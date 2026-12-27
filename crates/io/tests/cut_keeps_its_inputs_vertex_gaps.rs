//! A part swept along a spline rail, read from a file whose curves end a
//! little off their vertices (2.7e-4 on edges 1.6 long, more than a
//! ten-thousandth of them), cut by a tool. The reader covers those gaps with
//! the vertices' tolerances. The cut keeps the part's edges as they are but
//! builds its own vertices at the linear tolerance, so the result read as
//! invalid ("its curve misses its start vertex") though no edge moved. A
//! result vertex now takes a gap within the largest tolerance an input
//! vertex held: the cut is valid.
//!
//! The same holds for each function that makes a boolean, and for a rim that
//! starts and ends on one vertex: a cut that leaves such a rim whole became a
//! mesh.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_io::step::writer::write_step;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{
    BooleanOp, BooleanOptions, boolean, boolean_with_evolution, compound_cut,
};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::compound_ops::fuse_all;
use brepkit_operations::copy::copy_solid;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::{solid_bounding_box, solid_volume};
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::compound::Compound;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

#[test]
fn a_cut_keeps_the_vertex_gaps_its_inputs_held() {
    let mut topo = Topology::new();
    let part = read_step(include_str!("data/swept_spline_rail_part.step"), &mut topo).unwrap()[0];
    let tool = read_step(include_str!("data/swept_spline_rail_tool.step"), &mut topo).unwrap()[0];
    assert!(
        validate_solid(&topo, part).unwrap().is_valid(),
        "the part reads valid"
    );
    let cut = boolean(&mut topo, BooleanOp::Cut, part, tool).unwrap();
    let report = validate_solid(&topo, cut).unwrap();
    assert!(
        report.is_valid(),
        "{:?}",
        report
            .issues
            .iter()
            .map(|i| &i.description)
            .collect::<Vec<_>>()
    );
}

const HEIGHT: f64 = 10.0;

fn oval() -> NurbsCurve {
    let points: Vec<Point3> = [
        (20.0, 0.0),
        (20.0, 12.0),
        (0.0, 14.0),
        (-20.0, 12.0),
        (-20.0, -12.0),
        (0.0, -14.0),
        (20.0, -12.0),
        (20.0, 0.0),
    ]
    .iter()
    .map(|&(x, y)| Point3::new(x, y, 0.0))
    .collect();
    let mut knots = vec![0.0; 4];
    knots.extend([0.2, 0.4, 0.6, 0.8]);
    knots.extend([1.0; 4]);
    NurbsCurve::new(3, knots, points, vec![1.0; 8]).unwrap()
}

/// A prism on the oval whose wall is one face, closed on its own seam.
fn prism_with_one_wall(topo: &mut Topology) -> SolidId {
    let oval = oval();
    let raised = |z: f64| {
        let points = oval.control_points();
        let points = points.iter().map(|p| Point3::new(p.x(), p.y(), z));
        NurbsCurve::new(3, oval.knots().to_vec(), points.collect(), vec![1.0; 8]).unwrap()
    };
    let [low, high] = [0.0, HEIGHT].map(|z| {
        let curve = raised(z);
        let v = topo.add_vertex(Vertex::new(curve.control_points()[0], 1e-7));
        (
            v,
            topo.add_edge(Edge::new(v, v, EdgeCurve::NurbsCurve(curve))),
        )
    });
    let seam = topo.add_edge(Edge::new(low.0, high.0, EdgeCurve::Line));
    let net = oval
        .control_points()
        .iter()
        .map(|p| vec![*p, Point3::new(p.x(), p.y(), HEIGHT)])
        .collect();
    let surface = NurbsSurface::new(
        3,
        1,
        oval.knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        net,
        vec![vec![1.0; 2]; 8],
    )
    .unwrap();
    let mut face = |around: &[(_, bool)], surface| {
        let around = around.iter().map(|&(e, way)| OrientedEdge::new(e, way));
        let wire = topo.add_wire(Wire::new(around.collect(), true).unwrap());
        topo.add_face(Face::new(wire, vec![], surface))
    };
    let cap = |z: f64, d: f64| FaceSurface::Plane {
        normal: Vec3::new(0.0, 0.0, z),
        d,
    };
    let faces = vec![
        face(&[(low.1, false)], cap(-1.0, 0.0)),
        face(
            &[(low.1, true), (seam, true), (high.1, false), (seam, false)],
            FaceSurface::Nurbs(surface),
        ),
        face(&[(high.1, true)], cap(1.0, HEIGHT)),
    ];
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

fn prism_with_a_wall_in_pieces(topo: &mut Topology) -> SolidId {
    let oval = oval();
    let v = topo.add_vertex(Vertex::new(oval.control_points()[0], 1e-7));
    let rim = topo.add_edge(Edge::new(v, v, EdgeCurve::NurbsCurve(oval)));
    let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap());
    let base = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, base, Vec3::new(0.0, 0.0, 1.0), HEIGHT).unwrap()
}

/// The file with each vertex moved by what `off` gives for its place.
fn with_vertices_off(file: &str, off: impl Fn(Point3) -> Vec3) -> String {
    let vertices: Vec<&str> = file
        .lines()
        .filter_map(|line| line.split_once(" = VERTEX_POINT('', "))
        .map(|(_, point)| point.trim_end_matches(");"))
        .collect();
    let moved = file.lines().map(|line| {
        let Some((id, at)) = line.split_once(" = CARTESIAN_POINT('', (") else {
            return line.to_string();
        };
        if !vertices.contains(&id) {
            return line.to_string();
        }
        let at = at.trim_end_matches("));").split(',');
        let at: Vec<f64> = at.map(|x| x.trim().parse().unwrap()).collect();
        let at = Point3::new(at[0], at[1], at[2]);
        let (x, y, z) = {
            let moved = at + off(at);
            (moved.x(), moved.y(), moved.z())
        };
        format!("{id} = CARTESIAN_POINT('', ({x:.15E}, {y:.15E}, {z:.15E}));")
    });
    moved.collect::<Vec<_>>().join("\n")
}

/// The oval's area, and the part of it past x = 10 with y from -5 to 5.
fn areas() -> (f64, f64) {
    let (oval, steps) = (oval(), 200_000_u32);
    let at = |i: u32| oval.evaluate(f64::from(i) / f64::from(steps));
    let (mut whole, mut notch) = (0.0, 0.0);
    for i in 0..steps {
        let (p, q) = (at(i), at(i + 1));
        whole += (p.x() * q.y() - p.y() * q.x()) / 2.0;
        let middle = p + (q - p) * 0.5;
        if middle.x() > 10.0 && middle.y().abs() < 5.0 {
            notch += (middle.x() - 10.0) * (q.y() - p.y());
        }
    }
    (whole, notch)
}

type Op = fn(&mut Topology, SolidId, SolidId) -> SolidId;

const CUTS: [Op; 3] = [
    |topo, part, tool| boolean(topo, BooleanOp::Cut, part, tool).unwrap(),
    |topo, part, tool| {
        let cut = boolean_with_evolution(topo, BooleanOp::Cut, part, tool);
        cut.unwrap().0
    },
    |topo, part, tool| compound_cut(topo, part, &[tool], BooleanOptions::default()).unwrap(),
];

fn outward(by: f64) -> impl Fn(Point3) -> Vec3 {
    move |p| Vec3::new(p.x(), p.y(), 0.0) * (by / p.x().hypot(p.y()))
}

/// The result's mesh has no open edge, and the result holds the points that the
/// two solids say it does, on a grid over the tool, less those within 0.05 of a
/// face.
fn check_material(topo: &Topology, op: BooleanOp, [part, tool, result]: [SolidId; 3]) {
    let mesh = tessellate_solid(topo, result, 0.05).unwrap();
    assert!(is_watertight(&mesh), "the result's mesh is open");
    let over = solid_bounding_box(topo, tool).unwrap();
    let inside = |solid, p| match classify_point(topo, solid, p, 0.01, 0.05).unwrap() {
        PointClassification::Inside => Some(true),
        PointClassification::Outside => Some(false),
        PointClassification::OnBoundary => None,
    };
    let steps = 7_u32;
    let at =
        |low: f64, high: f64, i: u32| low + (high - low) * (f64::from(i) + 0.5) / f64::from(steps);
    let mut shared = 0;
    for i in 0..steps * steps * steps {
        let p = Point3::new(
            at(over.min.x(), over.max.x(), i % steps),
            at(over.min.y(), over.max.y(), i / steps % steps),
            at(over.min.z(), over.max.z(), i / steps / steps),
        );
        let (Some(a), Some(b)) = (inside(part, p), inside(tool, p)) else {
            continue;
        };
        shared += u32::from(a && b);
        let want = match op {
            BooleanOp::Cut => a && !b,
            BooleanOp::Fuse => a || b,
            BooleanOp::Intersect => a && b,
        };
        assert_eq!(inside(result, p), Some(want), "{op:?} at {p:?}");
    }
    assert!(shared > 0, "no point of the grid lies in both solids");
}

/// Runs `op` in three poses on the prism, read from a file with its vertices
/// off their edges, and on the tool. The result is valid, keeps the spline
/// walls, and has the volume `want`.
fn check(
    (kind, op): (BooleanOp, Op),
    prism: fn(&mut Topology) -> SolidId,
    off: impl Fn(Point3) -> Vec3,
    tool: impl Fn(&mut Topology) -> SolidId,
    want: f64,
) {
    let turned = Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4);
    let mirrored = Mat4::scale(-1.0, 1.0, 1.0);
    for pose in [Mat4::identity(), turned, mirrored] {
        let mut topo = Topology::new();
        let exact = prism(&mut topo);
        let file = with_vertices_off(&write_step(&topo, &[exact]).unwrap(), &off);
        let part = read_step(&file, &mut topo).unwrap()[0];
        assert!(validate_solid(&topo, part).unwrap().is_valid());
        let tool = tool(&mut topo);
        for solid in [part, tool] {
            transform_solid(&mut topo, solid, &pose).unwrap();
        }
        let result = op(&mut topo, part, tool);
        let report = validate_solid(&topo, result).unwrap();
        let issues: Vec<_> = report.issues.iter().map(|i| &i.description).collect();
        assert!(report.is_valid(), "{issues:?}");
        let faces = solid_faces(&topo, result).unwrap();
        let is_spline = |&f: &_| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_));
        let count = faces.len();
        assert!(faces.iter().any(is_spline), "{count} faces, no spline wall");
        let volume = solid_volume(&topo, result, 0.01).unwrap();
        assert!((volume - want).abs() < 0.3, "{volume} against {want}");
        check_material(&topo, kind, [part, tool, result]);
    }
}

/// A box across the prism's top rim.
fn across_the_rim(topo: &mut Topology) -> SolidId {
    let tool = make_box(topo, 20.0, 10.0, 10.0).unwrap();
    transform_solid(topo, tool, &Mat4::translation(10.0, -5.0, 5.0)).unwrap();
    tool
}

#[test]
fn each_cut_covers_the_gaps_at_a_walls_rims() {
    let (whole, notch) = areas();
    for op in CUTS.map(|cut| (BooleanOp::Cut, cut)) {
        let want = whole * HEIGHT - notch * 5.0;
        check(
            op,
            prism_with_a_wall_in_pieces,
            outward(1e-4),
            across_the_rim,
            want,
        );
        check(op, prism_with_one_wall, outward(2e-5), across_the_rim, want);
    }
}

#[test]
fn a_fuse_of_many_covers_the_gaps_at_a_walls_rims() {
    let op: Op = |topo, part, tool| {
        let twin = copy_solid(topo, tool).unwrap();
        let all = topo.add_compound(Compound::new(vec![part, tool, twin]));
        fuse_all(topo, all).unwrap()
    };
    let (whole, notch) = areas();
    let want = whole * HEIGHT + 2000.0 - notch * 5.0;
    check(
        (BooleanOp::Fuse, op),
        prism_with_a_wall_in_pieces,
        outward(1e-4),
        across_the_rim,
        want,
    );
}

/// A hole from the top cap out of the wall crosses neither rim, so each rim
/// stays whole, on its one vertex. A grid integral of the hole's share of the
/// prism gives 87.23.
#[test]
fn each_cut_covers_the_gap_of_a_rim_it_leaves_whole() {
    let slanted = |topo: &mut Topology| {
        let tool = make_cylinder(topo, 1.5, 40.0).unwrap();
        let place = Mat4::translation(-9.0, 1.0, 10.0)
            * Mat4::rotation_y(-2.18)
            * Mat4::translation(0.0, 0.0, -8.0);
        transform_solid(topo, tool, &place).unwrap();
        tool
    };
    let want = areas().0 * HEIGHT - 87.23;
    for op in CUTS.map(|cut| (BooleanOp::Cut, cut)) {
        let off = |_| Vec3::new(6e-5, 6e-5, 5e-5);
        check(op, prism_with_one_wall, off, slanted, want);
        // The hole's section ends on an edge that is 1e-4 off, and misses it by
        // its own fit's error more: 1.22e-4.
        check(
            op,
            prism_with_a_wall_in_pieces,
            outward(1e-4),
            slanted,
            want,
        );
    }
}

/// Three tools that reach into each other, taken at once: they are fused
/// first, and each step works on the result of the one before. The answer is
/// the same as that of one boolean after another.
#[test]
fn many_tools_at_once_cover_the_gaps_of_each_step() {
    let tools = |topo: &mut Topology, pose: &Mat4| {
        let block = make_box(topo, 11.0, 6.0, 14.2).unwrap();
        let long = make_cylinder(topo, 4.94, 29.7).unwrap();
        let short = make_cylinder(topo, 5.53, 15.2).unwrap();
        let placed = [
            (block, Mat4::translation(-3.1, -15.9, 3.0)),
            (
                long,
                Mat4::translation(-17.6, 6.2, 7.3)
                    * Mat4::rotation_z(1.97)
                    * Mat4::rotation_x(-0.6)
                    * Mat4::translation(0.0, 0.0, -14.85),
            ),
            (
                short,
                Mat4::translation(2.85, -12.9, 5.6)
                    * Mat4::rotation_z(0.93)
                    * Mat4::rotation_x(-0.47)
                    * Mat4::translation(0.0, 0.0, -7.6),
            ),
        ];
        placed.map(|(tool, place)| {
            transform_solid(topo, tool, &(*pose * place)).unwrap();
            tool
        })
    };
    let turned = Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4);
    let mirrored = Mat4::scale(-1.0, 1.0, 1.0);
    for pose in [Mat4::identity(), turned, mirrored] {
        for kind in [BooleanOp::Cut, BooleanOp::Fuse] {
            let mut topo = Topology::new();
            let exact = prism_with_a_wall_in_pieces(&mut topo);
            let file = write_step(&topo, &[exact]).unwrap();
            let part = read_step(&with_vertices_off(&file, outward(1e-4)), &mut topo).unwrap()[0];
            transform_solid(&mut topo, part, &pose).unwrap();
            let tools = tools(&mut topo, &pose);
            let one_by_one = tools
                .iter()
                .try_fold(part, |left, &tool| boolean(&mut topo, kind, left, tool))
                .unwrap();
            let at_once = if kind == BooleanOp::Cut {
                compound_cut(&mut topo, part, &tools, BooleanOptions::default()).unwrap()
            } else {
                let all = std::iter::once(part).chain(tools).collect();
                let all = topo.add_compound(Compound::new(all));
                fuse_all(&mut topo, all).unwrap()
            };
            let volume = |solid| solid_volume(&topo, solid, 0.01).unwrap();
            let off = (volume(at_once) - volume(one_by_one)).abs();
            assert!(off < 0.1, "{kind:?}: {off} between the two ways");
            for solid in [one_by_one, at_once] {
                let report = validate_solid(&topo, solid).unwrap();
                let issues: Vec<_> = report.issues.iter().map(|i| &i.description).collect();
                assert!(report.is_valid(), "{kind:?}: {issues:?}");
                let faces = solid_faces(&topo, solid).unwrap();
                let is_spline =
                    |&f: &_| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_));
                assert!(faces.iter().any(is_spline), "{kind:?}: no spline wall");
            }
        }
    }
}
