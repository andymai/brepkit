//! Rounds wider than one of the two faces beside them.
//!
//! The plate's top is a ring between its smooth outer wall and a pit. Where
//! the ring is narrower than the round, the round stays tangent to the top's
//! plane carried on past the ring's inner edge, and ends sharply where it
//! meets the pit's wall. That is the same solid as the plate rounded before
//! its pit is cut, which gives the volumes expected here.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::TAU;

use brepkit_check::classify::{ClassifyOptions, PointClassification, classify_point};
use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::loft::loft;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::{make_cone, make_cylinder, make_sphere};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// A smooth closed outline in the plane at `z`, `radius` from the axis at
/// each angle near enough, as four edges smooth where they meet.
fn outline(topo: &mut Topology, radius: impl Fn(f64) -> f64, z: f64) -> FaceId {
    let d: Vec<Point3> = (0..8)
        .map(|k| {
            let a = TAU * f64::from(k) / 8.0;
            Point3::new(radius(a) * a.cos(), radius(a) * a.sin(), z)
        })
        .collect();
    let at = |i: usize| d[i % 8];
    let mix = |a: Point3, b: Point3, t: f64| a + (b - a) * t;
    let spans: Vec<[Point3; 3]> = (0..8)
        .map(|k| {
            let b1 = mix(at(k + 1), at(k + 2), 1.0 / 3.0);
            let b2 = mix(at(k + 1), at(k + 2), 2.0 / 3.0);
            [mix(mix(at(k), at(k + 1), 2.0 / 3.0), b1, 0.5), b1, b2]
        })
        .collect();
    let corners: Vec<_> = (0..4)
        .map(|k| topo.add_vertex(Vertex::new(spans[2 * k][0], 1e-7)))
        .collect();
    let edges = (0..4)
        .map(|k| {
            let (p, q, r) = (spans[2 * k], spans[2 * k + 1], spans[(2 * k + 2) % 8]);
            let curve = NurbsCurve::new(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0],
                vec![p[0], p[1], p[2], q[0], q[1], q[2], r[0]],
                vec![1.0; 7],
            )
            .unwrap();
            let edge = Edge::new(
                corners[k],
                corners[(k + 1) % 4],
                EdgeCurve::NurbsCurve(curve),
            );
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    make_planar_face_from_wire(topo, wire).unwrap()
}

/// The plate, ten high.
fn plate(topo: &mut Topology) -> SolidId {
    let outer = outline(topo, |a| 1.5f64.mul_add((2.0 * a).cos(), 15.0), 0.0);
    extrude(topo, outer, Vec3::new(0.0, 0.0, 1.0), 10.0).unwrap()
}

/// The plate with a conical pit four deep, `rim` in radius at the top.
fn with_cone(topo: &mut Topology, rim: f64, degrees: f64) -> SolidId {
    let plate = plate(topo);
    let slope = degrees.to_radians().tan().max(0.5);
    let cone = make_cone(topo, rim - 4.0 / slope, rim + 2.0 / slope, 6.0).unwrap();
    transform_solid(topo, cone, &Mat4::translation(0.0, 0.0, 6.0)).unwrap();
    boolean(topo, BooleanOp::Cut, plate, cone).unwrap()
}

/// The plate with its top on a cylinder along y, and a freeform pit.
fn domed(topo: &mut Topology) -> SolidId {
    let plate = plate(topo);
    let rod = make_cylinder(topo, 40.0, 80.0).unwrap();
    let lay = Mat4::translation(0.0, 40.0, -30.0) * Mat4::rotation_x(TAU / 4.0);
    transform_solid(topo, rod, &lay).unwrap();
    let domed = boolean(topo, BooleanOp::Intersect, plate, rod).unwrap();
    let size = |size: f64| move |a: f64| size * 0.06f64.mul_add((3.0 * a).cos(), 1.0);
    let low = outline(topo, size(7.8), 6.0);
    let high = outline(topo, size(14.2), 14.0);
    let pit = loft(topo, &[low, high]).unwrap();
    boolean(topo, BooleanOp::Cut, domed, pit).unwrap()
}

/// A plate 30 long, 20 deep and ten high whose front is a freeform wall,
/// its top sloping off at `degrees` from a straight crease `y0` back.
fn open_plate(topo: &mut Topology, y0: f64, degrees: f64) -> SolidId {
    open_plate_with(topo, [4.0, -4.0], y0, degrees, None)
}

/// The same, its front bent to the poles at the heights `bend`, and with what
/// `left` makes left standing where the slope takes the plate off.
fn open_plate_with(
    topo: &mut Topology,
    bend: [f64; 2],
    y0: f64,
    degrees: f64,
    left: Option<Tool>,
) -> SolidId {
    let prism = |topo: &mut Topology, points: &[Point3], front: Option<NurbsCurve>, by: Vec3| {
        let corners: Vec<_> = points
            .iter()
            .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
            .collect();
        let edges = (0..corners.len())
            .map(|k| {
                let curve = match &front {
                    Some(front) if k == 0 => EdgeCurve::NurbsCurve(front.clone()),
                    _ => EdgeCurve::Line,
                };
                let edge = Edge::new(corners[k], corners[(k + 1) % corners.len()], curve);
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let face = make_planar_face_from_wire(topo, wire).unwrap();
        let length = by.length();
        extrude(topo, face, by.normalize().unwrap(), length).unwrap()
    };
    let front = [(0.0, 0.0), (10.0, bend[0]), (20.0, bend[1]), (30.0, 0.0)];
    let front = front.map(|(x, y)| Point3::new(x, y, 0.0)).to_vec();
    let corners = [
        front[0],
        front[3],
        Point3::new(30.0, 20.0, 0.0),
        Point3::new(0.0, 20.0, 0.0),
    ];
    let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let front = NurbsCurve::new(3, knots, front, vec![1.0; 4]).unwrap();
    let plate = prism(topo, &corners, Some(front), Vec3::new(0.0, 0.0, 10.0));
    // The slope goes down eight, then level.
    let run = 8.0 / degrees.to_radians().tan();
    let slope = [
        (y0, 10.0),
        (y0 + run, 2.0),
        (40.0, 2.0),
        (40.0, 30.0),
        (y0, 30.0),
    ]
    .map(|(y, z)| Point3::new(-5.0, y, z));
    let mut tool = prism(topo, &slope, None, Vec3::new(40.0, 0.0, 0.0));
    if let Some(left) = left {
        let left = left(topo);
        tool = boolean(topo, BooleanOp::Cut, tool, left).unwrap();
    }
    boolean(topo, BooleanOp::Cut, plate, tool).unwrap()
}

/// The freeform edge of the open plate's top.
fn front_edge(topo: &Topology, solid: SolidId) -> Vec<EdgeId> {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&edge| {
            let data = topo.edge(edge).unwrap();
            let high = |v| (topo.vertex(v).unwrap().point().z() - 10.0).abs() < 1e-9;
            matches!(data.curve(), EdgeCurve::NurbsCurve(_))
                && high(data.start())
                && high(data.end())
        })
        .collect()
}

/// The edges between the plate's outer wall and its top.
fn outer_edges(topo: &Topology, solid: SolidId) -> Vec<EdgeId> {
    let adjacency = topo.build_adjacency(solid).unwrap();
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&edge| {
            let data = topo.edge(edge).unwrap();
            let a = topo.vertex(data.start()).unwrap().point();
            let b = topo.vertex(data.end()).unwrap().point();
            let (t0, t1) = data.curve().domain_with_endpoints(a, b);
            let middle = data
                .curve()
                .evaluate_with_endpoints(f64::midpoint(t0, t1), a, b);
            let walls = adjacency
                .faces_for_edge(edge)
                .iter()
                .filter(|&&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_)))
                .count();
            walls == 1
                && [a, b, middle]
                    .iter()
                    .all(|p| p.x().hypot(p.y()) > 12.45 && p.z() > 5.0)
        })
        .collect()
}

/// Places by the middle of each of `edges`, a part's edges rounded at
/// `radius`: a little in from the edge, where the round takes the part off,
/// and a little inside the wall past the round, where it leaves it.
fn probes(topo: &Topology, solid: SolidId, edges: &[EdgeId], radius: f64) -> Vec<(Point3, bool)> {
    let adjacency = topo.build_adjacency(solid).unwrap();
    let mut probes = Vec::new();
    for &edge in edges {
        let data = topo.edge(edge).unwrap();
        let a = topo.vertex(data.start()).unwrap().point();
        let b = topo.vertex(data.end()).unwrap().point();
        let (t0, t1) = data.curve().domain_with_endpoints(a, b);
        let at = data
            .curve()
            .evaluate_with_endpoints(0.45f64.mul_add(t1 - t0, t0), a, b);
        let mut wall = Vec3::new(0.0, 0.0, 0.0);
        let mut top = wall;
        for &face in adjacency.faces_for_edge(edge) {
            let face = topo.face(face).unwrap();
            let (u, v) = face.surface().project_point(at).unwrap_or((0.0, 0.0));
            let normal = face.surface().normal(u, v);
            let out = if face.is_reversed() { -normal } else { normal };
            if matches!(face.surface(), FaceSurface::Nurbs(_)) {
                wall = out;
            } else {
                top = out;
            }
        }
        probes.push((at - (wall + top) * (0.05 * radius), false));
        probes.push((at - top * (1.2 * radius) - wall * (0.05 * radius), true));
    }
    probes
}

/// Rounds the edges `pick` gives of `build`'s part as built, turned and mirrored:
/// each time the part has `faces` faces. Gives the volumes before and after.
fn rounded(
    build: impl Fn(&mut Topology) -> SolidId,
    pick: impl Fn(&Topology, SolidId) -> Vec<EdgeId>,
    radius: f64,
    faces: usize,
) -> Vec<(f64, f64)> {
    let mut volumes = Vec::new();
    for pose in ["as built", "turned", "mirrored"] {
        let mut topo = Topology::new();
        let mut solid = build(&mut topo);
        let edges = pick(&topo, solid);
        assert!(!edges.is_empty());
        let edges = if pose == "turned" {
            let turn =
                Mat4::translation(3.0, -7.0, 2.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.1);
            transform_solid(&mut topo, solid, &turn).unwrap();
            edges
        } else if pose == "mirrored" {
            let (on, across) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
            solid = mirror(&mut topo, solid, on, across).unwrap();
            pick(&topo, solid)
        } else {
            edges
        };
        let before = solid_volume(&topo, solid, 1e-3).unwrap();
        let result = fillet_v2(&mut topo, solid, &edges, radius).unwrap();
        let own = solid_edges(&topo, result.solid).unwrap();
        let input = solid_edges(&topo, solid).unwrap();
        assert!(!own.iter().any(|e| input.contains(e)), "{pose}: shared");
        assert!(result.failed.is_empty(), "{pose}: {:?}", result.failed);
        let report = validate_solid(&topo, result.solid).unwrap();
        assert!(report.is_valid(), "{pose}: {:?}", report.issues);
        for deflection in [0.05, 0.5] {
            let mesh = tessellate_solid(&topo, result.solid, deflection).unwrap();
            assert!(is_watertight(&mesh), "{pose}: open at {deflection}");
        }
        for (at, left) in probes(&topo, solid, &edges, radius) {
            let options = ClassifyOptions::default();
            let found = classify_point(&topo, result.solid, at, &options).unwrap();
            let expected = if left {
                PointClassification::Inside
            } else {
                PointClassification::Outside
            };
            assert_eq!(found, expected, "{pose}: at {at:?}");
        }
        volumes.push((before, solid_volume(&topo, result.solid, 1e-3).unwrap()));
        assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), faces);
    }
    volumes
}

/// The plate with a conical pit, its round to take `off` off it.
fn check_cone((rim, degrees): (f64, f64), radius: f64, off: f64, faces: usize) {
    for (before, after) in rounded(
        |topo| with_cone(topo, rim, degrees),
        outer_edges,
        radius,
        faces,
    ) {
        let gone = before - after;
        assert!((gone - off).abs() < 1e-3, "took off {gone}, not {off}");
    }
}

#[test]
fn narrow_in_two_places() {
    check_cone((10.0, 30.0), 3.0, 156.515_76, 13);
    check_cone((11.5, 60.0), 2.0, 69.826_77, 13);
    check_cone((12.3, 30.0), 1.0, 17.392_69, 13);
}

#[test]
fn narrow_all_round() {
    check_cone((12.3, 30.0), 3.0, 137.853_81, 11);
    check_cone((12.3, 60.0), 3.0, 129.163_31, 11);
    check_cone((10.0, 60.0), 6.0, 566.921_05, 11);
}

#[test]
fn a_cylindrical_top_beside_a_freeform_pit() {
    for (_, after) in rounded(domed, outer_edges, 3.0, 16) {
        assert!((after - 4_416.691_46).abs() < 1e-3, "left {after}");
    }
}

/// An open round cut off at the plate's two ends, and over the slope between.
#[test]
fn an_open_edge() {
    for (y0, degrees, radius, off, faces) in [
        (3.0, 30.0, 2.0, 26.158_02, 10),
        (3.0, 60.0, 3.0, 58.333_90, 9),
        (2.0, 30.0, 1.0, 6.538_16, 10),
        (2.0, 60.0, 3.0, 54.449_41, 9),
    ] {
        let build = |topo: &mut Topology| open_plate(topo, y0, degrees);
        for (before, after) in rounded(build, front_edge, radius, faces) {
            let gone = before - after;
            assert!((gone - off).abs() < 1e-4, "took off {gone}, not {off}");
        }
    }
}

/// The edge where the top ends stored a little off the two faces it bounds,
/// as a file may hold it.
#[test]
fn a_crease_stored_off_its_faces() {
    for (rim, degrees, radius, off, faces, stray) in [
        (11.5, 60.0, 2.0, 69.826_77, 13, 1e-4),
        (12.3, 30.0, 1.0, 17.392_69, 13, 1e-4),
        (11.5, 60.0, 2.0, 69.826_77, 13, 1e-3),
        (12.3, 30.0, 2.0, 65.181_54, 13, 1e-3),
    ] {
        let build = |topo: &mut Topology| {
            let solid = with_cone(topo, rim, degrees);
            for edge in solid_edges(topo, solid).unwrap() {
                let data = topo.edge(edge).unwrap();
                let EdgeCurve::Circle(circle) = data.curve() else {
                    continue;
                };
                if (circle.radius() - rim).abs() > 1e-6 {
                    continue;
                }
                let loose = Circle3D::new_with_ref(
                    circle.center(),
                    circle.normal(),
                    rim + stray,
                    circle.u_axis(),
                )
                .unwrap();
                let (start, end) = (data.start(), data.end());
                let loose = EdgeCurve::Circle(loose);
                *topo.edge_mut(edge).unwrap() =
                    Edge::with_tolerance(start, end, loose, Some(2.0 * stray));
            }
            solid
        };
        for (before, after) in rounded(build, outer_edges, radius, faces) {
            let gone = before - after;
            // The edge's stray moves the measured areas either side of it.
            assert!(
                (gone - off).abs() < 300.0 * stray,
                "took off {gone}, not {off}"
            );
        }
    }
}

/// The open plate with `tool` cut from it, which breaks into the round: the
/// round is refused, and the part left alone.
fn check_refused(tool: impl Fn(&mut Topology) -> SolidId) {
    let mut topo = Topology::new();
    let plate = open_plate(&mut topo, 3.0, 60.0);
    let tool = tool(&mut topo);
    let solid = boolean(&mut topo, BooleanOp::Cut, plate, tool).unwrap();
    let edges = front_edge(&topo, solid);
    assert_eq!(edges.len(), 1);
    if let Ok(result) = fillet_v2(&mut topo, solid, &edges, 3.0) {
        assert!(!result.failed.is_empty(), "rounded through the tool");
    }
}

/// A bore along the open plate, its mouths clear of a round at three and its
/// middle where the front bulges out furthest: there its axis lies `under`
/// the round's top.
fn bore(topo: &mut Topology, size: f64, under: f64) -> SolidId {
    let bulge = 4.0 / 12.0f64.sqrt();
    let to = (3.0 - under) * 0.5f64.sqrt();
    let rod = make_cylinder(topo, size, 40.0).unwrap();
    let lay = Mat4::translation(-5.0, bulge + 3.0 - to, 7.0 + to) * Mat4::rotation_y(TAU / 4.0);
    transform_solid(topo, rod, &lay).unwrap();
    rod
}

/// No edge of the part tells that the round breaks into the bore.
#[test]
fn a_fine_bore_the_round_breaks_into_is_refused() {
    for size in [0.01, 0.03, 0.1] {
        check_refused(|topo| bore(topo, size, 0.6 * size));
    }
}

#[test]
fn a_fine_bore_just_under_the_round_stays() {
    let build = |topo: &mut Topology| {
        let plate = open_plate(topo, 3.0, 60.0);
        let rod = bore(topo, 0.03, 0.06);
        boolean(topo, BooleanOp::Cut, plate, rod).unwrap()
    };
    for (before, after) in rounded(build, front_edge, 3.0, 10) {
        let gone = before - after;
        assert!((gone - 58.333_90).abs() < 1e-4, "took off {gone}");
    }
}

/// A cavity the round runs into, wide or hardly at all.
#[test]
fn a_cavity_the_round_runs_into_is_refused() {
    for (size, into) in [(0.03, 0.03), (0.5, 0.05), (0.5, 0.01)] {
        check_refused(|topo| {
            let ball = make_sphere(topo, size, 32).unwrap();
            // The round's top, over the middle of the edge.
            let deep = 3.0 - (3.0 - size + into) * 0.5f64.sqrt();
            let place = Mat4::translation(15.0, deep, 10.0 - deep);
            transform_solid(topo, ball, &place).unwrap();
            ball
        });
    }
}

/// What makes a solid to fuse to a plate, or to cut from it.
type Tool<'a> = &'a dyn Fn(&mut Topology) -> SolidId;

/// The round takes off the corner between its two walls, and nothing that
/// stands out of it or lies deeper than the round. Its edges alone do not
/// tell: all of a dimple's rim can lie in the corner.
#[test]
fn a_pin_or_a_dimple_is_not_taken_off_whole() {
    let pin = |high: f64, at: (f64, f64, f64)| {
        move |topo: &mut Topology| {
            let pin = make_cylinder(topo, 0.6, high).unwrap();
            transform_solid(topo, pin, &Mat4::translation(at.0, at.1, at.2)).unwrap();
            pin
        }
    };
    let ball = |topo: &mut Topology| {
        let ball = make_sphere(topo, 1.2, 32).unwrap();
        transform_solid(topo, ball, &Mat4::translation(24.676_4, 0.4, 9.640_4)).unwrap();
        ball
    };
    let cases: [(f64, f64, f64, BooleanOp, Tool); 3] = [
        (
            2.1,
            15.0,
            3.0,
            BooleanOp::Fuse,
            &pin(5.3, (12.842_3, 2.398_2, 6.5)),
        ),
        (
            2.4,
            15.0,
            1.5,
            BooleanOp::Fuse,
            &pin(2.45, (9.699_9, 2.083, 8.0)),
        ),
        (3.2, 60.0, 4.0, BooleanOp::Cut, &ball),
    ];
    for (y0, degrees, radius, op, tool) in cases {
        for turned in [false, true] {
            let mut topo = Topology::new();
            let plate = open_plate(&mut topo, y0, degrees);
            let own = tool(&mut topo);
            let solid = boolean(&mut topo, op, plate, own).unwrap();
            let edges = front_edge(&topo, solid);
            assert_eq!(edges.len(), 1);
            if turned {
                let turn = Mat4::translation(3.0, -7.0, 2.0) * Mat4::rotation_x(0.7);
                transform_solid(&mut topo, solid, &turn).unwrap();
            }
            let Ok(result) = fillet_v2(&mut topo, solid, &edges, radius) else {
                continue;
            };
            if !result.failed.is_empty() {
                continue;
            }
            assert!(op == BooleanOp::Cut, "r {radius}: a round through a pin");
            // The dimple cut into the rounded plate.
            let mut exact = Topology::new();
            let plate = open_plate(&mut exact, y0, degrees);
            let edges = front_edge(&exact, plate);
            let round = fillet_v2(&mut exact, plate, &edges, radius).unwrap().solid;
            let own = tool(&mut exact);
            let want = boolean(&mut exact, op, round, own).unwrap();
            let want = solid_volume(&exact, want, 1e-3).unwrap();
            let got = solid_volume(&topo, result.solid, 1e-3).unwrap();
            assert!((got - want).abs() < 1e-3, "r {radius}: {got}, not {want}");
        }
    }
}

/// A pin and a dome on the slope by its crest, where the round ends: the
/// round leaves no gap between its faces, or is refused.
#[test]
fn a_round_by_a_pin_or_a_dome_on_the_slope_leaves_no_gap() {
    let lean = Mat4::rotation_x(-TAU / 6.0);
    let pin = |topo: &mut Topology| {
        let pin = make_cylinder(topo, 0.48, 2.8).unwrap();
        let up = Mat4::translation(7.109_618_12, 0.644, 9.923_789_76);
        transform_solid(topo, pin, &(up * lean * Mat4::translation(0.0, 0.0, -2.0))).unwrap();
        pin
    };
    let dome = |topo: &mut Topology| {
        let ball = make_sphere(topo, 0.2, 32).unwrap();
        let up = Mat4::translation(0.4, 2.496, 9.833_723_12);
        transform_solid(topo, ball, &(up * lean)).unwrap();
        ball
    };
    let cases: [(f64, Tool); 2] = [(0.6, &pin), (2.4, &dome)];
    for (y0, left) in cases {
        let mut topo = Topology::new();
        let bend = [-8.0 / 3.0; 2];
        let solid = open_plate_with(&mut topo, bend, y0, 60.0, Some(left));
        let edges = front_edge(&topo, solid);
        assert_eq!(edges.len(), 1);
        let Ok(result) = fillet_v2(&mut topo, solid, &edges, 4.0) else {
            continue;
        };
        if result.failed.is_empty() {
            let mesh = tessellate_solid(&topo, result.solid, 0.006).unwrap();
            assert!(is_watertight(&mesh), "crest at {y0}: a gap");
        }
    }
}

/// An edge with no angle picked with the others: it is left alone.
#[test]
fn with_a_smooth_edge_picked_too() {
    let mut topo = Topology::new();
    let solid = with_cone(&mut topo, 11.5, 60.0);
    let mut edges = outer_edges(&topo, solid);
    let upright = solid_edges(&topo, solid).unwrap().into_iter().find(|&e| {
        let data = topo.edge(e).unwrap();
        let [a, b] = [data.start(), data.end()].map(|v| topo.vertex(v).unwrap().point());
        a.x().hypot(a.y()) > 12.45 && (a.z() - b.z()).abs() > 9.0
    });
    edges.push(upright.unwrap());
    let before = solid_volume(&topo, solid, 1e-3).unwrap();
    let result = fillet_v2(&mut topo, solid, &edges, 2.0).unwrap();
    assert!(!result.succeeded.contains(&upright.unwrap()));
    let gone = before - solid_volume(&topo, result.solid, 1e-3).unwrap();
    assert!((gone - 69.826_77).abs() < 1e-3, "took off {gone}");
}
