//! A prism on a closed B-spline profile as a file holds it: one wall closed
//! round its profile (a single rational B-spline closed along u), bounded by
//! its two rims and its seam each way, and two plane caps bounded by one rim
//! each. A box cut through its wall stays exact, as the same cut does on the
//! prism brepkit extrudes, whose wall comes in pieces. A band of a longer
//! closed wall bounds only its own part of it.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{
    BooleanOp, BooleanOptions, boolean_with_evolution, boolean_with_options, mesh_fallback_count,
    mesh_fallback_declined_count,
};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const HEIGHT: f64 = 10.0;

/// Held by each test that runs or declines the mesh fallback: its counters
/// are the whole process's.
static FALLBACKS: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A closed cubic B-spline round an oval about the origin in z = 0, run
/// counter-clockwise seen from +z, clamped at its start on +x.
fn oval() -> NurbsCurve {
    let pts: Vec<Point3> = [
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
    let n = pts.len();
    let mut knots = vec![0.0; 4];
    #[allow(clippy::cast_precision_loss)]
    knots.extend((1..n - 3).map(|k| k as f64 / (n - 3) as f64));
    knots.extend([1.0; 4]);
    NurbsCurve::new(3, knots, pts, vec![1.0; n]).unwrap()
}

/// The closed curve `c` started over at its parameter `t`.
fn rebased(c: &NurbsCurve, t: f64) -> NurbsCurve {
    let pieces = brepkit_heal::upgrade::split_curve::split_curve_at_params(c, &[t]).unwrap();
    let (a, b) = (&pieces[0], &pieces[1]);
    let (a0, _) = a.domain();
    let (b0, b1) = b.domain();
    let mut knots: Vec<f64> = b.knots()[..b.knots().len() - 1]
        .iter()
        .map(|&k| k - b0)
        .collect();
    knots.extend(
        a.knots()[c.degree() + 1..]
            .iter()
            .map(|&k| k - a0 + b1 - b0),
    );
    let mut points = b.control_points().to_vec();
    points.extend_from_slice(&a.control_points()[1..]);
    let mut weights = b.weights().to_vec();
    weights.extend_from_slice(&a.weights()[1..]);
    NurbsCurve::new(c.degree(), knots, points, weights).unwrap()
}

/// The profile's point `t` along it, at height `z`.
fn on_wall(t: f64, z: f64) -> Point3 {
    let p = oval().evaluate(t);
    Point3::new(p.x(), p.y(), z)
}

/// A seam from the foot of the wall's closing line to its head that runs
/// `reach` along the profile at half height: on the wall, off the line. Each
/// half moves evenly along the profile and up, within the profile's first
/// knot span, so each is one cubic.
fn bent_seam(reach: f64) -> NurbsCurve {
    let half = |from: (f64, f64), to: (f64, f64)| {
        let at = |s: f64| on_wall((to.0 - from.0) * s + from.0, (to.1 - from.1) * s + from.1);
        let origin = Point3::new(0.0, 0.0, 0.0);
        let [p0, p1, p2, p3] = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0].map(|s| at(s) - origin);
        let near = p1 * 27.0 - p0 * 8.0 - p3;
        let far = p2 * 27.0 - p0 - p3 * 8.0;
        [
            origin + p0,
            origin + (near * 2.0 - far) * (1.0 / 18.0),
            origin + (far * 2.0 - near) * (1.0 / 18.0),
            origin + p3,
        ]
    };
    let mut points = half((0.0, 0.0), (reach, 0.5 * HEIGHT)).to_vec();
    points.extend_from_slice(&half((reach, 0.5 * HEIGHT), (0.0, HEIGHT))[1..]);
    let mut knots = vec![0.0; 4];
    knots.extend([0.5; 3]);
    knots.extend([1.0; 4]);
    NurbsCurve::new(3, knots, points, vec![1.0; 7]).unwrap()
}

/// How a file writes the prism's one closed wall.
#[derive(Clone, Copy)]
struct Written {
    /// Where along the profile the two vertices and the seam stand.
    seam_at: f64,
    /// Where along the profile each rim's curve starts, bottom then top.
    rim_starts: [f64; 2],
    /// How far along the profile the seam runs at half height; zero for the
    /// straight ruling.
    bend: f64,
    /// Whether the wall's surface closes along v rather than u.
    closes_v: bool,
}

/// The plain way: seam, rims and surface all start at the profile's start.
const PLAIN: Written = Written {
    seam_at: 0.0,
    rim_starts: [0.0, 0.0],
    bend: 0.0,
    closes_v: false,
};

/// The prism with its wall one face closed round the profile, as `written`.
fn written_prism(topo: &mut Topology, written: Written) -> SolidId {
    let curve = oval();
    let up: Vec<Point3> = curve
        .control_points()
        .iter()
        .map(|p| Point3::new(p.x(), p.y(), HEIGHT))
        .collect();
    let columns: Vec<Vec<Point3>> = curve
        .control_points()
        .iter()
        .zip(&up)
        .map(|(&low, &high)| vec![low, high])
        .collect();
    let wall = if written.closes_v {
        NurbsSurface::new(
            1,
            curve.degree(),
            vec![0.0, 0.0, 1.0, 1.0],
            curve.knots().to_vec(),
            vec![curve.control_points().to_vec(), up],
            vec![curve.weights().to_vec(); 2],
        )
    } else {
        NurbsSurface::new(
            curve.degree(),
            1,
            curve.knots().to_vec(),
            vec![0.0, 0.0, 1.0, 1.0],
            columns,
            curve.weights().iter().map(|&w| vec![w, w]).collect(),
        )
    }
    .unwrap();
    let rim = |start: f64, z: f64| {
        let from = if start > 0.0 {
            rebased(&curve, start)
        } else {
            curve.clone()
        };
        NurbsCurve::new(
            from.degree(),
            from.knots().to_vec(),
            from.control_points()
                .iter()
                .map(|p| Point3::new(p.x(), p.y(), z))
                .collect(),
            from.weights().to_vec(),
        )
        .unwrap()
    };
    let a = topo.add_vertex(Vertex::new(on_wall(written.seam_at, 0.0), 1e-7));
    let b = topo.add_vertex(Vertex::new(on_wall(written.seam_at, HEIGHT), 1e-7));
    let low = topo.add_edge(Edge::new(
        a,
        a,
        EdgeCurve::NurbsCurve(rim(written.rim_starts[0], 0.0)),
    ));
    let high = topo.add_edge(Edge::new(
        b,
        b,
        EdgeCurve::NurbsCurve(rim(written.rim_starts[1], HEIGHT)),
    ));
    let seam_curve = if written.bend == 0.0 {
        EdgeCurve::Line
    } else {
        EdgeCurve::NurbsCurve(bent_seam(written.bend))
    };
    let seam = topo.add_edge(Edge::new(a, b, seam_curve));
    let mut round = [(low, true), (seam, true), (high, false), (seam, false)];
    // A reversed face's wire runs the other way about its surface's normal.
    if written.closes_v {
        round.reverse();
        round = round.map(|(edge, forward)| (edge, !forward));
    }
    let round = round
        .map(|(edge, forward)| OrientedEdge::new(edge, forward))
        .to_vec();
    let wall_wire = topo.add_wire(Wire::new(round, true).unwrap());
    // The profile runs counter-clockwise seen from +z, so along it crossed
    // with up faces out: the natural normal with u along the profile, and its
    // opposite with v along it.
    let surface = FaceSurface::Nurbs(wall);
    let wall = topo.add_face(if written.closes_v {
        Face::new_reversed(wall_wire, vec![], surface)
    } else {
        Face::new(wall_wire, vec![], surface)
    });
    let bottom_wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(low, false)], true).unwrap());
    let bottom = topo.add_face(Face::new(
        bottom_wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, -1.0),
            d: 0.0,
        },
    ));
    let top_wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(high, true)], true).unwrap());
    let top = topo.add_face(Face::new(
        top_wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: HEIGHT,
        },
    ));
    let shell = topo.add_shell(Shell::new(vec![bottom, wall, top]).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// The prism brepkit extrudes from the same profile, its wall in pieces.
fn extruded_prism(topo: &mut Topology) -> SolidId {
    let curve = oval();
    let p0 = curve.control_points()[0];
    let v = topo.add_vertex(Vertex::new(p0, 1e-7));
    let e = topo.add_edge(Edge::new(v, v, EdgeCurve::NurbsCurve(curve)));
    let w = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap());
    let f = make_planar_face_from_wire(topo, w).unwrap();
    extrude(topo, f, Vec3::new(0.0, 0.0, 1.0), HEIGHT).unwrap()
}

/// A box cut from the prism, with points of the prism it takes away and
/// points it leaves. `length` is along x.
struct Cut {
    corner: (f64, f64, f64),
    length: f64,
    height: f64,
    taken: &'static [(f64, f64, f64)],
    left: &'static [(f64, f64, f64)],
}

/// The box's extent along y.
const WIDTH: f64 = 10.0;

/// Boxes through the wall: across the top cap, across the bottom cap, two up
/// through the top cap on either side, and five strictly between the caps: two
/// clear of the profile's start and its middle, one across each, and one
/// through the wall at both.
const CUTS: [Cut; 9] = [
    Cut {
        corner: (10.0, -5.0, 5.0),
        length: 20.0,
        height: 10.0,
        taken: &[(15.0, 0.0, 8.0)],
        left: &[(15.0, 0.0, 2.0), (0.0, 0.0, 8.0), (-15.0, 0.0, 8.0)],
    },
    Cut {
        corner: (10.0, -5.0, -5.0),
        length: 20.0,
        height: 10.0,
        taken: &[(15.0, 0.0, 2.0)],
        left: &[(15.0, 0.0, 8.0), (0.0, 0.0, 2.0), (-15.0, 0.0, 2.0)],
    },
    Cut {
        corner: (-30.0, 4.0, 2.0),
        length: 20.0,
        height: 10.0,
        taken: &[(-14.0, 7.0, 5.0)],
        left: &[(-14.0, 7.0, 1.0), (-14.0, 0.0, 5.0), (0.0, 7.0, 5.0)],
    },
    Cut {
        corner: (-5.0, 8.0, 2.0),
        length: 20.0,
        height: 10.0,
        taken: &[(0.0, 10.0, 5.0)],
        left: &[(0.0, 10.0, 1.0), (0.0, 6.0, 5.0), (-10.0, 7.0, 5.0)],
    },
    Cut {
        corner: (-5.0, 8.0, 3.0),
        length: 20.0,
        height: 4.0,
        taken: &[(0.0, 10.0, 5.0)],
        left: &[(0.0, 10.0, 1.5), (0.0, 10.0, 8.5), (0.0, 6.0, 5.0)],
    },
    Cut {
        corner: (-30.0, 4.0, 3.0),
        length: 20.0,
        height: 4.0,
        taken: &[(-14.0, 7.0, 5.0)],
        left: &[(-14.0, 7.0, 1.5), (-14.0, 7.0, 8.5), (0.0, 7.0, 5.0)],
    },
    Cut {
        corner: (10.0, -5.0, 3.0),
        length: 20.0,
        height: 4.0,
        taken: &[(15.0, 0.0, 5.0)],
        left: &[(15.0, 0.0, 1.5), (15.0, 0.0, 8.5), (0.0, 0.0, 5.0)],
    },
    Cut {
        corner: (-30.0, -5.0, 3.0),
        length: 20.0,
        height: 4.0,
        taken: &[(-14.0, 0.0, 5.0)],
        left: &[(-14.0, 0.0, 1.5), (-14.0, 0.0, 8.5), (0.0, 0.0, 5.0)],
    },
    Cut {
        corner: (-30.0, -5.0, 3.0),
        length: 60.0,
        height: 4.0,
        taken: &[(15.0, 0.0, 5.0), (0.0, 0.0, 5.0), (-14.0, 0.0, 5.0)],
        left: &[(15.0, 0.0, 1.5), (0.0, 0.0, 8.5), (0.0, 8.0, 5.0)],
    },
];

fn block(topo: &mut Topology, cut: &Cut) -> SolidId {
    let block = make_box(topo, cut.length, WIDTH, cut.height).unwrap();
    let at = Mat4::translation(cut.corner.0, cut.corner.1, cut.corner.2);
    transform_solid(topo, block, &at).unwrap();
    block
}

fn try_cut(
    topo: &mut Topology,
    prism: SolidId,
    cut: &Cut,
    mesh_fallback: bool,
) -> Result<SolidId, brepkit_operations::OperationsError> {
    let block = block(topo, cut);
    let options = BooleanOptions {
        mesh_fallback,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, BooleanOp::Cut, prism, block, options)
}

fn side(topo: &Topology, solid: SolidId, p: (f64, f64, f64)) -> PointClassification {
    classify_point(topo, solid, Point3::new(p.0, p.1, p.2), 0.01, 1e-6).unwrap()
}

/// The volume the same cut leaves of the prism brepkit extrudes, once each
/// probe is known to stand inside the uncut prism and on its stated side of
/// the box.
fn reference_volume(cut: &Cut) -> f64 {
    let mut topo = Topology::new();
    let prism = extruded_prism(&mut topo);
    let in_box = |p: (f64, f64, f64)| {
        [
            (p.0 - cut.corner.0, cut.length),
            (p.1 - cut.corner.1, WIDTH),
            (p.2 - cut.corner.2, cut.height),
        ]
        .iter()
        .all(|&(along, size)| along > 0.0 && along < size)
    };
    for (points, taken) in [(cut.taken, true), (cut.left, false)] {
        for &p in points {
            assert_eq!(side(&topo, prism, p), PointClassification::Inside, "{p:?}");
            assert_eq!(in_box(p), taken, "{p:?}");
        }
    }
    let left = try_cut(&mut topo, prism, cut, false).unwrap();
    solid_volume(&topo, left, 0.001).unwrap()
}

/// Whether `solid` keeps a B-spline face. A mesh result has plane faces only.
fn has_spline_face(topo: &Topology, solid: SolidId) -> bool {
    solid_faces(topo, solid)
        .unwrap()
        .into_iter()
        .any(|f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_)))
}

/// `result` held to the extruded prism's cut: valid, closed, its volume within
/// `within` of that one, the probes it takes outside and those it leaves
/// inside.
fn assert_cut(
    topo: &Topology,
    result: SolidId,
    cut: &Cut,
    expected: f64,
    within: f64,
    label: &str,
) {
    assert!(
        is_watertight(&tessellate_solid(topo, result, 0.05).unwrap()),
        "{label}: not watertight"
    );
    assert_cut_solid(topo, result, cut, expected, within, label);
}

/// [`assert_cut`] without the mesh.
fn assert_cut_solid(
    topo: &Topology,
    result: SolidId,
    cut: &Cut,
    expected: f64,
    within: f64,
    label: &str,
) {
    let report = validate_solid(topo, result).unwrap();
    assert!(report.is_valid(), "{label}: {:?}", report.issues);
    let volume = solid_volume(topo, result, 0.001).unwrap();
    assert!(
        (volume - expected).abs() < within * expected,
        "{label}: {volume} against {expected}"
    );
    for (points, want) in [
        (cut.taken, PointClassification::Outside),
        (cut.left, PointClassification::Inside),
    ] {
        for &p in points {
            assert_eq!(side(topo, result, p), want, "{label}: {p:?}");
        }
    }
}

/// Every cut of the prism as `written` stays exact, with the mesh fallback
/// off and on.
fn assert_cuts_exactly(written: Written, name: &str) {
    for cut in &CUTS {
        let expected = reference_volume(cut);
        for mesh_fallback in [false, true] {
            let label = format!(
                "{name}, box {:?} {} high, mesh fallback {mesh_fallback}",
                cut.corner, cut.height
            );
            let mut topo = Topology::new();
            let prism = written_prism(&mut topo, written);
            assert!(validate_solid(&topo, prism).unwrap().is_valid(), "{label}");
            let result = try_cut(&mut topo, prism, cut, mesh_fallback)
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert!(
                has_spline_face(&topo, result),
                "{label}: no B-spline face survives"
            );
            assert_cut(&topo, result, cut, expected, 1e-6, &label);
        }
    }
}

/// A box through the closed wall, across a cap or between them, cuts as it
/// does the extruded prism: exact, valid, watertight, the same volume.
#[test]
fn a_box_cut_through_a_closed_bspline_wall_stays_exact() {
    assert_cuts_exactly(PLAIN, "plain");
}

/// The notches between the caps that cross the seam, the middle of the wall
/// or both, wherever the prism and the box stand.
#[test]
fn a_notch_across_the_seam_cuts_exactly_in_every_pose() {
    type Pose = (
        &'static str,
        fn(&mut Topology, SolidId) -> SolidId,
        fn(Point3) -> Point3,
    );
    const PLANE: (Point3, Vec3) = (Point3::new(0.3, 0.0, 0.0), Vec3::new(1.0, 0.2, 0.1));
    fn turn() -> Mat4 {
        Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::rotation_y(0.3)
    }
    let poses: [Pose; 2] = [
        (
            "turned",
            |topo, solid| {
                transform_solid(topo, solid, &turn()).unwrap();
                solid
            },
            |p| turn().mul_point(p),
        ),
        (
            "mirrored",
            |topo, solid| mirror(topo, solid, PLANE.0, PLANE.1).unwrap(),
            |p| {
                let n = PLANE.1.normalize().unwrap();
                p - n * (2.0 * (p - PLANE.0).dot(n))
            },
        ),
    ];
    for cut in &CUTS[6..] {
        let expected = reference_volume(cut);
        for (name, pose, moved) in poses {
            let label = format!("{name}, box {:?} {} long", cut.corner, cut.length);
            let mut topo = Topology::new();
            let prism = written_prism(&mut topo, PLAIN);
            let prism = pose(&mut topo, prism);
            let block = block(&mut topo, cut);
            let block = pose(&mut topo, block);
            let options = BooleanOptions {
                mesh_fallback: false,
                ..BooleanOptions::default()
            };
            let result = boolean_with_options(&mut topo, BooleanOp::Cut, prism, block, options)
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            let report = validate_solid(&topo, result).unwrap();
            assert!(report.is_valid(), "{label}: {:?}", report.issues);
            let mesh = tessellate_solid(&topo, result, 0.05).unwrap();
            assert!(is_watertight(&mesh), "{label}: not watertight");
            let volume = solid_volume(&topo, result, 0.001).unwrap();
            assert!(
                (volume - expected).abs() < 1e-9 * expected,
                "{label}: {volume} against {expected}"
            );
            for (points, want) in [
                (cut.taken, PointClassification::Outside),
                (cut.left, PointClassification::Inside),
            ] {
                for &(x, y, z) in points {
                    let p = moved(Point3::new(x, y, z));
                    let side = classify_point(&topo, result, p, 0.01, 1e-6).unwrap();
                    assert_eq!(side, want, "{label}: {p:?}");
                }
            }
        }
    }
}

/// The cut that tells where each face comes from takes the raw result of the
/// exact engine too, which is as invalid on these notches. On the wall's two
/// halves it still names one face of the prism or the box for each of its own,
/// and the one wall for each piece of it.
#[test]
fn a_notch_across_the_seam_cuts_exactly_with_its_evolution() {
    for cut in &CUTS {
        let label = format!("box {:?} {} long", cut.corner, cut.length);
        let mut topo = Topology::new();
        let prism = written_prism(&mut topo, PLAIN);
        let block = block(&mut topo, cut);
        let is_wall = |topo: &Topology, face: FaceId| {
            matches!(topo.face(face).unwrap().surface(), FaceSurface::Nurbs(_))
        };
        let mut named = solid_faces(&topo, prism).unwrap();
        named.retain(|&f| is_wall(&topo, f));
        assert_eq!(named.len(), 1);
        let wall = named[0].index();
        let (result, evolution) = boolean_with_evolution(&mut topo, BooleanOp::Cut, prism, block)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        assert!(
            has_spline_face(&topo, result),
            "{label}: no B-spline face survives"
        );
        for face in solid_faces(&topo, result).unwrap() {
            let from: Vec<usize> = evolution
                .modified
                .iter()
                .filter(|(_, to)| to.contains(&face.index()))
                .map(|(&source, _)| source)
                .collect();
            assert_eq!(from.len(), 1, "{label}: {face:?} from {from:?}");
            assert_eq!(from[0] == wall, is_wall(&topo, face), "{label}: {face:?}");
        }
        assert_cut(&topo, result, cut, reference_volume(cut), 1e-6, &label);
    }
}

/// A cavity inside the prism takes no part in the notch, and the evolution
/// says what became of its faces as it does for the walls around them. Its
/// floor and ceiling lie 1 from the caps, on planes of the same stored normals.
#[test]
fn a_notch_in_a_hollow_prism_tracks_the_cavity_s_faces() {
    let mut topo = Topology::new();
    let prism = written_prism(&mut topo, PLAIN);
    let core = make_box(&mut topo, 4.0, 4.0, HEIGHT - 2.0).unwrap();
    transform_solid(&mut topo, core, &Mat4::translation(-2.0, -2.0, 1.0)).unwrap();
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let hollow = boolean_with_options(&mut topo, BooleanOp::Cut, prism, core, options).unwrap();
    let cavity = |topo: &Topology, solid: SolidId| -> Vec<usize> {
        let shells = topo.solid(solid).unwrap().inner_shells().to_vec();
        shells
            .into_iter()
            .flat_map(|s| topo.shell(s).unwrap().faces().to_vec())
            .map(brepkit_topology::arena::Id::index)
            .collect()
    };
    let before = cavity(&topo, hollow);
    assert_eq!(before.len(), 6);

    let cut = &CUTS[6];
    let block = block(&mut topo, cut);
    let (result, evolution) =
        boolean_with_evolution(&mut topo, BooleanOp::Cut, hollow, block).unwrap();
    let left = cut.left.iter().filter(|&&p| p != (0.0, 0.0, 5.0));
    for (&p, want) in left
        .map(|p| (p, PointClassification::Inside))
        .chain(cut.taken.iter().map(|p| (p, PointClassification::Outside)))
        .chain([(&(0.0, 0.0, 5.0), PointClassification::Outside)])
    {
        assert_eq!(side(&topo, result, p), want, "{p:?}");
    }
    let volume = solid_volume(&topo, result, 0.001).unwrap();
    let expected = 16.0f64.mul_add(2.0 - HEIGHT, reference_volume(cut));
    assert!(
        (volume - expected).abs() < 1e-6 * expected,
        "{volume} against {expected}"
    );
    assert!(has_spline_face(&topo, result));
    let after = cavity(&topo, result);
    assert_eq!(after.len(), 6);
    for face in solid_faces(&topo, hollow).unwrap() {
        let inner = before.contains(&face.index());
        let kept = evolution.modified.get(&face.index());
        assert!(
            kept.is_some_and(|to| to.iter().all(|f| after.contains(f) == inner)),
            "face {}, of the cavity: {inner}, goes to {kept:?}",
            face.index()
        );
    }
}

/// A block fused through the closed wall, across its seam or not, joins the
/// prism exactly.
#[test]
fn a_box_fused_through_a_closed_bspline_wall_stays_exact() {
    for cut in &CUTS {
        let label = format!("box {:?} {} long", cut.corner, cut.length);
        let options = BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        };
        let mut topo = Topology::new();
        let prism = written_prism(&mut topo, PLAIN);
        let block = block(&mut topo, cut);
        let whole = solid_volume(&topo, block, 0.001).unwrap();
        let expected = reference_volume(cut) + whole;
        let result = boolean_with_options(&mut topo, BooleanOp::Fuse, prism, block, options)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let report = validate_solid(&topo, result).unwrap();
        assert!(report.is_valid(), "{label}: {:?}", report.issues);
        assert!(has_spline_face(&topo, result), "{label}");
        let mesh = tessellate_solid(&topo, result, 0.05).unwrap();
        assert!(is_watertight(&mesh), "{label}: not watertight");
        let volume = solid_volume(&topo, result, 0.001).unwrap();
        assert!(
            (volume - expected).abs() < 1e-6 * expected,
            "{label}: {volume} against {expected}"
        );
        for &p in cut.taken.iter().chain(cut.left) {
            let side = side(&topo, result, p);
            assert_eq!(side, PointClassification::Inside, "{label}: {p:?}");
        }
    }
}

/// Where the halves of the wall's surface are not the halves of its face, the
/// wall stays whole and the exact notch across its seam stays invalid. With
/// the mesh fallback off the cut fails, with it on the mesh answers where it
/// is valid, and where the mesh is no better the exact result stands.
#[test]
fn a_notch_in_a_wall_that_cannot_be_split_falls_back_to_a_valid_mesh_alone() {
    let _alone = FALLBACKS.lock();
    let cut = &CUTS[6];
    let expected = reference_volume(cut);
    for (bend, meshes) in [(1e-7, true), (0.04, false)] {
        let written = Written { bend, ..PLAIN };
        let counted = |mesh_fallback: bool| {
            let mut topo = Topology::new();
            let prism = written_prism(&mut topo, written);
            let before = (mesh_fallback_count(), mesh_fallback_declined_count());
            let result = try_cut(&mut topo, prism, cut, mesh_fallback);
            let ran = mesh_fallback_count() - before.0;
            let declined = mesh_fallback_declined_count() - before.1;
            (topo, result, (ran, declined))
        };
        let (_, result, counts) = counted(false);
        let refused = result.unwrap_err().to_string();
        assert!(refused.contains("mesh fallback"), "bend {bend}: {refused}");
        assert_eq!(counts, (0, 1), "bend {bend}");

        let (topo, result, counts) = counted(true);
        let result = result.unwrap();
        let label = format!("bend {bend}");
        if meshes {
            assert_eq!(counts, (1, 0), "{label}");
            assert!(!has_spline_face(&topo, result), "{label}");
            assert_cut(&topo, result, cut, expected, 1e-2, &label);
        } else {
            assert_eq!(counts, (0, 0), "{label}");
            assert!(has_spline_face(&topo, result), "{label}");
            assert!(
                !validate_solid(&topo, result).unwrap().is_valid(),
                "{label}"
            );
            let volume = solid_volume(&topo, result, 0.001).unwrap();
            assert!(
                (volume - expected).abs() < 1e-6 * expected,
                "{label}: {volume} against {expected}"
            );
        }
    }
}

/// A notch or a lug that overlaps the wall by less than its chords sag falls
/// between the two meshes: the mesh fallback gives a valid solid with a
/// ten-thousandth of it. The exact result keeps it, invalid as it is.
#[test]
fn a_mesh_that_misses_a_thin_overlap_does_not_stand_for_the_exact_result() {
    let _alone = FALLBACKS.lock();
    let bend = 0.02;
    let touch = on_wall(bend, 5.0);
    let cut = Cut {
        corner: (touch.x() - 1e-3, touch.y() - 5.0, 4.9),
        length: 20.0,
        height: 0.2,
        taken: &[],
        left: &[],
    };
    for op in [BooleanOp::Cut, BooleanOp::Fuse] {
        let mut topo = Topology::new();
        let prism = written_prism(&mut topo, Written { bend, ..PLAIN });
        let whole = solid_volume(&topo, prism, 0.001).unwrap();
        let tool = block(&mut topo, &cut);
        let before = mesh_fallback_count();
        let options = BooleanOptions::default();
        let result = boolean_with_options(&mut topo, op, prism, tool, options).unwrap();
        assert_eq!(mesh_fallback_count(), before, "{op:?}");
        assert!(has_spline_face(&topo, result), "{op:?}");
        let volume = solid_volume(&topo, result, 0.001).unwrap();

        let mut topo = Topology::new();
        let prism = extruded_prism(&mut topo);
        let tool = block(&mut topo, &cut);
        let options = BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        };
        let result = boolean_with_options(&mut topo, op, prism, tool, options).unwrap();
        let expected = solid_volume(&topo, result, 0.001).unwrap();
        let overlap = match op {
            BooleanOp::Fuse => whole + cut.length * WIDTH * cut.height - expected,
            _ => whole - expected,
        };
        assert!(overlap > 0.2, "{op:?}: {overlap}");
        assert!(
            (volume - expected).abs() < 1e-5,
            "{op:?}: {volume} against {expected}"
        );
    }
}

/// A closed rim's vertex stands anywhere on its curve, so a file may start
/// each rim's curve away from the seam, at the point the wall splits at too.
#[test]
fn rims_whose_curves_start_away_from_the_seam_cut_exactly() {
    for rim_starts in [[0.3, 0.3], [0.3, 0.7], [0.0, 0.5], [0.5, 0.0]] {
        let written = Written {
            rim_starts,
            ..PLAIN
        };
        assert_cuts_exactly(written, &format!("rims start at {rim_starts:?}"));
    }
}

/// The same wall with its surface closed along v.
#[test]
fn a_wall_closed_along_v_cuts_exactly() {
    for rim_starts in [[0.0, 0.0], [0.3, 0.7]] {
        let written = Written {
            rim_starts,
            closes_v: true,
            ..PLAIN
        };
        assert_cuts_exactly(written, &format!("closed along v, rims at {rim_starts:?}"));
    }
}

/// With the seam away from the line where the wall's surface closes, the
/// surface's own two halves are not the two halves of the face. A cut then
/// stays whole: every result it gives is closed and has the extruded prism's
/// volume, exact where it is exact and within the mesh's own error where the
/// mesh fallback runs.
#[test]
fn a_closed_wall_seamed_off_its_surface_s_closing_line_cuts_closed() {
    let _alone = FALLBACKS.lock();
    for seam_at in [0.3, 0.7] {
        let written = Written {
            seam_at,
            rim_starts: [seam_at; 2],
            ..PLAIN
        };
        for cut in &CUTS {
            let expected = reference_volume(cut);
            for (mesh_fallback, within) in [(false, 1e-6), (true, 1e-2)] {
                let label = format!(
                    "seam {seam_at}, box {:?} {} high, mesh fallback {mesh_fallback}",
                    cut.corner, cut.height
                );
                let mut topo = Topology::new();
                let prism = written_prism(&mut topo, written);
                assert!(validate_solid(&topo, prism).unwrap().is_valid(), "{label}");
                let result = match try_cut(&mut topo, prism, cut, mesh_fallback) {
                    Ok(result) => result,
                    Err(_) if !mesh_fallback => continue,
                    Err(e) => panic!("{label}: {e}"),
                };
                assert_cut(&topo, result, cut, expected, within, &label);
            }
        }
    }
}

/// A seam from the closing line's foot to its head may still run across the
/// wall between them. The surface's halves are not that face's halves either:
/// with the mesh fallback off, a cut gives the extruded prism's own result or
/// none. The mesh fallback is left out: on this face, kept whole, it is wrong
/// by itself.
#[test]
fn a_seam_meeting_the_closing_line_only_at_its_ends_gives_no_wrong_exact_cut() {
    let _alone = FALLBACKS.lock();
    // A bend of 1e-7 along the profile still takes the seam 1.8e-5 off the
    // line, far past its own tolerance.
    for bend in [1e-7, 0.04, 0.12] {
        let written = Written { bend, ..PLAIN };
        let mut made = 0;
        for cut in &CUTS {
            let expected = reference_volume(cut);
            let label = format!("bend {bend}, box {:?} {} high", cut.corner, cut.height);
            let mut topo = Topology::new();
            let prism = written_prism(&mut topo, written);
            assert!(validate_solid(&topo, prism).unwrap().is_valid(), "{label}");
            let Ok(result) = try_cut(&mut topo, prism, cut, false) else {
                continue;
            };
            made += 1;
            assert_cut_solid(&topo, result, cut, expected, 1e-6, &label);
            // The seam bent past the notch leaves its hole across the line
            // where the surface closes, which the mesher cannot join yet:
            // `a_hole_across_a_closed_wall_s_closing_line_meshes_closed`.
            let hole_on_line = bend > 0.1 && cut.height < 5.0 && cut.corner.0 + cut.length > 20.0;
            let mesh = tessellate_solid(&topo, result, 0.05).unwrap();
            assert!(hole_on_line || is_watertight(&mesh), "{label}: open");
        }
        assert!(made > 0, "bend {bend}: no cut came back exact");
    }
}

#[test]
#[ignore = "open: the mesher leaves a hole open where a closed B-spline wall's surface closes (#3053)"]
fn a_hole_across_a_closed_wall_s_closing_line_meshes_closed() {
    for cut in [&CUTS[6], &CUTS[8]] {
        let mut topo = Topology::new();
        let written = Written {
            bend: 0.12,
            ..PLAIN
        };
        let prism = written_prism(&mut topo, written);
        let result = try_cut(&mut topo, prism, cut, false).unwrap();
        assert!(validate_solid(&topo, result).unwrap().is_valid());
        let mesh = tessellate_solid(&topo, result, 0.05).unwrap();
        assert!(is_watertight(&mesh), "box {:?}", cut.corner);
    }
}

/// The prism with its wall one face closed round the profile. The wall's
/// surface reaches `beyond` past each cap, so with `beyond > 0` the face is
/// a band of it between two closed curves round its middle.
fn closed_prism(topo: &mut Topology, beyond: f64) -> SolidId {
    let curve = oval();
    let up = |p: Point3| Point3::new(p.x(), p.y(), p.z() + HEIGHT);
    let at = |p: Point3, z: f64| Point3::new(p.x(), p.y(), z);
    let wall = NurbsSurface::new(
        curve.degree(),
        1,
        curve.knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        curve
            .control_points()
            .iter()
            .map(|&p| vec![at(p, -beyond), at(p, HEIGHT + beyond)])
            .collect(),
        curve.weights().iter().map(|&w| vec![w, w]).collect(),
    )
    .unwrap();
    let top_curve = NurbsCurve::new(
        curve.degree(),
        curve.knots().to_vec(),
        curve.control_points().iter().map(|&p| up(p)).collect(),
        curve.weights().to_vec(),
    )
    .unwrap();
    let p0 = curve.control_points()[0];
    let a = topo.add_vertex(Vertex::new(p0, 1e-7));
    let b = topo.add_vertex(Vertex::new(up(p0), 1e-7));
    let low = topo.add_edge(Edge::new(a, a, EdgeCurve::NurbsCurve(curve)));
    let high = topo.add_edge(Edge::new(b, b, EdgeCurve::NurbsCurve(top_curve)));
    let seam = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
    let wall_wire = Wire::new(
        vec![
            OrientedEdge::new(low, true),
            OrientedEdge::new(seam, true),
            OrientedEdge::new(high, false),
            OrientedEdge::new(seam, false),
        ],
        true,
    )
    .unwrap();
    let wall_wire = topo.add_wire(wall_wire);
    // The profile runs counter-clockwise seen from +z, so the wall's
    // natural normal (along the profile, crossed with up) faces out.
    let wall = topo.add_face(Face::new(wall_wire, vec![], FaceSurface::Nurbs(wall)));
    let bottom_wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(low, false)], true).unwrap());
    let bottom = topo.add_face(Face::new(
        bottom_wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, -1.0),
            d: 0.0,
        },
    ));
    let top_wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(high, true)], true).unwrap());
    let top = topo.add_face(Face::new(
        top_wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: HEIGHT,
        },
    ));
    let shell = topo.add_shell(Shell::new(vec![bottom, wall, top]).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// A band of a longer closed wall, between two closed curves round its
/// middle, bounds only its own part of the wall: points past the caps, where
/// the wall's surface runs on, classify outside.
#[test]
fn a_band_of_a_closed_bspline_wall_bounds_only_its_part() {
    let mut topo = Topology::new();
    let prism = closed_prism(&mut topo, 5.0);
    assert!(validate_solid(&topo, prism).unwrap().is_valid());
    for (p, inside) in [
        (Point3::new(0.0, 0.0, 5.0), true),
        (Point3::new(15.0, 3.0, 9.0), true),
        (Point3::new(0.0, 0.0, 12.0), false),
        (Point3::new(0.0, 0.0, -2.0), false),
        (Point3::new(25.0, 0.0, 5.0), false),
        (Point3::new(5.0, 2.0, 13.0), false),
    ] {
        let got = classify_point(&topo, prism, p, 0.01, 1e-7).unwrap();
        let expected = if inside {
            PointClassification::Inside
        } else {
            PointClassification::Outside
        };
        assert_eq!(got, expected, "{p:?}");
    }
}
