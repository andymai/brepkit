//! Top edges of a lofted plate rounded together: a straight one on an
//! upright plane wall and two B-spline ones on walls that lean.
//!
//! Two rounds meeting reach the edge between their walls at different
//! depths. The one that reaches farther runs on to the other wall and
//! notches it, and the other ends on it. Where they reach it at one point
//! they meet along a crease from there.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::loft::{loft, loft_smooth};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// The plate's height.
const HEIGHT: f64 = 5.0;

/// One side's points from the tip to the straight side, set out by `lean`.
fn side(lean: f64) -> [(f64, f64); 5] {
    [
        (0.0, 107.0 + lean),
        (28.0 + 0.7 * lean, 92.0 + 0.7 * lean),
        (44.0 + lean, 64.0),
        (51.6 + lean, 32.4),
        (53.2 + lean, 0.0),
    ]
}

/// The outline at height `z`, moved by `skew` along its straight side: that
/// side and two B-splines to a tip.
fn outline(topo: &mut Topology, z: f64, (lean, skew): (f64, f64)) -> FaceId {
    let half = |s: f64| side(lean).map(|(x, y)| Point3::new(s * x + skew, y, z));
    let left = half(-1.0);
    let mut right = half(1.0);
    right.reverse();
    let ends = [left[0], left[4], right[0]].map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let spline = |p: &[Point3]| EdgeCurve::NurbsCurve(interpolate(p, 3).unwrap());
    let edges = [
        Edge::new(ends[0], ends[1], spline(&left)),
        Edge::new(ends[1], ends[2], EdgeCurve::Line),
        Edge::new(ends[2], ends[0], spline(&right)),
    ]
    .map(|e| OrientedEdge::new(topo.add_edge(e), true));
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    make_planar_face_from_wire(topo, wire).unwrap()
}

/// The plate, its foot set out by `lean` all round but on the straight
/// side, and moved by `skew` along that.
fn plate(topo: &mut Topology, (lean, skew): (f64, f64)) -> SolidId {
    let faces = [
        outline(topo, 0.0, (lean, skew)),
        outline(topo, HEIGHT, (0.0, 0.0)),
    ];
    loft(topo, &faces).unwrap()
}

/// Its top's straight edge, then the B-splines where `x` has the sign of
/// `left` and where it has not.
fn picks(topo: &Topology, solid: SolidId, left: f64) -> [EdgeId; 3] {
    let ends = |e: EdgeId| {
        let e = topo.edge(e).unwrap();
        [e.start(), e.end()].map(|v| topo.vertex(v).unwrap().point())
    };
    let top: Vec<EdgeId> = solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&e| ends(e).iter().all(|p| (p.z() - HEIGHT).abs() < 1e-9))
        .collect();
    let across = |e: EdgeId| left * ends(e).iter().map(|p| p.x()).sum::<f64>();
    [
        *top.iter().find(|&&e| across(e).abs() < 1.0).unwrap(),
        *top.iter().find(|&&e| across(e) > 1.0).unwrap(),
        *top.iter().find(|&&e| across(e) < -1.0).unwrap(),
    ]
}

/// The left B-spline's unit direction at its tip, or at its other end.
fn direction(tip: bool) -> (f64, f64) {
    let points = side(0.0).map(|(x, y)| Point3::new(-x, y, 0.0));
    let curve = interpolate(&points, 3).unwrap();
    let (t0, t1) = curve.domain();
    let along = curve.derivatives(if tip { t0 } else { t1 }, 1)[1];
    (along.x() / along.length(), along.y() / along.length())
}

/// The volume two rounds of radius `r` both take at a corner whose top edges
/// cross at an angle of this sine: at each depth, the parallelogram where the
/// strips they take along their walls cross. A wall's slope is how far it
/// runs out for each unit down, square to its top edge.
fn shared(slopes: [f64; 2], sine: f64, r: f64) -> f64 {
    let deep = slopes
        .map(|m| r * (1.0 - m / m.hypot(1.0)))
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    let count = 20_000;
    let step = deep / f64::from(count);
    (0..count)
        .map(|k| {
            let z = (f64::from(k) + 0.5) * step;
            let ball = (r * r - (r - z) * (r - z)).sqrt();
            let strips = slopes.map(|m| r * (m.hypot(1.0) - m) - ball + m * z);
            strips[0] * strips[1] / sine * step
        })
        .sum()
}

/// The plate with its B-spline walls curved going down: at depth `d` they are
/// set out by `a * d - b * d^2`.
fn bulging_plate(topo: &mut Topology, (a, b): (f64, f64)) -> SolidId {
    let faces = [HEIGHT, 0.5 * HEIGHT, 0.0].map(|d| {
        let lean = a * d - b * d * d;
        outline(topo, HEIGHT - d, (lean, 0.0))
    });
    loft_smooth(topo, &faces).unwrap()
}

/// The plate leaning by `lean`, posed, and its picks.
fn posed(topo: &mut Topology, pose: &str, lean: (f64, f64)) -> (SolidId, [EdgeId; 3]) {
    let solid = plate(topo, lean);
    place(topo, pose, solid)
}

/// The plate `solid`, posed, and its picks.
fn place(topo: &mut Topology, pose: &str, solid: SolidId) -> (SolidId, [EdgeId; 3]) {
    let turn = Mat4::translation(30.0, -20.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
    let picked = picks(topo, solid, -1.0);
    match pose {
        "turned" => {
            transform_solid(topo, solid, &turn).unwrap();
            (solid, picked)
        }
        "mirrored" => {
            let (from, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
            let image = mirror(topo, solid, from, normal).unwrap();
            let picked = picks(topo, image, 1.0);
            (image, picked)
        }
        _ => (solid, picked),
    }
}

/// The volume rounding `set` takes off, checked to leave a valid solid of
/// `faces` faces.
fn taken(topo: &Topology, solid: SolidId, set: &[EdgeId], r: f64, faces: usize, at: &str) -> f64 {
    let whole = solid_volume(topo, solid, 1e-3).unwrap();
    let mut topo = topo.clone();
    let made = fillet_v2(&mut topo, solid, set, r)
        .unwrap_or_else(|e| panic!("{at}, {} edges: {e}", set.len()));
    assert!(made.failed.is_empty(), "{at}: {:?}", made.failed);
    assert!(
        validate_solid(&topo, made.solid).unwrap().is_valid(),
        "{at}"
    );
    assert_eq!(
        solid_faces(&topo, made.solid).unwrap().len(),
        faces,
        "{at}, {} edges",
        set.len()
    );
    whole - solid_volume(&topo, made.solid, 1e-3).unwrap()
}

/// The straight edge and the left B-spline, at several leans and radii.
fn check_line_and_spline(pose: &str) {
    let sine = direction(false).1.abs();
    // The least leans end a contact within a file's digits of the third edge.
    let nearly_upright = [0.0005, 0.0015, 0.003, -0.0005, -0.001];
    let leaning = [0.02, 0.13, 0.5, 2.0, -0.02, -0.13, -0.5];
    for lean in nearly_upright.into_iter().chain(leaning) {
        for r in [0.4, 1.0] {
            let at = format!("{pose}, lean {lean}, r {r}");
            let mut topo = Topology::new();
            let (solid, [line, spline, _]) = posed(&mut topo, pose, (lean, 0.0));
            let off = |set: &[EdgeId], faces| taken(&topo, solid, set, r, faces, &at);
            let both = off(&[line], 6) + off(&[spline], 6) - off(&[line, spline], 7);
            let want = shared([0.0, lean * sine / HEIGHT], sine, r);
            assert!(
                (both - want).abs() < 0.01 * want,
                "{at}: the rounds share {both}, not {want}"
            );
        }
    }
}

/// The straight edge and the left B-spline where its wall bulges, upright or
/// nearly at some depth the rounds reach, or stands a hair off upright.
fn check_bulge(pose: &str) {
    let sine = direction(false).1.abs();
    for bulge in [
        (0.02, 0.01),
        (0.00118, 0.00177),
        (0.0005, 0.00177),
        (0.02, 0.05),
        (-0.0013, 0.0),
        (-1.2e-6, -9.1e-5),
        (2.7e-5, 9.8e-5),
        (-4.6e-6, 4.1e-6),
        (3e-8, 0.0),
    ] {
        for r in [0.05, 0.2, 0.4, 1.0] {
            let at = format!("{pose}, bulge {bulge:?}, r {r}");
            let mut topo = Topology::new();
            let solid = bulging_plate(&mut topo, bulge);
            let (solid, [line, spline, _]) = place(&mut topo, pose, solid);
            let off = |set: &[EdgeId], faces| taken(&topo, solid, set, r, faces, &at);
            let both = off(&[line], 6) + off(&[spline], 6) - off(&[line, spline], 7);
            // The wall's slope over the depth the rounds take is small: the
            // shared volume is an upright wall's, but for about that much.
            // The last term is what the measure of the whole plate leaves.
            let slope = bulge.0.abs() + 2.0 * r * bulge.1.abs();
            let want = shared([0.0, 0.0], sine, r);
            assert!(
                (both - want).abs() < (0.01 + 2.0 * slope) * want + 1e-5,
                "{at}: the rounds share {both}, not {want}"
            );
        }
    }
}

/// The two B-splines, meeting at the tip, and all three edges, the walls at
/// the tip leaning alike and not.
fn check_tip(pose: &str) {
    let (x, y) = direction(true);
    for lean in [
        (0.13, 0.0),
        (2.0, 0.0),
        (-0.13, 0.0),
        (0.13, 0.05),
        (0.5, 0.5),
        (-0.2, 0.3),
        (0.0, -0.4),
    ] {
        for r in [0.4, 1.0] {
            let at = format!("{pose}, lean {lean:?}, r {r}");
            let mut topo = Topology::new();
            let (solid, [line, left, right]) = posed(&mut topo, pose, lean);
            let off = |set: &[EdgeId], faces| taken(&topo, solid, set, r, faces, &at);
            let alone = off(&[left], 6) + off(&[right], 6);
            let pair = off(&[left, right], 7);
            let both = alone - pair;
            // The walls' normals at the tip are (-|y|, |x|) and (|y|, |x|).
            let slope = |s: f64| (lean.0 * x.abs() + s * lean.1 * y.abs()) / HEIGHT;
            let want = shared([slope(-1.0), slope(1.0)], 2.0 * (x * y).abs(), r);
            assert!(
                (both - want).abs() < 0.02 * want,
                "{at}: the rounds share {both}, not {want}"
            );
            // The straight edge meets each of them as it meets it alone.
            let straight = off(&[line], 6);
            let corners: f64 = [left, right]
                .into_iter()
                .map(|spline| straight + off(&[spline], 6) - off(&[line, spline], 7))
                .sum();
            let all = off(&[line, left, right], 8);
            assert!(
                (pair + straight - corners - all).abs() < 1e-3 * r.powi(3),
                "{at}: all three take {all}"
            );
        }
    }
}

#[test]
fn line_and_spline_as_built() {
    check_line_and_spline("as built");
}

#[test]
fn line_and_spline_turned() {
    check_line_and_spline("turned");
}

#[test]
fn line_and_spline_mirrored() {
    check_line_and_spline("mirrored");
}

#[test]
fn tip_as_built() {
    check_tip("as built");
}

#[test]
fn tip_turned() {
    check_tip("turned");
}

#[test]
fn tip_mirrored() {
    check_tip("mirrored");
}

#[test]
fn bulging_wall_as_built() {
    check_bulge("as built");
}

#[test]
fn bulging_wall_turned() {
    check_bulge("turned");
}

#[test]
fn bulging_wall_mirrored() {
    check_bulge("mirrored");
}
