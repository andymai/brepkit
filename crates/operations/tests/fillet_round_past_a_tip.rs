//! A round a little wider than the bend at its outline's tip.
//!
//! The slab's outline is a quadratic B-spline nose, from `(-A, 0)` up to a
//! tip at `(0, H / 2)` and down to `(A, 0)`, closed by a straight edge, and
//! extruded `T` up `z`. At its tip the nose bends with radius `A² / H`. The
//! nose's top edge is rounded: with a radius below the tip's bend the ball
//! rolls round the tip; with one past it, it cannot, and its contact on the
//! top face runs back past the tip, loops and crosses itself. The round now
//! cuts that crossing out: up to the section through the crossing point the
//! round is as walked, on from the other section through it too, and between
//! them the band runs from that point down to the wall's contact, tangent to
//! the wall. It had been refused ("turns back on itself").
//!
//! What a round takes off is known: at each place, the height it takes at the
//! distance to the nose, the nearest way.
//!
//! On a slab too shallow for the round to leave anything of its top, it is
//! refused, or right: a strip of the top's plane beside the slab was built.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const T: f64 = 30.0;

/// The tip's bend radius.
const BEND: f64 = 22.5;

/// The slab whose nose's poles stand `h` up, twice as far as its tip.
fn slab(topo: &mut Topology, h: f64) -> SolidId {
    let a = (BEND * h).sqrt();
    let (left, right) = (Point3::new(-a, 0.0, 0.0), Point3::new(a, 0.0, 0.0));
    let nose = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![right, Point3::new(0.0, h, 0.0), left],
        vec![1.0, 1.0, 1.0],
    )
    .unwrap();
    let [vl, vr] = [left, right].map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let edges = [
        Edge::new(vl, vr, EdgeCurve::Line),
        Edge::new(vr, vl, EdgeCurve::NurbsCurve(nose)),
    ]
    .map(|edge| OrientedEdge::new(topo.add_edge(edge), true));
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    let up = Vec3::new(0.0, 0.0, 1.0);
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane { normal: up, d: 0.0 },
    ));
    extrude(topo, face, up, T).unwrap()
}

/// The nose's top edge.
fn nose_top(topo: &Topology, solid: SolidId) -> EdgeId {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            matches!(edge.curve(), EdgeCurve::NurbsCurve(_))
                && (topo.vertex(edge.start()).unwrap().point().z() - T).abs() < 1e-9
        })
        .expect("the nose's top edge")
}

/// The volume the round should take off the slab: over its left half, twice,
/// closer places taken near the nose, where the round is steep.
fn known(h: f64, r: f64) -> f64 {
    const ALONG: u32 = 400;
    const ACROSS: u32 = 300;
    let a = (BEND * h).sqrt();
    // The nose at `x`, carried on straight past its end, and its slope.
    let nose = |x: f64| {
        let on = x.max(-a);
        let slope = -on / BEND;
        (0.5 * (h - on * on / BEND) + slope * (x - on), slope)
    };
    let mut sum = 0.0;
    for i in 0..ALONG {
        let x = -a * (f64::from(i) + 0.5) / f64::from(ALONG);
        let (top, _) = nose(x);
        for j in 0..ACROSS {
            let q = (f64::from(j) + 0.5) / f64::from(ACROSS);
            let y = top - top * q * q;
            // The foot on this half: from the place to it, the way is square
            // to the nose. Its left end stands past any foot.
            let (mut lo, mut hi) = (x - 2.0 * r - top, 0.0);
            for _ in 0..50 {
                let foot = f64::midpoint(lo, hi);
                let (up, slope) = nose(foot);
                if (x - foot) + (y - up) * slope > 0.0 {
                    lo = foot;
                } else {
                    hi = foot;
                }
            }
            let d = (x - lo).hypot(y - nose(lo).0);
            if d < r {
                let height = r - (r * r - (r - d).powi(2)).sqrt();
                sum += height * 2.0 * top * q / f64::from(ACROSS);
            }
        }
    }
    2.0 * sum * a / f64::from(ALONG)
}

/// Rounds the nose, checks the result and gives the volume taken off; `None`
/// where it is refused.
fn taken_off(h: f64, r: f64) -> Option<f64> {
    let mut topo = Topology::new();
    let solid = slab(&mut topo, h);
    let edge = nose_top(&topo, solid);
    let before = solid_volume(&topo, solid, 1e-3).unwrap();
    let result = fillet_v2(&mut topo, solid, &[edge], r).ok()?;
    if !result.failed.is_empty() {
        return None;
    }
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "r = {r}: {:?}", report.issues);
    let mesh = tessellate_solid(&topo, result.solid, 0.05).unwrap();
    assert!(is_watertight(&mesh), "r = {r}: mesh not watertight");
    Some(before - solid_volume(&topo, result.solid, 1e-3).unwrap())
}

#[test]
fn a_round_past_its_tip_s_bend_cuts_its_contact_s_crossing() {
    for past in [-1.5, -0.5, 0.5, 1.5, 3.5] {
        let r = BEND + past;
        let (lost, want) = (taken_off(120.0, r).unwrap(), known(120.0, r));
        assert!(
            (lost - want).abs() < 1e-3 * want,
            "r = {r}: lost {lost}, not {want}"
        );
    }
}

#[test]
fn a_round_past_the_whole_top_is_right_or_refused() {
    for r in [BEND - 1.5, BEND + 0.5, BEND + 3.5] {
        let Some(lost) = taken_off(40.0, r) else {
            continue;
        };
        let want = known(40.0, r);
        assert!(
            (lost - want).abs() < 1e-3 * want,
            "r = {r}: lost {lost}, not {want}"
        );
    }
}

/// The farthest any edge of a curved face lies from that face, its stored
/// curve in the face's parameters read against the edge all along.
fn farthest_off_a_face(topo: &Topology, solid: SolidId) -> f64 {
    let mut farthest = 0.0_f64;
    for face in solid_faces(topo, solid).unwrap() {
        let data = topo.face(face).unwrap();
        for oriented in topo.wire(data.outer_wire()).unwrap().edges() {
            let Some(pcurve) = topo.pcurves().get(oriented.edge(), face) else {
                continue;
            };
            let edge = topo.edge(oriented.edge()).unwrap();
            let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
            let (from, to) = edge.curve().domain_with_endpoints(a, b);
            for k in 0..=500 {
                let at = |from: f64, to: f64| from + (to - from) * f64::from(k) / 500.0;
                let uv = pcurve.evaluate(at(pcurve.t_start(), pcurve.t_end()));
                let Some(on) = data.surface().evaluate(uv.x(), uv.y()) else {
                    continue;
                };
                let point = edge.curve().evaluate_with_endpoints(at(from, to), a, b);
                farthest = farthest.max((on - point).length());
            }
        }
    }
    farthest
}

/// Across the cut the band's side on the top is the crossing point alone. That
/// stretch is a face of its own, with three sides; no face keeps a side that
/// is a point over part of its length. The band's edges keep to their faces
/// across the cut too, where the contact runs far along the wall.
#[test]
fn a_cut_crossing_s_band_is_three_faces() {
    let poses = [
        Mat4::identity(),
        Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9),
        Mat4([
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]),
    ];
    for (past, want) in [(-0.5, 5), (0.5, 7), (3.5, 7), (6.0, 7)] {
        let r = BEND + past;
        for (pose, turn) in poses.iter().enumerate() {
            let mut topo = Topology::new();
            let solid = slab(&mut topo, 120.0);
            let edge = nose_top(&topo, solid);
            let middle = |topo: &Topology, edge: EdgeId| {
                let data = topo.edge(edge).unwrap();
                let [a, b] = [data.start(), data.end()].map(|v| topo.vertex(v).unwrap().point());
                let (from, to) = data.curve().domain_with_endpoints(a, b);
                data.curve()
                    .evaluate_with_endpoints(f64::midpoint(from, to), a, b)
            };
            let at = turn.mul_point(middle(&topo, edge));
            transform_solid(&mut topo, solid, turn).unwrap();
            let edge = solid_edges(&topo, solid)
                .unwrap()
                .into_iter()
                .find(|&e| (middle(&topo, e) - at).length() < 1e-6)
                .unwrap();
            let before = solid_volume(&topo, solid, 1e-3).unwrap();
            let result = fillet_v2(&mut topo, solid, &[edge], r).unwrap();
            assert!(result.failed.is_empty(), "r = {r}, pose {pose}");
            let solid = result.solid;
            let report = validate_solid(&topo, solid).unwrap();
            assert!(
                report.is_valid(),
                "r = {r}, pose {pose}: {:?}",
                report.issues
            );
            let mesh = tessellate_solid(&topo, solid, 0.05).unwrap();
            assert!(is_watertight(&mesh), "r = {r}, pose {pose}: open mesh");
            let lost = before - solid_volume(&topo, solid, 1e-3).unwrap();
            let known = known(120.0, r);
            assert!(
                (lost - known).abs() < 1e-3 * known,
                "r = {r}, pose {pose}: lost {lost}, not {known}"
            );
            assert_eq!(
                solid_faces(&topo, solid).unwrap().len(),
                want,
                "r = {r}, pose {pose}: faces"
            );
            let off = farthest_off_a_face(&topo, solid);
            assert!(
                off < 3e-5,
                "r = {r}, pose {pose}: an edge {off} off its face"
            );
            for edge in solid_edges(&topo, solid).unwrap() {
                let EdgeCurve::NurbsCurve(curve) = topo.edge(edge).unwrap().curve() else {
                    continue;
                };
                let still = curve
                    .control_points()
                    .windows(curve.degree() + 1)
                    .any(|run| run.iter().all(|p| (*p - run[0]).length() < 1e-9));
                assert!(!still, "r = {r}, pose {pose}: an edge stands still");
            }
        }
    }
}
