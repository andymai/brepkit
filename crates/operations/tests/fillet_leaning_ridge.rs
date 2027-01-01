//! Rounds along both long edges of a narrow top that tapers, the top
//! narrower than both rounds together all along.
//!
//! The round picked first is made whole. The second's ball rests on its own
//! side and on the line where the first round ends on the top, so the top
//! goes and the two rounds meet along that line. Made as two whole rounds
//! meeting in a ridge, the pair took off a quarter too much.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::{make_planar_face_from_wire, make_polygon_wire};
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;

const LONG: f64 = 40.0;
const HIGH: f64 = 12.0;
const R: f64 = 3.0;

/// A bar `w0` wide at one end and `w1` at the other, and its two long top
/// edges, the bar then moved by `pose`.
fn bar(topo: &mut Topology, w0: f64, w1: f64, pose: Option<&Mat4>) -> (SolidId, Vec<EdgeId>) {
    let p = |x: f64, y: f64| Point3::new(x, y, 0.0);
    let outline = [
        p(0.0, -w0 / 2.0),
        p(LONG, -w1 / 2.0),
        p(LONG, w1 / 2.0),
        p(0.0, w0 / 2.0),
    ];
    let wire = make_polygon_wire(topo, &outline, 1e-7).unwrap();
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    let solid = extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), HIGH).unwrap();
    let edges = solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&id| {
            let edge = topo.edge(id).unwrap();
            let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
            a.z() > HIGH - 1e-9 && b.z() > HIGH - 1e-9 && (a.x() - b.x()).abs() > LONG / 2.0
        })
        .collect();
    if let Some(pose) = pose {
        transform_solid(topo, solid, pose).unwrap();
    }
    (solid, edges)
}

/// What the two rounds take off: the depth of the highest ball over each
/// point of the top, summed. The bar is its own mirror image, so either
/// side may be the first.
fn taken_off(w0: f64, w1: f64) -> f64 {
    const N: u32 = 400;
    let lean = ((w0 - w1) / 2.0 / LONG).atan();
    let (co, si) = (lean.cos(), lean.sin());
    let first = |x: f64, y: f64| (y + w0 / 2.0) * co - x * si;
    let second = |x: f64, y: f64| (w0 / 2.0 - y) * co - x * si;
    // The line the first round ends on, and the height of the ball that
    // rests on it at `s` and on the second side.
    let from = (-si * R, co * R - w0 / 2.0);
    let ball = |s: f64, x: f64, y: f64| {
        let foot = (from.0 + co * s, from.1 + si * s);
        let cosine = (R - second(foot.0, foot.1)) / (R * (2.0 * lean).cos());
        let centre = (foot.0 + si * cosine * R, foot.1 - co * cosine * R);
        let off = (x - centre.0).powi(2) + (y - centre.1).powi(2);
        if cosine >= 1.0 || off >= R * R {
            return f64::NEG_INFINITY;
        }
        (R * R - off).sqrt() - R * (1.0 - cosine * cosine).sqrt()
    };
    let depth = |x: f64, y: f64| {
        let in_from_edge = first(x, y);
        if in_from_edge <= R {
            return R - (R * R - (R - in_from_edge).powi(2)).sqrt();
        }
        let near = (x - from.0) * co + (y - from.1) * si;
        let (mut at, mut step) = (near, 0.2);
        for _ in 0..9 {
            at = (-8..=8)
                .map(|k| at + step * f64::from(k))
                .max_by(|&a, &b| ball(a, x, y).total_cmp(&ball(b, x, y)))
                .unwrap();
            step /= 4.0;
        }
        -ball(at, x, y)
    };
    let mut sum = 0.0;
    for i in 0..N {
        let x = (f64::from(i) + 0.5) / f64::from(N) * LONG;
        let half = 0.5 * (w0 + (w1 - w0) * x / LONG);
        for j in 0..N {
            // Crowded toward both edges, where the rounds stand upright.
            let q = (f64::from(j) + 0.5) / f64::from(N) * 2.0 - 1.0;
            let y = half * q * (1.5 - 0.5 * q * q);
            let wide = half * 1.5 * (1.0 - q * q) * 2.0 / f64::from(N);
            let deep = depth(x, y);
            if deep.is_finite() {
                sum += deep * wide * LONG / f64::from(N);
            }
        }
    }
    sum
}

fn poses() -> [Option<Mat4>; 3] {
    let turned =
        Mat4::translation(37.0, 483.0, -11.0) * Mat4::rotation_z(0.4229) * Mat4::rotation_x(1.0);
    [
        None,
        Some(turned),
        Some(turned * Mat4::scale(1.0, 1.0, -1.0)),
    ]
}

#[test]
fn second_round_rests_on_the_first_along_a_tapering_strip() {
    for (w0, w1) in [(5.5, 3.4), (3.5, 5.8), (5.0, 4.0), (4.0, 3.99)] {
        let want = taken_off(w0, w1);
        for (k, pose) in poses().iter().enumerate() {
            for swap in [false, true] {
                let what = format!("{w0} to {w1}, pose {k}, swapped {swap}");
                let mut topo = Topology::new();
                let (solid, mut edges) = bar(&mut topo, w0, w1, pose.as_ref());
                assert_eq!(edges.len(), 2);
                if swap {
                    edges.reverse();
                }
                let result = fillet_v2(&mut topo, solid, &edges, R).expect(&what);
                assert!(result.failed.is_empty(), "{what}: {:?}", result.failed);
                let report = validate_solid(&topo, result.solid).unwrap();
                assert!(report.is_valid(), "{what}: {:?}", report.issues);
                let mesh = tessellate_solid(&topo, result.solid, 0.01).unwrap();
                assert!(is_watertight(&mesh), "{what}: open mesh");
                assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), 7, "{what}");
                let whole = f64::midpoint(w0, w1) * LONG * HIGH;
                let taken = whole - solid_volume(&topo, result.solid, 1e-3).unwrap();
                assert!(
                    (taken - want).abs() < 1e-3 * want,
                    "{what}: took off {taken}, not {want}"
                );
            }
        }
    }
}

/// Narrower than one radius at the thin end, the first round runs out
/// through the second's side: refused, not made as two whole rounds.
#[test]
fn strip_narrower_than_the_radius_at_one_end_is_refused() {
    for pose in &poses() {
        let mut topo = Topology::new();
        let (solid, edges) = bar(&mut topo, 5.5, 2.7, pose.as_ref());
        let result = fillet_v2(&mut topo, solid, &edges, R);
        assert!(result.is_err() || !result.unwrap().failed.is_empty());
    }
}
