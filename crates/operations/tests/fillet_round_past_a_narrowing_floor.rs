//! A round whose floor narrows under it. A box stands on a lower block whose
//! side wall lies half a radius inside the box's side, so past the block's
//! end the box's bottom along that side is a strip narrower than the radius.
//! The box's bottom side edge rounded at r = 1: up to the block the round is
//! the usual cylinder; over the block it rests on the bottom's plane, its
//! contact there past the strip, and is cut off by the plane of the block's
//! wall, which rises to meet it. The round takes off its whole corner up to
//! the block and only the part outside the wall's plane over it.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::FRAC_PI_4;

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::{make_planar_face_from_wire, make_polygon_wire};
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::solid::SolidId;

/// The box: x 0..LENGTH, y -3..10, z -14..14.
const LENGTH: f64 = 30.0;
/// Where the block under the box starts along x.
const BLOCK_START: f64 = 20.0;
/// How far inside the box's side the block's side wall stands.
const STEP: f64 = 0.5;

fn box_at(topo: &mut Topology, min: [f64; 3], max: [f64; 3]) -> SolidId {
    let solid = make_box(topo, max[0] - min[0], max[1] - min[1], max[2] - min[2]).unwrap();
    transform_solid(topo, solid, &Mat4::translation(min[0], min[1], min[2])).unwrap();
    solid
}

/// The box fused on the block, and its volume.
fn part(topo: &mut Topology) -> (SolidId, f64) {
    let body = box_at(topo, [0.0, -3.0, -14.0], [LENGTH, 10.0, 14.0]);
    let block = box_at(
        topo,
        [BLOCK_START, -10.0, -14.0 + STEP],
        [LENGTH + 10.0, -3.0, 14.0 + STEP],
    );
    let volume = LENGTH * 13.0 * 28.0 + (LENGTH + 10.0 - BLOCK_START) * 7.0 * 28.0;
    (boolean(topo, BooleanOp::Fuse, body, block).unwrap(), volume)
}

/// The box's bottom edge along its -z side.
fn bottom_side_edge(topo: &Topology, part: SolidId) -> EdgeId {
    let edges: Vec<EdgeId> = solid_edges(topo, part)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            let (a, b) = (
                topo.vertex(edge.start()).unwrap().point(),
                topo.vertex(edge.end()).unwrap().point(),
            );
            matches!(edge.curve(), EdgeCurve::Line)
                && [a, b]
                    .iter()
                    .all(|p| (p.y() + 3.0).abs() < 1e-9 && (p.z() + 14.0).abs() < 1e-9)
        })
        .collect();
    assert_eq!(edges.len(), 1, "the bottom side edge in one piece");
    edges[0]
}

/// The area the round takes off a cross-section where it rests on the
/// bottom's plane but only the part outside the wall's plane, `STEP` in
/// from the side, goes: the corner between the side, the bottom and the
/// round, cut at the wall's plane.
fn clipped_section(r: f64) -> f64 {
    // With u measured from the round's centre plane towards the side,
    // the round stands 1 - sqrt(1 - u^2) (times r) off the bottom, for u
    // from 1 - STEP / r to 1.
    let a = 1.0 - STEP / r;
    let integral = |u: f64| 0.5 * (u * (1.0 - u * u).sqrt() + u.asin());
    r * r * ((1.0 - a) - (integral(1.0) - integral(a)))
}

#[test]
fn a_round_over_a_narrowing_floor_is_cut_at_the_wall() {
    let r = 1.0;
    let mut topo = Topology::new();
    let (part, volume) = part(&mut topo);
    let before = solid_volume(&topo, part, 1e-3).unwrap();
    assert!(
        (before - volume).abs() < 1e-6 * volume,
        "{before} vs {volume}"
    );
    let edge = bottom_side_edge(&topo, part);
    let result = fillet_v2(&mut topo, part, &[edge], r).unwrap();
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    for deflection in [0.5, 0.05] {
        let mesh = tessellate_solid(&topo, result.solid, deflection).unwrap();
        assert!(is_watertight(&mesh), "mesh not watertight at {deflection}");
    }
    let taken =
        BLOCK_START * (1.0 - FRAC_PI_4) * r * r + (LENGTH - BLOCK_START) * clipped_section(r);
    let after = solid_volume(&topo, result.solid, 1e-3).unwrap();
    assert!(
        (before - after - taken).abs() < 1e-6 * before,
        "took off {} where the closed form takes off {taken}",
        before - after
    );
}

/// A hole down through the box and the block, close by the wall's plane and
/// in reach of the round there: the round takes off what it takes off
/// without the hole, and the hole stays open.
#[test]
fn a_hole_by_the_wall_stays_open_under_the_round() {
    let mut topo = Topology::new();
    let (part, _) = part(&mut topo);
    let drill = make_cylinder(&mut topo, 0.24, 40.0).unwrap();
    let at = Mat4::translation(25.0, 20.0, -14.0 + STEP + 0.3);
    let down = at * Mat4::rotation_x(std::f64::consts::FRAC_PI_2);
    transform_solid(&mut topo, drill, &down).unwrap();
    let part = boolean(&mut topo, BooleanOp::Cut, part, drill).unwrap();
    let before = solid_volume(&topo, part, 1e-3).unwrap();
    let edge = bottom_side_edge(&topo, part);
    let result = fillet_v2(&mut topo, part, &[edge], 1.0).unwrap();
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    // Between the side and the round, 0.02 deep there, on the hole's axis.
    let inside = Point3::new(25.0, -2.99, -14.0 + STEP + 0.3);
    assert_eq!(
        classify_point(&topo, result.solid, inside, 0.01, 1e-7).unwrap(),
        PointClassification::Outside,
        "the round fills the hole"
    );
    let taken = BLOCK_START * (1.0 - FRAC_PI_4) + (LENGTH - BLOCK_START) * clipped_section(1.0);
    let after = solid_volume(&topo, result.solid, 1e-3).unwrap();
    assert!(
        (before - after - taken).abs() < 1e-8 * before,
        "took off {} where the closed form takes off {taken}",
        before - after
    );
}

/// Two parallel edges of one face on stretches that do not overlap, each
/// nearer the line of the other's round than its radius: the two rounds never
/// meet, and each takes off the whole corner of its own edge.
#[test]
fn rounds_on_separate_stretches_leave_each_other_be() {
    let r = 1.5;
    let mut topo = Topology::new();
    let outline = [
        [0.0, 0.0],
        [8.0, 0.0],
        [8.0, 10.0],
        [9.0, 10.0],
        [9.0, 20.0],
        [1.0, 20.0],
        [1.0, 10.0],
        [0.0, 10.0],
    ]
    .map(|[x, y]| Point3::new(x, y, 0.0));
    let wire = make_polygon_wire(&mut topo, &outline, 1e-7).unwrap();
    let base = make_planar_face_from_wire(&mut topo, wire).unwrap();
    let part = extrude(&mut topo, base, Vec3::new(0.0, 0.0, 1.0), 5.0).unwrap();
    let before = solid_volume(&topo, part, 1e-3).unwrap();
    let picks: Vec<EdgeId> = solid_edges(&topo, part)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            let ends = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
            let mid = ends[0] + (ends[1] - ends[0]) * 0.5;
            [Point3::new(0.0, 5.0, 5.0), Point3::new(1.0, 15.0, 5.0)]
                .iter()
                .any(|&p| (mid - p).length() < 1e-9)
        })
        .collect();
    assert_eq!(picks.len(), 2);
    for picks in [[picks[0], picks[1]], [picks[1], picks[0]]] {
        let result = fillet_v2(&mut topo, part, &picks, r).unwrap();
        assert!(result.failed.is_empty(), "{:?}", result.failed);
        assert!(validate_solid(&topo, result.solid).unwrap().is_valid());
        let taken = 2.0 * 10.0 * (1.0 - FRAC_PI_4) * r * r;
        let after = solid_volume(&topo, result.solid, 1e-3).unwrap();
        assert!(
            (before - after - taken).abs() < 1e-6 * before,
            "took off {} where the closed form takes off {taken}",
            before - after
        );
    }
}

/// The block's side wall runs aslant to the edge under the round. No plane
/// along the edge cuts the round off there, so it is refused.
#[test]
fn a_round_that_would_cut_into_a_wall_aslant_to_its_edge_is_refused() {
    for (near, far) in [(0.2, 0.5), (0.5, 0.2)] {
        let mut topo = Topology::new();
        let body = box_at(&mut topo, [0.0, -3.0, -14.0], [LENGTH, 10.0, 14.0]);
        let corners = [
            (BLOCK_START, near),
            (LENGTH, far),
            (LENGTH, 28.5),
            (BLOCK_START, 28.5),
        ]
        .map(|(x, in_from_side)| Point3::new(x, -10.0, -14.0 + in_from_side));
        let outline = make_polygon_wire(&mut topo, &corners, 1e-7).unwrap();
        let foot = make_planar_face_from_wire(&mut topo, outline).unwrap();
        let block = extrude(&mut topo, foot, Vec3::new(0.0, 1.0, 0.0), 7.0).unwrap();
        let part = boolean(&mut topo, BooleanOp::Fuse, body, block).unwrap();
        let edge = bottom_side_edge(&topo, part);
        if let Ok(result) = fillet_v2(&mut topo, part, &[edge], 1.0) {
            assert_eq!(result.failed.len(), 1);
        }
    }
}

/// What a round of radius `r` along a face's edge would take from under a
/// round boss of radius 1, its axis `from_side` in from the edge.
fn under_the_boss(from_side: f64, r: f64) -> f64 {
    // The corner's section taken off over a strip, by the distance from the
    // round's contact.
    let taken = |w: f64| r * w - f64::midpoint(w * (r * r - w * w).sqrt(), r * r * (w / r).asin());
    let count = 20_000;
    let step = std::f64::consts::PI / f64::from(count);
    (0..count)
        .map(|k| {
            let half = ((f64::from(k) + 0.5) * step).sin();
            let (near, far) = (from_side - half, (from_side + half).min(r));
            if near < far {
                (taken(r - near) - taken(r - far)) * half * step
            } else {
                0.0
            }
        })
        .sum()
}

/// A boss on the bottom stands half over the round. The round takes nothing
/// off the boss, nor from under its foot: its wall runs on down to the band.
#[test]
fn a_boss_half_over_the_round_stands_on_it() {
    let r = 4.0;
    for from_side in [3.5, 4.0, 4.5] {
        let mut topo = Topology::new();
        let body = box_at(&mut topo, [0.0, -3.0, -14.0], [LENGTH, 10.0, 14.0]);
        let boss = make_cylinder(&mut topo, 1.0, 5.0).unwrap();
        let at = Mat4::translation(15.0, -3.0, -14.0 + from_side)
            * Mat4::rotation_x(std::f64::consts::FRAC_PI_2);
        transform_solid(&mut topo, boss, &at).unwrap();
        let part = boolean(&mut topo, BooleanOp::Fuse, body, boss).unwrap();
        let before = solid_volume(&topo, part, 1e-3).unwrap();
        let edge = bottom_side_edge(&topo, part);
        let result = fillet_v2(&mut topo, part, &[edge], r).unwrap();
        assert!(result.failed.is_empty(), "{:?}", result.failed);
        assert!(validate_solid(&topo, result.solid).unwrap().is_valid());
        let taken = LENGTH * (1.0 - FRAC_PI_4) * r * r - under_the_boss(from_side, r);
        let after = solid_volume(&topo, result.solid, 1e-3).unwrap();
        assert!(
            (before - after - taken).abs() < 1e-9 * before,
            "took off {} where the closed form takes off {taken}",
            before - after
        );
    }
}
