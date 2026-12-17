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
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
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
