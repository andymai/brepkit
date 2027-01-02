//! Two rounds along the top of one wall, the top two planes meeting at a
//! slight kink along a crease that leaves the wall at a shallow angle.
//!
//! The block's top is level up to a crease running from the middle of its
//! front's top edge at `ANGLE` to it, and falls away by `KINK` beyond. Both
//! pieces of the front's top edge are rounded at `R`. The ball crosses the
//! crease where it rests on the front and on the crease at once, `R / sin
//! ANGLE` along it: 5.8 radii from the corner. The search for that point
//! stopped at four radii, the rounds ended on their own sections, and the
//! fillet was not made.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::solid::SolidId;

const LENGTH: f64 = 120.0;
const DEPTH: f64 = 60.0;
const HEIGHT: f64 = 40.0;
/// Where along the front the crease starts.
const START: f64 = 50.0;
/// The crease's angle to the front's top edge, in degrees.
const ANGLE: f64 = 10.0;
/// The turn between the two top planes, in degrees.
const KINK: f64 = 1.5;
const R: f64 = 5.0;

/// The block.
fn part(topo: &mut Topology) -> SolidId {
    let block = make_box(topo, LENGTH, DEPTH, HEIGHT).unwrap();
    // A box whose bottom is the falling plane: level, then turned about the
    // crease, here the `x` axis, and laid along it.
    let cutter = make_box(topo, 1000.0, 500.0, 200.0).unwrap();
    for m in [
        Mat4::translation(-500.0, -500.0, 0.0),
        Mat4::rotation_x(KINK.to_radians()),
        Mat4::rotation_z(ANGLE.to_radians()),
        Mat4::translation(START, 0.0, HEIGHT),
    ] {
        transform_solid(topo, cutter, &m).unwrap();
    }
    boolean(topo, BooleanOp::Cut, block, cutter).unwrap()
}

/// The two pieces of the front's top edge, on the block as built or
/// mirrored in `x`.
fn front_top_edges(topo: &Topology, solid: SolidId) -> Vec<EdgeId> {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            [edge.start(), edge.end()].iter().all(|&v| {
                let p = topo.vertex(v).unwrap().point();
                p.y().abs() < 1e-6 && p.z() > HEIGHT / 2.0
            })
        })
        .collect()
}

/// What a round of radius `R` takes off a corner of interior angle `phi`,
/// per unit length.
fn taken(phi: f64) -> f64 {
    R * R * (1.0 / (phi / 2.0).tan() - (PI - phi) / 2.0)
}

#[test]
fn rounds_hand_over_far_along_a_shallow_crease() {
    for pose in ["as built", "turned", "mirrored"] {
        let mut topo = Topology::new();
        let mut solid = part(&mut topo);
        if pose == "mirrored" {
            let (at, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
            solid = mirror(&mut topo, solid, at, normal).unwrap();
        }
        let edges = front_top_edges(&topo, solid);
        assert_eq!(edges.len(), 2, "{pose}: two pieces of the front's top edge");
        if pose == "turned" {
            let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
            transform_solid(&mut topo, solid, &turn).unwrap();
        }
        let before = solid_volume(&topo, solid, 0.01).unwrap();
        let result = fillet_v2(&mut topo, solid, &edges, R).expect(pose);
        assert!(result.failed.is_empty(), "{pose}: {:?}", result.failed);
        let report = validate_solid(&topo, result.solid).unwrap();
        assert!(report.is_valid(), "{pose}: {:?}", report.issues);
        assert!(is_watertight(
            &tessellate_solid(&topo, result.solid, 0.05).unwrap()
        ));
        // The falling plane's normal, and so its angle with the front.
        let (kink, angle) = (KINK.to_radians(), ANGLE.to_radians());
        let phi = PI - (kink.sin() * angle.cos()).acos();
        let expected = (1..=2)
            .map(|k| match k {
                1 => taken(PI / 2.0) * START,
                _ => taken(phi) * (LENGTH - START) / (kink.tan() * angle.sin()).atan().cos(),
            })
            .sum::<f64>();
        let removed = before - solid_volume(&topo, result.solid, 0.01).unwrap();
        assert!(
            (removed - expected).abs() < 0.02 * expected,
            "{pose}: took off {removed}, about {expected} expected"
        );
    }
}
