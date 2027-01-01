//! Rounds along a circular rim that cutting their ring must refuse.
//!
//! Where the blend engine refuses a rim, its round can be made by cutting the
//! ring its section sweeps out of the part. Under something standing on the
//! cap, such a cut is a groove: the solid is valid and watertight, and it is no
//! round of the part.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::solid::SolidId;

fn box_at(topo: &mut Topology, min: [f64; 3], max: [f64; 3]) -> SolidId {
    let solid = make_box(topo, max[0] - min[0], max[1] - min[1], max[2] - min[2]).unwrap();
    transform_solid(topo, solid, &Mat4::translation(min[0], min[1], min[2])).unwrap();
    solid
}

fn rod_at(topo: &mut Topology, radius: f64, height: f64, foot: [f64; 3]) -> SolidId {
    let solid = make_cylinder(topo, radius, height).unwrap();
    transform_solid(topo, solid, &Mat4::translation(foot[0], foot[1], foot[2])).unwrap();
    solid
}

fn fused(topo: &mut Topology, a: SolidId, b: SolidId) -> SolidId {
    boolean(topo, BooleanOp::Fuse, a, b).unwrap()
}

fn refused(topo: &mut Topology, solid: SolidId, edges: &[EdgeId], radius: f64) -> bool {
    fillet_v2(topo, solid, edges, radius).map_or(true, |result| !result.failed.is_empty())
}

/// A square post on a drum, the drum's rim rounded so wide that the round's
/// contact on the drum's top lies all under the post.
#[test]
fn a_rim_s_round_under_a_post_is_refused() {
    let mut topo = Topology::new();
    let drum = make_cylinder(&mut topo, 10.0, 20.0).unwrap();
    let post = box_at(&mut topo, [-6.0, -6.0, 20.0], [6.0, 6.0, 30.0]);
    let part = fused(&mut topo, drum, post);
    let rim: Vec<EdgeId> = solid_edges(&topo, part)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            matches!(topo.edge(e).unwrap().curve(), EdgeCurve::Circle(c)
                if (c.radius() - 10.0).abs() < 1e-9 && (c.center().z() - 20.0).abs() < 1e-9)
        })
        .collect();
    assert_eq!(rim.len(), 1);
    assert!(refused(&mut topo, part, &rim, 5.0));
}

/// The area two discs cover together, the second `apart` from the first.
fn covered(a: f64, b: f64, apart: f64) -> f64 {
    if apart + b <= a {
        return PI * a * a;
    }
    if apart + a <= b {
        return PI * b * b;
    }
    let x = (apart * apart + a * a - b * b) / (2.0 * apart);
    let y = apart - x;
    let lens = a * a * (x / a).acos() - x * (a * a - x * x).sqrt() + b * b * (y / b).acos()
        - y * (b * b - y * y).sqrt();
    PI * (a * a + b * b) - lens
}

/// A shaft off a drum's axis: the ledge round it is narrower than the round
/// on one side only. The round's ring cut there would undercut the shaft: its
/// wall runs on down to the round instead.
#[test]
fn a_rim_s_round_under_part_of_a_shaft_leaves_the_shaft_whole() {
    for (offset, radius) in [(2.0, 3.0), (0.4, 3.2)] {
        let mut topo = Topology::new();
        let drum = make_cylinder(&mut topo, 11.0, 20.0).unwrap();
        let shaft = rod_at(&mut topo, 8.0, 15.0, [0.0, offset, 20.0]);
        let part = fused(&mut topo, drum, shaft);
        let rim: Vec<EdgeId> = solid_edges(&topo, part)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                matches!(topo.edge(e).unwrap().curve(), EdgeCurve::Circle(c)
                    if (c.radius() - 11.0).abs() < 1e-9 && (c.center().z() - 20.0).abs() < 1e-9)
            })
            .collect();
        assert_eq!(rim.len(), 1, "offset {offset}");
        let before = solid_volume(&topo, part, 0.01).unwrap();
        let result = fillet_v2(&mut topo, part, &rim, radius).unwrap();
        assert!(result.failed.is_empty(), "offset {offset}");
        let report = validate_solid(&topo, result.solid).unwrap();
        assert!(report.is_valid(), "offset {offset}: {:?}", report.issues);
        let mesh = tessellate_solid(&topo, result.solid, 0.05).unwrap();
        assert!(is_watertight(&mesh), "offset {offset}");
        // At each depth the round leaves a disc, and the shaft stands.
        let slices = 4000;
        let slice = radius / f64::from(slices);
        let expected: f64 = (0..slices)
            .map(|k| {
                let up = radius - (f64::from(k) + 0.5) * slice;
                let left = 11.0 - radius + (radius * radius - up * up).sqrt();
                (PI * 121.0 - covered(left, 8.0, offset)) * slice
            })
            .sum();
        let taken = before - solid_volume(&topo, result.solid, 0.01).unwrap();
        assert!(
            (taken - expected).abs() < 1e-4 * expected,
            "offset {offset}: took off {taken}, expected {expected}"
        );
    }
}

/// A boss whose foot lies wholly over the round: neither of the round's
/// contacts touches it, and the ring would cut it free of the drum.
#[test]
fn a_rim_s_round_that_would_cut_a_boss_free_is_refused() {
    for (at, boss, radius) in [(8.0, 1.0, 3.5), (8.5, 0.6, 3.0)] {
        let mut topo = Topology::new();
        let drum = make_cylinder(&mut topo, 10.0, 20.0).unwrap();
        let boss = rod_at(&mut topo, boss, 6.0, [at, 0.0, 18.0]);
        let part = fused(&mut topo, drum, boss);
        let rim: Vec<EdgeId> = solid_edges(&topo, part)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                matches!(topo.edge(e).unwrap().curve(), EdgeCurve::Circle(c)
                    if (c.radius() - 10.0).abs() < 1e-9 && (c.center().z() - 20.0).abs() < 1e-9)
            })
            .collect();
        assert_eq!(rim.len(), 1, "boss at {at}");
        assert!(refused(&mut topo, part, &rim, radius), "boss at {at}");
    }
}
