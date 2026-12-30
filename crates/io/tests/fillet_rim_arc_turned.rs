//! The hinge boss of `fillet_rim_arc_over_bores.rs`, its bottom rim's arc
//! rounded at r = 7 with the part turned and mirrored.
//!
//! The round is cut as the ring its section sweeps, whose round face is a
//! band of a spindle torus (tube radius 7 about a ring of radius 3). The
//! band bulges past the circles that bound it. The boolean boxed it by its
//! edges alone, so with the ring's axis off the world's the bulge stood out
//! of the box, a bore's section with it stopped at the box, and the fillet
//! was refused.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::reader::read_step;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;

/// The boss's bottom rim as read: the circle edge of radius 10 through its
/// lowest point.
fn rim(topo: &Topology, solid: SolidId) -> EdgeId {
    let lowest = Point3::new(0.0, 0.2, -20.5);
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            let EdgeCurve::Circle(c) = edge.curve() else {
                return false;
            };
            let a = topo.vertex(edge.start()).unwrap().point();
            let b = topo.vertex(edge.end()).unwrap().point();
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            (c.radius() - 10.0).abs() < 1e-6
                && (0..=64).any(|k| {
                    let t = (t1 - t0).mul_add(f64::from(k) / 64.0, t0);
                    (edge.curve().evaluate_with_endpoints(t, a, b) - lowest).length() < 1e-3
                })
        })
        .unwrap()
}

/// Rounds the rim of the hinge moved by `pose`: the same solid, in its new
/// place, whatever the pose.
fn rounds_the_same(name: &str, pose: Mat4) {
    let mut topo = Topology::new();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/hinge_boss_over_bores.step");
    let part = read_step(&std::fs::read_to_string(path).unwrap(), &mut topo).unwrap()[0];
    let edge = rim(&topo, part);
    transform_solid(&mut topo, part, &pose).unwrap();
    let result = fillet_v2(&mut topo, part, &[edge], 7.0).unwrap();
    assert!(result.failed.is_empty(), "{name}: {:?}", result.failed);
    let solid = result.solid;
    assert!(validate_solid(&topo, solid).unwrap().is_valid(), "{name}");
    let mesh = tessellate_solid(&topo, solid, 0.05).unwrap();
    assert!(is_watertight(&mesh), "{name}");
    assert_eq!(solid_faces(&topo, solid).unwrap().len(), 14, "{name}");
    let volume = solid_volume(&topo, solid, 1e-3).unwrap();
    assert!(
        (volume - 9093.01).abs() < 1e-4 * 9093.01,
        "{name}: {volume}"
    );
}

#[test]
fn turned_about_z() {
    rounds_the_same("0.6", Mat4::rotation_z(0.6));
    rounds_the_same("-0.9", Mat4::rotation_z(-0.9));
}

#[test]
fn turned_about_two_axes_and_moved() {
    let turn = Mat4::rotation_z(0.6) * Mat4::rotation_x(-0.4);
    rounds_the_same("zx", Mat4::translation(3.0, -2.0, 5.0) * turn);
    rounds_the_same("zy", Mat4::rotation_z(2.1) * Mat4::rotation_y(0.7));
}

#[test]
fn mirrored_and_turned() {
    let mirror = Mat4::scale(-1.0, 1.0, 1.0);
    rounds_the_same("x", mirror);
    rounds_the_same(
        "zx",
        Mat4::rotation_z(0.6) * Mat4::rotation_x(-0.4) * mirror,
    );
}
