//! A pin that floats in the notch a tilted cone cuts into a round bar.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_cone, make_cylinder};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;

/// The pin crosses the bar's cylinder where the cone took the bar's wall away.
/// The loop of that crossing lies in the notch of the wall's outline, so it is
/// no patch of the wall, and the cut leaves the bar as it was.
#[test]
fn a_pin_loose_in_a_notch_takes_nothing_off_the_bar() {
    let mut topo = Topology::new();
    let bar = make_cylinder(&mut topo, 3.0, 6.5).unwrap();
    transform_solid(&mut topo, bar, &Mat4::translation(2.0, -3.5, -0.25)).unwrap();
    let cone = make_cone(&mut topo, 4.0, 1.5, 4.0).unwrap();
    let pose = Mat4::translation(2.45, -0.25, 0.75) * Mat4::rotation_y(-0.5);
    transform_solid(&mut topo, cone, &pose).unwrap();
    let part = boolean(&mut topo, BooleanOp::Cut, bar, cone).unwrap();
    let volume = solid_volume(&topo, part, 0.01).unwrap();
    let faces = solid_faces(&topo, part).unwrap().len();

    let pin = make_cylinder(&mut topo, 0.425, 1.6).unwrap();
    let pose =
        Mat4::translation(-0.1, -0.95, 1.4) * Mat4::rotation_x(0.25) * Mat4::rotation_y(-0.35);
    transform_solid(&mut topo, pin, &pose).unwrap();
    let before = mesh_fallback_count();
    let left = boolean(&mut topo, BooleanOp::Cut, part, pin).unwrap();
    assert_eq!(mesh_fallback_count(), before, "the cut fell back to a mesh");
    assert!(validate_solid(&topo, left).unwrap().is_valid());
    assert_eq!(solid_faces(&topo, left).unwrap().len(), faces);
    let got = solid_volume(&topo, left, 0.01).unwrap();
    assert!((got - volume).abs() < 1e-9, "{got}, not {volume}");
}
