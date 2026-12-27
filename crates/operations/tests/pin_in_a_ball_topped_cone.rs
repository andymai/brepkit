//! A pin inside the cone of a cone with a ball on its wide end. The solid has
//! a cone's wall and a ball's, and no flat face.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_cone, make_cylinder, make_sphere};
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;

#[test]
fn the_cone_under_a_ball_is_solid() {
    let mut topo = Topology::new();
    let cone = make_cone(&mut topo, 0.0, 2.0, 5.0).unwrap();
    let ball = make_sphere(&mut topo, 2.2, 32).unwrap();
    transform_solid(&mut topo, ball, &Mat4::translation(0.0, 0.0, 5.5)).unwrap();
    let part = boolean(&mut topo, BooleanOp::Fuse, cone, ball).unwrap();
    let volume = solid_volume(&topo, part, 0.01).unwrap();
    let pin = 0.2 * 0.2 * 0.2 * std::f64::consts::PI;
    for (op, want) in [
        (BooleanOp::Fuse, volume),
        (BooleanOp::Cut, volume - pin),
        (BooleanOp::Intersect, pin),
    ] {
        let rod = make_cylinder(&mut topo, 0.2, 0.2).unwrap();
        transform_solid(&mut topo, rod, &Mat4::translation(0.0, 0.0, 2.0)).unwrap();
        let before = mesh_fallback_count();
        let result = boolean(&mut topo, op, part, rod).unwrap();
        assert_eq!(mesh_fallback_count(), before, "{op:?}");
        let got = solid_volume(&topo, result, 0.01).unwrap();
        assert!((got - want).abs() < 1e-9, "{op:?}: {got}, not {want}");
    }
}
