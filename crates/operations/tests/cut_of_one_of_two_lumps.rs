//! A cut that meets only one of a solid's two separate lumps.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cone, make_sphere};
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;

/// Where the cut of the ball fails, the whole boolean fails over: the block
/// beside it is no whole answer.
#[test]
fn a_cut_of_the_ball_keeps_the_ball() {
    let mut topo = Topology::new();
    let ball = make_sphere(&mut topo, 3.5, 32).unwrap();
    let pose = Mat4::scale(1.0, 1.5, 0.75) * Mat4::translation(-2.5, -2.0, -1.5);
    transform_solid(&mut topo, ball, &pose).unwrap();
    let block = make_box(&mut topo, 7.0, 9.0, 0.75).unwrap();
    transform_solid(&mut topo, block, &Mat4::translation(20.0, 0.0, 0.0)).unwrap();
    let block_volume = solid_volume(&topo, block, 0.01).unwrap();
    let part = boolean(&mut topo, BooleanOp::Fuse, block, ball).unwrap();
    let whole = solid_volume(&topo, part, 0.01).unwrap();
    assert!(whole > block_volume + 200.0, "both lumps: {whole}");

    let tool = make_cone(&mut topo, 2.5, 3.5, 3.5).unwrap();
    transform_solid(&mut topo, tool, &Mat4::translation(-2.5, 2.0, -1.5)).unwrap();
    let tool_volume = solid_volume(&topo, tool, 0.01).unwrap();
    let cut = boolean(&mut topo, BooleanOp::Cut, part, tool).unwrap();
    let left = solid_volume(&topo, cut, 0.01).unwrap();
    assert!(
        left > whole - tool_volume,
        "{left} is left of {whole}, by a tool of {tool_volume}"
    );
}
