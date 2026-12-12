//! A ball intersected with a large body whose skin is B-spline faces. The
//! section of the ball with one of the body's B-spline faces is marched
//! across the surfaces step by step, and the march stopped at its 200th step
//! partway across both faces: the section dangled, a face split into nothing,
//! and the intersect fell back to a mesh. A march now takes up to 2000 steps
//! each way.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;

const BALL: &str = include_str!("data/long_march_ball.step");
const BODY: &str = include_str!("data/long_march_body.step");

#[test]
fn an_intersect_along_a_long_marched_section_stays_exact() {
    let mut topo = Topology::new();
    let ball = read_step(BALL, &mut topo).unwrap()[0];
    let body = read_step(BODY, &mut topo).unwrap()[0];
    let opts = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let result = boolean_with_options(&mut topo, BooleanOp::Intersect, ball, body, opts)
        .expect("the exact intersect succeeds");
    let report = validate_solid(&topo, result).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    // A reference kernel's volume of the same intersect.
    let volume = solid_volume(&topo, result, 0.01).unwrap();
    assert!(
        (volume - 9633.127).abs() < 0.05,
        "volume {volume}, a reference kernel's 9633.127"
    );
}
