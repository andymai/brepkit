//! A ball of radius 10 less a cap cut off by a tilted plane, and a second
//! ball of the same radius fused onto it from above. The first ball's
//! sphere face is bounded by the cap's rim, which does not wind the
//! sphere's axis (the cap sits off to one side), and by a vertex loop at
//! its pole: the face holds both poles.
//!
//! The face's latitude window was read from the rim alone, as the band of
//! latitudes the rim spans. The two balls meet in a circle above that band,
//! which read as off the face and was dropped, and the fuse came back as the
//! two balls laid over each other: valid, and as heavy as both. The window
//! now runs to each pole the face's trim holds.
//!
//! The part is hand-written STEP: brepkit's own writer gives the face a
//! frame about the rim's axis, where the rim is one latitude.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_sphere;
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;

const PART: &str = include_str!("data/ball_less_a_cap.step");

#[test]
fn a_ball_fused_onto_a_ball_less_a_cap_takes_off_their_lens() {
    use std::f64::consts::PI;
    let (r, d) = (10.0_f64, 12.0_f64);
    // The plane stands 7 from the centre: the cap it cuts off is 3 high.
    let part_volume = 4.0 / 3.0 * PI * r.powi(3) - PI * 9.0 * (3.0 * r - 3.0) / 3.0;
    // Two equal balls a distance d apart share a lens of this volume.
    let lens = PI * 4.0f64.mul_add(r, d) * (2.0 * r - d).powi(2) / 12.0;
    let expected = part_volume + 4.0 / 3.0 * PI * r.powi(3) - lens;
    for ball_first in [false, true] {
        let mut topo = Topology::new();
        let part = read_step(PART, &mut topo).unwrap()[0];
        assert!(
            (solid_volume(&topo, part, 0.001).unwrap() - part_volume).abs() < 1e-6 * part_volume,
            "the part reads as the ball less its cap"
        );
        let ball = make_sphere(&mut topo, r, 32).unwrap();
        transform_solid(&mut topo, ball, &Mat4::translation(0.0, 0.0, d)).unwrap();
        let opts = BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        };
        let (a, b) = if ball_first {
            (ball, part)
        } else {
            (part, ball)
        };
        let fused = boolean_with_options(&mut topo, BooleanOp::Fuse, a, b, opts).unwrap();
        let volume = solid_volume(&topo, fused, 0.001).unwrap();
        assert!(
            (volume - expected).abs() < 1e-6 * expected,
            "fused {volume}; the two less their lens {lens} make {expected}"
        );
    }
}
