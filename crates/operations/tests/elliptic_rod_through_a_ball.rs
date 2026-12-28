//! A rod of elliptic section that runs into a ball.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_cylinder, make_sphere};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;

/// The rod's wall that ends up in the ball is left over beside a finished
/// shell, joined to it along edges that the shell already closes. It is no
/// lost lump, and the fuse keeps its exact faces.
#[test]
fn a_rod_of_elliptic_section_fuses_with_a_ball_exactly() {
    let mut topo = Topology::new();
    let ball = make_sphere(&mut topo, 3.5, 32).unwrap();
    transform_solid(&mut topo, ball, &Mat4::translation(1.5, 0.5, -2.0)).unwrap();
    let rod = make_cylinder(&mut topo, 1.0, 5.0).unwrap();
    let pose = Mat4::translation(0.0, -1.5, -4.0) * Mat4::scale(1.0, 1.5, 1.0);
    transform_solid(&mut topo, rod, &pose).unwrap();

    let before = mesh_fallback_count();
    let fused = boolean(&mut topo, BooleanOp::Fuse, ball, rod).unwrap();
    assert_eq!(
        mesh_fallback_count(),
        before,
        "the fuse fell back to a mesh"
    );
    assert!(validate_solid(&topo, fused).unwrap().is_valid());
    assert_eq!(solid_faces(&topo, fused).unwrap().len(), 5);

    // The ball and the rod less what they share, by columns up the rod.
    let cells = 600_u32;
    let step = |k: u32| (f64::from(k) + 0.5) / f64::from(cells);
    let mut shared = 0.0;
    for i in 0..cells {
        for j in 0..cells {
            let (x, y) = (2.0 * step(i) - 1.0, 3.0 * step(j) - 3.0);
            let under = 12.25 - (x - 1.5).powi(2) - (y - 0.5).powi(2);
            if x * x + ((y + 1.5) / 1.5).powi(2) < 1.0 && under > 0.0 {
                let (low, high) = (-2.0 - under.sqrt(), -2.0 + under.sqrt());
                shared += (high.min(1.0) - low.max(-4.0)).max(0.0);
            }
        }
    }
    shared *= 6.0 / f64::from(cells * cells);
    let pi = std::f64::consts::PI;
    let want = 4.0 / 3.0 * pi * 3.5_f64.powi(3) + 7.5 * pi - shared;
    let got = solid_volume(&topo, fused, 0.01).unwrap();
    assert!((got - want).abs() < 5e-3, "{got}, not {want}");
}
