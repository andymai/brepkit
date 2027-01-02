//! The rim of a low boss on a round rod, rounded wider than its wall is tall
//! anywhere: the ball pivots on the wall's far edge, a closed spline whose
//! own start need not be its vertex.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_cone, make_cylinder};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::solid::SolidId;

const HEIGHT: f64 = 30.0;
const BOSS: f64 = 5.0;
/// How far the boss's top stands from the rod's axis.
const TOP: f64 = 10.6;

/// A rod along z, `low` wide at its foot and `high` at its top, its seam
/// turned by `seam` about its axis, and a boss out of it along x; then the
/// whole moved by `place`. With it, the boss's rim.
fn part(
    topo: &mut Topology,
    (low, high): (f64, f64),
    seam: f64,
    place: &Mat4,
) -> (SolidId, EdgeId) {
    let rod = if (low - high).abs() < 1e-12 {
        make_cylinder(topo, low, HEIGHT).unwrap()
    } else {
        make_cone(topo, low, high, HEIGHT).unwrap()
    };
    let lift = Mat4::translation(0.0, 0.0, -0.5 * HEIGHT);
    transform_solid(topo, rod, &(Mat4::rotation_z(seam) * lift)).unwrap();
    let boss = make_cylinder(topo, BOSS, TOP).unwrap();
    // The boss's own seam clear of the rod's.
    let along = Mat4::rotation_y(std::f64::consts::FRAC_PI_2) * Mat4::rotation_z(0.7);
    transform_solid(topo, boss, &along).unwrap();
    let solid = boolean(topo, BooleanOp::Fuse, rod, boss).unwrap();
    let rim = solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let data = topo.edge(e).unwrap();
            matches!(data.curve(), EdgeCurve::Circle(c)
                if (c.radius() - BOSS).abs() < 1e-9 && (c.center().x() - TOP).abs() < 1e-9)
        })
        .expect("the boss's rim");
    transform_solid(topo, solid, place).unwrap();
    (solid, rim)
}

/// What the round takes where the wall is lower than the radius all round:
/// at each angle the ball touches the boss's top and rests on the wall's far
/// edge.
fn taken_pivoting((low, high): (f64, f64), radius: f64) -> f64 {
    const N: u32 = 1200;
    let mut sum = 0.0;
    for k in 0..N {
        let turn = (f64::from(k) + 0.5) / f64::from(N) * std::f64::consts::TAU;
        let (y, z) = (BOSS * turn.cos(), BOSS * turn.sin());
        let wide = low + (high - low) * (z / HEIGHT + 0.5);
        let wall = TOP - (wide * wide - y * y).sqrt();
        let reach = (radius * radius - (radius - wall).powi(2)).sqrt();
        for i in 0..N {
            let out = (f64::from(i) + 0.5) / f64::from(N) * reach;
            let down = radius - (radius * radius - out * out).sqrt();
            sum += down * (BOSS - reach + out) * reach;
        }
    }
    sum * std::f64::consts::TAU / f64::from(N) / f64::from(N)
}

fn check(rod: (f64, f64), seam: f64, radius: f64, place: &Mat4, want: f64) {
    let mut topo = Topology::new();
    let (solid, rim) = part(&mut topo, rod, seam, place);
    let before = solid_volume(&topo, solid, 1e-4).unwrap();
    let what = format!("rod {rod:?}, seam {seam}, r {radius}");
    let result =
        fillet_v2(&mut topo, solid, &[rim], radius).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(result.failed.is_empty(), "{what}");
    assert!(
        validate_solid(&topo, result.solid).unwrap().is_valid(),
        "{what}"
    );
    let off = before - solid_volume(&topo, result.solid, 1e-4).unwrap();
    assert!((off - want).abs() < 1e-3 * want, "{what}: {off} for {want}");
}

#[test]
fn a_round_taller_than_the_whole_wall() {
    let turned = Mat4::translation(3.0, -7.0, 11.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9);
    let mirrored = turned * Mat4::scale(1.0, 1.0, -1.0);
    for rod in [(10.0, 10.0), (10.3, 9.7)] {
        for radius in [2.5, 3.5] {
            let want = taken_pivoting(rod, radius);
            for place in [Mat4::identity(), turned, mirrored] {
                check(rod, 1.2, radius, &place, want);
            }
        }
    }
}
