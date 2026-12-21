//! Rods of a reinforcing mesh: rods along `x` lie across rods along `y`, 5
//! above them, and each pair overlaps by 1. A rod along `x` is a cylinder
//! along `z` turned on to `x`, so its seam runs along its bottom, through
//! each place where a rod below crosses it.
//!
//! Each section of two rods is a closed loop that starts on that seam. Its
//! start must count as one crossing of the seam however float noise falls
//! there, or the rod's face is split along only part of the loop.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI};

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{self, BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::compound_ops::fuse_all;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_cylinder;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::compound::Compound;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::solid::SolidId;

const RADIUS: f64 = 3.0;
/// The height of the rods along `y`: 30 of cover under the top of a slab
/// 150 deep, less a rod's width.
const LEVEL: f64 = 114.0;
const LIFT: f64 = 5.0;
const PITCH: f64 = 200.0;
const ALONG_Y: f64 = 1760.0;
const ALONG_X: f64 = 760.0;

fn rod_along_y(topo: &mut Topology, x: f64) -> SolidId {
    let rod = make_cylinder(topo, RADIUS, ALONG_Y).unwrap();
    let pose = Mat4::translation(x, -ALONG_Y / 2.0, LEVEL) * Mat4::rotation_x(-FRAC_PI_2);
    transform_solid(topo, rod, &pose).unwrap();
    rod
}

/// A rod along `x`, its seam turned `seam` about its axis from the bottom.
fn rod_along_x(topo: &mut Topology, y: f64, seam: f64) -> SolidId {
    let rod = make_cylinder(topo, RADIUS, ALONG_X).unwrap();
    let pose = Mat4::translation(-ALONG_X / 2.0, y, LEVEL + LIFT)
        * Mat4::rotation_y(FRAC_PI_2)
        * Mat4::rotation_z(seam);
    transform_solid(topo, rod, &pose).unwrap();
    rod
}

/// The volume two crossing rods share: at height `z` it is a rectangle of
/// one rod's chord by the other's (Simpson's rule).
fn shared_volume() -> f64 {
    let chord = |r: f64, d: f64| 2.0 * (r * r - d * d).max(0.0).sqrt();
    let width = |z: f64| chord(RADIUS, z) * chord(RADIUS, LIFT - z);
    let (lo, hi) = (LIFT - RADIUS, RADIUS);
    let n = 20_000;
    let h = (hi - lo) / f64::from(n);
    let inner: f64 = (1..n)
        .map(|k| {
            let w = if k % 2 == 1 { 4.0 } else { 2.0 };
            w * width(lo + h * f64::from(k))
        })
        .sum();
    (width(lo) + inner + width(hi)) * h / 3.0
}

fn edges_not_used_twice(topo: &Topology, solid: SolidId) -> usize {
    let mut uses: HashMap<_, usize> = HashMap::new();
    for face in solid_faces(topo, solid).unwrap() {
        let face = topo.face(face).unwrap();
        for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wire).unwrap().edges() {
                *uses.entry(oe.edge()).or_default() += 1;
            }
        }
    }
    uses.values().filter(|&&n| n != 2).count()
}

fn centred(i: u32, n: u32) -> f64 {
    (f64::from(i) - f64::from(n - 1) / 2.0) * PITCH
}

/// Checks `fused`, made of `below` rods along `y` and `above` rods along
/// `x`, against the rods' volumes less what each pair shares.
fn check(topo: &Topology, fused: SolidId, below: u32, above: u32, what: &str) {
    let report = validate_solid(topo, fused).unwrap();
    assert!(report.is_valid(), "{what}: {:?}", report.issues);
    assert_eq!(edges_not_used_twice(topo, fused), 0, "{what}");
    assert_eq!(
        solid_faces(topo, fused).unwrap().len(),
        3 * (below + above) as usize,
        "{what}: a wall and two caps for each rod"
    );
    let rods_volume =
        PI * RADIUS * RADIUS * (f64::from(below) * ALONG_Y + f64::from(above) * ALONG_X);
    let expected = rods_volume - f64::from(below * above) * shared_volume();
    let volume = solid_volume(topo, fused, 0.001).unwrap();
    assert!(
        (volume - expected).abs() < 1e-4 * expected,
        "{what}: volume {volume} should be {expected}"
    );
}

/// One rod along `x` across two rods along `y`, at each place a rod along
/// `x` takes in the slab mesh below: by the one-pass fuse of all three, and
/// by a fuse of the two rods below and then the rod across them.
#[test]
fn a_rod_whose_seam_two_rods_cross_fuses_with_them() {
    let exact = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    for seam in [0.0, FRAC_PI_2] {
        for i in 0..9 {
            let y = centred(i, 9);
            let what = format!(
                "a rod at y = {y}, seam turned {:.0} degrees",
                seam.to_degrees()
            );

            let mut topo = Topology::new();
            let rods = [
                rod_along_y(&mut topo, -PITCH / 2.0),
                rod_along_y(&mut topo, PITCH / 2.0),
                rod_along_x(&mut topo, y, seam),
            ];
            let fused = brepkit_algo::gfa::fuse_n(&mut topo, &rods)
                .unwrap_or_else(|e| panic!("{what}, one pass: {e}"));
            check(&topo, fused, 2, 1, &format!("{what}, one pass"));

            let below = boolean_with_options(&mut topo, BooleanOp::Fuse, rods[0], rods[1], exact)
                .unwrap_or_else(|e| panic!("{what}, the rods below: {e}"));
            let fused = boolean_with_options(&mut topo, BooleanOp::Fuse, below, rods[2], exact)
                .unwrap_or_else(|e| panic!("{what}, in pairs: {e}"));
            check(&topo, fused, 2, 1, &format!("{what}, in pairs"));
        }
    }
}

/// The slab mesh: four rods along `y` and nine across them, fused in one
/// call.
#[test]
fn a_slab_mesh_of_four_rods_by_nine_fuses_in_one() {
    let mut topo = Topology::new();
    let mut rods: Vec<SolidId> = (0..4)
        .map(|j| rod_along_y(&mut topo, centred(j, 4)))
        .collect();
    rods.extend((0..9).map(|i| rod_along_x(&mut topo, centred(i, 9), 0.0)));
    let compound = topo.add_compound(Compound::new(rods));
    let before = boolean::mesh_fallback_count();
    let fused = fuse_all(&mut topo, compound).unwrap();
    assert_eq!(boolean::mesh_fallback_count(), before, "mesh fallback");
    check(&topo, fused, 4, 9, "the slab mesh");
}
