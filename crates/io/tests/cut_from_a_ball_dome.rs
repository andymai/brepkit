//! A dome whose wall is one B-spline face on a ball's patch: the patch closes
//! to a pole at both ends of its `v`, and the face runs from a rim circle
//! (where a plane cap closes the dome) down to the far pole, its seam run
//! up to that pole and back. Two discs are cut from it.
//!
//! The face's trim read a point by a ray toward the pole the face reaches,
//! which meets no edge there, so every point read as off the face. A disc
//! wholly inside the dome was read as outside it, and the cut came back as
//! the dome unchanged. The ray now runs away from the pole the face reaches.
//!
//! Once a disc through the dome's wall was cut, the operations layer's spur
//! cleanup took the seam, which runs out to the pole and back, for a spur.
//! The face was left bounded by its rim alone and read as the patch's far
//! side, and the result measured more than twice its volume. A B-spline
//! patch's pole now keeps its seam, as a cone's apex and a sphere's poles
//! already did.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_topology::Topology;

const PART: &str = include_str!("data/ball_dome_part.step");
const INNER: &str = include_str!("data/ball_dome_inner_disc.step");
const THROUGH: &str = include_str!("data/ball_dome_through_disc.step");

/// The dome's volume, the disc's, and the volume left by cutting the disc.
fn cut(disc: &str) -> (f64, f64, f64) {
    let mut topo = Topology::new();
    let part = read_step(PART, &mut topo).unwrap()[0];
    let tool = read_step(disc, &mut topo).unwrap()[0];
    let before = solid_volume(&topo, part, 0.001).unwrap();
    let tool_volume = solid_volume(&topo, tool, 0.001).unwrap();
    let opts = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let result = boolean_with_options(&mut topo, BooleanOp::Cut, part, tool, opts).unwrap();
    (
        before,
        tool_volume,
        solid_volume(&topo, result, 0.001).unwrap(),
    )
}

#[test]
fn a_disc_inside_a_ball_dome_is_cut_as_a_cavity() {
    let (before, disc, after) = cut(INNER);
    let removed = before - after;
    assert!(
        (removed - disc).abs() < 1e-6 * before,
        "took off {removed} for a disc of {disc} lying inside the dome"
    );
}

#[test]
fn a_disc_through_a_ball_dome_s_wall_takes_off_part_of_itself() {
    let (before, disc, after) = cut(THROUGH);
    let removed = before - after;
    // The disc reaches out through the wall: it takes off most of itself,
    // and not all.
    assert!(
        removed > 0.5 * disc && removed < disc,
        "took off {removed} for a disc of {disc} through the dome's wall"
    );
}

const PEG: &str = include_str!("data/peg_dome.step");
const PIN: &str = include_str!("data/peg_axis_pin.step");

/// A peg whose head is a B-spline dome, its seam run up to its pole, cut by
/// a pin down its axis through the pole. The face no longer reaches the
/// pole, and its seam, left running out across the pin's hole and back, is
/// a spur, which goes: kept, the hole's wire crossed it and the result was
/// invalid.
#[test]
fn a_pin_down_a_dome_s_axis_leaves_a_valid_bore() {
    use brepkit_operations::validate::validate_solid;
    let mut topo = Topology::new();
    let peg = read_step(PEG, &mut topo).unwrap()[0];
    let pin = read_step(PIN, &mut topo).unwrap()[0];
    let before = solid_volume(&topo, peg, 0.001).unwrap();
    let opts = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let result = boolean_with_options(&mut topo, BooleanOp::Cut, peg, pin, opts).unwrap();
    let report = validate_solid(&topo, result).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let removed = before - solid_volume(&topo, result, 0.001).unwrap();
    let pin_volume = solid_volume(&topo, pin, 0.001).unwrap();
    assert!(
        removed > 0.0 && removed < pin_volume,
        "took off {removed} for a pin of {pin_volume}"
    );
}
