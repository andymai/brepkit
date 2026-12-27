//! A thin plate just off a face that stands a hair out of square with the
//! rest of its solid.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::solid::SolidId;

const TILT: f64 = 3e-5;

fn block(topo: &mut Topology, lo: [f64; 3], hi: [f64; 3], pose: &Mat4) -> SolidId {
    let solid = make_box(topo, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]).unwrap();
    let at = Mat4::translation(lo[0], lo[1], lo[2]);
    transform_solid(topo, solid, &(*pose * at)).unwrap();
    solid
}

/// `plate` touches `part` nowhere: a fuse adds all of it, a cut takes nothing.
fn assert_apart(topo: &mut Topology, part: SolidId, plate: SolidId) {
    let volume = |topo: &Topology, s| solid_volume(topo, s, 0.01).unwrap();
    let (whole, thin) = (volume(topo, part), volume(topo, plate));
    for (op, want) in [(BooleanOp::Fuse, whole + thin), (BooleanOp::Cut, whole)] {
        let result = boolean(topo, op, part, plate).unwrap();
        let got = volume(topo, result);
        assert!((got - want).abs() < 1e-6, "{op:?}: {got}, not {want}");
    }
}

/// The block's top drops 2.7 thousandths over its length, and its pocket stands
/// square.
#[test]
fn a_plate_over_a_tilted_pocketed_block_is_apart_from_it() {
    let mut topo = Topology::new();
    let tilted = Mat4::rotation_x(-TILT);
    let part = block(&mut topo, [0.0; 3], [100.0, 100.0, 20.0], &tilted);
    let square = Mat4::identity();
    let pocket = block(&mut topo, [5.0, 5.0, 5.0], [95.0, 60.0, 21.0], &square);
    let part = boolean(&mut topo, BooleanOp::Cut, part, pocket).unwrap();
    let top = 20.0 - 80.0 * TILT;
    let (lo, hi) = ([40.0, 80.0, top + 2e-4], [60.0, 90.0, top + 1.2e-3]);
    let plate = block(&mut topo, lo, hi, &square);
    assert_apart(&mut topo, part, plate);
}

/// A round bar kept below a plane that drops as much from the bar's axis to
/// its rim.
#[test]
fn a_plate_over_the_low_side_of_a_tilted_cap_is_apart_from_it() {
    let mut topo = Topology::new();
    let rod = make_cylinder(&mut topo, 100.0, 20.0).unwrap();
    let tilted = Mat4::translation(0.0, 0.0, 10.0) * Mat4::rotation_x(-TILT);
    let (lo, hi) = ([-200.0, -200.0, -40.0], [200.0, 200.0, 0.0]);
    let below = block(&mut topo, lo, hi, &tilted);
    let part = boolean(&mut topo, BooleanOp::Intersect, rod, below).unwrap();
    let top = 10.0 - 80.0 * TILT;
    let (lo, hi) = ([-10.0, 80.0, top + 2e-4], [10.0, 90.0, top + 1.2e-3]);
    let plate = block(&mut topo, lo, hi, &Mat4::identity());
    assert_apart(&mut topo, part, plate);
}
