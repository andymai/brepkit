//! Slots a few ten-thousandths wide cut across plates metres long.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;

#[test]
fn a_slot_across_a_long_plate_takes_out_its_own_volume() {
    for (long, wide) in [(1000.0, 5e-4), (5000.0, 2e-3), (5000.0, 5e-4)] {
        let mut topo = Topology::new();
        let plate = make_box(&mut topo, long, long, 10.0).unwrap();
        let slot = make_box(&mut topo, wide, long + 20.0, 5.0).unwrap();
        let place = Mat4::translation(0.4 * long, -10.0, 7.0);
        transform_solid(&mut topo, slot, &place).unwrap();
        let before = mesh_fallback_count();
        let cut = boolean(&mut topo, BooleanOp::Cut, plate, slot).unwrap();
        assert_eq!(
            mesh_fallback_count(),
            before,
            "{long} long, slot {wide}: meshed"
        );
        let taken = 10.0 * long * long - solid_volume(&topo, cut, 0.01).unwrap();
        let expected = 3.0 * wide * long;
        assert!(
            (taken - expected).abs() < 1e-3 * expected,
            "{long} long, slot {wide}: took {taken}, expected {expected}"
        );
    }
}
