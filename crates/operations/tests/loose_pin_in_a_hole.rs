//! A pin that runs through a plate's hole without touching the plate.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::{solid_edges, solid_faces, solid_vertices};
use brepkit_topology::solid::SolidId;

fn at(topo: &mut Topology, solid: SolidId, x: f64, y: f64, z: f64) -> SolidId {
    transform_solid(topo, solid, &Mat4::translation(x, y, z)).unwrap();
    solid
}

fn counts(topo: &Topology, solid: SolidId) -> (usize, usize, usize) {
    (
        solid_faces(topo, solid).unwrap().len(),
        solid_edges(topo, solid).unwrap().len(),
        solid_vertices(topo, solid).unwrap().len(),
    )
}

/// The plate's planes cross the pin's seam where the plate has its hole, so
/// the plate leaves the pin as it is.
#[test]
fn a_plate_leaves_a_pin_loose_in_its_hole_whole() {
    for round_hole in [true, false] {
        let mut topo = Topology::new();
        let plate = make_box(&mut topo, 20.0, 20.0, 2.0).unwrap();
        let tool = if round_hole {
            let c = make_cylinder(&mut topo, 5.0, 4.0).unwrap();
            at(&mut topo, c, 10.0, 10.0, -1.0)
        } else {
            let b = make_box(&mut topo, 8.0, 8.0, 4.0).unwrap();
            at(&mut topo, b, 6.0, 6.0, -1.0)
        };
        let holed = boolean(&mut topo, BooleanOp::Cut, plate, tool).unwrap();
        let pin = make_cylinder(&mut topo, 2.0, 10.0).unwrap();
        let pin = at(&mut topo, pin, 10.0, 10.0, -4.0);
        let before = mesh_fallback_count();
        let left = boolean(&mut topo, BooleanOp::Cut, pin, holed).unwrap();
        assert_eq!(mesh_fallback_count(), before, "round hole: {round_hole}");
        assert_eq!(
            counts(&topo, left),
            counts(&topo, pin),
            "round hole: {round_hole}"
        );
        let volume = solid_volume(&topo, left, 0.01).unwrap();
        assert!(
            (volume - 40.0 * std::f64::consts::PI).abs() < 1e-9,
            "round hole: {round_hole}, volume {volume}"
        );
    }
}
