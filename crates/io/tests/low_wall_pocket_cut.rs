//! A ring whose side walls are B-spline faces, cut by a round pocket that
//! reaches over one of its walls.
//!
//! The wall beside the pocket rises to `z = 10`, and the pocket's cylinder
//! runs from `z = 0` to `z = 20`. The cylinder's rulings through the wall's
//! top edge cross it where that edge, a curve fitted apart from the wall,
//! meets the cylinder: a little off the wall's exact ruling, inside the
//! crossing vertex's tolerance but past the linear one. The rulings were
//! left whole from `z = 20` to `z = 0`, one of them was dropped as running
//! off the wall, and the wall stood whole across the pocket's floor: the
//! cut fell back to a mesh.
//!
//! Read from STEP, written by brepkit's own writer.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::read_step;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

fn load(topo: &mut Topology, name: &str) -> SolidId {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    read_step(&std::fs::read_to_string(path).unwrap(), topo).unwrap()[0]
}

#[test]
fn a_pocket_over_a_low_wall_cuts_exactly() {
    let mut topo = Topology::new();
    let ring = load(&mut topo, "low_wall_ring.step");
    let pocket = load(&mut topo, "low_wall_pocket.step");

    let res = boolean(&mut topo, BooleanOp::Cut, ring, pocket).unwrap();

    let report = validate_solid(&topo, res).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let faces = solid_faces(&topo, res).unwrap();
    let kind = |pick: fn(&FaceSurface) -> bool| {
        faces
            .iter()
            .filter(|&&f| pick(topo.face(f).unwrap().surface()))
            .count()
    };
    // The pocket's wall and floor, the ring's walls split by it, and its
    // caps; a mesh fallback leaves only planes.
    assert_eq!(kind(|s| matches!(s, FaceSurface::Cylinder(_))), 1);
    assert_eq!(kind(|s| matches!(s, FaceSurface::Nurbs(_))), 9);
    assert_eq!(kind(|s| matches!(s, FaceSurface::Plane { .. })), 3);
    assert_eq!(faces.len(), 13);

    // What the cut takes away is what the two share.
    let mut topo2 = Topology::new();
    let ring2 = load(&mut topo2, "low_wall_ring.step");
    let pocket2 = load(&mut topo2, "low_wall_pocket.step");
    let ring_volume = solid_volume(&topo2, ring2, 1e-3).unwrap();
    let common = boolean(&mut topo2, BooleanOp::Intersect, ring2, pocket2).unwrap();
    let common_volume = solid_volume(&topo2, common, 1e-3).unwrap();
    let volume = solid_volume(&topo, res, 1e-3).unwrap();
    assert!(
        (volume + common_volume - ring_volume).abs() < 1e-6 * ring_volume,
        "cut {volume} + common {common_volume} against the ring's {ring_volume}"
    );
}
