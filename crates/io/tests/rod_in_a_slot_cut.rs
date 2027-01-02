//! A rod standing in a slot of a part, cut by the part.
//!
//! The part is two plates with a slot between them. Beside the rod, its
//! side wall is one B-spline face extruded along the rod's axis over both
//! plates' height, trimmed away where the slot opens. The rod fills the
//! slot's height, its caps on the plates' faces, and its wall crosses the
//! wall's surface where the surface runs on through the open slot. The
//! exact rulings of a cylinder against an extruded wall gave two lines
//! there, through the slot, which split the rod's wall and the wall's
//! surface off its trim: the result was left with a strip of the wall
//! inside the rod, and the cut fell back to a mesh. The rod only touches
//! the part, so the cut leaves it whole. A sliver of each cap, 2 long and
//! 0.05 wide, lies on the plates: the wall's long edge crosses the rod's rim
//! and comes back within a sixty-fourth of its length. The cap and the plate
//! are split along the same arc there, and the cap's two pieces merge again.
//!
//! Read from STEP, written by brepkit's own writer.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::read_step;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean, boolean_with_options};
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
fn a_rod_in_a_slot_is_left_whole() {
    let mut topo = Topology::new();
    let rod = load(&mut topo, "slot_wall_rod.step");
    let part = load(&mut topo, "slot_wall_part.step");
    let rod_volume = solid_volume(&topo, rod, 1e-3).unwrap();

    let split = boolean(&mut topo, BooleanOp::Cut, rod, part).unwrap();
    let kept = solid_volume(&topo, split, 1e-3).unwrap();
    assert!(
        (kept - rod_volume).abs() < 1e-9 * rod_volume,
        "volume {kept} before merging, the rod's {rod_volume}"
    );

    let opts = BooleanOptions::default();
    let res = boolean_with_options(&mut topo, BooleanOp::Cut, rod, part, opts).unwrap();

    let report = validate_solid(&topo, res).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let faces = solid_faces(&topo, res).unwrap();
    let kind = |pick: fn(&FaceSurface) -> bool| {
        faces
            .iter()
            .filter(|&&f| pick(topo.face(f).unwrap().surface()))
            .count()
    };
    // The rod's wall and caps; a mesh fallback leaves only planes.
    assert_eq!(kind(|s| matches!(s, FaceSurface::Cylinder(_))), 1);
    assert_eq!(kind(|s| matches!(s, FaceSurface::Plane { .. })), 2);
    assert_eq!(faces.len(), 3);
    let volume = solid_volume(&topo, res, 1e-3).unwrap();
    assert!(
        (volume - rod_volume).abs() < 1e-9 * rod_volume,
        "volume {volume}, the rod's {rod_volume}"
    );
}
