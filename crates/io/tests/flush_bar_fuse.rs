//! A bar fused into a plate, flush with it on both sides, its rounded end
//! standing out through the plate's slanted face.
//!
//! On one side the plate's outline already follows the bar's rounded end:
//! two of its B-spline edges are spans of the bar's end curve, up to where
//! the slanted face cuts across it. The coplanar phase reads a B-spline
//! edge by its chords, and the bar's end, bulging out, has its chords
//! inside the plate along those spans: they came out as sections a hair
//! off both edges, the bar's side split into slivers along them, and the
//! fuse was refused (a misplaced hole) and fell back to a mesh.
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
fn a_bar_flush_with_a_plate_fuses_exactly() {
    let mut topo = Topology::new();
    let plate = load(&mut topo, "flush_bar_plate.step");
    let bar = load(&mut topo, "flush_bar.step");

    let res = boolean(&mut topo, BooleanOp::Fuse, plate, bar).unwrap();

    let report = validate_solid(&topo, res).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let faces = solid_faces(&topo, res).unwrap();
    let kind = |pick: fn(&FaceSurface) -> bool| {
        faces
            .iter()
            .filter(|&&f| pick(topo.face(f).unwrap().surface()))
            .count()
    };
    // The plate's rounds and the bar's end beyond the slanted face; a mesh
    // fallback leaves only planes, hundreds of them.
    assert_eq!(kind(|s| matches!(s, FaceSurface::Nurbs(_))), 7);
    assert_eq!(kind(|s| matches!(s, FaceSurface::Plane { .. })), 13);

    // The fuse is the two less what they share.
    let mut topo2 = Topology::new();
    let plate2 = load(&mut topo2, "flush_bar_plate.step");
    let bar2 = load(&mut topo2, "flush_bar.step");
    let plate_volume = solid_volume(&topo2, plate2, 1e-3).unwrap();
    let bar_volume = solid_volume(&topo2, bar2, 1e-3).unwrap();
    let common = boolean(&mut topo2, BooleanOp::Intersect, plate2, bar2).unwrap();
    let common_volume = solid_volume(&topo2, common, 1e-3).unwrap();
    let volume = solid_volume(&topo, res, 1e-3).unwrap();
    assert!(
        (volume - plate_volume - bar_volume + common_volume).abs() < 1e-6 * volume,
        "fuse {volume} against the plate's {plate_volume}, the bar's {bar_volume} \
         and their common {common_volume}"
    );
}
