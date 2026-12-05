//! A short loft fused onto a long one, flush with it along one end cap.
//!
//! The two lofts share the end cap at `x = -548`: the same plane outline,
//! one B-spline edge and one line. Away from the cap the short loft's wall
//! parts from the long loft's and crosses it, and the crossing reaches the
//! cap at a point inside the shared B-spline edge. Each loft's edge there
//! lies on the other loft's wall, so phase EF found no crossing on either,
//! the section ended with no vertex on the edges, and the long loft's wall
//! stood whole across it: the fuse fell back to a mesh.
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
fn a_loft_flush_along_a_cap_fuses_exactly() {
    let mut topo = Topology::new();
    let short = load(&mut topo, "flush_loft_short.step");
    let long = load(&mut topo, "flush_loft_long.step");

    let res = boolean(&mut topo, BooleanOp::Fuse, short, long).unwrap();

    let report = validate_solid(&topo, res).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let faces = solid_faces(&topo, res).unwrap();
    let kind = |pick: fn(&FaceSurface) -> bool| {
        faces
            .iter()
            .filter(|&&f| pick(topo.face(f).unwrap().surface()))
            .count()
    };
    // Each loft's walls where they stand out of the other (one small piece
    // read as a plane), the short loft's far cap and top, the long loft's
    // far cap and the shared cap; a mesh fallback leaves only planes.
    assert_eq!(kind(|s| matches!(s, FaceSurface::Nurbs(_))), 3);
    assert_eq!(kind(|s| matches!(s, FaceSurface::Plane { .. })), 5);
    assert_eq!(faces.len(), 8);

    // The fuse adds to the long loft what of the short one stands out of it.
    let mut topo2 = Topology::new();
    let short2 = load(&mut topo2, "flush_loft_short.step");
    let long2 = load(&mut topo2, "flush_loft_long.step");
    let long_volume = solid_volume(&topo2, long2, 1e-3).unwrap();
    let out = boolean(&mut topo2, BooleanOp::Cut, short2, long2).unwrap();
    let out_volume = solid_volume(&topo2, out, 1e-3).unwrap();
    let volume = solid_volume(&topo, res, 1e-3).unwrap();
    assert!(
        (volume - long_volume - out_volume).abs() < 1e-6 * volume,
        "fuse {volume} against the long loft's {long_volume} and the rest {out_volume}"
    );
}
