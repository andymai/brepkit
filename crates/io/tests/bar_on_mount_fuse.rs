//! A bar whose rounded end lies in a mount, fused with it and cut by it.
//!
//! The bar's end is one B-spline face. The mount is cut off along a slanted
//! plane past the bar's end, and where that plane leaves a corner of the
//! end standing, the mount carries a small face of the same surface: a
//! triangle at the end's top corner, and its mirror at the bottom. The bar
//! and the mount also share their flat sides.
//!
//! The section of the bar's flat side with the top triangle is the
//! intersection of the plane with the triangle's whole surface: it runs the
//! length of the bar's rounded end, though the triangle holds only its top
//! tenth. Its piece past the triangle, along the bar's own end edge, cut the
//! bar's flat side as if it were a new edge there, and the fuse fell back
//! to a mesh.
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

/// The result of `op` on the bar and the mount, checked valid and exact,
/// with its volume.
fn run(op: BooleanOp, nurbs: usize, planes: usize) -> f64 {
    let mut topo = Topology::new();
    let bar = load(&mut topo, "bar_on_mount_bar.step");
    let mount = load(&mut topo, "bar_on_mount_mount.step");
    let res = boolean(&mut topo, op, bar, mount).unwrap();

    let report = validate_solid(&topo, res).unwrap();
    assert!(report.is_valid(), "{op:?}: {:?}", report.issues);
    let faces = solid_faces(&topo, res).unwrap();
    let kind = |pick: fn(&FaceSurface) -> bool| {
        faces
            .iter()
            .filter(|&&f| pick(topo.face(f).unwrap().surface()))
            .count()
    };
    // A mesh fallback leaves only planes.
    assert_eq!(
        kind(|s| matches!(s, FaceSurface::Nurbs(_))),
        nurbs,
        "{op:?}"
    );
    assert_eq!(
        kind(|s| matches!(s, FaceSurface::Plane { .. })),
        planes,
        "{op:?}"
    );
    solid_volume(&topo, res, 1e-3).unwrap()
}

#[test]
fn a_bar_ending_in_a_mount_fuses_and_cuts_exactly() {
    let fuse = run(BooleanOp::Fuse, 7, 13);
    let cut = run(BooleanOp::Cut, 1, 5);

    // The fuse adds to the mount what of the bar stands out of it.
    let mut topo = Topology::new();
    let mount = load(&mut topo, "bar_on_mount_mount.step");
    let mount_volume = solid_volume(&topo, mount, 1e-3).unwrap();
    assert!(
        (fuse - mount_volume - cut).abs() < 1e-6 * fuse,
        "fuse {fuse} against the mount's {mount_volume} and the rest {cut}"
    );
}
