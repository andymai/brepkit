//! A tube whose wall is one B-spline face closed round u, its knots
//! unclamped across u (one knot before the clamp, as a file may write it),
//! intersected with a block.
//!
//! The boolean retries with such a wall split in two halves, and the split
//! first proves the wall's seam lies on the line where the surface closes.
//! That line was read as the first row of control points, which is the
//! surface's boundary only where the knots across it are clamped, so an
//! unclamped wall was never split and the intersect fell back to a mesh. The
//! line is now the surface's iso-curve at the start of the closed direction.
//!
//! Read from STEP, written by brepkit's own writer.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::read_step;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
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
fn an_unclamped_tube_intersects_exactly() {
    let mut topo = Topology::new();
    let tool = load(&mut topo, "unclamped_tube_tool.step");
    let tube = load(&mut topo, "unclamped_tube.step");

    let res = boolean(&mut topo, BooleanOp::Intersect, tool, tube).unwrap();

    let faces: Vec<_> = solid_faces(&topo, res)
        .unwrap()
        .into_iter()
        .map(|f| topo.face(f).unwrap().surface().clone())
        .collect();
    let count = |pick: fn(&FaceSurface) -> bool| faces.iter().filter(|s| pick(s)).count();
    // A mesh fallback leaves only planes.
    assert_eq!(
        count(|s| matches!(s, FaceSurface::Nurbs(_))),
        1,
        "fell back to a mesh"
    );
    assert_eq!(count(|s| matches!(s, FaceSurface::Cylinder(_))), 1);
    assert_eq!(count(|s| matches!(s, FaceSurface::Plane { .. })), 4);
    // A reference kernel's volume of the same intersect.
    let volume = solid_volume(&topo, res, 0.01).unwrap();
    let expected = 3058.5076;
    assert!(
        (volume - expected).abs() < 1e-4 * expected,
        "volume {volume}, expected {expected}"
    );
}
