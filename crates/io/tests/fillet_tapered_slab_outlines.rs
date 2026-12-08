//! A slab whose outline is a rectangle with round corners, its walls
//! tapering towards one face and both faces tilted to them, rounded at
//! r = 20 round both outlines: sixteen edges, a line and an ellipse in
//! turn, each line between two planes and each ellipse between a plane and
//! a corner's cylinder, all meeting smoothly.
//!
//! Along each line the round is the exact cylinder between the face and
//! its side wall, and at each end it meets the walked round of the ellipse
//! beyond. The side wall turns into the corner's cylinder along a ruling
//! that, the walls tapering, is not square to the line: where the side
//! wall leans in, the ball's contact on it crosses that ruling before the
//! corner's section. The straight round ended on that section with its
//! contact past the side wall, and the side wall's trimmed outline crossed
//! itself. The rounds now hand the ball over on the section through the
//! crossing, the straight round keeping its cylinder.
//!
//! Read from STEP, written by brepkit's own writer.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::reader::read_step;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::FaceSurface;

#[test]
fn rounds_of_a_tapered_slab_s_outlines_hand_over_at_its_corners() {
    let mut topo = Topology::new();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tapered_slab_outlines.step");
    let slab = read_step(&std::fs::read_to_string(path).unwrap(), &mut topo).unwrap()[0];
    // The two outlines: the edges of the slab's two faces, the planes of
    // eight edges each.
    let mut edges = Vec::new();
    for face in solid_faces(&topo, slab).unwrap() {
        let data = topo.face(face).unwrap();
        let wire = topo.wire(data.outer_wire()).unwrap();
        if matches!(data.surface(), FaceSurface::Plane { .. }) && wire.edges().len() == 8 {
            edges.extend(
                wire.edges()
                    .iter()
                    .map(brepkit_topology::OrientedEdge::edge),
            );
        }
    }
    assert_eq!(edges.len(), 16);
    let result = fillet_v2(&mut topo, slab, &edges, 20.0).unwrap();
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    // The input's 10 faces and the 16 bands.
    let faces = solid_faces(&topo, result.solid).unwrap();
    assert_eq!(faces.len(), 26);
    // The lines' rounds stay exact cylinders.
    let cylinders = faces
        .iter()
        .filter(|&&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Cylinder(_)))
        .count();
    assert_eq!(cylinders, 12);
    // As a reference kernel measures it, within 1e-4.
    let volume = solid_volume(&topo, result.solid, 0.1).unwrap();
    let expected = 4_493_637.94;
    assert!(
        (volume - expected).abs() < 1e-4 * expected,
        "volume {volume}, expected {expected}"
    );
}
