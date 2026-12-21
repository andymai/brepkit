//! A straight edge rounded at r = 1 where the plane face beside it holds a
//! concave corner arc of radius 1 at each end of the edge's offset: the
//! round's contact on that face, a radius in from the edge, lands exactly on
//! the two vertices where the arcs start. The face is cut into its strip
//! under the contact and an ear at each end, which touch the strip only at
//! those vertices. The trim keeps all three, the ears closed by the round's
//! end sections, rather than dropping the ears as the far side of a split
//! edge: the result is valid, watertight, one face more than the part, and
//! takes off the round's closed-form volume.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_io::step::reader::read_step;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};

const PART: &str = include_str!("data/slot_face_rounded_onto_its_corner_arcs.step");

/// The edge's length, and where it runs: along x at y = 7, z = 35.5.
const LENGTH: f64 = 167.0;

#[test]
fn a_contact_landing_on_corner_arcs_keeps_the_ears() {
    let mut topo = Topology::new();
    let part = read_step(PART, &mut topo).unwrap()[0];
    let faces = solid_faces(&topo, part).unwrap().len();
    let edges: Vec<EdgeId> = solid_edges(&topo, part)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            let (a, b) = (
                topo.vertex(edge.start()).unwrap().point(),
                topo.vertex(edge.end()).unwrap().point(),
            );
            matches!(edge.curve(), EdgeCurve::Line)
                && [a, b]
                    .iter()
                    .all(|p| (p.y() - 7.0).abs() < 1e-9 && (p.z() - 35.5).abs() < 1e-9)
                && ((a - b).length() - LENGTH).abs() < 1e-9
        })
        .collect();
    assert_eq!(edges.len(), 1);
    let before = solid_volume(&topo, part, 1e-3).unwrap();
    let r = 1.0;
    let result = fillet_v2(&mut topo, part, &edges, r).unwrap();
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    // The round: the patches closing its ends lie flush with the walls there
    // and are one face with them.
    assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), faces + 1);
    for deflection in [0.5, 0.05] {
        let mesh = tessellate_solid(&topo, result.solid, deflection).unwrap();
        assert!(is_watertight(&mesh), "mesh not watertight at {deflection}");
    }
    let after = solid_volume(&topo, result.solid, 1e-3).unwrap();
    let removed = LENGTH * (1.0 - PI / 4.0) * r * r;
    assert!(
        ((before - after) - removed).abs() < 1e-6 * removed,
        "took off {}, the round takes {removed}",
        before - after
    );
}
