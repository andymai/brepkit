//! A slot's end chamfered round its rim: two straight sides and the half
//! circle between them, tangent only to a file's digits (each join kinks by
//! about 2e-6 rad, as a writer's rounding leaves it). The chain chamfer
//! reads such joins as tangent: read as corners, they are too shallow to
//! mitre, and the chamfer fell to the blend engine, which failed. The
//! result is valid, watertight, a face more per edge, and takes off the
//! chamfer's triangle along each edge: on the half circle about the
//! triangle's centroid.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_io::step::reader::read_step;
use brepkit_operations::chamfer::chamfer;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};

const PART: &str = include_str!("data/slot_end_chain_with_file_kinks.step");

/// The slot's end: its half circle (radius 15) and the two straight sides
/// running on from it (30 long), at y = -20.
fn slot_end(topo: &Topology, part: brepkit_topology::solid::SolidId) -> Vec<EdgeId> {
    solid_edges(topo, part)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            let (a, b) = (
                topo.vertex(edge.start()).unwrap().point(),
                topo.vertex(edge.end()).unwrap().point(),
            );
            let level = (a.y() + 20.0).abs() < 1e-6 && (b.y() + 20.0).abs() < 1e-6;
            level
                && match edge.curve() {
                    EdgeCurve::Circle(c) => (c.radius() - 15.0).abs() < 1e-6,
                    EdgeCurve::Line => {
                        ((a - b).length() - 30.0).abs() < 1e-3 && (a.x() - b.x()).abs() < 1e-6
                    }
                    _ => false,
                }
        })
        .collect()
}

#[test]
fn a_slot_end_tangent_to_a_file_s_digits_is_chamfered_as_one_chain() {
    let mut topo = Topology::new();
    let part = read_step(PART, &mut topo).unwrap()[0];
    let faces = solid_faces(&topo, part).unwrap().len();
    let edges = slot_end(&topo, part);
    assert_eq!(edges.len(), 3);
    let (mut lines, mut radius) = (0.0, 0.0);
    for &e in &edges {
        let edge = topo.edge(e).unwrap();
        match edge.curve() {
            EdgeCurve::Circle(c) => radius = c.radius(),
            _ => {
                lines += (topo.vertex(edge.start()).unwrap().point()
                    - topo.vertex(edge.end()).unwrap().point())
                .length();
            }
        }
    }
    let before = solid_volume(&topo, part, 1e-3).unwrap();
    let d = 2.0;
    let result = chamfer(&mut topo, part, &edges, d).unwrap();
    let report = validate_solid(&topo, result).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    assert_eq!(solid_faces(&topo, result).unwrap().len(), faces + 3);
    for deflection in [0.5, 0.05] {
        let mesh = tessellate_solid(&topo, result, deflection).unwrap();
        assert!(is_watertight(&mesh), "mesh not watertight at {deflection}");
    }
    // The triangle d²/2 along the sides, and turned half round the axis on
    // the half circle about its centroid, d/3 out from the slot's wall.
    let triangle = 0.5 * d * d;
    let removed = triangle * (lines + PI * (radius + d / 3.0));
    let after = solid_volume(&topo, result, 1e-3).unwrap();
    assert!(
        ((before - after) - removed).abs() < 1e-6 * removed,
        "took off {}, the chamfer takes {removed}",
        before - after
    );
}
