//! A long side of a thin wedge rounded wider than the wedge is in places.
//!
//! The wedge is a triangle 100 long and 2.55 wide at its blunt end, drawn
//! up. Over most of its length the round runs off the top and is cut off by
//! the far side. What it takes off is known: the height the round takes at
//! each distance from the side, over the triangle.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const LONG: f64 = 100.0;
const HALF: f64 = 1.275;
const DEEP: f64 = 30.0;

fn wedge(topo: &mut Topology) -> SolidId {
    let corners = [(0.0, 0.0), (LONG, -HALF), (LONG, HALF)]
        .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)));
    let edges = [(0, 1), (1, 2), (2, 0)].map(|(a, b)| {
        let edge = Edge::new(corners[a], corners[b], EdgeCurve::Line);
        OrientedEdge::new(topo.add_edge(edge), true)
    });
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), DEEP).unwrap()
}

/// The two long sides of the top.
fn sides(topo: &Topology, solid: SolidId) -> Vec<EdgeId> {
    let mut sides = solid_edges(topo, solid).unwrap();
    sides.retain(|&edge| {
        let edge = topo.edge(edge).unwrap();
        let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
        (a.z() - DEEP).abs() < 1e-9 && (b.z() - DEEP).abs() < 1e-9 && (a - b).length() > 50.0
    });
    sides
}

/// What the round takes off: over the triangle, the height it takes at each
/// distance from the side.
fn taken(radius: f64) -> f64 {
    const ALONG: u32 = 2_000;
    const ACROSS: u32 = 500;
    let side = LONG.hypot(HALF);
    let (dx, dy) = (1.0 / f64::from(ALONG), 1.0 / f64::from(ACROSS));
    let mut sum = 0.0;
    for i in 0..ALONG {
        let x = (f64::from(i) + 0.5) * dx;
        let width = 2.0 * HALF * x;
        for j in 0..ACROSS {
            let y = (f64::from(j) + 0.5) * dy * width * LONG / side;
            if y < radius {
                let height = radius - (radius * radius - (radius - y).powi(2)).sqrt();
                sum += height * LONG * dx * width * dy;
            }
        }
    }
    sum
}

fn posed(topo: &mut Topology, solid: SolidId, pose: usize) -> SolidId {
    match pose {
        0 => solid,
        1 => {
            let turn =
                Mat4::translation(3.0, -7.0, 2.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(-1.1);
            transform_solid(topo, solid, &turn).unwrap();
            solid
        }
        _ => {
            let (at, normal) = (Point3::new(0.3, -0.2, 0.1), Vec3::new(1.0, 0.4, -0.3));
            mirror(topo, solid, at, normal).unwrap()
        }
    }
}

#[test]
fn a_round_that_runs_off_the_wedge_is_cut_off_by_its_far_side() {
    for radius in [0.5, 1.0, 2.0, 2.5] {
        let want = taken(radius);
        for side in 0..2 {
            for pose in 0..3 {
                let at = format!("r {radius}, side {side}, pose {pose}");
                let topo = &mut Topology::new();
                let solid = wedge(topo);
                let place = solid_edges(topo, solid)
                    .unwrap()
                    .iter()
                    .position(|&e| e == sides(topo, solid)[side])
                    .unwrap();
                let solid = posed(topo, solid, pose);
                let edge = solid_edges(topo, solid).unwrap()[place];
                let result = fillet_v2(topo, solid, &[edge], radius).unwrap();
                assert!(result.failed.is_empty(), "{at}: {:?}", result.failed);
                let report = validate_solid(topo, result.solid).unwrap();
                assert!(report.is_valid(), "{at}: {:?}", report.issues);
                let mesh = tessellate_solid(topo, result.solid, 0.01).unwrap();
                assert!(is_watertight(&mesh), "{at}");
                assert_eq!(solid_faces(topo, result.solid).unwrap().len(), 6, "{at}");
                let whole = LONG * HALF * DEEP;
                let took = whole - solid_volume(topo, result.solid, 1e-3).unwrap();
                assert!((took - want).abs() < 0.01, "{at}: took {took}, not {want}");
            }
        }
    }
}

/// Wider than the wedge at its widest, the round leaves nothing of the top.
/// It is refused, or right: a strip of the top's plane beside the wedge was
/// built for it.
#[test]
fn a_round_wider_than_the_whole_wedge_is_right_or_refused() {
    for radius in [2.56, 2.6, 3.0, 5.0] {
        let topo = &mut Topology::new();
        let solid = wedge(topo);
        let edge = sides(topo, solid)[0];
        let Ok(result) = fillet_v2(topo, solid, &[edge], radius) else {
            continue;
        };
        if result.solid == solid {
            continue;
        }
        let took = LONG * HALF * DEEP - solid_volume(topo, result.solid, 1e-3).unwrap();
        let want = taken(radius);
        assert!(
            (took - want).abs() < 0.01,
            "r {radius}: took {took}, not {want}"
        );
    }
}
