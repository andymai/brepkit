//! Rounds along straight edges that cutting their prisms must refuse.
//!
//! Where the blend engine refuses straight edges, their rounds can be made by
//! cutting each one's prism out of the part. Such a cut can leave a valid,
//! watertight solid of about the right volume that is no round of the part: a
//! pin cut free of it, a corner of three rounds with no ball, or material past
//! the part's own end. Each part here gives one of those.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::{make_planar_face_from_wire, make_polygon_wire};
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::solid::SolidId;

fn box_at(topo: &mut Topology, min: [f64; 3], max: [f64; 3]) -> SolidId {
    let solid = make_box(topo, max[0] - min[0], max[1] - min[1], max[2] - min[2]).unwrap();
    transform_solid(topo, solid, &Mat4::translation(min[0], min[1], min[2])).unwrap();
    solid
}

fn rod_at(topo: &mut Topology, radius: f64, height: f64, foot: [f64; 3]) -> SolidId {
    let solid = make_cylinder(topo, radius, height).unwrap();
    transform_solid(topo, solid, &Mat4::translation(foot[0], foot[1], foot[2])).unwrap();
    solid
}

/// The outline `points` in the plane `z = from`, extruded up by `height`.
fn plate(topo: &mut Topology, points: &[[f64; 2]], from: f64, height: f64) -> SolidId {
    let points: Vec<Point3> = points
        .iter()
        .map(|p| Point3::new(p[0], p[1], from))
        .collect();
    let wire = make_polygon_wire(topo, &points, 1e-7).unwrap();
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), height).unwrap()
}

fn fused(topo: &mut Topology, a: SolidId, b: SolidId) -> SolidId {
    boolean(topo, BooleanOp::Fuse, a, b).unwrap()
}

fn ends(topo: &Topology, edge: EdgeId) -> [Point3; 2] {
    let edge = topo.edge(edge).unwrap();
    [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point())
}

fn edge_between(topo: &Topology, solid: SolidId, a: [f64; 3], b: [f64; 3]) -> EdgeId {
    let [a, b] = [a, b].map(|p| Point3::new(p[0], p[1], p[2]));
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let [p, q] = ends(topo, e);
            (p - a).length() + (q - b).length() < 1e-6 || (p - b).length() + (q - a).length() < 1e-6
        })
        .expect("the edge")
}

fn refused(topo: &mut Topology, solid: SolidId, edges: &[EdgeId], radius: f64) -> bool {
    fillet_v2(topo, solid, edges, radius).map_or(true, |result| !result.failed.is_empty())
}

/// A pin standing on a block 2 from its edge, wholly on the strip a round of
/// 4 takes: cut, the pin is left hanging in the air.
#[test]
fn a_round_that_would_cut_a_pin_free_is_refused() {
    let mut topo = Topology::new();
    let block = box_at(&mut topo, [0.0; 3], [20.0; 3]);
    let pin = rod_at(&mut topo, 1.0, 5.0, [10.0, 2.0, 20.0]);
    let part = fused(&mut topo, block, pin);
    let edge = edge_between(&topo, part, [0.0, 0.0, 20.0], [20.0, 0.0, 20.0]);
    assert!(refused(&mut topo, part, &[edge], 4.0));
}

/// A block narrowing over another, its three edges at one corner rounded:
/// they close on a ball there, which cutting each one's strip leaves out.
#[test]
fn three_rounds_at_a_corner_are_refused_without_their_ball() {
    let mut topo = Topology::new();
    let body = box_at(&mut topo, [0.0, -3.0, -14.0], [30.0, 10.0, 14.0]);
    let foot = box_at(&mut topo, [20.0, -10.0, -13.5], [40.0, -3.0, 14.5]);
    let part = fused(&mut topo, body, foot);
    let corner = Point3::new(0.0, -3.0, -14.0);
    let edges: Vec<EdgeId> = solid_edges(&topo, part)
        .unwrap()
        .into_iter()
        .filter(|&e| ends(&topo, e).iter().any(|&p| (p - corner).length() < 1e-9))
        .collect();
    assert_eq!(edges.len(), 3);
    assert!(refused(&mut topo, part, &edges, 1.0));
}

/// A plate with a slanted end over a rib half a radius inside its edge: the
/// rib's wall keeps its part of the round's strip, which ends aslant with the
/// plate and not square to the edge past it.
#[test]
fn a_round_over_a_rib_to_a_slanted_end_adds_nothing_past_it() {
    let mut topo = Topology::new();
    let outline = [[0.0, 0.0], [30.0, 0.0], [20.0, 10.0], [0.0, 10.0]];
    let top = plate(&mut topo, &outline, 0.0, 10.0);
    let rib = plate(
        &mut topo,
        &[[20.0, 0.5], [29.5, 0.5], [20.0, 10.0]],
        -5.0,
        5.0,
    );
    let part = fused(&mut topo, top, rib);
    let edge = edge_between(&topo, part, [0.0; 3], [30.0, 0.0, 0.0]);
    assert!(refused(&mut topo, part, &[edge], 1.0));
}
