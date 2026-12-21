//! A hole's rim chamfered where the face it opens in has a B-spline edge.
//!
//! The plate is a prism whose profile closes with a cubic B-spline bulge (as
//! a file writes a drawn outline), drilled through clear of the bulge. The
//! rim chamfer makes the countersink exactly as on a plain plate, but it
//! must first know the chamfer's ring on the face reaches no other edge,
//! and it bounded only lines and circles: with a B-spline edge anywhere on
//! the face it declined, and the blend engine's chamfer failed. A B-spline's
//! nearest approach to the hole's axis is now found by projection: the
//! countersink takes off the ring `d` square at the rim less half, swept at
//! its centroid, `r + d / 3` from the axis.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::chamfer::chamfer;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_cylinder;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const B: f64 = 5.0;
const X0: f64 = 10.0;
const H: f64 = 6.0;
const R: f64 = 1.0;

/// A prism: the profile `x = 0`, `y = -B`, `y = B` closed by a bulge out to
/// `x = X0 + 3` stored as a cubic B-spline, `H` up `z`, drilled through at
/// `(4, 0)` with radius `R`.
fn drilled_spline_plate(topo: &mut Topology) -> SolidId {
    let points: Vec<Point3> = (0..=20)
        .map(|k| {
            let s = f64::from(k) / 10.0 - 1.0;
            let x = X0 + 3.0 * (1.0 - s * s) * (1.0 + 0.4 * s);
            Point3::new(x, B * s, 0.0)
        })
        .collect();
    let spline = interpolate(&points, 3).unwrap();
    let corners = [(X0, -B), (X0, B), (0.0, B), (0.0, -B)];
    let ids: Vec<_> = corners
        .iter()
        .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
        .collect();
    let edges: Vec<_> = (0..ids.len())
        .map(|i| {
            let curve = if i == 0 {
                EdgeCurve::NurbsCurve(spline.clone())
            } else {
                EdgeCurve::Line
            };
            let edge = Edge::new(ids[i], ids[(i + 1) % ids.len()], curve);
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let prism = extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), H).unwrap();
    let drill = make_cylinder(topo, R, H + 4.0).unwrap();
    transform_solid(topo, drill, &Mat4::translation(4.0, 0.0, -2.0)).unwrap();
    boolean(topo, BooleanOp::Cut, prism, drill).unwrap()
}

/// The hole's top rim: the closed circle at `z = H`.
fn top_rim(topo: &Topology, solid: SolidId) -> EdgeId {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            matches!(edge.curve(), EdgeCurve::Circle(c) if (c.radius() - R).abs() < 1e-9)
                && (topo.vertex(edge.start()).unwrap().point().z() - H).abs() < 1e-9
        })
        .unwrap()
}

#[test]
fn a_holes_rim_in_a_face_with_a_spline_edge_countersinks() {
    for d in [0.5, 1.0] {
        let mut topo = Topology::new();
        let plate = drilled_spline_plate(&mut topo);
        let before = solid_volume(&topo, plate, 1e-3).unwrap();
        let rim = top_rim(&topo, plate);
        let sunk = chamfer(&mut topo, plate, &[rim], d).unwrap();
        assert!(
            validate_solid(&topo, sunk).unwrap().is_valid(),
            "d {d}: invalid"
        );
        let taken = before - solid_volume(&topo, sunk, 1e-3).unwrap();
        let truth = 2.0 * PI * (R + d / 3.0) * (0.5 * d * d);
        assert!(
            (taken - truth).abs() < 1e-4 * truth,
            "d {d}: took off {taken}, the countersink is {truth}"
        );
    }
}
