//! A rim edge of a rectangular hole chamfered where the face's outline is
//! one closed B-spline edge (a drawn outline, read from a file).
//!
//! The trim of the face checks that the new contact line meets no other
//! wire of the face, and read a B-spline edge by the box of all its control
//! points: a closed outline's box holds the whole face, so every contact
//! read as meeting it and the chamfer was refused. The B-spline is now read
//! piece by piece, as a circle is, and the chamfer takes off the bevel's
//! prism, `d^2 / 2` along the edge (its ends on the hole's square walls).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::TAU;

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::chamfer::chamfer;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const H: f64 = 8.0;

/// A rounded-square plate 60 across, `H` thick, its outline one closed
/// B-spline edge, with a 20 x 10 hole through its middle.
fn holed_spline_disc(topo: &mut Topology) -> SolidId {
    // A rounded square, |x|^4 + |y|^4 = 30^4, through 64 points round it
    // and back to the first: no circle an extrusion could recognise.
    let points: Vec<Point3> = (0..=64)
        .map(|k| {
            let a = TAU * f64::from(k % 64) / 64.0;
            let (c, s) = (a.cos(), a.sin());
            let r = 30.0 / (c.powi(4) + s.powi(4)).powf(0.25);
            Point3::new(r * c, r * s, 0.0)
        })
        .collect();
    let rim = interpolate(&points, 3).unwrap();
    let (t0, _) = brepkit_math::traits::ParametricCurve::domain(&rim);
    let start = topo.add_vertex(Vertex::new(rim.evaluate(t0), 1e-7));
    let edge = topo.add_edge(Edge::new(start, start, EdgeCurve::NurbsCurve(rim)));
    let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap());
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let disc = extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), H).unwrap();
    let hole = make_box(topo, 20.0, 10.0, H + 4.0).unwrap();
    transform_solid(topo, hole, &Mat4::translation(-10.0, -5.0, -2.0)).unwrap();
    boolean(topo, BooleanOp::Cut, disc, hole).unwrap()
}

/// The hole's top edge along `y = -5`.
fn rim_edge(topo: &Topology, solid: SolidId) -> EdgeId {
    let (a, b) = (Point3::new(-10.0, -5.0, H), Point3::new(10.0, -5.0, H));
    brepkit_topology::explorer::solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            let p = topo.vertex(edge.start()).unwrap().point();
            let q = topo.vertex(edge.end()).unwrap().point();
            ((p - a).length() < 1e-9 && (q - b).length() < 1e-9)
                || ((p - b).length() < 1e-9 && (q - a).length() < 1e-9)
        })
        .unwrap()
}

#[test]
fn a_hole_edge_in_a_face_with_a_closed_spline_outline_chamfers() {
    for d in [1.0, 4.0] {
        let mut topo = Topology::new();
        let disc = holed_spline_disc(&mut topo);
        let before = solid_volume(&topo, disc, 1e-3).unwrap();
        let edge = rim_edge(&topo, disc);
        let cut = chamfer(&mut topo, disc, &[edge], d).unwrap();
        assert!(
            validate_solid(&topo, cut).unwrap().is_valid(),
            "d {d}: invalid"
        );
        let taken = before - solid_volume(&topo, cut, 1e-3).unwrap();
        let truth = 0.5 * d * d * 20.0;
        assert!(
            (taken - truth).abs() < 1e-4 * truth,
            "d {d}: took off {taken}, the bevel holds {truth}"
        );
    }
}
