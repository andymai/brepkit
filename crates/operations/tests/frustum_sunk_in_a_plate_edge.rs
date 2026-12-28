//! A frustum lying on its side, its wide end sunk into the edge of a plate
//! thinner than it is.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_cone;
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// A plate 9 by 6 by 2.5, its far side straight or a spline.
fn plate(topo: &mut Topology, spline: bool) -> SolidId {
    let far = if spline {
        let points = [(4.5, 3.0), (1.5, 4.4), (-1.5, 3.4), (-4.5, 3.0)];
        EdgeCurve::NurbsCurve(
            NurbsCurve::new(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                points.map(|(x, y)| Point3::new(x, y, 0.0)).to_vec(),
                vec![1.0; 4],
            )
            .unwrap(),
        )
    } else {
        EdgeCurve::Line
    };
    let corners = [(-4.5, -3.0), (4.5, -3.0), (4.5, 3.0), (-4.5, 3.0)]
        .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)));
    let curves = [EdgeCurve::Line, EdgeCurve::Line, far, EdgeCurve::Line];
    let edges = curves
        .into_iter()
        .enumerate()
        .map(|(i, curve)| {
            let edge = topo.add_edge(Edge::new(corners[i], corners[(i + 1) % 4], curve));
            OrientedEdge::new(edge, true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let normal = Vec3::new(0.0, 0.0, 1.0);
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane { normal, d: 0.0 },
    ));
    extrude(topo, face, normal, 2.5).unwrap()
}

/// The plate cuts a window in the frustum's wide end, and the window's corners
/// lie on the outline of the piece round it.
#[test]
fn a_frustum_sunk_in_a_plate_edge_adds_up() {
    for spline in [false, true] {
        let mut volumes = [0.0; 3];
        let mut operands = [0.0; 2];
        for (k, op) in [BooleanOp::Fuse, BooleanOp::Cut, BooleanOp::Intersect]
            .into_iter()
            .enumerate()
        {
            let mut topo = Topology::new();
            let base = plate(&mut topo, spline);
            let frustum = make_cone(&mut topo, 2.5, 1.5, 2.5).unwrap();
            let pose =
                Mat4::translation(-2.5, -2.5, 1.0) * Mat4::rotation_x(std::f64::consts::FRAC_PI_2);
            transform_solid(&mut topo, frustum, &pose).unwrap();
            operands = [base, frustum].map(|s| solid_volume(&topo, s, 0.01).unwrap());

            let before = mesh_fallback_count();
            let solid = boolean(&mut topo, op, base, frustum).unwrap();
            assert_eq!(mesh_fallback_count(), before, "{op:?}, spline {spline}");
            volumes[k] = solid_volume(&topo, solid, 0.01).unwrap();
            let in_both = Point3::new(-2.5, -2.75, 1.0);
            let got = classify_point(&topo, solid, in_both, 0.01, 1e-7).unwrap();
            let want = if op == BooleanOp::Cut {
                PointClassification::Outside
            } else {
                PointClassification::Inside
            };
            assert_eq!(got, want, "{op:?}, spline {spline}: a point in both");
        }
        let [base, frustum] = operands;
        let [fused, cut, common] = volumes;
        assert!(
            (cut + common - base).abs() < 1e-9,
            "spline {spline}: cut {cut} and common {common} are not the plate {base}"
        );
        assert!(
            (fused - frustum - cut).abs() < 1e-9,
            "spline {spline}: fused {fused} is not the frustum {frustum} and the cut {cut}"
        );
    }
}
