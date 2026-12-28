//! A solid fused, intersected or cut with itself: the fuse and the intersect
//! are a copy of it, whatever its faces are, and the cut leaves nothing.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::curves2d::{Curve2D, Line2D};
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point2, Vec2};
use brepkit_operations::OperationsError;
use brepkit_operations::boolean::{BooleanOp, boolean, boolean_with_evolution};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder, make_torus};
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::{face_edges, solid_edges, solid_faces, solid_vertices};
use brepkit_topology::face::FaceSurface;
use brepkit_topology::pcurve::PCurve;
use brepkit_topology::solid::SolidId;

fn hollow_box(topo: &mut Topology) -> SolidId {
    let outer = make_box(topo, 4.0, 4.0, 4.0).unwrap();
    let inner = make_box(topo, 2.0, 2.0, 2.0).unwrap();
    transform_solid(topo, inner, &Mat4::translation(1.0, 1.0, 1.0)).unwrap();
    boolean(topo, BooleanOp::Cut, outer, inner).unwrap()
}

/// A cylinder stretched to an elliptic one, whose wall is a B-spline.
fn elliptic_rod(topo: &mut Topology) -> SolidId {
    let rod = make_cylinder(topo, 2.0, 5.0).unwrap();
    transform_solid(topo, rod, &Mat4::scale(1.0, 1.5, 1.0)).unwrap();
    rod
}

fn ringed_box(topo: &mut Topology) -> SolidId {
    let slab = make_box(topo, 12.0, 12.0, 2.0).unwrap();
    transform_solid(topo, slab, &Mat4::translation(-6.0, -6.0, -2.0)).unwrap();
    let ring = make_torus(topo, 4.0, 1.0, 32).unwrap();
    boolean(topo, BooleanOp::Fuse, slab, ring).unwrap()
}

type Make = fn(&mut Topology) -> SolidId;
const SOLIDS: [(&str, Make); 3] = [
    ("hollow box", hollow_box),
    ("elliptic rod", elliptic_rod),
    ("box with a ring", ringed_box),
];

#[test]
fn a_fuse_or_an_intersect_with_itself_is_a_copy() {
    for (name, make) in SOLIDS {
        for op in [BooleanOp::Fuse, BooleanOp::Intersect] {
            let mut topo = Topology::new();
            let a = make(&mut topo);
            let before = solid_volume(&topo, a, 0.01).unwrap();
            let result = boolean(&mut topo, op, a, a).unwrap();
            assert_ne!(result, a, "{name}, {op:?}: the input came back");
            let shared = solid_vertices(&topo, a)
                .unwrap()
                .iter()
                .filter(|v| solid_vertices(&topo, result).unwrap().contains(v))
                .count();
            assert_eq!(shared, 0, "{name}, {op:?}: vertices shared with the input");
            let counts = |s| {
                (
                    solid_faces(&topo, s).unwrap().len(),
                    solid_edges(&topo, s).unwrap().len(),
                )
            };
            assert_eq!(counts(result), counts(a), "{name}, {op:?}");
            transform_solid(&mut topo, result, &Mat4::scale(2.0, 2.0, 2.0)).unwrap();
            let after = solid_volume(&topo, a, 0.01).unwrap();
            assert!(
                (after - before).abs() < 1e-9 * before,
                "{name}, {op:?}: scaling the result took the input from {before} to {after}"
            );
        }
    }
}

/// The curve that trims a B-spline wall in the wall's own parameters comes
/// along on the copy.
#[test]
fn a_fuse_with_itself_keeps_the_trim_curves() {
    let mut topo = Topology::new();
    let rod = elliptic_rod(&mut topo);
    let wall = *solid_faces(&topo, rod)
        .unwrap()
        .iter()
        .find(|&&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Nurbs(_)))
        .unwrap();
    let edge = face_edges(&topo, wall).unwrap()[0];
    let trim = Line2D::new(Point2::new(0.0, 0.25), Vec2::new(1.0, 0.0)).unwrap();
    topo.pcurves_mut()
        .set(edge, wall, PCurve::new(Curve2D::Line(trim), 0.0, 1.0));
    let trims = |topo: &Topology, solid| {
        let faces = solid_faces(topo, solid).unwrap();
        faces
            .iter()
            .map(|&f| topo.pcurves().pcurves_for_face(f).len())
            .sum::<usize>()
    };
    let before = trims(&topo, rod);
    assert!(before > 0);
    for op in [BooleanOp::Fuse, BooleanOp::Intersect] {
        let copy = boolean(&mut topo, op, rod, rod).unwrap();
        assert_eq!(trims(&topo, copy), before, "{op:?}");
    }
}

#[test]
fn a_cut_with_itself_leaves_nothing() {
    for (name, make) in SOLIDS {
        let mut topo = Topology::new();
        let a = make(&mut topo);
        let result = boolean(&mut topo, BooleanOp::Cut, a, a);
        assert!(
            matches!(result, Err(OperationsError::EmptyResult { .. })),
            "{name}: {result:?}"
        );
        let result = boolean_with_evolution(&mut topo, BooleanOp::Cut, a, a);
        assert!(
            matches!(result, Err(OperationsError::EmptyResult { .. })),
            "{name}, tracked: {:?}",
            result.map(|(s, _)| s)
        );
    }
}
