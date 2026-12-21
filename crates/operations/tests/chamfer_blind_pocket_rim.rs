//! A bevel round a small blind pocket's rim that takes up its walls whole:
//! the frustum's run past them would cut a dent into the pocket's floor.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::chamfer::chamfer_two_on;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;

const THICK: f64 = 20.0;

/// A 60 x 60 plate with a 2 x 2 pocket, `depth` deep, in the middle of its
/// top, and the pocket's rim, each edge with the top face.
fn pocketed(topo: &mut Topology, depth: f64) -> (SolidId, Vec<(EdgeId, FaceId)>) {
    let plate = make_box(topo, 60.0, 60.0, THICK).unwrap();
    let pocket = make_box(topo, 2.0, 2.0, depth + 1.0).unwrap();
    transform_solid(topo, pocket, &Mat4::translation(29.0, 29.0, THICK - depth)).unwrap();
    let part = boolean(topo, BooleanOp::Cut, plate, pocket).unwrap();
    let top = solid_faces(topo, part)
        .unwrap()
        .into_iter()
        .find(|&f| {
            matches!(topo.face(f).unwrap().surface(), FaceSurface::Plane { normal, d }
                if normal.z() > 1.0 - 1e-9 && (d - THICK).abs() < 1e-9)
        })
        .unwrap();
    let on_rim = |p: Point3| {
        (p.z() - THICK).abs() < 1e-9 && (p.x() - 30.0).abs() < 2.0 && (p.y() - 30.0).abs() < 2.0
    };
    let rim: Vec<_> = solid_edges(topo, part)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            [edge.start(), edge.end()]
                .into_iter()
                .all(|v| on_rim(topo.vertex(v).unwrap().point()))
        })
        .map(|e| (e, top))
        .collect();
    assert_eq!(rim.len(), 4);
    (part, rim)
}

/// The frustum of a 2 x 2 pocket widened by `top`, `wall` down, less the
/// pocket.
fn removed(top: f64, wall: f64) -> f64 {
    let area = |s: f64| (2.0 + 2.0 * s) * (2.0 + 2.0 * s);
    wall / 6.0 * (area(top) + 4.0 * area(0.5 * top) + area(0.0)) - area(0.0) * wall
}

#[test]
fn a_bevel_down_to_a_pocket_s_floor_leaves_the_floor_whole() {
    for (top, wall) in [(20.0, 6.0), (6.0, 6.0), (20.0, 1.0)] {
        let mut topo = Topology::new();
        let (part, rim) = pocketed(&mut topo, wall);
        let before = solid_volume(&topo, part, 1e-3).unwrap();
        if let Ok(result) = chamfer_two_on(&mut topo, part, &rim, top, wall) {
            let taken = before - solid_volume(&topo, result, 1e-3).unwrap();
            let truth = removed(top, wall);
            assert!(
                (taken - truth).abs() < 1e-7 * truth,
                "{top} by {wall}: took off {taken}, not {truth}"
            );
        }
    }
}

#[test]
fn a_bevel_that_ends_above_a_pocket_s_floor_is_cut() {
    let mut topo = Topology::new();
    let (part, rim) = pocketed(&mut topo, 8.0);
    let before = solid_volume(&topo, part, 1e-3).unwrap();
    let result = chamfer_two_on(&mut topo, part, &rim, 20.0, 6.0).unwrap();
    let taken = before - solid_volume(&topo, result, 1e-3).unwrap();
    let truth = removed(20.0, 6.0);
    assert!((taken - truth).abs() < 1e-7 * truth, "{taken} for {truth}");
}
