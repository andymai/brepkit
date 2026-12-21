//! A bevel round a hole's rim that cutting its frustum must refuse.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::chamfer::chamfer_two_on;
use brepkit_operations::primitives::make_box;
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;

fn box_at(topo: &mut Topology, min: [f64; 3], max: [f64; 3]) -> SolidId {
    let solid = make_box(topo, max[0] - min[0], max[1] - min[1], max[2] - min[2]).unwrap();
    transform_solid(topo, solid, &Mat4::translation(min[0], min[1], min[2])).unwrap();
    solid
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

/// A boss half a unit from a hole in a plate, inside the width of the bevel
/// round the hole: the bevel's cut would part it from the plate.
#[test]
fn a_hole_s_bevel_under_a_boss_is_refused() {
    let mut topo = Topology::new();
    let block = box_at(&mut topo, [0.0; 3], [60.0, 40.0, 10.0]);
    let hole = box_at(&mut topo, [20.0, 15.0, -1.0], [40.0, 25.0, 11.0]);
    let part = boolean(&mut topo, BooleanOp::Cut, block, hole).unwrap();
    let boss = box_at(&mut topo, [28.0, 25.5, 10.0], [32.0, 26.5, 15.0]);
    let part = fused(&mut topo, part, boss);
    let top: FaceId = solid_faces(&topo, part)
        .unwrap()
        .into_iter()
        .find(|&f| {
            let face = topo.face(f).unwrap();
            matches!(face.surface(), FaceSurface::Plane { normal, .. } if normal.z().abs() > 0.9)
                && !face.inner_wires().is_empty()
                && topo
                    .wire(face.outer_wire())
                    .unwrap()
                    .edges()
                    .iter()
                    .all(|oe| (ends(&topo, oe.edge())[0].z() - 10.0).abs() < 1e-9)
        })
        .unwrap();
    let rim = [[20.0, 15.0], [40.0, 15.0], [40.0, 25.0], [20.0, 25.0]].map(|[x, y]| [x, y, 10.0]);
    let picks: Vec<(EdgeId, FaceId)> = (0..4)
        .map(|k| (edge_between(&topo, part, rim[k], rim[(k + 1) % 4]), top))
        .collect();
    for (d1, d2) in [(2.0, 6.0), (6.0, 2.0)] {
        assert!(
            chamfer_two_on(&mut topo, part, &picks, d1, d2).is_err(),
            "{d1} by {d2}"
        );
    }
}
