//! A plate with a rectangular hole through it, the hole's whole top rim
//! chamfered by two distances: `top` into the plate's top face and `wall`
//! down the hole's walls. The four bevels meet at the hole's inside
//! corners, where the blend engine's chamfer and the flat-bevel rebuild
//! cannot close them; the chamfer takes off the frustum they bound, the hole
//! widened by `top` at the top narrowing to the hole `wall` down, less the
//! hole. With `wall` the plate's thickness the walls go whole and the hole
//! tapers through.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::chamfer::chamfer_two_on;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;

const THICK: f64 = 10.0;
const HX: f64 = 20.0;
const HY: f64 = 10.0;

/// A 60 x 40 plate, z from 0 to `THICK`, with a `HX` x `HY` hole through its
/// middle.
fn holed_plate(topo: &mut Topology) -> SolidId {
    let plate = make_box(topo, 60.0, 40.0, THICK).unwrap();
    let hole = make_box(topo, HX, HY, THICK + 4.0).unwrap();
    transform_solid(
        topo,
        hole,
        &Mat4::translation(30.0 - HX / 2.0, 20.0 - HY / 2.0, -2.0),
    )
    .unwrap();
    boolean(topo, BooleanOp::Cut, plate, hole).unwrap()
}

/// The edge of `solid` whose ends are `a` and `b`, either way round.
fn edge_between(topo: &Topology, solid: SolidId, a: Point3, b: Point3) -> EdgeId {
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

/// The plate's top face.
fn top_face(topo: &Topology, solid: SolidId) -> FaceId {
    brepkit_topology::explorer::solid_faces(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&f| {
            matches!(topo.face(f).unwrap().surface(), FaceSurface::Plane { normal, d }
                if normal.z() > 1.0 - 1e-9 && (d - THICK).abs() < 1e-9)
        })
        .unwrap()
}

/// Chamfers the hole's top rim, `top` into the top face and `wall` down the
/// walls: the chamfered plate and its volume before.
fn chamfer_rim(top: f64, wall: f64) -> (Topology, SolidId, f64) {
    let mut topo = Topology::new();
    let plate = holed_plate(&mut topo);
    let before = solid_volume(&topo, plate, 1e-3).unwrap();
    let face = top_face(&topo, plate);
    let (x0, x1) = (30.0 - HX / 2.0, 30.0 + HX / 2.0);
    let (y0, y1) = (20.0 - HY / 2.0, 20.0 + HY / 2.0);
    let corners = [
        Point3::new(x0, y0, THICK),
        Point3::new(x1, y0, THICK),
        Point3::new(x1, y1, THICK),
        Point3::new(x0, y1, THICK),
    ];
    let edges: Vec<(EdgeId, FaceId)> = (0..4)
        .map(|i| {
            (
                edge_between(&topo, plate, corners[i], corners[(i + 1) % 4]),
                face,
            )
        })
        .collect();
    let chamfered = chamfer_two_on(&mut topo, plate, &edges, top, wall).unwrap();
    (topo, chamfered, before)
}

/// The frustum the bevels bound, less the hole: a prismatoid whose sections
/// are the hole widened by `top` falling linearly to nothing over `wall`.
fn removed(top: f64, wall: f64) -> f64 {
    let area = |s: f64| (HX + 2.0 * s) * (HY + 2.0 * s);
    wall / 6.0 * (area(top) + 4.0 * area(0.5 * top) + area(0.0)) - area(0.0) * wall
}

fn assert_takes_off(top: f64, wall: f64) {
    let (topo, solid, before) = chamfer_rim(top, wall);
    assert!(
        validate_solid(&topo, solid).unwrap().is_valid(),
        "top {top}, wall {wall}: invalid"
    );
    let mesh = tessellate_solid(&topo, solid, 0.05).unwrap();
    assert!(
        is_watertight(&mesh),
        "top {top}, wall {wall}: mesh not watertight"
    );
    let taken = before - solid_volume(&topo, solid, 1e-3).unwrap();
    let truth = removed(top, wall);
    assert!(
        (taken - truth).abs() < 1e-6 * truth.max(1.0),
        "top {top}, wall {wall}: took off {taken}, the frustum less the hole is {truth}"
    );
}

#[test]
fn a_holes_rim_chamfers_by_two_distances_partway_down() {
    assert_takes_off(2.0, 6.0);
    assert_takes_off(1.5, 3.0);
}

#[test]
fn a_holes_rim_chamfered_the_plates_thickness_down_tapers_through() {
    assert_takes_off(2.0, THICK);
}
