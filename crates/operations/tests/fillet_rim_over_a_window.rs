//! A block with a window cut into its front face, the window's top and
//! bottom each exactly a radius from the block's top and bottom, the front
//! face's top and bottom edges rounded: each round's contact on the front
//! face runs along the window's top or bottom edge, so the front face is
//! left as its two sides joined by strips of no width above and below the
//! window. The rounds take the window's edges, the front face splits into
//! its two sides, and the window's top and bottom meet the rounds: the
//! result is valid, its mesh is watertight, and its volume is the block's
//! less the window and what the rounds take off.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;

const LENGTH: f64 = 60.0;
const WIDTH: f64 = 40.0;
const HEIGHT: f64 = 30.0;
/// The window's width along the front face, and how deep it is cut.
const WINDOW: f64 = 20.0;
const DEPTH: f64 = 10.0;

/// The window's height, `below` above the block's bottom and `above` below
/// its top.
fn window_height((below, above): (f64, f64)) -> f64 {
    HEIGHT - below - above
}

/// The block, its window `margins` from its bottom and top.
fn windowed_block(topo: &mut Topology, margins: (f64, f64)) -> SolidId {
    let block = make_box(topo, LENGTH, WIDTH, HEIGHT).unwrap();
    let window = make_box(topo, WINDOW, DEPTH + 1.0, window_height(margins)).unwrap();
    transform_solid(
        topo,
        window,
        &Mat4::translation(0.5 * (LENGTH - WINDOW), -1.0, margins.0),
    )
    .unwrap();
    boolean(topo, BooleanOp::Cut, block, window).unwrap()
}

/// The front face's top and bottom edges, along the block's whole length.
fn front_rims(topo: &Topology, block: SolidId) -> Vec<EdgeId> {
    solid_edges(topo, block)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            let (a, b) = (
                topo.vertex(edge.start()).unwrap().point(),
                topo.vertex(edge.end()).unwrap().point(),
            );
            a.y().abs() < 1e-9
                && b.y().abs() < 1e-9
                && (a.z() - b.z()).abs() < 1e-9
                && ((a - b).length() - LENGTH).abs() < 1e-9
        })
        .collect()
}

/// Rounds the front rims of the block, its window `margins` from its
/// bottom and top, by `r`, in the pose `pose`, and checks the result.
fn round(margins: (f64, f64), r: f64, pose: &Mat4, faces: usize) {
    let mut topo = Topology::new();
    let block = windowed_block(&mut topo, margins);
    let edges = front_rims(&topo, block);
    assert_eq!(edges.len(), 2);
    transform_solid(&mut topo, block, pose).unwrap();
    let result = fillet_v2(&mut topo, block, &edges, r).unwrap();
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), faces);
    for deflection in [0.5, 0.05] {
        let mesh = tessellate_solid(&topo, result.solid, deflection).unwrap();
        assert!(
            is_watertight(&mesh),
            "margins {margins:?}, r {r}: mesh not watertight at {deflection}"
        );
    }
    let block_volume = LENGTH * WIDTH * HEIGHT - WINDOW * DEPTH * window_height(margins);
    let truth = 2.0f64.mul_add(-(LENGTH * (1.0 - PI / 4.0) * r * r), block_volume);
    let volume = solid_volume(&topo, result.solid, 0.01).unwrap();
    assert!(
        (volume - truth).abs() < 1e-9 * truth,
        "margins {margins:?}, r {r}: volume {volume}, truth {truth}"
    );
}

#[test]
fn a_window_one_radius_from_the_rims_splits_the_front_face() {
    let turned = Mat4::rotation_z(0.7) * Mat4::rotation_x(0.3);
    for pose in [Mat4::identity(), turned] {
        // The block's 6 faces and the window's 5, the front face in two,
        // and two rounds.
        round((5.0, 5.0), 5.0, &pose, 14);
    }
}

#[test]
fn a_window_one_radius_from_one_rim_notches_the_front_face() {
    let turned = Mat4::rotation_z(0.7) * Mat4::rotation_x(0.3);
    for pose in [Mat4::identity(), turned] {
        // The hole opens into the front face's outline, which stays whole.
        round((5.0, 8.0), 5.0, &pose, 13);
        round((8.0, 5.0), 5.0, &pose, 13);
    }
}

#[test]
fn a_window_farther_from_the_rims_stays_a_hole() {
    round((5.0, 5.0), 4.0, &Mat4::identity(), 13);
}
