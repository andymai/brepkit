//! One edge of a block rounded where its front steps back part way along, by
//! less than the round is wide.
//!
//! The front of the block lies at `y = 0` up to `STEP`, then set back: by
//! `near` there and by `far` at the block's end. The short top edge of the
//! first part is rounded at `R`. The step's face is narrower than the round,
//! so it cannot end it: the round was closed by a wall left standing across
//! it on the step's plane. Now the ball rolls on along the top to the
//! block's end, and takes off what of the part set back it reaches.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::compound_ops::solid_pieces;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_box;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::{make_planar_face_from_wire, make_polygon_wire};
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;

const LENGTH: f64 = 100.0;
const DEPTH: f64 = 20.0;
const HEIGHT: f64 = 15.0;
const STEP: f64 = 20.0;
const R: f64 = 4.0;

/// The block, and the top edge of its front's first part.
fn block(topo: &mut Topology, near: f64, far: f64) -> (SolidId, EdgeId) {
    let corners = [
        (0.0, 0.0),
        (STEP, 0.0),
        (STEP, near),
        (LENGTH, far),
        (LENGTH, DEPTH),
        (0.0, DEPTH),
    ]
    .map(|(x, y)| Point3::new(x, y, 0.0));
    let wire = make_polygon_wire(topo, &corners, 1e-7).unwrap();
    let base = make_planar_face_from_wire(topo, wire).unwrap();
    let solid = extrude(topo, base, Vec3::new(0.0, 0.0, 1.0), HEIGHT).unwrap();
    (solid, picked(topo, solid, 1.0))
}

/// The edge from `(0, 0, HEIGHT)` to `(side * STEP, 0, HEIGHT)`.
fn picked(topo: &Topology, solid: SolidId, side: f64) -> EdgeId {
    let ends = [0.0, side * STEP].map(|x| Point3::new(x, 0.0, HEIGHT));
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&edge| {
            let edge = topo.edge(edge).unwrap();
            let at = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
            ends.iter()
                .all(|&p| at.iter().any(|&q| (p - q).length() < 1e-9))
        })
        .unwrap()
}

/// What the round takes off a section whose front is set back by `depth`.
fn section(depth: f64) -> f64 {
    let u = (R - depth).max(0.0);
    R * u - 0.5 * (u * (R * R - u * u).sqrt() + R * R * (u / R).asin())
}

/// What the round run on to the block's end takes off.
fn run_on(near: f64, far: f64) -> f64 {
    const PIECES: u32 = 2000;
    let size = (LENGTH - STEP) / f64::from(PIECES);
    let depth = |x: f64| near + (far - near) * (x - STEP) / (LENGTH - STEP);
    let past: f64 = (0..PIECES)
        .map(|k| {
            let x = STEP + size * f64::from(k);
            let sum = section(depth(x)) + section(depth(x + size));
            size * (sum + 4.0 * section(depth(x + 0.5 * size))) / 6.0
        })
        .sum();
    STEP * section(0.0) + past
}

/// Rounds the edge, checks the result's validity and what it took off, and
/// returns its number of faces.
fn check(topo: &mut Topology, solid: SolidId, edge: EdgeId, taken: f64, case: &str) -> usize {
    let before = solid_volume(topo, solid, 1e-3).unwrap();
    let result = fillet_v2(topo, solid, &[edge], R).expect("the fillet builds");
    assert!(result.failed.is_empty(), "{case}: {:?}", result.failed);
    let report = validate_solid(topo, result.solid).unwrap();
    assert!(report.is_valid(), "{case}: {:?}", report.issues);
    let removed = before - solid_volume(topo, result.solid, 1e-3).unwrap();
    assert!(
        (removed - taken).abs() < 1e-5 * taken,
        "{case}: took off {removed}, worked out {taken}"
    );
    solid_faces(topo, result.solid).unwrap().len()
}

/// The front set back evenly, closing up to the first part's plane, and
/// drawing away from it; as built, turned, and mirrored.
#[test]
fn the_round_runs_on_past_the_step() {
    for (near, far) in [(0.5, 0.5), (0.5, 0.0), (0.5, 1.5), (3.0, 2.0)] {
        for pose in ["as built", "turned", "mirrored"] {
            let mut topo = Topology::new();
            let (mut solid, mut edge) = block(&mut topo, near, far);
            if pose == "turned" {
                let to = Mat4::translation(3.0, -7.0, 11.0)
                    * Mat4::rotation_x(0.7)
                    * Mat4::rotation_z(1.9);
                transform_solid(&mut topo, solid, &to).unwrap();
            }
            if pose == "mirrored" {
                let (origin, across) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
                solid = mirror(&mut topo, solid, origin, across).unwrap();
                edge = picked(&topo, solid, -1.0);
            }
            let case = format!("set back {near} to {far}, {pose}");
            let faces = check(&mut topo, solid, edge, run_on(near, far), &case);
            assert_eq!(faces, 9, "{case}: the block's eight faces and the round");
        }
    }
}

/// A step wider than the round ends it.
#[test]
fn a_wide_step_ends_the_round() {
    let mut topo = Topology::new();
    let (solid, edge) = block(&mut topo, 6.0, 6.0);
    let taken = STEP * R * R * (1.0 - PI / 4.0);
    check(&mut topo, solid, edge, taken, "a wide step");
}

/// A boss on the strip past the step, over the round's contact or wholly
/// inside it, is neither hollowed out from below nor cut free.
#[test]
fn a_boss_past_the_step_is_not_undercut() {
    for (near, far) in [(3.0, 6.0), (1.0, 3.0)] {
        let mut topo = Topology::new();
        let (base, _) = block(&mut topo, 0.5, 0.5);
        let boss = make_box(&mut topo, 10.0, far - near, 5.0).unwrap();
        transform_solid(&mut topo, boss, &Mat4::translation(50.0, near, HEIGHT)).unwrap();
        let solid = boolean(&mut topo, BooleanOp::Fuse, base, boss).unwrap();
        let edge = picked(&topo, solid, 1.0);
        let Ok(result) = fillet_v2(&mut topo, solid, &[edge], R) else {
            continue;
        };
        for face in solid_faces(&topo, result.solid).unwrap() {
            let wire = topo.face(face).unwrap().outer_wire();
            let first = topo.wire(wire).unwrap().edges()[0].edge();
            let at = topo.edge(first).unwrap().start();
            let z = topo.vertex(at).unwrap().point().z();
            let up = topo.face(face).unwrap().effective_plane_normal();
            let roof = up.is_some_and(|n| n.z() < -0.999) && (z - HEIGHT).abs() < 1e-9;
            assert!(!roof, "the boss at {near} to {far} hangs over the round");
        }
        let pieces = solid_pieces(&mut topo, result.solid).unwrap();
        assert_eq!(pieces.len(), 1, "the boss at {near} to {far} is cut free");
    }
}
