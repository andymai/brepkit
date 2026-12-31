//! Rounds along walls that bend by a hair where they meet.
//!
//! A drawn outline turns by a few hundred-thousandths of a radian at a joint
//! between two straight pieces. The rounds along them end on one section
//! through the walls' edge, with no wedge a few hundredths of a micron wide
//! left between them.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::{make_planar_face_from_wire, make_polygon_wire};
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;

const HALF: f64 = 20.0;
const HEIGHT: f64 = 8.0;
const DEPTH: f64 = 12.0;
const R: f64 = 1.0;
/// Past this bend one section no longer lies on both rounds, and a band wide
/// enough to mesh may stand between them.
const SHARED: f64 = 2.5e-4;

/// A bar whose front turns by `bend` at its middle, out (the part's corner
/// there convex) or in, and its edges whose two ends `pick` holds as built.
fn bar(
    topo: &mut Topology,
    bend: f64,
    pose: &str,
    pick: impl Fn(Point3, Point3) -> bool,
) -> (SolidId, Vec<EdgeId>) {
    // Each end stands square to its half of the front.
    let (sin, cos) = (0.5 * bend).sin_cos();
    let (near, far) = (
        (HALF * cos, HALF * sin),
        (HALF * cos - DEPTH * sin, HALF * sin + DEPTH * cos),
    );
    let outline = [(-near.0, near.1), (0.0, 0.0), near, far, (-far.0, far.1)]
        .map(|(x, y)| Point3::new(x, y, 0.0));
    let wire = make_polygon_wire(topo, &outline, 1e-7).unwrap();
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    let mut solid = extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), HEIGHT).unwrap();
    if pose == "mirrored" {
        let (at, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        solid = mirror(topo, solid, at, normal).unwrap();
    }
    let edges = solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
            pick(a, b)
        })
        .collect();
    if pose == "turned" {
        let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
        transform_solid(topo, solid, &turn).unwrap();
    }
    (solid, edges)
}

fn on_top(p: Point3) -> bool {
    (p.z() - HEIGHT).abs() < 1e-9
}

/// Both of the front's top edges rounded.
fn check(bend: f64) {
    for pose in ["as built", "turned", "mirrored"] {
        let case = format!("bend {bend}, {pose}");
        let mut topo = Topology::new();
        let (solid, edges) = bar(&mut topo, bend, pose, |a, b| {
            [a, b].iter().all(|&p| p.y() < 0.5 && on_top(p))
        });
        assert_eq!(edges.len(), 2, "{case}");
        let before = solid_volume(&topo, solid, 0.01).unwrap();
        let faces = solid_faces(&topo, solid).unwrap().len();
        let result = fillet_v2(&mut topo, solid, &edges, R).expect(&case);
        assert!(result.failed.is_empty(), "{case}: {:?}", result.failed);
        let rounded = result.solid;
        let report = validate_solid(&topo, rounded).unwrap();
        assert!(report.is_valid(), "{case}: {:?}", report.issues);
        assert!(
            is_watertight(&tessellate_solid(&topo, rounded, 0.05).unwrap()),
            "{case}"
        );
        // One round per edge and nothing between them.
        if bend.abs() <= SHARED {
            assert_eq!(
                solid_faces(&topo, rounded).unwrap().len(),
                faces + 2,
                "{case}"
            );
        }
        let taken = before - solid_volume(&topo, rounded, 0.01).unwrap();
        let expected = 2.0 * HALF * R * R * (1.0 - std::f64::consts::FRAC_PI_4);
        assert!(
            (taken - expected).abs() < 1e-4 * expected,
            "{case}: took off {taken}, expected {expected}"
        );
    }
}

#[test]
fn rounds_along_walls_bent_out_by_a_hair_share_a_section() {
    for bend in [2.3e-5, 2e-4] {
        check(bend);
    }
}

#[test]
fn rounds_along_walls_bent_in_by_a_hair_share_a_section() {
    for bend in [-2.3e-5, -2e-4] {
        check(bend);
    }
}

#[test]
fn rounds_along_walls_bent_a_little_more_still_close() {
    for bend in [2.9e-4, 1e-3, 1.3e-3, -2.9e-4, -1e-3, -1.3e-3] {
        check(bend);
    }
}

/// The whole top and both of the front's ends rounded: each front round is
/// cut back to a ball at its far end, and the two still meet at the bend.
#[test]
fn rounds_along_walls_bent_by_a_hair_end_in_balls_at_their_far_corners() {
    for bend in [2.3e-5, 1.5e-4, -2.3e-5, -1.5e-4] {
        for pose in ["as built", "turned", "mirrored"] {
            let case = format!("bend {bend}, {pose}");
            let mut topo = Topology::new();
            let (solid, edges) = bar(&mut topo, bend, pose, |a, b| {
                let at_a_front_end = |p: Point3| p.y() < 0.5 && p.x().abs() > 1.0;
                on_top(a) && on_top(b)
                    || at_a_front_end(a) && at_a_front_end(b) && (a.x() - b.x()).abs() < 1.0
            });
            assert_eq!(edges.len(), 7, "{case}");
            let before = solid_volume(&topo, solid, 0.01).unwrap();
            let result = fillet_v2(&mut topo, solid, &edges, R).expect(&case);
            assert!(result.failed.is_empty(), "{case}: {:?}", result.failed);
            let report = validate_solid(&topo, result.solid).unwrap();
            assert!(report.is_valid(), "{case}: {:?}", report.issues);
            let mesh = tessellate_solid(&topo, result.solid, 0.05).unwrap();
            assert!(is_watertight(&mesh), "{case}");
            // Off each edge short of the corners' cubes, off each of these
            // round a ball at the front, and round two crossed cylinders at
            // the back.
            let quarter = 1.0 - std::f64::consts::FRAC_PI_4;
            let along = 2.0 * (2.0 * HALF - 2.0) + 2.0 * (DEPTH - 2.0) + 2.0 * (HEIGHT - 1.0);
            let expected = along * quarter + 2.0 * (1.0 - std::f64::consts::PI / 6.0) + 2.0 / 3.0;
            let taken = before - solid_volume(&topo, result.solid, 0.01).unwrap();
            assert!(
                (taken - expected).abs() < 1e-4 * expected,
                "{case}: took off {taken}, expected {expected}"
            );
        }
    }
}
