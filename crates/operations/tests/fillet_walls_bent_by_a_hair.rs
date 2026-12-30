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
use brepkit_topology::explorer::{solid_edges, solid_faces};

const HALF: f64 = 20.0;
const HEIGHT: f64 = 8.0;
const R: f64 = 1.0;
/// Past this bend one section no longer lies on both rounds, and a band wide
/// enough to mesh may stand between them.
const SHARED: f64 = 2.5e-4;

/// A bar whose front turns by `bend` at its middle, out (the part's corner
/// there convex) or in, both of the front's top edges rounded.
fn check(bend: f64) {
    for pose in ["as built", "turned", "mirrored"] {
        let case = format!("bend {bend}, {pose}");
        let mut topo = Topology::new();
        // Each end stands square to its half of the front.
        let (sin, cos) = (0.5 * bend).sin_cos();
        let (near, far) = (
            (HALF * cos, HALF * sin),
            (HALF * cos - 12.0 * sin, HALF * sin + 12.0 * cos),
        );
        let outline = [(-near.0, near.1), (0.0, 0.0), near, far, (-far.0, far.1)]
            .map(|(x, y)| Point3::new(x, y, 0.0));
        let wire = make_polygon_wire(&mut topo, &outline, 1e-7).unwrap();
        let face = make_planar_face_from_wire(&mut topo, wire).unwrap();
        let mut solid = extrude(&mut topo, face, Vec3::new(0.0, 0.0, 1.0), HEIGHT).unwrap();
        if pose == "mirrored" {
            let (at, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
            solid = mirror(&mut topo, solid, at, normal).unwrap();
        }
        let edges: Vec<_> = solid_edges(&topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                let edge = topo.edge(e).unwrap();
                [edge.start(), edge.end()].iter().all(|&v| {
                    let p = topo.vertex(v).unwrap().point();
                    p.y() < 0.5 && (p.z() - HEIGHT).abs() < 1e-9
                })
            })
            .collect();
        assert_eq!(edges.len(), 2, "{case}");
        if pose == "turned" {
            let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
            transform_solid(&mut topo, solid, &turn).unwrap();
        }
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
