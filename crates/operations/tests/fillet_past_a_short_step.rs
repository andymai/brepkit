//! Rounds of two walls that a short step sets apart.
//!
//! The outline steps sideways by far less than the rounds' radius, the step's
//! own edge left sharp. The two rounds each end on the step's plane, and the
//! step's face runs up between them.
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

const LENGTH: f64 = 30.0;
const HEIGHT: f64 = 8.0;
const R: f64 = 1.0;

fn check(step: f64) {
    for pose in ["as built", "turned", "mirrored"] {
        let case = format!("step {step}, {pose}");
        let mut topo = Topology::new();
        let outline = [
            (0.0, 0.0),
            (13.0, 0.0),
            (13.0, step),
            (LENGTH, step),
            (LENGTH, 12.0),
            (0.0, 12.0),
        ]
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
                let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
                [a, b]
                    .iter()
                    .all(|p| p.y() < 0.5 && (p.z() - HEIGHT).abs() < 1e-9)
                    && (b - a).length() > 1.0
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
        assert_eq!(
            solid_faces(&topo, rounded).unwrap().len(),
            faces + 2,
            "{case}"
        );
        let taken = before - solid_volume(&topo, rounded, 0.01).unwrap();
        let expected = LENGTH * R * R * (1.0 - std::f64::consts::FRAC_PI_4);
        assert!(
            (taken - expected).abs() < 1e-6 * expected,
            "{case}: took off {taken}, expected {expected}"
        );
    }
}

#[test]
fn rounds_either_side_of_a_short_step_end_on_its_plane() {
    for step in [0.004, 0.05, 0.3] {
        check(step);
    }
}
