//! A slice of a pointed cone, its corner at the apex, through STEP.
//!
//! The slice's outline runs through the apex, where the cone's angle has no
//! value, so it may read as going round the axis. Taken for a rim, it got a
//! seam to a second vertex at the apex, run both ways, and other readers
//! refused the face.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::{read_step, write_step};
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::revolve::revolve;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::{make_planar_face_from_wire, make_polygon_wire};
use brepkit_topology::explorer::{solid_edges, solid_faces, solid_vertices};

const R: f64 = 3.449;

#[test]
fn a_slice_of_a_pointed_cone_gains_no_seam() {
    let turned =
        Mat4::translation(37.0, 48.3, -11.0) * Mat4::rotation_z(0.4229) * Mat4::rotation_x(1.0);
    let poses = [
        ("as built", Mat4::identity()),
        ("turned", turned),
        ("mirrored", turned * Mat4::scale(1.0, 1.0, -1.0)),
    ];
    // All but flat, and an ordinary cone.
    for rise in [R * 0.1_f64.to_radians().tan(), 2.0] {
        for degrees in [40.0_f64, 90.0, 177.0, 200.0, 234.0, 300.0] {
            for (name, pose) in &poses {
                let what = format!("rise {rise}, {degrees} degrees, {name}");
                let mut topo = Topology::new();
                let outline = [
                    Point3::new(0.0, 0.0, 0.0),
                    Point3::new(R, 0.0, 0.0),
                    Point3::new(R, 0.0, 1.0),
                    Point3::new(0.0, 0.0, 1.0 + rise),
                ];
                let wire = make_polygon_wire(&mut topo, &outline, 1e-7).unwrap();
                let face = make_planar_face_from_wire(&mut topo, wire).unwrap();
                let axis = Vec3::new(0.0, 0.0, 1.0);
                let turn = degrees.to_radians();
                let solid = revolve(&mut topo, face, outline[0], axis, turn).unwrap();
                transform_solid(&mut topo, solid, pose).unwrap();

                let text = write_step(&topo, &[solid]).unwrap();
                let mut back = Topology::new();
                let read = read_step(&text, &mut back).unwrap();
                assert_eq!(read.len(), 1, "{what}");
                let count = |topo: &Topology, solid| {
                    [
                        solid_faces(topo, solid).unwrap().len(),
                        solid_edges(topo, solid).unwrap().len(),
                        solid_vertices(topo, solid).unwrap().len(),
                    ]
                };
                assert_eq!(count(&back, read[0]), count(&topo, solid), "{what}");
                let report = validate_solid(&back, read[0]).unwrap();
                assert!(report.is_valid(), "{what}: {:?}", report.issues);
                let want = 0.5 * turn * R * R * (1.0 + rise / 3.0);
                let volume = solid_volume(&back, read[0], 1e-3).unwrap();
                assert!(
                    (volume - want).abs() < 1e-6 * want,
                    "{what}: {volume}, not {want}"
                );
            }
        }
    }
}
