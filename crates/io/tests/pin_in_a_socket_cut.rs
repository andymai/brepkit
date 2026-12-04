//! A pin cut by a tube with a socket in its side that the pin's end sits in.
//!
//! The socket is a hole of the pin's own radius on the pin's axis, so the
//! tube only touches the pin, and the cut leaves the pin whole. Where the
//! tube's outer wall crosses the pin's wall, it meets the pin right round:
//! a closed section winding once round the pin, touching its seam at one
//! vertex. The split walked that ring into the wall's outer wire from one
//! copy of the vertex to the other and kept it as a hole too, each of its
//! edges used twice by one face; the result was refused, and the cut fell
//! back to a mesh. The wall now splits into the two bands the ring parts.
//!
//! Read from STEP, written by brepkit's own writer.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::read_step;
use brepkit_math::vec::Vec3;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::{face_area, solid_volume};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

fn load(topo: &mut Topology, name: &str) -> SolidId {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    read_step(&std::fs::read_to_string(path).unwrap(), topo).unwrap()[0]
}

/// The area of `solid`'s cylinder faces.
fn wall_area(topo: &Topology, solid: SolidId) -> f64 {
    solid_faces(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Cylinder(_)))
        .map(|f| face_area(topo, f, 1e-3).unwrap())
        .sum()
}

/// The volume of a closed triangle mesh.
fn mesh_volume(mesh: &brepkit_operations::tessellate::TriangleMesh) -> f64 {
    mesh.indices
        .chunks(3)
        .map(|t| {
            let [a, b, c] = [0, 1, 2].map(|k| {
                let p = mesh.positions[t[k] as usize];
                Vec3::new(p.x(), p.y(), p.z())
            });
            a.dot(b.cross(c)) / 6.0
        })
        .sum()
}

#[test]
fn a_pin_its_socket_only_touches_is_left_whole() {
    let mut topo = Topology::new();
    let pin = load(&mut topo, "pin_in_a_socket_pin.step");
    let tube = load(&mut topo, "pin_in_a_socket_tube.step");
    let (pin_volume, pin_wall) = (
        solid_volume(&topo, pin, 1e-3).unwrap(),
        wall_area(&topo, pin),
    );

    let res = boolean(&mut topo, BooleanOp::Cut, pin, tube).unwrap();

    let report = validate_solid(&topo, res).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let faces = solid_faces(&topo, res).unwrap();
    let kind = |pick: fn(&FaceSurface) -> bool| {
        faces
            .iter()
            .filter(|&&f| pick(topo.face(f).unwrap().surface()))
            .count()
    };
    // The two caps and the wall in the two bands the ring parts; a mesh
    // fallback leaves only planes.
    assert_eq!(kind(|s| matches!(s, FaceSurface::Plane { .. })), 2);
    assert_eq!(kind(|s| matches!(s, FaceSurface::Cylinder(_))), 2);
    let wall = wall_area(&topo, res);
    assert!(
        (wall - pin_wall).abs() < 1e-6 * pin_wall,
        "wall {wall}, the pin's {pin_wall}"
    );
    let mesh = tessellate_solid(&topo, res, 0.01).unwrap();
    assert!(is_watertight(&mesh), "mesh not watertight");
    let volume = mesh_volume(&mesh);
    assert!(
        (volume - pin_volume).abs() < 1e-3 * pin_volume,
        "volume {volume}, the pin's {pin_volume}"
    );
}
