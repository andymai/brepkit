//! A whole round wall whose seam steps round it part way up.
//!
//! Two walls merged into one can leave their seams at different angles: the
//! wall's wire then runs up a ruling, round an arc and up another ruling, and
//! back the same way. The wall meshes as one with a straight seam does.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::surfaces::{ConicalSurface, CylindricalSurface};
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cone, make_cylinder};
use brepkit_operations::sew::sew_faces;
use brepkit_operations::tessellate::{TriangleMesh, is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::{solid_faces, solid_vertices};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const HEIGHT: f64 = 9.0;
const STEP_AT: f64 = 2.0;
const FOOT: f64 = 3.0;

/// A rod along z, `FOOT` in radius at its foot and `top` at its top, its
/// wall's seam at the angle `from` below `STEP_AT` and at `to` above it. It
/// runs to a point where `top` is zero.
fn rod(topo: &mut Topology, top: f64, from: f64, to: f64) -> SolidId {
    let up = Vec3::new(0.0, 0.0, 1.0);
    let radius = |z: f64| FOOT + (top - FOOT) * z / HEIGHT;
    let surface = if (top - FOOT).abs() < 1e-12 {
        FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), up, FOOT).unwrap(),
        )
    } else {
        let apex = Point3::new(0.0, 0.0, FOOT * HEIGHT / (FOOT - top));
        let half = (HEIGHT / (FOOT - top)).atan();
        FaceSurface::Cone(ConicalSurface::new(apex, -up, half).unwrap())
    };
    let at = |angle: f64, z: f64| Point3::new(radius(z) * angle.cos(), radius(z) * angle.sin(), z);
    let mut vertex = |angle: f64, z: f64| topo.add_vertex(Vertex::new(at(angle, z), 1e-7));
    let [foot, low, high, head] = [
        vertex(from, 0.0),
        vertex(from, STEP_AT),
        vertex(to, STEP_AT),
        vertex(to, HEIGHT),
    ];
    // Every circle turns with the angle and starts at its own vertex.
    let round = |z: f64, start: f64| {
        let x = Vec3::new(start.cos(), start.sin(), 0.0);
        let circle =
            Circle3D::with_axes(Point3::new(0.0, 0.0, z), up, radius(z), x, up.cross(x)).unwrap();
        EdgeCurve::Circle(circle)
    };
    let mut edge = |a, b, curve| topo.add_edge(Edge::new(a, b, curve));
    let foot_rim = edge(foot, foot, round(0.0, from));
    let head_rim = (top > 0.0).then(|| edge(head, head, round(HEIGHT, to)));
    let lower = edge(foot, low, EdgeCurve::Line);
    let step = edge(low, high, round(STEP_AT, from));
    let upper = edge(high, head, EdgeCurve::Line);

    let mut face = |uses: &[(_, bool)], surface| {
        let uses = uses.iter().map(|&(e, along)| OrientedEdge::new(e, along));
        let wire = topo.add_wire(Wire::new(uses.collect(), true).unwrap());
        topo.add_face(Face::new(wire, Vec::new(), surface))
    };
    let mut wall = vec![(foot_rim, true), (lower, true), (step, true), (upper, true)];
    wall.extend(head_rim.map(|rim| (rim, false)));
    wall.extend([(upper, false), (step, false), (lower, false)]);
    let mut faces = vec![
        face(&wall, surface),
        face(
            &[(foot_rim, false)],
            FaceSurface::Plane {
                normal: -up,
                d: 0.0,
            },
        ),
    ];
    if let Some(rim) = head_rim {
        let (normal, d) = (up, HEIGHT);
        faces.push(face(&[(rim, true)], FaceSurface::Plane { normal, d }));
    }
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, Vec::new()))
}

fn mesh_volume(mesh: &TriangleMesh) -> f64 {
    mesh.indices
        .chunks_exact(3)
        .map(|t| {
            let [a, b, c] =
                [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize] - Point3::new(0.0, 0.0, 0.0));
            a.dot(b.cross(c)) / 6.0
        })
        .sum()
}

/// A cone that runs to a point: its mesh came out empty, which reads as
/// watertight. The tip's vertex may lie off the apex, within its tolerance.
#[test]
fn a_pointed_cone_whose_seam_steps_round_it_has_a_mesh() {
    let expected = std::f64::consts::PI * HEIGHT / 3.0 * FOOT * FOOT;
    for (from, to) in [(0.0, 0.3), (0.4, 0.7), (0.0, 1.0), (0.0, 0.01)] {
        for (deflection, off) in [0.5, 0.15]
            .into_iter()
            .flat_map(|d| [0.0, 5e-10, 2e-9, 9e-8].map(|off| (d, off)))
        {
            let case = format!("seam from {from} to {to}, deflection {deflection}, tip {off} off");
            let mut topo = Topology::new();
            let solid = rod(&mut topo, 0.0, from, to);
            for v in solid_vertices(&topo, solid).unwrap() {
                let tip = topo.vertex_mut(v).unwrap();
                if tip.point().z() > HEIGHT - 1e-6 {
                    tip.set_point(Point3::new(off, 0.0, HEIGHT));
                }
            }
            let mesh = tessellate_solid(&topo, solid, deflection).unwrap();
            let volume = mesh_volume(&mesh);
            assert!(
                (volume - expected).abs() < 0.1 * expected,
                "{case}: mesh holds {volume} of {expected}"
            );
        }
    }
}

#[test]
fn a_wall_whose_seam_steps_round_it_meshes_whole() {
    for top in [FOOT, 1.0] {
        let expected = std::f64::consts::PI * HEIGHT / 3.0 * (FOOT * FOOT + FOOT * top + top * top);
        for (from, to) in [(0.0, 1.0), (0.4, 2.6), (5.5, 6.9), (3.0, 3.05)] {
            let case = format!("top {top}, seam from {from} to {to}");
            let mut topo = Topology::new();
            let solid = rod(&mut topo, top, from, to);
            let report = validate_solid(&topo, solid).unwrap();
            assert!(report.is_valid(), "{case}: {:?}", report.issues);
            for deflection in [0.5, 0.1, 0.01] {
                let mesh = tessellate_solid(&topo, solid, deflection).unwrap();
                assert!(is_watertight(&mesh), "{case}, deflection {deflection}");
                let volume = mesh_volume(&mesh);
                // Inscribed: short of the rod by no more than a layer the
                // deflection thick over its wall.
                let layer = std::f64::consts::TAU * FOOT * HEIGHT * deflection;
                assert!(
                    volume < expected + 1e-9 && volume > expected - layer,
                    "{case}, deflection {deflection}: mesh holds {volume} of {expected}"
                );
            }
            let volume = solid_volume(&topo, solid, 0.01).unwrap();
            assert!(
                (volume - expected).abs() < 1e-9 * expected,
                "{case}: volume {volume}, expected {expected}"
            );
        }
    }
}

/// A cone cut off just short of its tip, with a bore in its wall. Sewn, the
/// vertex on the small head's rim gets a tolerance that reaches the apex: the
/// head is still a head, and not the tip.
#[test]
fn a_sewn_cone_with_a_small_head_and_a_bore_meshes_whole() {
    let quarter = std::f64::consts::FRAC_PI_2;
    let poses = [
        ("as built", Mat4::identity()),
        (
            "turned",
            Mat4::translation(-31.0, 12.0, 45.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    // Square to the axis the head's rim is a circle, aslant an ellipse.
    for slant in [0.0, 0.4] {
        for (name, pose) in &poses {
            let case = format!("{name}, head aslant by {slant}");
            let mut topo = Topology::new();
            let mut part = make_cone(&mut topo, 3.0, 0.002, 8.994).unwrap();
            let bore = make_cylinder(&mut topo, 0.5, 4.5).unwrap();
            let radial = Mat4::rotation_z(2.0) * Mat4::translation(0.5, 0.0, 3.0);
            transform_solid(&mut topo, bore, &(radial * Mat4::rotation_y(quarter))).unwrap();
            part = boolean(&mut topo, BooleanOp::Cut, part, bore).unwrap();
            if slant > 0.0 {
                let above = make_box(&mut topo, 2.0, 2.0, 2.0).unwrap();
                let tilted = Mat4::translation(0.0, 0.0, 8.99) * Mat4::rotation_x(slant);
                let place = tilted * Mat4::translation(-1.0, -1.0, 0.0);
                transform_solid(&mut topo, above, &place).unwrap();
                part = boolean(&mut topo, BooleanOp::Cut, part, above).unwrap();
            }
            let expected = solid_volume(&topo, part, 1e-3).unwrap();
            let faces = solid_faces(&topo, part).unwrap();
            let sewn = sew_faces(&mut topo, &faces, 0.01).unwrap();
            transform_solid(&mut topo, sewn, pose).unwrap();
            let report = validate_solid(&topo, sewn).unwrap();
            assert!(report.is_valid(), "{case}: {:?}", report.issues);
            for deflection in [0.3, 0.1, 0.02] {
                let mesh = tessellate_solid(&topo, sewn, deflection).unwrap();
                assert!(is_watertight(&mesh), "{case}, deflection {deflection}");
                let volume = mesh_volume(&mesh);
                assert!(
                    (volume - expected).abs() < 0.04 * expected,
                    "{case}, deflection {deflection}: mesh holds {volume} of {expected}"
                );
            }
        }
    }
}
