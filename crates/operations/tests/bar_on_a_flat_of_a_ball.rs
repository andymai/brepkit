//! A bar fused on a flat cut in a ball's side. The ball's one sphere face runs
//! from the flat's rim out to each of its poles and back, the two cuts it is
//! opened along. The boolean took one of them for a stray run out and back and
//! dropped it, and the face then read as the small cap the flat cut off.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::tessellate_solid;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const R: f64 = 10.0;
/// How far the flat stands from the ball's centre.
const FLAT: f64 = 9.0;

fn ball_with_a_flat(topo: &mut Topology) -> SolidId {
    let rim_r = (R * R - FLAT * FLAT).sqrt();
    let mut vertex = |x: f64, z: f64| topo.add_vertex(Vertex::new(Point3::new(x, 0.0, z), 1e-7));
    let (top, bottom) = (vertex(FLAT, rim_r), vertex(FLAT, -rim_r));
    let (north, south) = (vertex(0.0, R), vertex(0.0, -R));
    let (x, y) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
    let arc = |centre: f64, normal: Vec3, radius: f64| {
        EdgeCurve::Circle(Circle3D::new(Point3::new(centre, 0.0, 0.0), normal, radius).unwrap())
    };
    let down = topo.add_edge(Edge::new(top, bottom, arc(FLAT, -x, rim_r)));
    let up = topo.add_edge(Edge::new(bottom, top, arc(FLAT, -x, rim_r)));
    let to_north = topo.add_edge(Edge::new(top, north, arc(0.0, -y, R)));
    let to_south = topo.add_edge(Edge::new(bottom, south, arc(0.0, y, R)));
    let round = [
        (down, true),
        (to_south, true),
        (to_south, false),
        (up, true),
        (to_north, true),
        (to_north, false),
    ];
    let round = round.map(|(e, forward)| OrientedEdge::new(e, forward));
    let round = topo.add_wire(Wire::new(round.to_vec(), true).unwrap());
    let back = [up, down].map(|e| OrientedEdge::new(e, false));
    let back = topo.add_wire(Wire::new(back.to_vec(), true).unwrap());
    let sphere =
        brepkit_math::surfaces::SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), R).unwrap();
    let sphere = topo.add_face(Face::new(round, vec![], FaceSurface::Sphere(sphere)));
    let flat = topo.add_face(Face::new(
        back,
        vec![],
        FaceSurface::Plane { normal: x, d: FLAT },
    ));
    let shell = topo.add_shell(Shell::new(vec![sphere, flat]).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

fn mesh_volume(topo: &Topology, solid: SolidId) -> f64 {
    let mesh = tessellate_solid(topo, solid, 0.02).unwrap();
    let at = |i: u32| mesh.positions[i as usize] - Point3::new(0.0, 0.0, 0.0);
    mesh.indices
        .chunks_exact(3)
        .map(|t| at(t[0]).dot(at(t[1]).cross(at(t[2]))) / 6.0)
        .sum()
}

#[test]
fn a_ball_keeps_the_seam_to_each_of_its_poles() {
    let poses = [
        ("as built", Mat4::identity()),
        (
            "turned",
            Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::translation(3.0, -2.0, 5.0),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    let off = R - FLAT;
    let ball = 4.0 / 3.0 * PI * R.powi(3) - PI * off * off * (3.0 * R - off) / 3.0;
    for (pose, matrix) in &poses {
        let mut topo = Topology::new();
        let part = ball_with_a_flat(&mut topo);
        // 3 x 3, from 4 under the flat to 3 over it.
        let bar = make_box(&mut topo, 7.0, 3.0, 3.0).unwrap();
        transform_solid(&mut topo, bar, &Mat4::translation(5.0, -1.5, -1.5)).unwrap();
        for solid in [part, bar] {
            transform_solid(&mut topo, solid, matrix).unwrap();
        }
        let meshed = mesh_volume(&topo, part);
        assert!(
            (meshed - ball).abs() < 5e-3 * ball,
            "{pose}: the ball meshes to {meshed}"
        );
        let options = BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        };
        let fused = boolean_with_options(&mut topo, BooleanOp::Fuse, part, bar, options).unwrap();
        let report = validate_solid(&topo, fused).unwrap();
        assert!(report.is_valid(), "{pose}: {:?}", report.issues);
        let expected = ball + 27.0;
        let volume = solid_volume(&topo, fused, 0.02).unwrap();
        assert!(
            (volume - expected).abs() < 1e-4 * expected,
            "{pose}: volume {volume}, closed form {expected}"
        );
        let meshed = mesh_volume(&topo, fused);
        assert!(
            (meshed - expected).abs() < 5e-3 * expected,
            "{pose}: meshes to {meshed}, closed form {expected}"
        );
    }
}
