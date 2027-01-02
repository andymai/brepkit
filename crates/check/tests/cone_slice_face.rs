//! The face of a cone's slice, whose wire runs through the apex, where the
//! cone's angle is whatever rounding makes of it. Its area and its flux have
//! closed forms, and hold however the slice is turned and wherever its wire
//! starts.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_check::properties::{exact_face_area, exact_face_volume};
use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::surfaces::ConicalSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const RADIUS: f64 = 3.0;
const HEIGHT: f64 = 4.0;
/// Where the cone's own angle starts round the slice: the apex itself reads
/// as the angle 0 or half a turn, as its rounding falls.
const ZEROS: [f64; 4] = [0.0, PI, 1.0, -2.0];

/// The slice from the angle 0 to `turn` of a cone with its apex up, in the
/// frame `(x, y, z)` at `foot`, its wire started at the corner `start`. The
/// cone's own angle runs from the angle `zero` of the slice.
fn slice(
    topo: &mut Topology,
    frame: [Vec3; 3],
    foot: Point3,
    [turn, zero]: [f64; 2],
    start: usize,
) -> FaceId {
    let [x, y, z] = frame;
    let apex = foot + z * HEIGHT;
    let across = x * zero.cos() + y * zero.sin();
    // The cone opens down, so its own x and y turn the other way round it.
    let surface =
        ConicalSurface::with_ref_dir(apex, z * -1.0, (HEIGHT / RADIUS).atan(), across).unwrap();
    let rim = Circle3D::with_axes(foot, z, RADIUS, x, y).unwrap();
    let mut vertex = |p: Point3| topo.add_vertex(Vertex::new(p, 1e-7));
    let (tip, a, b) = (
        vertex(apex),
        vertex(rim.evaluate(0.0)),
        vertex(rim.evaluate(turn)),
    );
    let edges = [
        Edge::new(tip, a, EdgeCurve::Line),
        Edge::new(a, b, EdgeCurve::Circle(rim)),
        Edge::new(b, tip, EdgeCurve::Line),
    ];
    let mut wire: Vec<OrientedEdge> = edges
        .into_iter()
        .map(|e| OrientedEdge::new(topo.add_edge(e), true))
        .collect();
    wire.rotate_left(start);
    let wire = topo.add_wire(Wire::new(wire, true).unwrap());
    topo.add_face(Face::new(wire, vec![], FaceSurface::Cone(surface)))
}

#[test]
fn a_cone_slice_reads_the_same_however_it_is_turned() {
    let foot = Point3::new(5.0, -2.0, 1.0);
    let about = Point3::new(0.5, 0.25, -1.0);
    for turn in [0.3_f64, 1.5, 3.0, PI, 3.5, 5.0, 6.0] {
        let area = 0.5 * turn * RADIUS * RADIUS.hypot(HEIGHT);
        for pose in 0..24_u32 {
            let t = f64::from(pose);
            let at = Mat4::rotation_z(0.37 * t) * Mat4::rotation_x(0.61 * t);
            let axis = |v: Vec3| {
                at.mul_point(Point3::new(v.x(), v.y(), v.z())) - Point3::new(0.0, 0.0, 0.0)
            };
            let frame = [
                axis(Vec3::new(1.0, 0.0, 0.0)),
                axis(Vec3::new(0.0, 1.0, 0.0)),
                axis(Vec3::new(0.0, 0.0, 1.0)),
            ];
            // The face lies on planes through the apex, so its flux is a
            // third of the apex's offset along the sum of its normals.
            let (sin, cos) = turn.sin_cos();
            let normals = frame[0] * (0.5 * HEIGHT * RADIUS * sin)
                + frame[1] * (0.5 * HEIGHT * RADIUS * (1.0 - cos))
                + frame[2] * (0.5 * RADIUS * RADIUS * turn);
            let flux = (foot + frame[2] * HEIGHT - about).dot(normals) / 3.0;
            for (start, zero) in (0..3).flat_map(|k| ZEROS.map(|zero| (k, zero))) {
                let case = format!("turn {turn}, zero {zero}, pose {pose}, from corner {start}");
                let mut topo = Topology::new();
                let face = slice(&mut topo, frame, foot, [turn, zero], start);
                let found = exact_face_area(&topo, face).unwrap();
                let found = found.unwrap_or_else(|| panic!("{case}: no area"));
                assert!(
                    (found - area).abs() < 1e-9 * area,
                    "{case}: area {found}, expected {area}"
                );
                let found = exact_face_volume(&topo, face, about).unwrap();
                let found = found.unwrap_or_else(|| panic!("{case}: no flux"));
                assert!(
                    (found - flux).abs() < 1e-9 * area,
                    "{case}: flux {found}, expected {flux}"
                );
            }
        }
    }
}
