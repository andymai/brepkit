//! The whole top outline of a tapered D-shaped block, rounded at once.
//!
//! The front and the two sides are straight, the back is half a turn running
//! tangent out of the sides, and every wall leans in towards the top. The
//! back's centre shifts with height, so the edge between a side and the back
//! leans too, and the ball crosses it off the corner's section. All four
//! walls bend with height, B-splines, so every round is walked. The
//! contact of a round along a straight edge is itself straight, and three
//! points of it in line gave no frame on the top face: neither the front
//! corners' carry nor the smooth hand-over at the back was made, and the
//! fillet failed.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::{FRAC_PI_2, PI};

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::loft::loft_smooth;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const HEIGHT: f64 = 60.0;
/// The half width, the front's `y` and the back's centre against `z`, as the
/// coefficients of 1, `z` and `z^2`.
const WIDTH: [f64; 3] = [15.0, -0.17, 0.0008];
const FRONT: [f64; 3] = [0.0, 0.07, -0.0005];
const CENTRE: [f64; 3] = [23.0, 0.05, 0.0];

fn at([c0, c1, c2]: [f64; 3], z: f64) -> f64 {
    c2.mul_add(z, c1).mul_add(z, c0)
}

fn slope([_, c1, c2]: [f64; 3], z: f64) -> f64 {
    (2.0 * c2).mul_add(z, c1)
}

/// The block's outline at height `z`.
fn outline(topo: &mut Topology, z: f64) -> FaceId {
    let (w, f, c) = (at(WIDTH, z), at(FRONT, z), at(CENTRE, z));
    let corners = [(-w, f), (w, f), (w, c), (-w, c)]
        .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, z), 1e-7)));
    let up = Vec3::new(0.0, 0.0, 1.0);
    let back = Circle3D::new(Point3::new(0.0, c, z), up, w).unwrap();
    let edges = (0..4)
        .map(|k| {
            let curve = if k == 2 {
                EdgeCurve::Circle(back.clone())
            } else {
                EdgeCurve::Line
            };
            let edge = Edge::new(corners[k], corners[(k + 1) % 4], curve);
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    make_planar_face_from_wire(topo, wire).unwrap()
}

/// The block, its walls B-splines bent with height.
fn block(topo: &mut Topology) -> SolidId {
    let sections = [-HEIGHT, -0.5 * HEIGHT, 0.0].map(|z| outline(topo, z));
    loft_smooth(topo, &sections).unwrap()
}

/// The top outline's four edges.
fn rim(topo: &Topology, solid: SolidId) -> Vec<EdgeId> {
    let mut edges = solid_edges(topo, solid).unwrap();
    edges.retain(|&edge| {
        let edge = topo.edge(edge).unwrap();
        [edge.start(), edge.end()]
            .iter()
            .all(|&v| topo.vertex(v).unwrap().point().z().abs() < 1e-9)
    });
    assert_eq!(edges.len(), 4);
    edges
}

/// How far the block reaches at height `z` along a wall's outward direction,
/// and the change of that as the direction turns: `wall` gives both for the
/// wall alone, and then its slope against `z`. Above its contact the round's
/// ball, resting under the top, takes the wall's place.
fn reach(z: f64, r: f64, wall: impl Fn(f64) -> [f64; 3]) -> (f64, f64) {
    let mut contact = -r;
    for _ in 0..25 {
        let lean = wall(contact)[2];
        contact = (r * lean / lean.hypot(1.0)).mul_add(-1.0, -r);
    }
    if z <= contact {
        let [h, turn, _] = wall(z);
        return (h, turn);
    }
    let [h, turn, lean] = wall(contact);
    let ball = (r * r - (z + r) * (z + r)).max(0.0).sqrt();
    (h - r / lean.hypot(1.0) + ball, turn)
}

/// The block's area at height `z`, its top rounded by `r` (sharp at 0).
fn area(z: f64, r: f64) -> f64 {
    const STEPS: u32 = 600;
    let front = -reach(z, r, |z| [-at(FRONT, z), 0.0, -slope(FRONT, z)]).0;
    let mut points: Vec<(f64, f64)> = (0..=STEPS)
        .map(|k| {
            let (s, c) = (PI * f64::from(k) / f64::from(STEPS)).sin_cos();
            let (h, turn) = reach(z, r, |z| {
                [
                    at(CENTRE, z).mul_add(s, at(WIDTH, z)),
                    at(CENTRE, z) * c,
                    slope(CENTRE, z).mul_add(s, slope(WIDTH, z)),
                ]
            });
            (h * c - turn * s, h * s + turn * c)
        })
        .collect();
    let (right, left) = (points[0].0, points[points.len() - 1].0);
    points.extend([(left, front), (right, front)]);
    let next = points.iter().cycle().skip(1);
    0.5 * points
        .iter()
        .zip(next)
        .map(|(a, b)| a.0 * b.1 - a.1 * b.0)
        .sum::<f64>()
}

/// What the rounds take off: every wall leans in, so they reach at most `r`
/// below the top.
fn expected(r: f64) -> f64 {
    const STEPS: u32 = 300;
    let width = FRAC_PI_2 / f64::from(STEPS);
    (0..STEPS)
        .map(|k| {
            let (s, c) = ((f64::from(k) + 0.5) * width).sin_cos();
            let z = r * (s - 1.0);
            (area(z, 0.0) - area(z, r)) * r * c * width
        })
        .sum()
}

fn check(pose: &str) {
    let mut topo = Topology::new();
    let mut solid = block(&mut topo);
    let mut picks = rim(&topo, solid);
    let sharp = solid_volume(&topo, solid, 1e-3).unwrap();
    match pose {
        "turned" => {
            let turn = Mat4::translation(40.0, -25.0, 60.0)
                * Mat4::rotation_y(0.7)
                * Mat4::rotation_x(0.4)
                * Mat4::rotation_z(2.3);
            transform_solid(&mut topo, solid, &turn).unwrap();
        }
        "mirrored" => {
            let (from, normal) = (Point3::new(3.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
            solid = mirror(&mut topo, solid, from, normal).unwrap();
            picks = rim(&topo, solid);
        }
        _ => {}
    }
    for r in [4.0, 9.0] {
        let result = fillet_v2(&mut topo, solid, &picks, r).unwrap();
        assert!(
            result.failed.is_empty(),
            "{pose}, r {r}: {:?}",
            result.failed
        );
        let report = validate_solid(&topo, result.solid).unwrap();
        assert!(report.is_valid(), "{pose}, r {r}: {:?}", report.issues);
        // The input's six and a round along each edge.
        assert_eq!(
            solid_faces(&topo, result.solid).unwrap().len(),
            10,
            "{pose}, r {r}"
        );
        let taken = sharp - solid_volume(&topo, result.solid, 1e-3).unwrap();
        let exact = expected(r);
        assert!(
            (taken - exact).abs() < 2e-3 * exact,
            "{pose}, r {r}: took off {taken}, expected {exact}"
        );
    }
}

#[test]
fn a_tapered_d_block_rounded_all_round_its_top() {
    check("as built");
}

#[test]
fn a_tapered_d_block_turned() {
    check("turned");
}

#[test]
fn a_tapered_d_block_mirrored() {
    check("mirrored");
}
