//! Two edges of a plate rounded together, a straight one and a B-spline one,
//! where the edge between their walls is stored bowed off one of them by a
//! file's tolerance, its ends exact.
//!
//! The rounds end where the walls cross, off that edge, and the corner found
//! no end on it. Each edge alone was rounded all the same.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::loft::loft;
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

const LENGTH: f64 = 30.0;
const WIDTH: f64 = 20.0;
const HEIGHT: f64 = 5.0;
const TILT: f64 = 0.05;
const BEND: f64 = -0.003;

/// How far the B-spline wall goes in for each unit up.
const LEANS: [f64; 3] = [0.02, -0.02, 0.13];

/// Where the B-spline wall stands at `y` and height `z`.
fn wall(lean: f64, y: f64, z: f64) -> f64 {
    lean * z + TILT * y + BEND * y * y
}

/// The outline at height `z`: three straight sides and the B-spline one.
fn outline(topo: &mut Topology, lean: f64, z: f64) -> FaceId {
    let points = [
        Point3::new(wall(lean, 0.0, z), 0.0, z),
        Point3::new(LENGTH, 0.0, z),
        Point3::new(LENGTH, WIDTH, z),
        Point3::new(wall(lean, WIDTH, z), WIDTH, z),
    ];
    let v = points.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let middle = Point3::new(lean * z + 0.5 * TILT * WIDTH, 0.5 * WIDTH, z);
    let curve = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![points[3], middle, points[0]],
        vec![1.0; 3],
    )
    .unwrap();
    let edges = [
        Edge::new(v[0], v[1], EdgeCurve::Line),
        Edge::new(v[1], v[2], EdgeCurve::Line),
        Edge::new(v[2], v[3], EdgeCurve::Line),
        Edge::new(v[3], v[0], EdgeCurve::NurbsCurve(curve)),
    ]
    .map(|e| OrientedEdge::new(topo.add_edge(e), true));
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    make_planar_face_from_wire(topo, wire).unwrap()
}

/// Of the edges that meet at the origin: the straight one along `x`, the
/// B-spline one at `z = 0`, and the one up between their walls.
fn at_corner(topo: &Topology, solid: SolidId) -> [EdgeId; 3] {
    let ends = |e: EdgeId| {
        let e = topo.edge(e).unwrap();
        [e.start(), e.end()].map(|v| topo.vertex(v).unwrap().point())
    };
    let from_origin = |p: &Point3| Vec3::new(p.x(), p.y(), p.z()).length() < 1e-9;
    let mut found = [None; 3];
    for e in solid_edges(topo, solid).unwrap() {
        let ends = ends(e);
        if !ends.iter().any(from_origin) {
            continue;
        }
        let far = *ends.iter().find(|p| !from_origin(p)).unwrap();
        let which = if far.z() > 1.0 {
            2
        } else if far.y() > 1.0 {
            1
        } else {
            0
        };
        found[which] = Some(e);
    }
    found.map(Option::unwrap)
}

/// `edge`, a straight one, bowed by `by` in `waves` half waves.
fn bow(topo: &mut Topology, edge: EdgeId, by: Vec3, waves: f64) {
    let data = topo.edge(edge).unwrap();
    let [a, b] = [data.start(), data.end()].map(|v| topo.vertex(v).unwrap().point());
    let points: Vec<Point3> = (0..=40)
        .map(|k| {
            let t = f64::from(k) / 40.0;
            a + (b - a) * t + by * (waves * std::f64::consts::PI * t).sin()
        })
        .collect();
    let curve = EdgeCurve::NurbsCurve(interpolate(&points, 3).unwrap());
    topo.edge_mut(edge).unwrap().set_curve(curve);
}

/// The volume two rounds of radius `r` both take at a corner whose top edges
/// cross at an angle of this sine: at each depth, the parallelogram where the
/// strips they take along their walls cross. A wall's slope is how far it
/// runs out for each unit down, square to its top edge.
fn shared(slopes: [f64; 2], sine: f64, r: f64) -> f64 {
    let deep = slopes
        .map(|m| r * (1.0 - m / m.hypot(1.0)))
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    let count = 20_000;
    let step = deep / f64::from(count);
    (0..count)
        .map(|k| {
            let z = (f64::from(k) + 0.5) * step;
            let ball = (r * r - (r - z) * (r - z)).sqrt();
            let strips = slopes.map(|m| r * (m.hypot(1.0) - m) - ball + m * z);
            strips[0] * strips[1] / sine * step
        })
        .sum()
}

/// The plate leaning by `lean`, the edge up between its walls bowed (see
/// [`bow`]), in a pose; with its straight and its B-spline edge.
fn plate(topo: &mut Topology, pose: &str, lean: f64, bowed: (Vec3, f64)) -> (SolidId, [EdgeId; 2]) {
    let faces = [0.0, HEIGHT].map(|z| outline(topo, lean, z));
    let mut solid = loft(topo, &faces).unwrap();
    let [.., up] = at_corner(topo, solid);
    bow(topo, up, bowed.0, bowed.1);
    if pose == "mirrored" {
        let (from, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        solid = mirror(topo, solid, from, normal).unwrap();
    }
    let [line, spline, _] = at_corner(topo, solid);
    if pose == "turned" {
        let turn =
            Mat4::translation(30.0, -20.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
        transform_solid(topo, solid, &turn).unwrap();
    }
    (solid, [line, spline])
}

/// The volume left by rounding `set`, checked to be a valid solid of `faces`
/// faces.
fn left(topo: &Topology, solid: SolidId, set: &[EdgeId], r: f64, faces: usize, at: &str) -> f64 {
    let mut topo = topo.clone();
    let made = fillet_v2(&mut topo, solid, set, r)
        .unwrap_or_else(|e| panic!("{at}, {} edges: {e}", set.len()));
    assert!(made.failed.is_empty(), "{at}: {:?}", made.failed);
    assert_eq!(made.succeeded.len(), set.len(), "{at}");
    let valid = validate_solid(&topo, made.solid).unwrap();
    assert!(valid.is_valid(), "{at}");
    let count = solid_faces(&topo, made.solid).unwrap().len();
    assert_eq!(count, faces, "{at}, {} edges", set.len());
    solid_volume(&topo, made.solid, 1e-3).unwrap()
}

fn check(pose: &str) {
    let d = 2.8e-6;
    for lean in LEANS {
        // The whole and each round alone are measured on the plate with its
        // edge exact: a measure of the bowed one follows the bow.
        let mut exact = Topology::new();
        let straight = (Vec3::new(0.0, 0.0, 0.0), 1.0);
        let (solid, [line, spline]) = plate(&mut exact, pose, lean, straight);
        let whole = solid_volume(&exact, solid, 1e-3).unwrap();
        let sine = 1.0 / TILT.hypot(1.0);
        for r in [0.2, 0.4, 1.0] {
            let at = format!("{pose}, lean {lean}, r {r}");
            let alone = [line, spline].map(|e| left(&exact, solid, &[e], r, 7, &at));
            // The wall goes in by `lean` for each unit from the rounded face.
            let both = shared([0.0, -lean * sine], sine, r);
            let want = alone[0] + alone[1] - whole + both;
            for bowed in [
                (Vec3::new(0.0, d, 0.0), 1.0),
                (Vec3::new(0.0, -d, 0.0), 3.0),
                (Vec3::new(d, 0.0, 0.0), 1.0),
                (Vec3::new(-d, 0.0, 0.0), 3.0),
            ] {
                let at = format!("{at}, bowed {bowed:?}");
                let mut topo = Topology::new();
                let (solid, set) = plate(&mut topo, pose, lean, bowed);
                for e in set {
                    left(&topo, solid, &[e], r, 7, &at);
                }
                let got = left(&topo, solid, &set, r, 8, &at);
                assert!(
                    (got - want).abs() < 0.01 * both + 5e-5,
                    "{at}: {got} is left, not {want}"
                );
            }
        }
    }
}

#[test]
fn as_built() {
    check("as built");
}

#[test]
fn turned() {
    check("turned");
}

#[test]
fn mirrored() {
    check("mirrored");
}
