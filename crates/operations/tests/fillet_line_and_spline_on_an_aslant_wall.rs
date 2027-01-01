//! Two top edges of a plate rounded together, a straight one and a B-spline
//! one whose wall is a patch that runs aslant: down it, the patch also runs
//! along the edge, and the plate's flat front cuts it across from the corner.
//!
//! The rounds end on each other's walls. Where the patch runs aslant the
//! B-spline edge's round does not stand square to the front at its end: its
//! contact on the top may lie past the front where the one on the wall lies
//! on it, and the crease between the rounds may run back past that end.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::loft::loft;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_box;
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

/// How far the B-spline side runs in `y`, and the plate's height.
const LENGTH: f64 = 29.3;
const HEIGHT: f64 = 5.0;

/// A plate, its top at `z = 0`: the B-spline side is `x = tilt y + bend y^2`
/// at the top, and `aslant` along `-y` for each unit down.
#[derive(Clone, Copy, Debug)]
struct Side {
    tilt: f64,
    bend: f64,
    aslant: f64,
}

/// The outline at depth `d`, before the front is cut.
fn outline(topo: &mut Topology, side: Side, d: f64) -> FaceId {
    let at = |x: f64, y: f64| Point3::new(x, y - side.aslant * d, -d);
    let far = side.bend.mul_add(LENGTH * LENGTH, side.tilt * LENGTH);
    let points = [
        at(0.0, 0.0),
        at(30.0, 0.0),
        at(30.0, LENGTH),
        at(far, LENGTH),
    ];
    let v = points.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let middle = at(0.5 * side.tilt * LENGTH, 0.5 * LENGTH);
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

/// The plate, cut flat at `y = 0`.
fn plate(topo: &mut Topology, side: Side) -> SolidId {
    let faces = [outline(topo, side, HEIGHT), outline(topo, side, 0.0)];
    let whole = loft(topo, &faces).unwrap();
    let front = make_box(topo, 100.0, 50.0, 50.0).unwrap();
    transform_solid(topo, front, &Mat4::translation(-50.0, -50.0, -25.0)).unwrap();
    boolean(topo, BooleanOp::Cut, whole, front).unwrap()
}

/// The top's straight front edge and its B-spline one, which meet at the
/// origin.
fn picks(topo: &Topology, solid: SolidId) -> [EdgeId; 2] {
    let near = |a: f64| a.abs() < 1e-6;
    let ends = |e: EdgeId| {
        let e = topo.edge(e).unwrap();
        [e.start(), e.end()].map(|v| topo.vertex(v).unwrap().point())
    };
    let corner: Vec<EdgeId> = solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let ends = ends(e);
            ends.iter().all(|p| near(p.z())) && ends.iter().any(|p| near(p.x()) && near(p.y()))
        })
        .collect();
    let front = |e: EdgeId| ends(e).iter().all(|p| near(p.y()));
    [
        *corner.iter().find(|&&e| front(e)).unwrap(),
        *corner.iter().find(|&&e| !front(e)).unwrap(),
    ]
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

/// The volume rounding `set` takes off, checked to leave a valid solid of
/// `faces` faces.
fn taken(topo: &Topology, solid: SolidId, set: &[EdgeId], r: f64, faces: usize, at: &str) -> f64 {
    let whole = solid_volume(topo, solid, 1e-3).unwrap();
    let mut topo = topo.clone();
    let made = fillet_v2(&mut topo, solid, set, r)
        .unwrap_or_else(|e| panic!("{at}, {} edges: {e}", set.len()));
    assert!(made.failed.is_empty(), "{at}: {:?}", made.failed);
    assert!(
        validate_solid(&topo, made.solid).unwrap().is_valid(),
        "{at}"
    );
    assert_eq!(
        solid_faces(&topo, made.solid).unwrap().len(),
        faces,
        "{at}, {} edges",
        set.len()
    );
    whole - solid_volume(&topo, made.solid, 1e-3).unwrap()
}

fn check(pose: &str) {
    let side = |tilt, bend, aslant| Side { tilt, bend, aslant };
    for side in [
        side(0.0, 0.0031, 0.695),
        side(0.0456, -0.0031, 0.695),
        side(-0.0456, 0.0031, 0.695),
        side(-0.00026, -0.0137, 0.18),
        side(-0.001, -0.008, 0.72),
    ] {
        let mut topo = Topology::new();
        let mut solid = plate(&mut topo, side);
        if pose == "mirrored" {
            let (from, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
            solid = mirror(&mut topo, solid, from, normal).unwrap();
        }
        let [line, spline] = picks(&topo, solid);
        if pose == "turned" {
            let turn =
                Mat4::translation(30.0, -20.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
            transform_solid(&mut topo, solid, &turn).unwrap();
        }
        let sine = 1.0 / side.tilt.hypot(1.0);
        for r in [0.05, 0.13, 0.4, 1.0] {
            let at = format!("{pose}, {side:?}, r {r}");
            let off = |set: &[EdgeId], faces| taken(&topo, solid, set, r, faces, &at);
            let both = off(&[line], 7) + off(&[spline], 7) - off(&[line, spline], 8);
            // At the front the B-spline wall goes in by this for each unit
            // down, square to its edge, and by its bend turns out of the
            // plane the integral takes it for. The last term is what the
            // measure of the whole plate leaves.
            let want = shared([0.0, -side.aslant * side.tilt * sine], sine, r);
            let turned = 2.0 * side.bend.abs() * side.aslant * side.aslant * r;
            assert!(
                (both - want).abs() < (0.01 + turned) * want + 1e-5,
                "{at}: the rounds share {both}, not {want}"
            );
        }
    }
}

#[test]
fn aslant_wall_as_built() {
    check("as built");
}

#[test]
fn aslant_wall_turned() {
    check("turned");
}

#[test]
fn aslant_wall_mirrored() {
    check("mirrored");
}
