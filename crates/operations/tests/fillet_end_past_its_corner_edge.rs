//! A round along a B-spline side whose end face changes a little way down.
//!
//! The end face leans one way over the top 1 and another below it, so the
//! edge at the round's end is shorter than the round is high: the round's
//! contact runs past that edge's far end and ends on the next face, and the
//! edge between the two end faces is cut back to the round, or run on to it.
//! The round left its end open there and was refused.
//!
//! The volume taken off is integrated over slices along the height.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// The prism's height.
const H: f64 = 12.0;

/// Its B-spline side in plan, a quadratic Bezier; the part lies above it.
const SIDE: [(f64, f64); 3] = [(-5.0, -3.0), (8.0, 0.0), (20.0, 0.0)];

/// Extrudes the outline of `edges` in the plane through its first point.
fn prism(topo: &mut Topology, corners: &[Point3], spline: bool, along: Vec3) -> SolidId {
    let vertices: Vec<_> = corners
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let mut edges = Vec::new();
    for k in 0..vertices.len() {
        let curve = if spline && k == 0 {
            let at = |(x, y)| Point3::new(x, y, 0.0);
            EdgeCurve::NurbsCurve(
                NurbsCurve::new(
                    2,
                    vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                    SIDE.map(at).to_vec(),
                    vec![1.0; 3],
                )
                .unwrap(),
            )
        } else {
            EdgeCurve::Line
        };
        let edge = Edge::new(vertices[k], vertices[(k + 1) % vertices.len()], curve);
        edges.push(OrientedEdge::new(topo.add_edge(edge), true));
    }
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let normal = along.normalize().unwrap();
    let origin = Point3::new(0.0, 0.0, 0.0);
    let surface = FaceSurface::Plane {
        normal,
        d: normal.dot(corners[0] - origin),
    };
    let face = topo.add_face(Face::new(wire, vec![], surface));
    extrude(topo, face, normal, along.length()).unwrap()
}

/// The prism with the B-spline side, `x` from -5 to 20.
fn plate(topo: &mut Topology) -> SolidId {
    let corners = [SIDE[0], SIDE[2], (20.0, 15.0), (-5.0, 15.0)];
    let corners = corners.map(|(x, y)| Point3::new(x, y, 0.0));
    prism(topo, &corners, true, Vec3::new(0.0, 0.0, H))
}

/// The top edge along the B-spline side.
fn top_edge(topo: &Topology, solid: SolidId) -> EdgeId {
    let on_top = |v| (topo.vertex(v).unwrap().point().z() - H).abs() < 1e-6;
    let mut found = solid_edges(topo, solid).unwrap().into_iter().filter(|&id| {
        let edge = topo.edge(id).unwrap();
        matches!(edge.curve(), EdgeCurve::NurbsCurve(_))
            && on_top(edge.start())
            && on_top(edge.end())
    });
    let edge = found.next().expect("the top edge");
    assert!(found.next().is_none());
    edge
}

/// What the round of `r` takes off: at depth `t` under the top, the strip
/// between the side and the side moved in by the round's depth there, over
/// the stretches of `x` that `open` gives.
fn taken_off(r: f64, open: impl Fn(f64) -> Vec<(f64, f64)>) -> f64 {
    const SLICES: u32 = 800;
    const STEPS: u32 = 2000;
    let at = |s: f64, d: f64| {
        let [p, k, q] = SIDE;
        let w = 1.0 - s;
        let x = w * w * p.0 + 2.0 * w * s * k.0 + s * s * q.0;
        let y = w * w * p.1 + 2.0 * w * s * k.1 + s * s * q.1;
        let dx = 2.0 * w * (k.0 - p.0) + 2.0 * s * (q.0 - k.0);
        let dy = 2.0 * w * (k.1 - p.1) + 2.0 * s * (q.1 - k.1);
        let long = dx.hypot(dy);
        (x - dy / long * d, y + dx / long * d)
    };
    // The area under the side moved in by `d`, over a stretch of `x`.
    let under = |d: f64, (from, to): (f64, f64)| {
        let mut area = 0.0;
        let mut last = at(0.0, d);
        for k in 1..=STEPS {
            let next = at(f64::from(k) / f64::from(STEPS), d);
            let (x0, x1) = (last.0.max(from), next.0.min(to));
            if x1 > x0 {
                let height = |x: f64| last.1 + (next.1 - last.1) * (x - last.0) / (next.0 - last.0);
                area += (x1 - x0) * 0.5 * (height(x0) + height(x1));
            }
            last = next;
        }
        area
    };
    let mut volume = 0.0;
    for k in 0..SLICES {
        // Slices crowd towards the top, where the round lies flat.
        let edge = |k: u32| r * (f64::from(k) / f64::from(SLICES)).powi(2);
        let t = 0.5 * (edge(k) + edge(k + 1));
        let d = r - (r * r - (r - t) * (r - t)).sqrt();
        for stretch in open(t) {
            volume += (under(d, stretch) - under(0.0, stretch)) * (edge(k + 1) - edge(k));
        }
    }
    volume
}

/// Rounds the top edge as built, turned and mirrored, and checks each result
/// and the volume taken off.
fn check(build: impl Fn(&mut Topology) -> SolidId, r: f64, faces: usize, expected: f64) {
    for pose in ["as built", "turned", "mirrored"] {
        let mut topo = Topology::new();
        let mut solid = build(&mut topo);
        let edge = top_edge(&topo, solid);
        let index = solid_edges(&topo, solid)
            .unwrap()
            .iter()
            .position(|&e| e == edge)
            .unwrap();
        if pose == "turned" {
            let turn = Mat4::rotation_x(0.7) * Mat4::rotation_z(1.1);
            transform_solid(&mut topo, solid, &turn).unwrap();
        } else if pose == "mirrored" {
            let (at, normal) = (Point3::new(1.0, 2.0, 3.0), Vec3::new(1.0, 0.0, 0.0));
            solid = mirror(&mut topo, solid, at, normal).unwrap();
        }
        let edge = solid_edges(&topo, solid).unwrap()[index];
        let before = solid_volume(&topo, solid, 0.01).unwrap();
        let result = fillet_v2(&mut topo, solid, &[edge], r).unwrap();
        assert!(result.failed.is_empty(), "{pose}: {:?}", result.failed);
        let report = validate_solid(&topo, result.solid).unwrap();
        assert!(report.is_valid(), "{pose}: {:?}", report.issues);
        assert!(is_watertight(
            &tessellate_solid(&topo, result.solid, 0.05).unwrap()
        ));
        let taken = before - solid_volume(&topo, result.solid, 0.01).unwrap();
        assert!(
            (taken - expected).abs() < 1e-3 * expected,
            "{pose}: took off {taken}, expected {expected}"
        );
        assert_eq!(
            solid_faces(&topo, result.solid).unwrap().len(),
            faces,
            "{pose}"
        );
    }
}

/// The plate with its end cut to `x = lean.0 t` over the top 1 (at depth `t`
/// under the top) and leaning by `lean.1` below that.
fn broken_end(topo: &mut Topology, lean: (f64, f64)) -> SolidId {
    let plate = plate(topo);
    let corners = [
        (-lean.0, H + 1.0),
        (lean.0, H - 1.0),
        (lean.0 + lean.1 * 12.0, -1.0),
        (30.0, -1.0),
        (30.0, H + 1.0),
    ]
    .map(|(x, z)| Point3::new(x, -10.0, z));
    let kept = prism(topo, &corners, false, Vec3::new(0.0, 40.0, 0.0));
    boolean(topo, BooleanOp::Intersect, plate, kept).unwrap()
}

fn end_at(lean: (f64, f64), t: f64) -> f64 {
    lean.0 * t.min(1.0) + lean.1 * (t - 1.0).max(0.0)
}

#[test]
fn an_end_face_turning_in_under_the_top() {
    let lean = (0.1, 0.5);
    let expected = taken_off(3.0, |t| vec![(end_at(lean, t), 20.0)]);
    check(|topo| broken_end(topo, lean), 3.0, 8, expected);
}

#[test]
fn an_end_face_turning_out_under_the_top() {
    let lean = (0.5, 0.1);
    let expected = taken_off(3.0, |t| vec![(end_at(lean, t), 20.0)]);
    check(|topo| broken_end(topo, lean), 3.0, 8, expected);
}
