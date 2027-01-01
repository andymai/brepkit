//! Both long sides of a tapering plate rounded at once, wider than half its
//! thin end and too wide for its nose.
//!
//! The rounds run off the top at both ends of the plate and meet there in a
//! ridge. What they take off is known: at each place, the height the nearer
//! side's round takes at its distance from that side.
//!
//! Where the rounds leave nothing of the face between them, they are refused.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const DEEP: f64 = 30.0;

/// Half a plate's width along it, from its nose to its thin end.
type Halves = &'static [(f64, f64)];

/// A nose of a right angle.
const BLUNT: Halves = &[
    (0.0, 0.0),
    (3.0, 3.0),
    (8.0, 5.2),
    (20.0, 7.3),
    (40.0, 7.9),
    (60.0, 6.6),
    (80.0, 4.1),
    (100.0, 1.275),
];

/// A nose that starts narrower, the sides bulging after it.
const SHARP: Halves = &[
    (0.0, 0.0),
    (2.0, 1.045),
    (5.0, 2.415),
    (10.0, 3.78),
    (20.0, 5.94),
    (50.0, 7.6),
    (80.0, 4.3),
    (90.0, 2.8),
    (95.0, 2.0),
    (100.0, 1.3),
];

fn side(halves: Halves, sign: f64) -> NurbsCurve {
    let points: Vec<Point3> = halves
        .iter()
        .map(|&(x, y)| Point3::new(x, sign * y, 0.0))
        .collect();
    interpolate(&points, 3).unwrap()
}

fn plate(topo: &mut Topology, halves: Halves) -> SolidId {
    let &(long, thin) = halves.last().unwrap();
    let corners = [(0.0, 0.0), (long, -thin), (long, thin)]
        .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)));
    let edges = [
        (0, 1, EdgeCurve::NurbsCurve(side(halves, -1.0)), true),
        (1, 2, EdgeCurve::Line, true),
        (0, 2, EdgeCurve::NurbsCurve(side(halves, 1.0)), false),
    ]
    .map(|(a, b, curve, forward)| {
        let edge = topo.add_edge(Edge::new(corners[a], corners[b], curve));
        OrientedEdge::new(edge, forward)
    });
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), DEEP).unwrap()
}

/// Where the two long sides of the top come among the plate's edges.
fn sides(topo: &Topology, solid: SolidId) -> Vec<usize> {
    let high = |v| (topo.vertex(v).unwrap().point().z() - DEEP).abs() < 1e-9;
    let edges = solid_edges(topo, solid).unwrap();
    (0..edges.len())
        .filter(|&k| {
            let edge = topo.edge(edges[k]).unwrap();
            high(edge.start())
                && high(edge.end())
                && matches!(edge.curve(), EdgeCurve::NurbsCurve(_))
        })
        .collect()
}

/// What the two rounds take off: twice the lower half's, closer places taken
/// near the side, where the round is steep.
fn taken(halves: Halves, radius: f64) -> f64 {
    const ALONG: u32 = 3_000;
    const ACROSS: u32 = 300;
    let lower = side(halves, -1.0);
    let (t0, t1) = lower.domain();
    // The side at `t`, and which way it runs; straight on past its ends.
    let at = |t: f64| {
        let u = t.clamp(t0, t1);
        let way = lower.derivatives(u, 1)[1];
        (lower.evaluate(u) + way * (t - u), way)
    };
    let dt = (t1 - t0) / f64::from(ALONG);
    let mut sum = 0.0;
    for i in 0..ALONG {
        let t = (f64::from(i) + 0.5) * dt + t0;
        let (on, way) = at(t);
        let half = -on.y();
        let mut foot = t;
        for j in 0..ACROSS {
            let q = (f64::from(j) + 0.5) / f64::from(ACROSS);
            let p = on + Vec3::new(0.0, half * q * q, 0.0);
            for _ in 0..30 {
                let (near, way) = at(foot);
                foot += (p - near).dot(way) / way.dot(way);
            }
            let d = (p - at(foot).0).length();
            if d < radius {
                let height = radius - (radius * radius - (radius - d).powi(2)).sqrt();
                sum += height * way.x() * dt * 2.0 * half * q / f64::from(ACROSS);
            }
        }
    }
    2.0 * sum
}

/// Rounds both sides, `radii` each, and checks what that takes off.
fn check(halves: Halves, radii: &[f64], pose: impl Fn(&mut Topology, SolidId) -> SolidId) {
    for &radius in radii {
        let topo = &mut Topology::new();
        let solid = plate(topo, halves);
        let places = sides(topo, solid);
        assert_eq!(places.len(), 2);
        let solid = pose(topo, solid);
        let edges = solid_edges(topo, solid).unwrap();
        let picked: Vec<EdgeId> = places.iter().map(|&k| edges[k]).collect();
        let whole = solid_volume(topo, solid, 1e-4).unwrap();
        let result = fillet_v2(topo, solid, &picked, radius).unwrap();
        assert!(result.failed.is_empty(), "r {radius}: {:?}", result.failed);
        let report = validate_solid(topo, result.solid).unwrap();
        assert!(report.is_valid(), "r {radius}: {:?}", report.issues);
        let mesh = tessellate_solid(topo, result.solid, 0.01).unwrap();
        assert!(is_watertight(&mesh), "r {radius}");
        // The plate's five and the two rounds.
        let faces = solid_faces(topo, result.solid).unwrap().len();
        assert_eq!(faces, 7, "r {radius}");
        let took = whole - solid_volume(topo, result.solid, 1e-4).unwrap();
        let want = taken(halves, radius);
        assert!(
            (took - want).abs() < 0.01,
            "r {radius}: took {took}, not {want}"
        );
    }
}

#[test]
fn as_built() {
    check(BLUNT, &[1.0, 1.5, 2.0, 3.0], |_, solid| solid);
}

#[test]
fn from_a_sharp_nose() {
    check(SHARP, &[1.5, 2.0, 3.0, 3.5], |_, solid| solid);
}

#[test]
fn turned() {
    check(BLUNT, &[2.0, 3.0], |topo, solid| {
        let turn =
            Mat4::translation(3.0, -7.0, 2.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(-1.1);
        transform_solid(topo, solid, &turn).unwrap();
        solid
    });
}

#[test]
fn mirrored() {
    check(BLUNT, &[2.0, 3.0], |topo, solid| {
        let (at, normal) = (Point3::new(0.3, -0.2, 0.1), Vec3::new(1.0, 0.4, -0.3));
        mirror(topo, solid, at, normal).unwrap()
    });
}

/// A rib `7` high on a base, its side from the origin bowed by `bow` at
/// `(20, bow)`, over the corners `ends`: and a second one as high beside it.
fn rib(topo: &mut Topology, bow: f64, ends: [(f64, f64); 3], second: bool) -> SolidId {
    let block = |topo: &mut Topology, size: [f64; 3], at: [f64; 3]| {
        let solid = make_box(topo, size[0], size[1], size[2]).unwrap();
        transform_solid(topo, solid, &Mat4::translation(at[0], at[1], at[2])).unwrap();
        solid
    };
    let at = |(x, y): (f64, f64)| Point3::new(x, y, 3.0);
    let points = [(0.0, 0.0), ends[0], ends[1], ends[2]].map(at);
    let corners = points.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let edges = (0..4)
        .map(|k| {
            let curve = if k == 0 {
                let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
                let poles = vec![points[0], at((20.0, bow)), points[1]];
                EdgeCurve::NurbsCurve(NurbsCurve::new(2, knots, poles, vec![1.0; 3]).unwrap())
            } else {
                EdgeCurve::Line
            };
            let edge = topo.add_edge(Edge::new(corners[k], corners[(k + 1) % 4], curve));
            OrientedEdge::new(edge, true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    let rib = extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), 7.0).unwrap();
    let base = block(topo, [50.0, 40.0, 4.0], [-5.0, -12.0, 0.0]);
    let mut whole = boolean(topo, BooleanOp::Fuse, base, rib).unwrap();
    if second {
        let other = block(topo, [40.0, 5.0, 7.0], [0.0, 20.0, 3.0]);
        whole = boolean(topo, BooleanOp::Fuse, whole, other).unwrap();
    }
    whole
}

/// The rounds leave nothing of the rib's top. The top of a second rib, on the
/// same plane, does not stand for it.
#[test]
fn a_second_rib_as_high_changes_nothing() {
    for second in [false, true] {
        let topo = &mut Topology::new();
        let ends = [(40.0, -2.925), (40.0, 2.925), (0.0, 3.3)];
        let solid = rib(topo, -2.3625, ends, second);
        // The two long edges of the rib's top.
        let picked: Vec<EdgeId> = solid_edges(topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                let edge = topo.edge(e).unwrap();
                let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
                let top = |p: Point3| (p.z() - 10.0).abs() < 1e-9 && p.y() < 10.0;
                top(a) && top(b) && (a.x() - b.x()).abs() > 1.0
            })
            .collect();
        assert_eq!(picked.len(), 2);
        let result = fillet_v2(topo, solid, &picked, 3.0);
        assert!(
            !result.is_ok_and(|result| result.failed.is_empty()),
            "second rib {second}: both edges rounded"
        );
    }
}
