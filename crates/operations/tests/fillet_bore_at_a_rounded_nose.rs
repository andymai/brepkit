//! The rim of a long plate rounded over a bore close to its nose.
//!
//! The plate runs `LONG` and ends in a half circle of radius `NOSE`, its
//! whole outline one B-spline edge. Where the round meets the plate's top,
//! the outline is `NOSE - r` wide, narrower than the bore, so the bore's rim
//! crosses it four times within a hundredth of its length: the top keeps a
//! sliver at the nose, and the rest of the rim lies on the round.
//!
//! A point of the plate `d` from the outline has material up to the round,
//! `r - sqrt(r^2 - (r - d)^2)` under the top. What the bore takes off the
//! rounded plate is that height over the bore's disc.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{boundary_edge_count, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire};

const LONG: f64 = 800.0;
const NOSE: f64 = 32.0;
const HIGH: f64 = 60.0;
const BORE: f64 = 15.0;

/// The plate, its back a plane at x = 0 and a bore `at` along it where
/// given, and its long top edge.
fn plate(topo: &mut Topology, at: Option<f64>) -> (SolidId, EdgeId) {
    let mut points = Vec::new();
    for k in 0..8 {
        points.push(Point3::new(LONG * f64::from(k) / 8.0, -NOSE, 0.0));
    }
    for k in 0..=16 {
        let a = PI * (f64::from(k) / 16.0 - 0.5);
        points.push(Point3::new(
            NOSE.mul_add(a.cos(), LONG),
            NOSE * a.sin(),
            0.0,
        ));
    }
    for k in (0..8).rev() {
        points.push(Point3::new(LONG * f64::from(k) / 8.0, NOSE, 0.0));
    }
    let rim = interpolate(&points, 3).unwrap();
    let ends: Vec<VertexId> = [points[0], points[points.len() - 1]]
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let rim = topo.add_edge(Edge::new(ends[0], ends[1], EdgeCurve::NurbsCurve(rim)));
    let back = topo.add_edge(Edge::new(ends[1], ends[0], EdgeCurve::Line));
    let wire = topo.add_wire(
        Wire::new(
            vec![OrientedEdge::new(rim, true), OrientedEdge::new(back, true)],
            true,
        )
        .unwrap(),
    );
    let up = Vec3::new(0.0, 0.0, 1.0);
    let bore = at.map(|at| {
        let circle = Circle3D::new(Point3::new(at, 0.0, 0.0), up, BORE).unwrap();
        let v = topo.add_vertex(Vertex::new(circle.evaluate(0.0), 1e-7));
        let edge = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle)));
        topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, false)], true).unwrap())
    });
    let face = topo.add_face(Face::new(
        wire,
        bore.into_iter().collect(),
        FaceSurface::Plane { normal: up, d: 0.0 },
    ));
    let solid = extrude(topo, face, up, HIGH).unwrap();
    let top = solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let e = topo.edge(e).unwrap();
            let z = topo.vertex(e.start()).unwrap().point().z();
            matches!(e.curve(), EdgeCurve::NurbsCurve(_)) && (z - HIGH).abs() < 1e-9
        })
        .unwrap();
    (solid, top)
}

/// The material over the bore's disc in the rounded plate. `rim` runs along
/// the plate's outline at close steps.
fn bored(rim: &[Point3], at: f64, r: f64) -> f64 {
    const RINGS: u32 = 120;
    const TURNS: u32 = 240;
    let mut sum = 0.0;
    for i in 0..RINGS {
        let out = BORE * (f64::from(i) + 0.5) / f64::from(RINGS);
        for k in 0..TURNS {
            let a = 2.0 * PI * (f64::from(k) + 0.5) / f64::from(TURNS);
            let (x, y) = (out.mul_add(a.cos(), at), out * a.sin());
            let d = rim
                .windows(2)
                .map(|w| {
                    let (dx, dy) = (w[1].x() - w[0].x(), w[1].y() - w[0].y());
                    let t = ((x - w[0].x()) * dx + (y - w[0].y()) * dy) / dx.mul_add(dx, dy * dy);
                    let t = t.clamp(0.0, 1.0);
                    (t.mul_add(dx, w[0].x()) - x).hypot(t.mul_add(dy, w[0].y()) - y)
                })
                .fold(f64::INFINITY, f64::min);
            let under = if d < r {
                r - (r * r - (r - d) * (r - d)).sqrt()
            } else {
                0.0
            };
            sum += (HIGH - under) * out;
        }
    }
    sum * BORE / f64::from(RINGS) * 2.0 * PI / f64::from(TURNS)
}

fn check(at: f64, r: f64, place: &Mat4) {
    let case = format!("bore at {at}, r {r}");
    let mut topo = Topology::new();
    let (whole, rim) = plate(&mut topo, None);
    let outline = {
        let edge = topo.edge(rim).unwrap();
        let EdgeCurve::NurbsCurve(curve) = edge.curve() else {
            panic!("{case}: the rim is a B-spline");
        };
        let (a, b) = curve.domain();
        (0..=4000)
            .map(|k| curve.evaluate((b - a).mul_add(f64::from(k) / 4000.0, a)))
            .collect::<Vec<_>>()
    };
    let round = fillet_v2(&mut topo, whole, &[rim], r).unwrap();
    assert!(round.failed.is_empty(), "{case}: the plate alone");
    let want = solid_volume(&topo, round.solid, 1e-3).unwrap() - bored(&outline, at, r);

    let (part, rim) = plate(&mut topo, Some(at));
    transform_solid(&mut topo, part, place).unwrap();
    let result = fillet_v2(&mut topo, part, &[rim], r).unwrap();
    assert!(result.failed.is_empty(), "{case}");
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{case}: {:?}", report.issues);
    let mesh = tessellate_solid(&topo, result.solid, 0.05).unwrap();
    assert_eq!(boundary_edge_count(&mesh), 0, "{case}: the mesh");
    let got = solid_volume(&topo, result.solid, 1e-3).unwrap();
    // The round itself takes some thousands of cubic units off over the bore.
    assert!((got - want).abs() < 2.0, "{case}: {got}, not {want}");
}

#[test]
fn a_rim_rounded_over_a_bore_at_the_nose() {
    for (at, r) in [(LONG - 6.0, 20.0), (LONG - 4.0, 20.0), (LONG - 6.0, 19.0)] {
        check(at, r, &Mat4::identity());
    }
}

#[test]
fn a_rim_rounded_over_a_bore_at_the_nose_turned_and_mirrored() {
    let turned = Mat4::translation(3.0, -7.0, 11.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9);
    for place in [turned, turned * Mat4::scale(1.0, 1.0, -1.0)] {
        check(LONG - 6.0, 20.0, &place);
    }
}
