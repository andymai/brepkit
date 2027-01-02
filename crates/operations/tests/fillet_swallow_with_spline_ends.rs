//! A round wider than the narrow face beside it, whose end edges are straight
//! but stored as B-splines, as a sweep writes them.
//!
//! The part is a thin curved blade: in plan a sector of a ring `W` wide,
//! its outer wall at `OUTER`, turning `ANGLE`, extruded `H` up `z`. The top edge of one wall is rounded at
//! a radius wider than the blade's top: the ball rests on that wall and pivots
//! on the far wall's top edge, and the top face goes.
//!
//! The narrow face was read as one the round swallows only where its end edges
//! were stored as lines. Otherwise the round was built tangent to that face
//! carried on past the far wall, which takes off far more than the ball does.
//!
//! The round is the same in every section through the ring's axis, so the
//! volume it takes off is that section's piece turned through `ANGLE`.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const W: f64 = 0.5;
const OUTER: f64 = 30.0;
const ANGLE: f64 = 0.8;
const H: f64 = 8.0;

fn on_ring(radius: f64, angle: f64) -> Point3 {
    Point3::new(radius * angle.cos(), radius * angle.sin(), 0.0)
}

fn spline(points: [Point3; 3], middle_weight: f64) -> EdgeCurve {
    EdgeCurve::NurbsCurve(
        NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            points.to_vec(),
            vec![1.0, middle_weight, 1.0],
        )
        .unwrap(),
    )
}

/// The arc at `radius` from angle `from` to angle `to`.
fn arc(radius: f64, from: f64, to: f64) -> EdgeCurve {
    let weight = (0.5 * ANGLE).cos();
    spline(
        [
            on_ring(radius, from),
            on_ring(radius / weight, 0.5 * ANGLE),
            on_ring(radius, to),
        ],
        weight,
    )
}

fn straight(a: Point3, b: Point3) -> EdgeCurve {
    spline([a, a + (b - a) * 0.5, b], 1.0)
}

fn blade(topo: &mut Topology) -> SolidId {
    let inner = OUTER - W;
    let corners = [
        on_ring(OUTER, 0.0),
        on_ring(OUTER, ANGLE),
        on_ring(inner, ANGLE),
        on_ring(inner, 0.0),
    ];
    let v = corners.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let edges = [
        Edge::new(v[0], v[1], arc(OUTER, 0.0, ANGLE)),
        Edge::new(v[1], v[2], EdgeCurve::Line),
        Edge::new(v[2], v[3], arc(inner, ANGLE, 0.0)),
        Edge::new(v[3], v[0], EdgeCurve::Line),
    ]
    .map(|edge| OrientedEdge::new(topo.add_edge(edge), true));
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    let normal = Vec3::new(0.0, 0.0, 1.0);
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane { normal, d: 0.0 },
    ));
    let solid = extrude(topo, face, normal, H).unwrap();
    // Every straight edge is stored as a spline.
    for id in solid_edges(topo, solid).unwrap() {
        let edge = topo.edge(id).unwrap();
        if matches!(edge.curve(), EdgeCurve::Line) {
            let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
            topo.edge_mut(id).unwrap().set_curve(straight(a, b));
        }
    }
    solid
}

/// The top edge of the wall at `radius`.
fn wall_top(topo: &Topology, solid: SolidId, radius: f64) -> EdgeId {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&edge| {
            let edge = topo.edge(edge).unwrap();
            [edge.start(), edge.end()].iter().all(|&v| {
                let p = topo.vertex(v).unwrap().point();
                (p.z() - H).abs() < 1e-9 && (p.x().hypot(p.y()) - radius).abs() < 1e-9
            })
        })
        .expect("the wall's top edge")
}

/// What the ball takes off, rolling on the outer wall or on the inner one:
/// its section's piece between the top and the arc from the wall up to the
/// far wall's top corner, each strip of it turned round the ring's axis.
fn taken(r: f64, outer: bool) -> f64 {
    const PIECES: u32 = 2000;
    let arc = |y: f64| (r * r - (r - y) * (r - y)).max(0.0).sqrt();
    // `y = W s^2`, so the arc's steep start at the wall is read evenly.
    let strip = |s: f64| {
        let y = W * s * s;
        let radius = if outer { OUTER - y } else { OUTER - W + y };
        (arc(W) - arc(y)) * radius * 2.0 * W * s
    };
    let step = 1.0 / f64::from(PIECES);
    let sum: f64 = (0..PIECES)
        .map(|k| {
            let s = step * f64::from(k);
            step * (strip(s) + 4.0 * strip(s + 0.5 * step) + strip(s + step)) / 6.0
        })
        .sum();
    ANGLE * sum
}

#[test]
fn a_round_swallows_a_narrow_face_whose_ends_are_straight_splines() {
    for (pose, to) in [
        ("as built", Mat4::identity()),
        ("turned", Mat4::rotation_z(1.0) * Mat4::rotation_y(0.3)),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ] {
        for (r, outer) in [(0.8, true), (1.5, true), (1.5, false), (2.5, true)] {
            let case = format!("{pose}, r = {r}, outer wall: {outer}");
            let mut topo = Topology::new();
            let solid = blade(&mut topo);
            let edge = wall_top(&topo, solid, if outer { OUTER } else { OUTER - W });
            transform_solid(&mut topo, solid, &to).unwrap();
            let before = solid_volume(&topo, solid, 1e-3).unwrap();

            let result = fillet_v2(&mut topo, solid, &[edge], r).unwrap();
            assert!(result.failed.is_empty(), "{case}: {:?}", result.failed);
            let report = validate_solid(&topo, result.solid).unwrap();
            assert!(report.is_valid(), "{case}: {:?}", report.issues);
            let faces = solid_faces(&topo, result.solid).unwrap().len();
            assert_eq!(faces, 6, "{case}: the round takes the top's place");

            let lost = before - solid_volume(&topo, result.solid, 1e-3).unwrap();
            let want = taken(r, outer);
            assert!(
                (lost - want).abs() <= 1e-4 * want,
                "{case}: took off {lost}, the ball {want}"
            );
        }
    }
}
