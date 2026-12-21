//! Two rounds along a top outline that turns slightly where a plane wall
//! meets a B-spline wall.
//!
//! The part is a prism whose plan runs from `A` to `B` straight, then on
//! from `B` to `C` along a straight B-spline turned `KINK` to the left, then
//! round a rectangle back to `A`. It is extruded up `z` and its top cut off
//! by a plane tilted `TILT` about `y`, so the top edges climb. Both top
//! edges along the front are rounded at `R`.
//!
//! Each round ended on its own section, square to its climbing spine, so at
//! the kink the B-spline wall's contact ended past the wall's vertical edge,
//! off the wall's surface, and the trim refused it. Now, where the fillet is
//! not made whole otherwise, both rounds end on one section through that
//! edge: the ball on the top and on the edge, its centre along the walls'
//! mean normal.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// The turn between the two front walls, in radians (0.85 degrees).
const KINK: f64 = 0.0148;
/// The top's tilt about `y`, in radians.
const TILT: f64 = 0.035;
/// The round's radius.
const R: f64 = 8.0;
/// The length of each front wall.
const SIDE: f64 = 30.0;

/// The prism, its top cut off by the tilted plane.
fn part(topo: &mut Topology) -> SolidId {
    let a = Point3::new(0.0, 0.0, 0.0);
    let b = Point3::new(SIDE, 0.0, 0.0);
    let c = Point3::new(SIDE + SIDE * KINK.cos(), SIDE * KINK.sin(), 0.0);
    let d = Point3::new(c.x(), 30.0, 0.0);
    let e = Point3::new(0.0, 30.0, 0.0);
    let corners = [a, b, c, d, e].map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    // A straight quadratic B-spline from `p` to `q`.
    let spline = |p: Point3, q: Point3| {
        let mid = Point3::new(
            f64::midpoint(p.x(), q.x()),
            f64::midpoint(p.y(), q.y()),
            0.0,
        );
        EdgeCurve::NurbsCurve(
            NurbsCurve::new(
                2,
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                vec![p, mid, q],
                vec![1.0, 1.0, 1.0],
            )
            .unwrap(),
        )
    };
    let edges = [
        Edge::new(corners[0], corners[1], spline(a, b)),
        Edge::new(corners[1], corners[2], spline(b, c)),
        Edge::new(corners[2], corners[3], EdgeCurve::Line),
        Edge::new(corners[3], corners[4], EdgeCurve::Line),
        Edge::new(corners[4], corners[0], EdgeCurve::Line),
    ]
    .map(|edge| OrientedEdge::new(topo.add_edge(edge), true));
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    let normal = Vec3::new(0.0, 0.0, 1.0);
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane { normal, d: 0.0 },
    ));
    let prism = extrude(topo, face, normal, 40.0).unwrap();
    // A box over the part, its bottom the tilted plane `z = 25 - x tan`.
    let cutter = make_box(topo, 200.0, 200.0, 100.0).unwrap();
    transform_solid(topo, cutter, &Mat4::translation(-50.0, -50.0, 0.0)).unwrap();
    transform_solid(topo, cutter, &Mat4::rotation_y(TILT)).unwrap();
    transform_solid(topo, cutter, &Mat4::translation(0.0, 0.0, 25.0)).unwrap();
    boolean(topo, BooleanOp::Cut, prism, cutter).unwrap()
}

/// The top edges along the front: those on the top plane at `y` near 0.
fn front_top_edges(topo: &Topology, solid: SolidId) -> Vec<EdgeId> {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&edge_id| {
            let edge = topo.edge(edge_id).unwrap();
            [edge.start(), edge.end()].iter().all(|&v| {
                let p = topo.vertex(v).unwrap().point();
                p.z() > 20.0 && p.y() < 1.0
            })
        })
        .collect()
}

#[test]
fn rounds_meeting_where_the_walls_turn_slightly_hand_over() {
    let mut topo = Topology::new();
    let solid = part(&mut topo);
    let edges = front_top_edges(&topo, solid);
    assert_eq!(edges.len(), 2, "the two front top edges");
    let before = solid_volume(&topo, solid, 0.01).unwrap();
    let result = fillet_v2(&mut topo, solid, &edges, R).expect("the fillet builds");
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    assert!(is_watertight(
        &tessellate_solid(&topo, result.solid, 0.05).unwrap()
    ));
    // The round takes off its corner's `(1 - pi / 4) R^2` all along the
    // front, the top edges' length across the tilt.
    let removed = before - solid_volume(&topo, result.solid, 0.01).unwrap();
    let length = 2.0 * SIDE / TILT.cos();
    let expected = (1.0 - std::f64::consts::FRAC_PI_4) * R * R * length;
    assert!(
        (removed - expected).abs() < 0.02 * expected,
        "took off {removed}, about {expected} expected"
    );
}
