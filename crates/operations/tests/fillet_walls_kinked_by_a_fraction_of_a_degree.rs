//! Rounds under a hollow B-spline top along two walls that turn by 0.3
//! degrees.
//!
//! Kept to the ball up to the hand-over at the kink, a round's outline
//! crossed itself and the fillet was refused. Where that does not hold, the
//! rounds are bridged to the hand-over in even steps.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;

use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{boundary_edge_count, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// The outline through `corners` at `z`, extruded `height` up; the edge from
/// the third corner is a cubic with its middle poles set in by `bow`.
fn prism(
    topo: &mut Topology,
    corners: &[(f64, f64)],
    z: f64,
    height: f64,
    bow: Option<[f64; 2]>,
) -> SolidId {
    let points: Vec<Point3> = corners.iter().map(|&(x, y)| Point3::new(x, y, z)).collect();
    let v: Vec<_> = points
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let n = points.len();
    let mut edges = Vec::new();
    for i in 0..n {
        let (a, b) = (points[i], points[(i + 1) % n]);
        let curve = match bow {
            Some([p, q]) if i == 2 => EdgeCurve::NurbsCurve(
                NurbsCurve::new(
                    3,
                    vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                    vec![
                        a,
                        a + (b - a) * 0.33 - Vec3::new(0.0, p, 0.0),
                        a + (b - a) * 0.67 - Vec3::new(0.0, q, 0.0),
                        b,
                    ],
                    vec![1.0; 4],
                )
                .unwrap(),
            ),
            _ => EdgeCurve::Line,
        };
        edges.push(OrientedEdge::new(
            topo.add_edge(Edge::new(v[i], v[(i + 1) % n], curve)),
            true,
        ));
    }
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let normal = Vec3::new(0.0, 0.0, 1.0);
    let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Plane { normal, d: z }));
    extrude(topo, face, normal, height).unwrap()
}

#[test]
fn rounds_hand_over_at_a_kink_of_a_fraction_of_a_degree() {
    const R: f64 = 1.779_867_871_617_82;
    let walls = [
        (0.0, 0.0),
        (5.352_615_980_291_599, 0.0),
        (12.061_440_038_682_3, -0.035_112_425_097_471_2),
    ];
    for pose in [
        Mat4::identity(),
        Mat4::translation(-31.0, 12.0, 45.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9),
        Mat4::scale(-1.0, 1.0, 1.0),
    ] {
        let mut topo = Topology::new();
        let [a, b, c] = walls;
        let block = prism(
            &mut topo,
            &[a, b, c, (c.0, c.1 + 25.0), (0.0, 25.0)],
            0.0,
            14.0,
            None,
        );
        let wide = c.0 + 20.0;
        let bowed = prism(
            &mut topo,
            &[(-10.0, -10.0), (wide, -10.0), (wide, 10.0), (-10.0, 10.0)],
            -200.0,
            400.0,
            Some([1.382_077_098_462_379_1, 0.817_895_361_852_984_1]),
        );
        transform_solid(
            &mut topo,
            bowed,
            &Mat4::rotation_x(std::f64::consts::FRAC_PI_2),
        )
        .unwrap();
        let solid = boolean(&mut topo, BooleanOp::Intersect, block, bowed).unwrap();
        let near = |p: Point3, (x, y): (f64, f64)| (p.x() - x).hypot(p.y() - y) < 1e-4;
        let edges: Vec<_> = [(a, b), (b, c)]
            .into_iter()
            .map(|(from, to)| {
                solid_edges(&topo, solid)
                    .unwrap()
                    .into_iter()
                    .find(|&e| {
                        let edge = topo.edge(e).unwrap();
                        let [p, q] =
                            [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
                        p.z() > 1.0
                            && ((near(p, from) && near(q, to)) || (near(p, to) && near(q, from)))
                    })
                    .unwrap()
            })
            .collect();
        transform_solid(&mut topo, solid, &pose).unwrap();
        let before = solid_volume(&topo, solid, 1e-3).unwrap();
        let result = fillet_v2(&mut topo, solid, &edges, R).expect("the fillet builds");
        assert!(result.failed.is_empty(), "{:?}", result.failed);
        let report = validate_solid(&topo, result.solid).unwrap();
        assert!(report.is_valid(), "{:?}", report.issues);
        let mesh = tessellate_solid(&topo, result.solid, 3e-3 * R).unwrap();
        assert_eq!(boundary_edge_count(&mesh), 0, "open mesh");
        let lost = before - solid_volume(&topo, result.solid, 1e-3).unwrap();
        assert!((lost - 8.2042).abs() < 1e-3 * 8.2042, "took off {lost}");
    }
}
