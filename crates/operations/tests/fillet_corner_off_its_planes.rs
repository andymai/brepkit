//! A straight edge between two planes that ends on a B-spline wall, its stored
//! end there a file's digits off the line the planes meet in.
//!
//! The round follows the planes' own line. One drawn along the edge as stored
//! leans off both planes, and its contacts miss the edges it ends on.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::extrude::extrude;
use brepkit_operations::loft::loft;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces, solid_vertices};
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const LENGTH: f64 = 30.0;

const WIDTH: f64 = 20.0;
const LEAN: f64 = 0.02;
const TILT: f64 = 0.05;
const BEND: f64 = -0.003;

/// Where the B-spline wall stands at `y` and height `z`.
fn wall(y: f64, z: f64) -> f64 {
    LEAN * z + TILT * y + BEND * y * y
}

/// The outline at height `z`: three straight sides and the B-spline one.
fn outline(topo: &mut Topology, z: f64) -> FaceId {
    let points = [
        Point3::new(wall(0.0, z), 0.0, z),
        Point3::new(LENGTH, 0.0, z),
        Point3::new(LENGTH, WIDTH, z),
        Point3::new(wall(WIDTH, z), WIDTH, z),
    ];
    let v = points.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let middle = Point3::new(LEAN * z + 0.5 * TILT * WIDTH, 0.5 * WIDTH, z);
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

/// What a round of radius `r` takes off: over its section, the length from
/// the wall to the far end.
fn removed(r: f64) -> f64 {
    let count = 1000;
    let step = r / f64::from(count);
    (0..count)
        .map(|i| {
            let y = (f64::from(i) + 0.5) * step;
            let top = r - (r * r - (r - y) * (r - y)).sqrt();
            // The wall leans evenly up `z`: its place at half the height.
            top * (LENGTH - wall(y, 0.5 * top)) * step
        })
        .sum()
}

/// The edge along `x` at the box's `y = 0`, `z = 0`.
fn pick(topo: &Topology, solid: SolidId) -> EdgeId {
    let on = |p: Point3| p.y().abs() < 1e-3 && p.z().abs() < 1e-3;
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let e = topo.edge(e).unwrap();
            [e.start(), e.end()]
                .iter()
                .all(|&v| on(topo.vertex(v).unwrap().point()))
        })
        .unwrap()
}

fn check(pose: &str) {
    let d = 2e-6;
    for off in [
        Vec3::new(0.0, d, 0.0),
        Vec3::new(0.0, -d, 0.0),
        Vec3::new(0.0, 0.0, d),
        Vec3::new(0.0, 0.0, -d),
        Vec3::new(d, -d, d),
    ] {
        for r in [0.05, 0.4, 1.0] {
            let at = format!("{pose}, off {off:?}, r {r}");
            let mut topo = Topology::new();
            let mut solid = {
                let faces = [outline(&mut topo, 0.0), outline(&mut topo, 5.0)];
                loft(&mut topo, &faces).unwrap()
            };
            // Read before the corner moves: the measure follows it.
            let whole = solid_volume(&topo, solid, 1e-3).unwrap();
            let corner = solid_vertices(&topo, solid)
                .unwrap()
                .into_iter()
                .find(|&v| {
                    let p = topo.vertex(v).unwrap().point();
                    Vec3::new(p.x(), p.y(), p.z()).length() < 1e-9
                })
                .unwrap();
            let moved = topo.vertex(corner).unwrap().point() + off;
            *topo.vertex_mut(corner).unwrap() = Vertex::new(moved, 4e-6);
            if pose == "mirrored" {
                let (from, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
                solid = mirror(&mut topo, solid, from, normal).unwrap();
            }
            let edge = pick(&topo, solid);
            if pose == "turned" {
                let turn = Mat4::translation(30.0, -20.0, 5.0)
                    * Mat4::rotation_z(0.7)
                    * Mat4::rotation_x(1.1);
                transform_solid(&mut topo, solid, &turn).unwrap();
            }
            let made =
                fillet_v2(&mut topo, solid, &[edge], r).unwrap_or_else(|e| panic!("{at}: {e}"));
            assert!(made.failed.is_empty(), "{at}: {:?}", made.failed);
            let valid = validate_solid(&topo, made.solid).unwrap();
            assert!(valid.is_valid(), "{at}");
            assert_eq!(solid_faces(&topo, made.solid).unwrap().len(), 7, "{at}");
            let got = whole - solid_volume(&topo, made.solid, 1e-3).unwrap();
            let want = removed(r);
            assert!(
                (got - want).abs() < 1e-3 * want + 1e-4,
                "{at}: took {got}, not {want}"
            );
        }
    }
}

/// A prism 8 high on `points`, the side that leaves `arc` a circle about the
/// point given with it.
fn prism(topo: &mut Topology, points: &[(f64, f64)], arc: Option<(usize, (f64, f64))>) -> SolidId {
    let count = points.len();
    let corners: Vec<_> = points
        .iter()
        .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
        .collect();
    let edges = (0..count)
        .map(|i| {
            let curve = match arc {
                Some((at, (x, y))) if at == i => {
                    let radius = (points[i].0 - x).hypot(points[i].1 - y);
                    let up = Vec3::new(0.0, 0.0, 1.0);
                    EdgeCurve::Circle(Circle3D::new(Point3::new(x, y, 0.0), up, radius).unwrap())
                }
                _ => EdgeCurve::Line,
            };
            let edge = Edge::new(corners[i], corners[(i + 1) % count], curve);
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), 8.0).unwrap()
}

/// One straight edge of a prism's top, one end of it stored off its planes:
/// the round takes off what it does on the exact part. The edges that end at
/// the corner are drawn to it, off a round moved on to the planes.
#[test]
fn an_edge_of_a_prism() {
    let square = [(0.0, 0.0), (24.0, 0.0), (24.0, 16.0), (0.0, 16.0)];
    let wedge = [(0.0, 0.0), (24.0, 0.0), (20.0, 15.0), (4.0, 12.0)];
    let (sin, cos) = 1.2_f64.sin_cos();
    let bowed = [
        (0.0, 0.0),
        (10.0, 0.0),
        (10.0 + 12.0 * sin, 12.0 - 12.0 * cos),
        (0.0, 12.0 - 12.0 * cos),
    ];
    let arc = Some((1, (10.0, 12.0)));
    let posed =
        Mat4::translation(-31.0, 12.0, 45.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9);
    // The outline, its arc, the corner, the side, the way off, the radius, the pose.
    let cases = [
        (
            square,
            None,
            0,
            0,
            Vec3::new(0.622_021, -0.630_031, -0.464_92) * 3e-5,
            0.4529,
            posed,
        ),
        (
            square,
            None,
            3,
            3,
            Vec3::new(0.109_661, 0.931_835, 0.345_916) * 3e-5,
            3.3648,
            Mat4::identity(),
        ),
        (
            wedge,
            None,
            2,
            2,
            Vec3::new(0.003_241, 0.130_963, 0.991_382) * 3e-6,
            0.9475,
            posed,
        ),
        (
            bowed,
            arc,
            1,
            0,
            Vec3::new(0.881_178, 0.406_154, 0.242_001) * 1e-5,
            0.5303,
            Mat4::identity(),
        ),
    ];
    let mut wrong = Vec::new();
    for (k, (points, arc, corner, side, off, r, pose)) in cases.into_iter().enumerate() {
        let mut topo = Topology::new();
        let solid = prism(&mut topo, &points, arc);
        transform_solid(&mut topo, solid, &pose).unwrap();
        let top = |i: usize| {
            let (x, y) = points[i % 4];
            pose.mul_point(Point3::new(x, y, 8.0))
        };
        let near = |topo: &Topology, v, i: usize| {
            (topo.vertex(v).unwrap().point() - top(i)).length() < 1e-9
        };
        let edge = solid_edges(&topo, solid)
            .unwrap()
            .into_iter()
            .find(|&e| {
                let e = topo.edge(e).unwrap();
                let ends = [e.start(), e.end()];
                [side, side + 1]
                    .iter()
                    .all(|&i| ends.iter().any(|&v| near(&topo, v, i)))
            })
            .unwrap();
        let whole = solid_volume(&topo, solid, 1e-4).unwrap();
        let took = |topo: &mut Topology| -> Result<f64, String> {
            let made = fillet_v2(topo, solid, &[edge], r).map_err(|e| e.to_string())?;
            let valid = validate_solid(topo, made.solid).unwrap().is_valid();
            if !made.failed.is_empty() || !valid {
                return Err(format!("valid {valid}, failed {:?}", made.failed));
            }
            Ok(whole - solid_volume(topo, made.solid, 1e-4).unwrap())
        };
        let want = took(&mut topo.clone()).unwrap();
        let corner = solid_vertices(&topo, solid)
            .unwrap()
            .into_iter()
            .find(|&v| near(&topo, v, corner))
            .unwrap();
        let moved = topo.vertex(corner).unwrap().point() + off;
        *topo.vertex_mut(corner).unwrap() = Vertex::new(moved, 1.01 * off.length());
        match took(&mut topo) {
            Ok(got) if (got - want).abs() < 2e-3 * want + 60.0 * off.length() => {}
            got => wrong.push(format!("case {k}: took {got:?}, not {want}")),
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The edge down from a corner rounded with the top's edge along a curved
/// wall, the corner stored off its faces: the two rounds are joined there, or
/// refused.
#[test]
fn two_edges_at_a_curved_walls_corner() {
    let points = [(0.0, 0.0), (20.0, 0.0), (20.0, 18.0), (0.0, 18.0)];
    for (off, r) in [
        (Vec3::new(-0.026_564, 0.116_088, 0.992_884), 0.540_43),
        (Vec3::new(0.921_893, 0.332_707, -0.198_543), 0.196_21),
    ] {
        let mut topo = Topology::new();
        let solid = prism(&mut topo, &points, Some((1, (8.0, 9.0))));
        let top = Point3::new(20.0, 0.0, 8.0);
        let near = |p: Point3, q: Point3| (p - q).length() < 1e-9;
        let edges: Vec<EdgeId> = solid_edges(&topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                let e = topo.edge(e).unwrap();
                let [a, b] = [e.start(), e.end()].map(|v| topo.vertex(v).unwrap().point());
                let far = if near(a, top) { b } else { a };
                (near(a, top) || near(b, top))
                    && (near(far, Point3::new(20.0, 18.0, 8.0))
                        || near(far, Point3::new(20.0, 0.0, 0.0)))
            })
            .collect();
        assert_eq!(edges.len(), 2);
        let corner = solid_vertices(&topo, solid)
            .unwrap()
            .into_iter()
            .find(|&v| near(topo.vertex(v).unwrap().point(), top))
            .unwrap();
        *topo.vertex_mut(corner).unwrap() = Vertex::new(top + off * 1e-5, 1.01e-5);
        let Ok(made) = fillet_v2(&mut topo, solid, &edges, r) else {
            continue;
        };
        if made.failed.is_empty() {
            let mesh = tessellate_solid(&topo, made.solid, 0.01).unwrap();
            assert!(is_watertight(&mesh), "r {r}: open mesh");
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
