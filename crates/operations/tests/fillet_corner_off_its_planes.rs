//! A straight edge between two planes that ends on a B-spline wall, its stored
//! end there a file's digits off the line the planes meet in.
//!
//! The round follows the planes' own line. One drawn along the edge as stored
//! leans off both planes, and its contacts miss the edges it ends on.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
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
