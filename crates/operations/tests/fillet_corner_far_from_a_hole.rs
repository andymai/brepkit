//! Two edges of a plate rounded together, a straight one and a spline one,
//! with a hole in the face they share or in the wall under the straight one.
//!
//! At their corner the spline's round is carried on to the straight one's
//! wall and the two meet along a crease. A hole anywhere in either face
//! refused that, however far off, and the fillet with it.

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

const LENGTH: f64 = 30.0;
const WIDTH: f64 = 20.0;
const HEIGHT: f64 = 5.0;

/// The outline at height `z`, its walls leaning in by `lean`: along `x`, up
/// to a smooth tip and back down.
fn outline(lean: f64, z: f64) -> [NurbsCurve; 3] {
    let inset = lean * z;
    let left = Point3::new(inset, 0.0, z);
    let right = Point3::new(LENGTH - inset, 0.0, z);
    let tip = Point3::new(0.5 * LENGTH, WIDTH - inset, z);
    let line = NurbsCurve::new(1, vec![0.0, 0.0, 1.0, 1.0], vec![left, right], vec![1.0; 2]);
    let spline = |points: [Point3; 4]| {
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        NurbsCurve::new(3, knots, points.to_vec(), vec![1.0; 4]).unwrap()
    };
    let up = spline([
        right,
        Point3::new(right.x() + 1.0, 8.0, z),
        Point3::new(tip.x() + 6.0, tip.y(), z),
        tip,
    ]);
    let down = spline([
        tip,
        Point3::new(tip.x() - 7.0, tip.y(), z),
        Point3::new(left.x() - 1.0, 9.0, z),
        left,
    ]);
    [line.unwrap(), up, down]
}

fn face(topo: &mut Topology, curves: &[NurbsCurve; 3]) -> FaceId {
    let ids = [0, 1, 2].map(|k: usize| {
        let start = curves[k].control_points()[0];
        topo.add_vertex(Vertex::new(start, 1e-7))
    });
    let [line, up, down] = curves.clone();
    let edges = [
        Edge::new(ids[0], ids[1], EdgeCurve::Line),
        Edge::new(ids[1], ids[2], EdgeCurve::NurbsCurve(up)),
        Edge::new(ids[2], ids[0], EdgeCurve::NurbsCurve(down)),
    ];
    assert_eq!(line.degree(), 1);
    let edges = edges.map(|e| OrientedEdge::new(topo.add_edge(e), true));
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    make_planar_face_from_wire(topo, wire).unwrap()
}

/// Where a box is cut out of the plate: a low corner and a size.
type Hole = (&'static str, [f64; 3], [f64; 3]);

/// Holes clear of both corners: in the top, through the plate, and in the
/// wall under the straight edge.
const CLEAR: [Hole; 3] = [
    ("blind", [12.0, 6.0, -1.0], [5.0, 4.0, 3.0]),
    ("through", [12.0, 6.0, -1.0], [5.0, 4.0, 8.0]),
    ("in the wall", [12.0, -1.0, 2.0], [5.0, 3.0, 1.5]),
];

/// The plate, with a hole or without, in a pose; and its outline's three
/// edges at `z = 0`, the straight one first.
fn plate(pose: &str, lean: f64, hole: Option<Hole>) -> (Topology, SolidId, [EdgeId; 3]) {
    let mut topo = Topology::new();
    let faces = [0.0, HEIGHT].map(|z| face(&mut topo, &outline(lean, z)));
    let mut solid = loft(&mut topo, &faces).unwrap();
    if let Some((_, [x, y, z], [dx, dy, dz])) = hole {
        let tool = make_box(&mut topo, dx, dy, dz).unwrap();
        transform_solid(&mut topo, tool, &Mat4::translation(x, y, z)).unwrap();
        solid = boolean(&mut topo, BooleanOp::Cut, solid, tool).unwrap();
    }
    let side = if pose == "mirrored" {
        let (from, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        solid = mirror(&mut topo, solid, from, normal).unwrap();
        -1.0
    } else {
        1.0
    };
    let edges = solid_edges(&topo, solid).unwrap();
    let corner = Point3::new(0.0, 0.0, 0.0);
    let [right, tip] = [LENGTH, 0.5 * LENGTH].map(|x| x * side);
    let tip = Point3::new(tip, WIDTH, 0.0);
    let right = Point3::new(right, 0.0, 0.0);
    let places = [(corner, right), (right, tip), (tip, corner)].map(|(from, to)| {
        let between = |e: &EdgeId| {
            let e = topo.edge(*e).unwrap();
            let [a, b] = [e.start(), e.end()].map(|v| topo.vertex(v).unwrap().point());
            let near = |p: Point3, q: Point3| (p - q).length() < 1e-6;
            near(a, from) && near(b, to) || near(a, to) && near(b, from)
        };
        edges.iter().position(between).unwrap()
    });
    if pose == "turned" {
        let turn =
            Mat4::translation(30.0, -20.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
        transform_solid(&mut topo, solid, &turn).unwrap();
    }
    let edges = solid_edges(&topo, solid).unwrap();
    (topo, solid, places.map(|k| edges[k]))
}

/// What rounding takes off the plate, and how many faces it adds.
fn taken(at: &str, plate: &(Topology, SolidId, [EdgeId; 3]), count: usize, r: f64) -> (f64, usize) {
    let (mut topo, solid, edges) = plate.clone();
    let whole = solid_volume(&topo, solid, 1e-3).unwrap();
    let faces = solid_faces(&topo, solid).unwrap().len();
    let made =
        fillet_v2(&mut topo, solid, &edges[..count], r).unwrap_or_else(|e| panic!("{at}: {e}"));
    assert!(made.failed.is_empty(), "{at}: {:?}", made.failed);
    let valid = validate_solid(&topo, made.solid).unwrap();
    assert!(valid.is_valid(), "{at}: {:?}", valid.issues);
    let left = solid_volume(&topo, made.solid, 1e-3).unwrap();
    let added = solid_faces(&topo, made.solid).unwrap().len() - faces;
    (whole - left, added)
}

/// A hole clear of the rounds takes nothing from what they take.
fn check(pose: &str) {
    // Walls leaning out are left out: there the corner is refused with no
    // hole as well.
    for lean in [0.02, 0.13] {
        let bare = plate(pose, lean, None);
        for hole in CLEAR {
            let holed = plate(pose, lean, Some(hole));
            for (count, r) in [(2, 0.4), (3, 0.05), (3, 0.4), (3, 0.8)] {
                let at = format!("{pose}, lean {lean}, hole {}, {count} edges, r {r}", hole.0);
                let (wanted, added) = taken(&at, &bare, count, r);
                let (got, faces) = taken(&at, &holed, count, r);
                // Three rounds, or two and the flat end of one at the tip.
                assert_eq!((added, faces), (3, 3), "{at}");
                assert!(
                    (got - wanted).abs() <= 1e-4 * wanted,
                    "{at}: {got} for {wanted}"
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
