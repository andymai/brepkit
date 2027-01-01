//! A block whose side runs from a flat on round an arc, its top and bottom
//! edges rounded. The seam between the flat and the arc is where the rounds
//! of the bottom's line and arc meet; a round of the top's line alone ends
//! at the seam's other end.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::{FRAC_PI_2, PI};

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{boundary_edge_count, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const FLAT: f64 = 10.0;
const BEND: f64 = 10.0;
const HIGH: f64 = 6.0;

fn poses() -> [(&'static str, Mat4); 3] {
    [
        ("as built", Mat4::identity()),
        (
            "turned",
            Mat4::translation(-31.0, 12.0, 45.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ]
}

/// The angle the arc of a block `deep` runs through.
fn turn(deep: f64) -> f64 {
    (1.0 - deep / BEND).acos()
}

/// The outline from (0, 0) to (FLAT, 0), round an arc about (FLAT, BEND) to
/// the line y = `deep`, and back along it, drawn up to HIGH.
fn block(topo: &mut Topology, deep: f64) -> SolidId {
    let up = Vec3::new(0.0, 0.0, 1.0);
    let arc = Circle3D::new(Point3::new(FLAT, BEND, 0.0), up, BEND).unwrap();
    let points = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(FLAT, 0.0, 0.0),
        Point3::new(FLAT + BEND * turn(deep).sin(), deep, 0.0),
        Point3::new(0.0, deep, 0.0),
    ];
    let corners = points.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let curves = [
        EdgeCurve::Line,
        EdgeCurve::Circle(arc),
        EdgeCurve::Line,
        EdgeCurve::Line,
    ];
    let mut edges = Vec::new();
    for (i, curve) in curves.into_iter().enumerate() {
        let edge = Edge::new(corners[i], corners[(i + 1) % 4], curve);
        edges.push(OrientedEdge::new(topo.add_edge(edge), true));
    }
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, face, up, HIGH).unwrap()
}

/// The edge of `solid` whose middle is `at`.
fn edge_at(topo: &Topology, solid: SolidId, at: Point3) -> EdgeId {
    let off = |&edge: &EdgeId| {
        let edge = topo.edge(edge).unwrap();
        let ends = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
        let (t0, t1) = edge.curve().domain_with_endpoints(ends[0], ends[1]);
        let middle = edge
            .curve()
            .evaluate_with_endpoints(0.5 * (t0 + t1), ends[0], ends[1]);
        (middle - at).length()
    };
    let edges = solid_edges(topo, solid).unwrap();
    let found = *edges
        .iter()
        .min_by(|a, b| off(a).total_cmp(&off(b)))
        .unwrap();
    assert!(off(&found) < 1e-6, "no edge at {at:?}");
    found
}

/// The middles of the line's edge and the arc's, at height `z`, on a block
/// `deep`.
fn middles(deep: f64, z: f64) -> [Point3; 2] {
    let half = 0.5 * turn(deep);
    [
        Point3::new(0.5 * FLAT, 0.0, z),
        Point3::new(FLAT + BEND * half.sin(), BEND - BEND * half.cos(), z),
    ]
}

/// What a round of radius `r` takes off a unit of straight edge, and off the
/// arc's quarter turn: the section's area times the way its centroid goes.
fn taken(r: f64) -> [f64; 2] {
    let area = r * r * (1.0 - 0.25 * PI);
    let inset = r * (10.0 - 3.0 * PI) / (12.0 - 3.0 * PI);
    [area, area * (BEND - inset) * FRAC_PI_2]
}

fn check(topo: &Topology, solid: SolidId, expected: f64, faces: usize, label: &str) {
    let report = validate_solid(topo, solid).unwrap();
    assert!(report.is_valid(), "{label}: {:?}", report.issues);
    let left = solid_volume(topo, solid, 1e-4).unwrap();
    assert!(
        (left - expected).abs() < 1e-6 * expected,
        "{label}: {left}, not {expected}"
    );
    let mesh = tessellate_solid(topo, solid, 0.05).unwrap();
    assert_eq!(boundary_edge_count(&mesh), 0, "{label}: open mesh");
    assert_eq!(solid_faces(topo, solid).unwrap().len(), faces, "{label}");
}

#[test]
fn rounds_meet_on_a_seam_another_round_ends_at() {
    for (name, pose) in poses() {
        for r in [0.5, 1.0, 2.0] {
            let label = format!("{name}, r {r}");
            let mut topo = Topology::new();
            let part = block(&mut topo, BEND);
            let [line, arc] = middles(BEND, 0.0);
            let picks = [line, arc, middles(BEND, HIGH)[0]].map(|at| edge_at(&topo, part, at));
            transform_solid(&mut topo, part, &pose).unwrap();
            let rounded = fillet_v2(&mut topo, part, &picks, r).unwrap();
            assert!(rounded.failed.is_empty(), "{label}: {:?}", rounded.failed);
            let [straight, turned] = taken(r);
            let whole = (FLAT * BEND + 0.25 * PI * BEND * BEND) * HIGH;
            let expected = whole - 2.0 * straight * FLAT - turned;
            // The block's six, three rounds, and the flat end the top's round
            // leaves on the seam.
            check(&topo, rounded.solid, expected, 10, &label);
        }
    }
}
