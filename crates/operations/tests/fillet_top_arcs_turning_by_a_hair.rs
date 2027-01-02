//! Two long arcs of a plate's top outline that turn by a hair where they
//! meet, rounded. Each round is an exact torus, which holds its two end
//! sections only. Moved by that hair on to one section and built again through
//! two, a round would be its chord, off the wall it rests on.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// The arcs' radius, and the length of each.
const ARC: f64 = 1000.0;
const LENGTH: f64 = 1.0;
const HEIGHT: f64 = 6.0;

/// A plate with two arcs on its far side, which turn by `turn` where they
/// meet, and its top edges along them.
fn plate(topo: &mut Topology, turn: f64) -> (SolidId, Vec<EdgeId>) {
    let (sin, cos) = (LENGTH / ARC).sin_cos();
    let centres = [
        Point3::new(0.0, -ARC, 0.0),
        Point3::new(ARC * turn.sin(), -ARC * turn.cos(), 0.0),
    ];
    let end = FRAC_PI_2 + turn + LENGTH / ARC;
    let first = Point3::new(ARC * sin, ARC * cos - ARC, 0.0);
    let last = centres[1] + Vec3::new(end.cos(), end.sin(), 0.0) * ARC;
    let corners = [
        first,
        Point3::new(0.0, 0.0, 0.0),
        last,
        Point3::new(last.x(), -8.0, 0.0),
        Point3::new(first.x(), -8.0, 0.0),
    ]
    .map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let up = Vec3::new(0.0, 0.0, 1.0);
    let edges = (0..5)
        .map(|k| {
            let curve = centres.get(k).map_or(EdgeCurve::Line, |&c| {
                EdgeCurve::Circle(Circle3D::new(c, up, ARC).unwrap())
            });
            let edge = Edge::new(corners[k], corners[(k + 1) % 5], curve);
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let base = make_planar_face_from_wire(topo, wire).unwrap();
    let solid = extrude(topo, base, up, HEIGHT).unwrap();
    let mut arcs = solid_edges(topo, solid).unwrap();
    arcs.retain(|&e| {
        let edge = topo.edge(e).unwrap();
        let z = topo.vertex(edge.start()).unwrap().point().z();
        matches!(edge.curve(), EdgeCurve::Circle(_)) && (z - HEIGHT).abs() < 1e-9
    });
    assert_eq!(arcs.len(), 2);
    (solid, arcs)
}

#[test]
fn two_arcs_that_turn_by_a_hair_keep_their_exact_rounds() {
    let turned =
        Mat4::translation(30.0, -20.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
    for (pose, to) in [
        ("upright", Mat4::identity()),
        ("turned", turned),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0)),
    ] {
        for turn in [1e-5, 1e-4, -1e-4] {
            for r in [0.5, 2.0] {
                let at = format!("{pose}, turn {turn}, r {r}");
                let mut topo = Topology::new();
                let (solid, arcs) = plate(&mut topo, turn);
                transform_solid(&mut topo, solid, &to).unwrap();
                let sharp = solid_volume(&topo, solid, 1e-4).unwrap();
                let made = fillet_v2(&mut topo, solid, &arcs, r).unwrap();
                assert!(made.failed.is_empty(), "{at}: {:?}", made.failed);
                let report = validate_solid(&topo, made.solid).unwrap();
                assert!(report.is_valid(), "{at}: {:?}", report.issues);
                let walked = solid_faces(&topo, made.solid)
                    .unwrap()
                    .into_iter()
                    .filter(|&f| topo.face(f).unwrap().surface().type_tag() == "nurbs")
                    .count();
                assert_eq!(walked, 0, "{at}");
                // The corner less the arc in it, along both arcs: their bend
                // moves it by less than a thousandth of `r`.
                let taken = sharp - solid_volume(&topo, made.solid, 1e-4).unwrap();
                let exact = (1.0 - FRAC_PI_4) * r * r * 2.0 * LENGTH;
                assert!(
                    (taken - exact).abs() < 3e-4 * exact,
                    "{at}: took off {taken}, expected {exact}"
                );
            }
        }
    }
}
