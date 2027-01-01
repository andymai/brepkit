//! A ledge along a plate's edge, narrower than the round of its long edge:
//! the ball rests on the ledge's side and rolls along its far edge, and the
//! ledge's top goes. Every section is the same arc, so the round is a
//! cylinder.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{boundary_edge_count, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::{make_planar_face_from_wire, make_polygon_wire};
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

const LONG: f64 = 40.0;
const WIDE: f64 = 4.0;
const HIGH: f64 = 7.0;

/// A plate LONG by 20 by 5, a ledge WIDE by HIGH standing along its front.
fn part(topo: &mut Topology) -> SolidId {
    let plate = make_box(topo, LONG, 20.0, 5.0).unwrap();
    let ledge = make_box(topo, LONG, WIDE, 5.0 + HIGH).unwrap();
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, BooleanOp::Fuse, plate, ledge, options).unwrap()
}

/// The edge of `solid` whose ends' middle is `at`.
fn edge_at(topo: &Topology, solid: SolidId, at: Point3) -> EdgeId {
    let found = solid_edges(topo, solid).unwrap().into_iter().find(|&e| {
        let edge = topo.edge(e).unwrap();
        let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
        (a + (b - a) * 0.5 - at).length() < 1e-9
    });
    found.unwrap()
}

/// What the round of the ledge's long edge takes off: over each point of the
/// ledge's top, down to the ball's arc there, which passes through the far
/// edge. Summed by the arc's angle, in which it is smooth.
fn taken(r: f64) -> f64 {
    const N: u32 = 2000;
    let far = ((r - WIDE) / r).acos();
    let step = far / f64::from(N);
    let strip: f64 = (0..N)
        .map(|i| (f64::from(i) + 0.5) * step)
        .map(|a| r * (far.sin() - a.sin()) * r * a.sin() * step)
        .sum();
    strip * LONG
}

#[test]
fn the_round_of_a_ledge_narrower_than_it_is_a_cylinder() {
    let poses = [
        ("as built", Mat4::identity()),
        (
            "turned",
            Mat4::translation(-31.0, 12.0, 45.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    let top = 5.0 + HIGH;
    for (name, pose) in poses {
        for r in [4.5, 5.0, 6.0] {
            let label = format!("{name}, r {r}");
            let mut topo = Topology::new();
            let solid = part(&mut topo);
            let edge = edge_at(&topo, solid, Point3::new(0.5 * LONG, 0.0, top));
            transform_solid(&mut topo, solid, &pose).unwrap();
            let rounded = fillet_v2(&mut topo, solid, &[edge], r).unwrap();
            assert!(rounded.failed.is_empty(), "{label}: {:?}", rounded.failed);
            let solid = rounded.solid;
            let report = validate_solid(&topo, solid).unwrap();
            assert!(report.is_valid(), "{label}: {:?}", report.issues);
            let mesh = tessellate_solid(&topo, solid, 0.05).unwrap();
            assert_eq!(boundary_edge_count(&mesh), 0, "{label}: open mesh");

            let expected = LONG * (20.0 * 5.0 + WIDE * HIGH) - taken(r);
            let left = solid_volume(&topo, solid, 1e-4).unwrap();
            assert!(
                (left - expected).abs() < 1e-3,
                "{label}: {left}, not {expected}"
            );
            let faces = solid_faces(&topo, solid).unwrap();
            let round = faces
                .iter()
                .filter(|&&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Cylinder(_)))
                .count();
            assert_eq!(round, 1, "{label}: the round is a cylinder");
            // The part's eight faces, the round in the ledge's top's place.
            assert_eq!(faces.len(), 8, "{label}");
        }
    }
}

/// A strip WIDE thick whose top, LONG along, ends on faces that lean out
/// going down, by `LEAN` for each unit of depth.
#[test]
fn a_ledge_between_leaning_end_faces_is_rounded_out_to_them() {
    const LEAN: f64 = 0.4;
    const N: u32 = 2000;
    for (name, mirror) in [("as built", 1.0), ("mirrored", -1.0)] {
        for r in [4.5, 5.0, 6.0] {
            let label = format!("{name}, r {r}");
            let mut topo = Topology::new();
            let foot = LEAN * HIGH;
            let outline = [
                Point3::new(-foot, 0.0, 0.0),
                Point3::new(LONG + foot, 0.0, 0.0),
                Point3::new(LONG, 0.0, HIGH),
                Point3::new(0.0, 0.0, HIGH),
            ];
            let wire = make_polygon_wire(&mut topo, &outline, 1e-7).unwrap();
            let face = make_planar_face_from_wire(&mut topo, wire).unwrap();
            let solid = extrude(&mut topo, face, Vec3::new(0.0, 1.0, 0.0), WIDE).unwrap();
            let edge = edge_at(&topo, solid, Point3::new(0.5 * LONG, 0.0, HIGH));
            transform_solid(&mut topo, solid, &Mat4::scale(mirror, 1.0, 1.0)).unwrap();
            let rounded = fillet_v2(&mut topo, solid, &[edge], r).unwrap();
            assert!(rounded.failed.is_empty(), "{label}: {:?}", rounded.failed);
            let report = validate_solid(&topo, rounded.solid).unwrap();
            assert!(report.is_valid(), "{label}: {:?}", report.issues);

            // Over each point of the ledge's top the piece taken off is as
            // deep as the arc is, and longer by twice the lean going down.
            let far = ((r - WIDE) / r).acos();
            let step = far / f64::from(N);
            let off: f64 = (0..N)
                .map(|i| (f64::from(i) + 0.5) * step)
                .map(|a| (r * (far.sin() - a.sin()), r * a.sin() * step))
                .map(|(deep, width)| (LONG * deep + LEAN * deep * deep) * width)
                .sum();
            let expected = WIDE * HIGH * (LONG + foot) - off;
            let left = solid_volume(&topo, rounded.solid, 1e-4).unwrap();
            assert!(
                (left - expected).abs() < 1e-5 * expected,
                "{label}: {left}, not {expected}"
            );
            assert_eq!(
                solid_faces(&topo, rounded.solid).unwrap().len(),
                6,
                "{label}"
            );
        }
    }
}
