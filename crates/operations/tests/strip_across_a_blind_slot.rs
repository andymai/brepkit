//! A strip cut off the end of a plate, across a blind slot with a round end
//! that opens at that end, and beside a drilled hole. The strip's edge crosses
//! the slot's mouth, where the plate has no face, so the plate's face divides
//! into pieces that cover it only together: one of them runs out over the
//! mouth.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::mirror::mirror;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::{measure, primitives, validate};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

fn block(topo: &mut Topology, a: [f64; 3], b: [f64; 3]) -> SolidId {
    let solid = primitives::make_box(topo, b[0] - a[0], b[1] - a[1], b[2] - a[2]).unwrap();
    transform_solid(topo, solid, &Mat4::translation(a[0], a[1], a[2])).unwrap();
    solid
}

/// A bar 10 wide along x, from x = 61 back to a round end about (20, 8), from
/// 1 under z = 0 to 3 over it.
fn slot_tool(topo: &mut Topology) -> SolidId {
    let up = Vec3::new(0.0, 0.0, 1.0);
    let corners = [(61.0, 3.0), (61.0, 13.0), (20.0, 13.0), (20.0, 3.0)]
        .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, -1.0), 1e-7)));
    let end = Circle3D::new(Point3::new(20.0, 8.0, -1.0), up, 5.0).unwrap();
    let edges: Vec<OrientedEdge> = (0..4)
        .map(|i| {
            let curve = if i == 2 {
                EdgeCurve::Circle(end.clone())
            } else {
                EdgeCurve::Line
            };
            let edge = topo.add_edge(Edge::new(corners[i], corners[(i + 1) % 4], curve));
            OrientedEdge::new(edge, true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let plane = FaceSurface::Plane {
        normal: up,
        d: -1.0,
    };
    let face = topo.add_face(Face::new(wire, vec![], plane));
    extrude(topo, face, up, 4.0).unwrap()
}

/// The slotted, drilled plate (60 x 50 x 8) and the block that takes its last
/// 15 off, as deep as the plate or standing out past it on every side.
fn plate_and_strip(topo: &mut Topology, past: f64) -> (SolidId, SolidId) {
    let plate = block(topo, [0.0, 0.0, 0.0], [60.0, 50.0, 8.0]);
    let slot = slot_tool(topo);
    let slotted = boolean(topo, BooleanOp::Cut, plate, slot).unwrap();
    let drill = primitives::make_cylinder(topo, 4.0, 10.0).unwrap();
    transform_solid(topo, drill, &Mat4::translation(39.0, 30.0, -1.0)).unwrap();
    let part = boolean(topo, BooleanOp::Cut, slotted, drill).unwrap();
    let strip = block(
        topo,
        [45.0, -past, 0.0],
        [60.0 + past, 50.0 + past, 8.0 + past],
    );
    (part, strip)
}

#[test]
fn a_strip_across_a_slot_open_at_the_plates_end_is_cut_and_fused_exactly() {
    // The slot with its half disc, and the hole.
    let hollow = 3.0f64.mul_add(40.0f64.mul_add(10.0, 12.5 * PI), 128.0 * PI);
    let part_volume = 24000.0 - hollow;
    // The strip less the slot's run across it.
    let shared = 15.0f64.mul_add(50.0 * 8.0, -(15.0 * 10.0 * 3.0));
    for past in [0.0, 1.0, 2.0] {
        let strip_volume = (15.0 + past) * 2.0f64.mul_add(past, 50.0) * (8.0 + past);
        for (turn, mirrored) in [(0.0, false), (0.7, false), (0.0, true), (2.1, true)] {
            for (op, want) in [
                (BooleanOp::Cut, part_volume - shared),
                (BooleanOp::Fuse, part_volume + strip_volume - shared),
            ] {
                let mut topo = Topology::new();
                let (part, strip) = plate_and_strip(&mut topo, past);
                let about = Mat4::rotation_z(turn) * Mat4::rotation_x(0.4 * turn);
                let [part, strip] = [part, strip].map(|solid| {
                    let solid = if mirrored {
                        let at = Point3::new(7.0, 0.0, 0.0);
                        mirror(&mut topo, solid, at, Vec3::new(1.0, 0.0, 0.0)).unwrap()
                    } else {
                        solid
                    };
                    transform_solid(&mut topo, solid, &about).unwrap();
                    solid
                });
                let case = format!("{op:?}, past {past}, turn {turn}, mirrored {mirrored}");
                let result = boolean(&mut topo, op, part, strip).unwrap();
                let faces = solid_faces(&topo, result).unwrap().len();
                // A mesh would have over a hundred.
                assert!(faces < 40, "{case}: {faces} faces");
                if op == BooleanOp::Cut {
                    assert_eq!(faces, 11, "{case}");
                }
                let report = validate::validate_solid(&topo, result).unwrap();
                assert!(report.is_valid(), "{case}: {:?}", report.issues);
                let volume = measure::solid_volume(&topo, result, 0.01).unwrap();
                assert!(
                    (volume - want).abs() < 1e-6 * want,
                    "{case}: {volume} for {want}"
                );
            }
        }
    }
}
