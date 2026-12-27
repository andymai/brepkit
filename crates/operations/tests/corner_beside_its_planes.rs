//! Rounds the corners of solids whose vertices lie a little off their faces'
//! planes, as a file that rounds its numbers leaves them.

#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::{make_planar_face_from_wire, make_polygon_wire};
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

fn edges_at(topo: &Topology, solid: SolidId, corner: [f64; 3]) -> Vec<EdgeId> {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&edge| {
            let edge = topo.edge(edge).unwrap();
            [edge.start(), edge.end()].into_iter().any(|vertex| {
                let at = topo.vertex(vertex).unwrap().point();
                let off = [at.x() - corner[0], at.y() - corner[1], at.z() - corner[2]];
                off[0].hypot(off[1]).hypot(off[2]) < 1e-6
            })
        })
        .collect()
}

/// Moves out the planes that face along one of `outward`, each by its own
/// distance.
fn shift_facing(topo: &mut Topology, solid: SolidId, outward: [Vec3; 3], by: [f64; 3]) {
    for face in solid_faces(topo, solid).unwrap() {
        let FaceSurface::Plane { normal, d } = *topo.face(face).unwrap().surface() else {
            continue;
        };
        let out = if topo.face(face).unwrap().is_reversed() {
            -normal
        } else {
            normal
        };
        for (along, by) in outward.into_iter().zip(by) {
            if out.dot(along) > 1.0 - 1e-9 {
                let d = d + by * normal.dot(out);
                let surface = FaceSurface::Plane { normal, d };
                topo.face_mut(face).unwrap().set_surface(surface);
            }
        }
    }
}

fn shift_planes(topo: &mut Topology, solid: SolidId, by: [f64; 3]) {
    for face in solid_faces(topo, solid).unwrap() {
        let FaceSurface::Plane { normal, d } = *topo.face(face).unwrap().surface() else {
            continue;
        };
        let along = by[0] * normal.x().abs() + by[1] * normal.y().abs() + by[2] * normal.z().abs();
        let surface = FaceSurface::Plane {
            normal,
            d: d + along,
        };
        topo.face_mut(face).unwrap().set_surface(surface);
    }
}

fn block(topo: &mut Topology) -> SolidId {
    make_box(topo, 20.0, 20.0, 10.0).unwrap()
}

fn volume(topo: &Topology, solid: SolidId) -> f64 {
    solid_volume(topo, solid, 0.0005).unwrap()
}

/// The rounds and balls hold every edge about them, and each corner of a ball
/// is on the flat face it touches.
fn assert_edges_on_rounds(topo: &Topology, solid: SolidId, within: f64) {
    let origin = Point3::new(0.0, 0.0, 0.0);
    let faces: Vec<_> = solid_faces(topo, solid)
        .unwrap()
        .into_iter()
        .map(|face| topo.face(face).unwrap())
        .collect();
    let vertices = |wire| -> Vec<_> {
        let wire = topo.wire(wire).unwrap();
        let edges = wire.edges().iter().map(|e| topo.edge(e.edge()).unwrap());
        edges.flat_map(|e| [e.start(), e.end()]).collect()
    };
    for face in &faces {
        if matches!(face.surface(), FaceSurface::Plane { .. }) {
            continue;
        }
        let kind = face.surface().type_tag();
        for oriented in topo.wire(face.outer_wire()).unwrap().edges() {
            let edge = topo.edge(oriented.edge()).unwrap();
            let [from, to] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
            let (t0, t1) = edge.curve().domain_with_endpoints(from, to);
            for k in 0..=16 {
                let t = t0 + (t1 - t0) * f64::from(k) / 16.0;
                let at = edge.curve().evaluate_with_endpoints(t, from, to);
                let (u, v) = face.surface().project_point(at).unwrap();
                let off = (face.surface().evaluate(u, v).unwrap() - at).length();
                assert!(off < within, "an edge {off} off a {kind}");
            }
        }
        if !matches!(face.surface(), FaceSurface::Sphere(_)) {
            continue;
        }
        for vertex in vertices(face.outer_wire()) {
            let at = topo.vertex(vertex).unwrap().point();
            for flat in &faces {
                if let FaceSurface::Plane { normal, d } = flat.surface()
                    && vertices(flat.outer_wire()).contains(&vertex)
                {
                    let off = (normal.dot(at - origin) - d).abs();
                    assert!(off < within, "a ball's corner {off} off its flat face");
                }
            }
        }
    }
}

/// What rounding takes off `length` of a square edge, and off `corners` where
/// three such rounds end on one ball.
fn taken(radius: f64, length: f64, corners: f64) -> f64 {
    (1.0 - PI / 4.0) * radius.powi(2) * length + corners * (1.0 - PI / 6.0) * radius.powi(3)
}

/// What the round takes off, once it is seen to round every edge.
fn rounded(topo: &mut Topology, solid: SolidId, edges: &[EdgeId], radius: f64) -> f64 {
    rounded_within(topo, solid, edges, radius, 1e-8)
}

/// [`rounded`], its edges no more than `within` off the rounds.
fn rounded_within(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
    within: f64,
) -> f64 {
    let before = volume(topo, solid);
    let result = fillet_v2(topo, solid, edges, radius).unwrap();
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    assert_eq!(result.succeeded.len(), edges.len());
    let report = validate_solid(topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let mesh = tessellate_solid(topo, result.solid, 0.01).unwrap();
    assert!(is_watertight(&mesh));
    assert_edges_on_rounds(topo, result.solid, within);
    before - volume(topo, result.solid)
}

fn assert_takes(took: f64, takes: f64) {
    assert!((took - takes).abs() < 0.02, "took {took}, not {takes}");
}

const SHIFTS: [[f64; 3]; 6] = [
    [3e-7, 0.0, 0.0],
    [3e-6, 0.0, 0.0],
    [0.0, -3e-6, 0.0],
    [1.5e-6, -3e-6, 2e-6],
    [9e-6, 0.0, -9e-6],
    [9e-6, 9e-6, 9e-6],
];

#[test]
fn a_blocks_corner_rounds() {
    for by in SHIFTS {
        for radius in [0.5, 2.0] {
            let topo = &mut Topology::new();
            let solid = block(topo);
            shift_planes(topo, solid, by);
            let edges = edges_at(topo, solid, [0.0, 0.0, 10.0]);
            assert_eq!(edges.len(), 3);
            let took = rounded(topo, solid, &edges, radius);
            assert_takes(took, taken(radius, 50.0 - 3.0 * radius, 1.0));
        }
    }
}

#[test]
fn every_edge_of_a_block_rounds() {
    for by in SHIFTS {
        for radius in [0.5, 2.0] {
            let topo = &mut Topology::new();
            let solid = block(topo);
            shift_planes(topo, solid, by);
            let edges = solid_edges(topo, solid).unwrap();
            assert_eq!(edges.len(), 12);
            let took = rounded(topo, solid, &edges, radius);
            assert_takes(took, taken(radius, 4.0 * (50.0 - 6.0 * radius), 8.0));
        }
    }
}

/// The corner of a block whose sides meet at 25 to 155 degrees, where a
/// round lies farthest from its ball for the same error in a plane.
#[test]
fn a_sharp_or_blunt_corner_rounds() {
    for degrees in [25.0_f64, 60.0, 120.0, 155.0] {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let outward = [
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(-sin, cos, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let took = |by: [f64; 3], radius: f64| {
            let topo = &mut Topology::new();
            let corners = [
                (0.0, 0.0),
                (40.0, 0.0),
                (40.0 + 40.0 * cos, 40.0 * sin),
                (40.0 * cos, 40.0 * sin),
            ]
            .map(|(x, y)| Point3::new(x, y, 0.0));
            let base = make_polygon_wire(topo, &corners, 1e-7).unwrap();
            let base = make_planar_face_from_wire(topo, base).unwrap();
            let solid = extrude(topo, base, Vec3::new(0.0, 0.0, 1.0), 10.0).unwrap();
            shift_facing(topo, solid, outward, by);
            let edges = edges_at(topo, solid, [0.0, 0.0, 10.0]);
            assert_eq!(edges.len(), 3);
            rounded(topo, solid, &edges, radius)
        };
        for radius in [0.01, 0.5] {
            let on_its_planes = took([0.0; 3], radius);
            for by in [[9e-6, 0.0, 0.0], [9e-6, -9e-6, 3e-6], [9e-6; 3], [-9e-6; 3]] {
                assert_takes(took(by, radius), on_its_planes);
            }
        }
    }
}

/// A ball so small beside the block that the rounds hardly shorten.
#[test]
fn a_large_block_rounds_by_a_tiny_ball() {
    for radius in [1e-5, 1e-4] {
        let topo = &mut Topology::new();
        let solid = make_box(topo, 200.0, 200.0, 200.0).unwrap();
        let edges = solid_edges(topo, solid).unwrap();
        let result = fillet_v2(topo, solid, &edges, radius).unwrap();
        assert!(result.failed.is_empty(), "{:?}", result.failed);
        assert_eq!(solid_faces(topo, result.solid).unwrap().len(), 6 + 12 + 8);
        let report = validate_solid(topo, result.solid).unwrap();
        assert!(report.is_valid(), "{:?}", report.issues);
    }
}

#[test]
fn a_pockets_corner_rounds() {
    for by in SHIFTS {
        for radius in [0.5, 2.0] {
            let topo = &mut Topology::new();
            let stock = block(topo);
            let tool = make_box(topo, 10.0, 10.0, 10.0).unwrap();
            transform_solid(topo, tool, &Mat4::translation(5.0, 5.0, 4.0)).unwrap();
            let solid = boolean(topo, BooleanOp::Cut, stock, tool).unwrap();
            shift_planes(topo, solid, by);
            let edges = edges_at(topo, solid, [5.0, 5.0, 4.0]);
            assert_eq!(edges.len(), 3);
            let took = rounded(topo, solid, &edges, radius);
            assert_takes(took, -taken(radius, 26.0 - 3.0 * radius, 1.0));
        }
    }
}

#[test]
fn a_corner_on_a_round_wall_rounds() {
    for radius in [0.5, 2.0] {
        let took = |by: [f64; 3]| {
            let topo = &mut Topology::new();
            let stock = block(topo);
            let tool = make_cylinder(topo, 8.0, 10.0).unwrap();
            transform_solid(topo, tool, &Mat4::translation(10.0, 5.0, 0.0)).unwrap();
            let solid = boolean(topo, BooleanOp::Intersect, stock, tool).unwrap();
            shift_planes(topo, solid, by);
            let edges = edges_at(topo, solid, [10.0 - 39.0_f64.sqrt(), 0.0, 10.0]);
            assert_eq!(edges.len(), 3);
            rounded(topo, solid, &edges, radius)
        };
        let on_its_planes = took([0.0; 3]);
        for by in SHIFTS {
            assert_takes(took(by), on_its_planes);
        }
    }
}

/// The three edges of one corner and a fourth on from the next: three rounds
/// end on a ball, and one of them meets the fourth's in a mitre. That round
/// turns about its far end to reach the ball, which carries the mitre, a
/// radius nearer, along by that much of the turn.
#[test]
fn a_ball_corner_beside_a_mitred_one_rounds() {
    let took = |by: [f64; 3]| {
        let topo = &mut Topology::new();
        let solid = block(topo);
        shift_planes(topo, solid, by);
        let mut edges = edges_at(topo, solid, [0.0, 0.0, 10.0]);
        let next = edges_at(topo, solid, [20.0, 0.0, 10.0]);
        edges.push(next.into_iter().find(|edge| !edges.contains(edge)).unwrap());
        let shift = by[0].hypot(by[1]).hypot(by[2]);
        rounded_within(topo, solid, &edges, 2.0, shift * 2.0 / 18.0 + 1e-8)
    };
    let on_its_planes = took([0.0; 3]);
    for by in SHIFTS {
        assert_takes(took(by), on_its_planes);
    }
}
