//! Meshes of solids with a plane face pinched away from its vertices: a hole
//! or a notch touches a side of the face, or stops a hair short of it.

#![allow(missing_docs, clippy::unwrap_used)]

use std::collections::HashMap;
use std::f64::consts::FRAC_PI_4;

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::{face_area, solid_volume};
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{TriangleMesh, tessellate, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

fn exact_cut(topo: &mut Topology, solid: SolidId, tool: SolidId) -> SolidId {
    let opts = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, BooleanOp::Cut, solid, tool, opts).unwrap()
}

/// Turns (1) or mirrors (2, 3) both solids, or leaves them upright.
fn posed(topo: &mut Topology, pose: usize, solids: [SolidId; 2]) -> [SolidId; 2] {
    let at = Point3::new(0.3, 0.0, 0.0);
    let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::rotation_y(0.3);
    solids.map(|solid| match pose {
        0 => solid,
        1 => {
            transform_solid(topo, solid, &turn).unwrap();
            solid
        }
        2 => mirror(topo, solid, at, Vec3::new(1.0, 0.2, 0.1)).unwrap(),
        _ => mirror(topo, solid, at, Vec3::new(0.3, 0.9, 0.2)).unwrap(),
    })
}

/// How many triangles run each mesh edge, up and down its vertex order.
fn edge_uses(mesh: &TriangleMesh) -> HashMap<(u32, u32), (usize, usize)> {
    let mut uses: HashMap<(u32, u32), (usize, usize)> = HashMap::new();
    for t in mesh.indices.chunks(3) {
        for (from, to) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let both = uses.entry((from.min(to), from.max(to))).or_default();
            if from < to {
                both.0 += 1;
            } else {
                both.1 += 1;
            }
        }
    }
    uses
}

/// Meshes `solid` at three deflections: each mesh edge is used once in each
/// direction, except that a line where two walls touch can be used twice, and
/// the mesh holds the solid's volume to `within` of it.
fn assert_meshes_closed(topo: &Topology, solid: SolidId, within: f64, case: &str) {
    let volume = solid_volume(topo, solid, 1e-3).unwrap();
    for deflection in [0.1, 0.01, 0.001] {
        let mesh = tessellate_solid(topo, solid, deflection).unwrap();
        let mut meshed = 0.0;
        for t in mesh.indices.chunks(3) {
            let [a, b, c] =
                [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize] - Point3::new(0.0, 0.0, 0.0));
            meshed += a.dot(b.cross(c)) / 6.0;
        }
        let uses = edge_uses(&mesh);
        let open = uses.values().filter(|&&(up, down)| up != down).count();
        assert_eq!(open, 0, "{case} at {deflection}: open mesh edges");
        let shared = uses.values().filter(|&&(up, _)| up > 1).count();
        assert!(shared <= 1, "{case} at {deflection}: {shared} touch lines");
        assert!(
            (meshed - volume).abs() < within * volume,
            "{case} at {deflection}: {meshed} for {volume}"
        );
    }
}

/// The triangulation runs a chord through a vertex within a millionth of the
/// chord's length of it, so the top alone broke its side at the hole's
/// corner, and the mesh opened between the top and the side.
#[test]
fn a_square_hole_whose_corner_stops_by_a_side_meshes_closed() {
    for gap in [0.0, 1e-6, 1e-5, 3e-5, 1e-4] {
        for pose in 0..4 {
            let mut topo = Topology::new();
            let block = make_box(&mut topo, 20.0, 20.0, 10.0).unwrap();
            let tool = make_box(&mut topo, 2.0, 2.0, 10.0).unwrap();
            let place = Mat4::translation(20.0 - 2.0_f64.sqrt() - gap, 11.3, 4.0)
                * Mat4::rotation_z(FRAC_PI_4)
                * Mat4::translation(-1.0, -1.0, 0.0);
            transform_solid(&mut topo, tool, &place).unwrap();
            let [block, tool] = posed(&mut topo, pose, [block, tool]);
            let cut = exact_cut(&mut topo, block, tool);
            assert_meshes_closed(&topo, cut, 1e-6, &format!("gap {gap}, pose {pose}"));
        }
    }
}

#[test]
fn a_round_hole_that_stops_by_a_side_meshes_closed() {
    for gap in [0.0, 1e-5, 1e-4] {
        for seam in [0.0, 1.0, 2.5] {
            for pose in 0..4 {
                let mut topo = Topology::new();
                let block = make_box(&mut topo, 20.0, 20.0, 10.0).unwrap();
                let tool = make_cylinder(&mut topo, 1.0, 10.0).unwrap();
                let place = Mat4::translation(19.0 - gap, 11.3, 4.0) * Mat4::rotation_z(seam);
                transform_solid(&mut topo, tool, &place).unwrap();
                let [block, tool] = posed(&mut topo, pose, [block, tool]);
                let cut = exact_cut(&mut topo, block, tool);
                let case = format!("gap {gap}, seam {seam}, pose {pose}");
                assert_meshes_closed(&topo, cut, 1e-3, &case);
            }
        }
    }
}

/// The hole's rim in the slanted top is an ellipse, and it touches the top's
/// lower or upper edge at a sample of its own.
#[test]
fn a_hole_touching_an_edge_of_a_slanted_top_meshes_closed() {
    for x in [9.0, -9.0] {
        for pose in 0..4 {
            let mut topo = Topology::new();
            let lean = Mat4::translation(0.0, 0.0, 5.0)
                * Mat4::rotation_y(0.5)
                * Mat4::translation(-30.0, -30.0, 0.0);
            let block = make_box(&mut topo, 20.0, 20.0, 30.0).unwrap();
            let low = Mat4::translation(-10.0, -10.0, -10.0);
            transform_solid(&mut topo, block, &low).unwrap();
            let rod = make_cylinder(&mut topo, 1.0, 30.0).unwrap();
            transform_solid(&mut topo, rod, &Mat4::translation(x, 0.0, -8.0)).unwrap();
            let [part, pin] = [block, rod].map(|solid| {
                let above = make_box(&mut topo, 60.0, 60.0, 60.0).unwrap();
                transform_solid(&mut topo, above, &lean).unwrap();
                exact_cut(&mut topo, solid, above)
            });
            let [part, pin] = posed(&mut topo, pose, [part, pin]);
            let cut = exact_cut(&mut topo, part, pin);
            assert_meshes_closed(&topo, cut, 1e-3, &format!("x {x}, pose {pose}"));
        }
    }
}

fn turns() -> [Mat4; 4] {
    [
        Mat4::identity(),
        Mat4::rotation_z(0.7),
        Mat4::translation(0.3, 0.1, -0.7) * Mat4::rotation_x(0.4) * Mat4::rotation_y(0.3),
        Mat4::rotation_x(1.1) * Mat4::rotation_z(2.0),
    ]
}

/// The plane of `z = 0` under `turn`, and which way it faces.
fn turned_plane(turn: Mat4) -> (FaceSurface, Vec3) {
    let origin = turn.mul_point(Point3::new(0.0, 0.0, 0.0));
    let normal = turn.mul_point(Point3::new(0.0, 0.0, 1.0)) - origin;
    let d = normal.dot(origin - Point3::new(0.0, 0.0, 0.0));
    (FaceSurface::Plane { normal, d }, normal)
}

/// A 20 x 10 plate, its top side notched by a V whose point stops `gap` short
/// of its bottom side, or touches it.
fn plate_pinched_by_a_notch(topo: &mut Topology, turn: Mat4, x: f64, gap: f64) -> FaceId {
    let corners = [
        (0.0, 0.0),
        (20.0, 0.0),
        (20.0, 10.0),
        (x + 3.0, 10.0),
        (x, gap),
        (x - 3.0, 10.0),
        (0.0, 10.0),
    ]
    .map(|(x, y)| topo.add_vertex(Vertex::new(turn.mul_point(Point3::new(x, y, 0.0)), 1e-7)));
    let edges = (0..corners.len())
        .map(|i| {
            let to = corners[(i + 1) % corners.len()];
            let side = Edge::new(corners[i], to, EdgeCurve::Line);
            OrientedEdge::new(topo.add_edge(side), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    topo.add_face(Face::new(wire, Vec::new(), turned_plane(turn).0))
}

/// The extrusion's wall on the notched plate's bottom side is whole, so it has
/// a mesh vertex at the notch's point only where the side shares it.
#[test]
fn a_plate_whose_notch_reaches_its_far_side_meshes_closed() {
    for turn in turns() {
        for x in [10.0, 7.3, 12.77] {
            for gap in [0.0, 1e-6, 1e-5, 1e-4] {
                let case = format!("x {x}, gap {gap}");
                let mut topo = Topology::new();
                let plate = plate_pinched_by_a_notch(&mut topo, turn, x, gap);
                let mesh = tessellate(&topo, plate, 0.01).unwrap();
                let most = edge_uses(&mesh).values().map(|n| n.0 + n.1).max();
                assert!(most <= Some(2), "{case}: {most:?} uses of one mesh edge");
                let area = face_area(&topo, plate, 1e-3).unwrap();
                assert!(
                    (area - 3.0f64.mul_add(gap, 170.0)).abs() < 1e-9,
                    "{case}: {area}"
                );
                let solid = extrude(&mut topo, plate, turned_plane(turn).1, 5.0).unwrap();
                assert_meshes_closed(&topo, solid, 1e-5, &case);
            }
        }
    }
}

/// A rounding error between the hole's sample at the touch and the disc's rim
/// is no clearance: the rim was refined to pass it, up to 2e8 samples, past
/// the mesher's limit.
#[test]
fn a_disc_whose_hole_touches_its_rim_meshes() {
    let wire = |topo: &mut Topology, turn: Mat4, (x, radius, seam): (f64, f64, f64)| -> WireId {
        let at = |x: f64, y: f64, z: f64| turn.mul_point(Point3::new(x, y, z));
        let o = at(0.0, 0.0, 0.0);
        let circle = Circle3D::with_axes(
            at(x, 0.0, 0.0),
            at(0.0, 0.0, 1.0) - o,
            radius,
            at(seam.cos(), seam.sin(), 0.0) - o,
            at(-seam.sin(), seam.cos(), 0.0) - o,
        )
        .unwrap();
        let start = topo.add_vertex(Vertex::new(circle.evaluate(0.0), 1e-7));
        let rim = topo.add_edge(Edge::new(start, start, EdgeCurve::Circle(circle)));
        topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap())
    };
    for k in 0..12 {
        let turn = Mat4::rotation_x(0.3 * f64::from(k)) * Mat4::rotation_z(0.7 * f64::from(k));
        for seam in [0.0, 0.3] {
            let mut topo = Topology::new();
            let rim = wire(&mut topo, turn, (0.0, 10.0, seam));
            let hole = wire(&mut topo, turn, (7.0, 3.0, 2.0 * seam));
            let (plane, up) = turned_plane(turn);
            let disc = topo.add_face(Face::new(rim, vec![hole], plane));
            let solid = extrude(&mut topo, disc, up, 5.0).unwrap();
            assert_meshes_closed(&topo, solid, 0.02, &format!("turn {k}, seam {seam}"));
        }
    }
}
