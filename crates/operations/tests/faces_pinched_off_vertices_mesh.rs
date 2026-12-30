//! Meshes of solids with a plane face pinched away from its vertices: a hole
//! or a notch touches a side of the face, or stops a hair short of it.

#![allow(missing_docs, clippy::unwrap_used)]

use std::collections::HashMap;
use std::f64::consts::FRAC_PI_4;

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::surfaces::CylindricalSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::{face_area, solid_volume};
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{
    TriangleMesh, tessellate, tessellate_solid, tessellate_solid_with_tolerance,
};
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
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
    solids.map(|solid| posed_one(topo, pose, solid))
}

fn posed_one(topo: &mut Topology, pose: usize, solid: SolidId) -> SolidId {
    let at = Point3::new(0.3, 0.0, 0.0);
    let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::rotation_y(0.3);
    match pose {
        0 => solid,
        1 => {
            transform_solid(topo, solid, &turn).unwrap();
            solid
        }
        2 => mirror(topo, solid, at, Vec3::new(1.0, 0.2, 0.1)).unwrap(),
        _ => mirror(topo, solid, at, Vec3::new(0.3, 0.9, 0.2)).unwrap(),
    }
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
    assert_meshes_closed_touching(topo, solid, within, 1, case);
}

/// As [`assert_meshes_closed`], the walls touching along up to `touches` lines.
fn assert_meshes_closed_touching(
    topo: &Topology,
    solid: SolidId,
    within: f64,
    touches: usize,
    case: &str,
) {
    let volume = solid_volume(topo, solid, 1e-3).unwrap();
    assert_meshes_hold(topo, solid, (volume, within), touches, case);
}

/// As [`assert_meshes_closed_touching`], for a solid of a known volume.
fn assert_meshes_hold(
    topo: &Topology,
    solid: SolidId,
    (volume, within): (f64, f64),
    touches: usize,
    case: &str,
) {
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
        assert!(
            shared <= touches,
            "{case} at {deflection}: {shared} touch lines"
        );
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

/// The polygon through `corners` of the plane `z = 0`, under `turn`.
fn polygon(topo: &mut Topology, turn: Mat4, corners: &[(f64, f64)]) -> FaceId {
    let corners: Vec<_> = corners
        .iter()
        .map(|&(x, y)| topo.add_vertex(Vertex::new(turn.mul_point(Point3::new(x, y, 0.0)), 1e-7)))
        .collect();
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
    ];
    polygon(topo, turn, &corners)
}

/// The extrusion's wall on the notched plate's bottom side is whole, so it has
/// a mesh vertex under the notch's point only where the side shares it. The
/// side stays straight there, so the mesh holds the gap too.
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
                assert_eq!(most, Some(2), "{case}: uses of one mesh edge");
                let want = 3.0f64.mul_add(gap, 170.0);
                let meshed: f64 = mesh
                    .indices
                    .chunks(3)
                    .map(|t| {
                        let [a, b, c] = [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]);
                        0.5 * (b - a).cross(c - a).length()
                    })
                    .sum();
                // A side bent to the notch's point leaves out the sliver of 10
                // times the gap under it.
                let within = 10.0f64.mul_add(gap, 1e-9);
                assert!((meshed - want).abs() < within, "{case}: meshed {meshed}");
                let area = face_area(&topo, plate, 1e-3).unwrap();
                assert!((area - want).abs() < 1e-9, "{case}: {area}");
                let solid = extrude(&mut topo, plate, turned_plane(turn).1, 5.0).unwrap();
                assert_meshes_closed(&topo, solid, 1e-9, &case);
            }
        }
    }
}

/// A triangle is meshed as it is, so the side that its far corner lies beside
/// stays whole: broken there, the triangle folded on to itself and the prism's
/// two ends were left out.
#[test]
fn a_prism_on_a_thin_triangle_keeps_its_ends() {
    for turn in turns() {
        for height in [3e-5, 1e-5, 2e-6] {
            let mut topo = Topology::new();
            let end = polygon(&mut topo, turn, &[(0.0, 0.0), (20.0, 0.0), (10.0, height)]);
            let prism = extrude(&mut topo, end, turned_plane(turn).1, 5.0).unwrap();
            assert_meshes_closed(&topo, prism, 1e-5, &format!("height {height}"));
        }
    }
}

/// Only the first notch's point lies within the band of the whole side. Each
/// of the others lies within the band of the part that the one before leaves.
#[test]
fn a_side_bent_to_one_notch_takes_the_next_one_s_point() {
    let corners = [
        (0.0, 0.0),
        (20.0, 0.0),
        (20.0, 10.0),
        (3.4, 10.0),
        (3.0, 5.1e-5),
        (2.6, 10.0),
        (2.4, 10.0),
        (2.0, 3.7e-5),
        (1.6, 10.0),
        (1.4, 10.0),
        (1.0, 1.95e-5),
        (0.6, 10.0),
        (0.0, 10.0),
    ];
    for (k, turn) in turns().into_iter().enumerate() {
        let mut topo = Topology::new();
        let plate = polygon(&mut topo, turn, &corners);
        let solid = extrude(&mut topo, plate, turned_plane(turn).1, 5.0).unwrap();
        assert_meshes_closed_touching(&topo, solid, 1e-5, 3, &format!("turn {k}"));
    }
}

/// A circle about `(x, 0)` under `turn`, its vertex at the angle `seam`.
fn round_wire(topo: &mut Topology, turn: Mat4, (x, radius, seam): (f64, f64, f64)) -> WireId {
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
}

/// A rounding error between the hole's sample at the touch and the disc's rim
/// is no clearance: the rim was refined to pass it, up to 2e8 samples, past
/// the mesher's limit.
#[test]
fn a_disc_whose_hole_touches_its_rim_meshes() {
    for k in 0..12 {
        let turn = Mat4::rotation_x(0.3 * f64::from(k)) * Mat4::rotation_z(0.7 * f64::from(k));
        for seam in [0.0, 0.3] {
            let mut topo = Topology::new();
            let rim = round_wire(&mut topo, turn, (0.0, 10.0, seam));
            let hole = round_wire(&mut topo, turn, (7.0, 3.0, 2.0 * seam));
            let (plane, up) = turned_plane(turn);
            let disc = topo.add_face(Face::new(rim, vec![hole], plane));
            let solid = extrude(&mut topo, disc, up, 5.0).unwrap();
            assert_meshes_closed(&topo, solid, 0.02, &format!("turn {k}, seam {seam}"));
        }
    }
}

/// The hole's nearest point to the rim lies 9e-7 round it from the rim's
/// vertex, and 4e-7 off it. The splice gives the rim no point that near its
/// end, and refined to pass it, the rim takes 15,000 samples.
#[test]
fn a_rim_takes_a_hole_s_point_beside_its_vertex() {
    let mut topo = Topology::new();
    let turn = Mat4::identity();
    let rim = round_wire(&mut topo, turn, (0.0, 10.0, 9e-8));
    let hole = round_wire(&mut topo, turn, (5.0 - 4e-7, 5.0, 0.0));
    let (plane, up) = turned_plane(turn);
    let disc = topo.add_face(Face::new(rim, vec![hole], plane));
    let solid = extrude(&mut topo, disc, up, 5.0).unwrap();
    let mesh = tessellate_solid_with_tolerance(&topo, solid, 10.0, 2.0).unwrap();
    for (edge, (up, down)) in edge_uses(&mesh) {
        assert_eq!((up, down), (1, 1), "{edge:?}");
    }
    let points = mesh.positions.len();
    assert!(points < 100, "{points} points");
}

/// A disc of radius 10 with a round hole, 5 high, under `turn`. Each wall is
/// bounded by its two rims alone, with no seam, and each rim's circle starts
/// `frame` round from the rim's vertex, where no sample falls.
fn seamless_ring(
    topo: &mut Topology,
    turn: Mat4,
    (hole_x, hole_radius): (f64, f64),
    vertices: (f64, f64),
    frames: (f64, f64),
) -> SolidId {
    let at = |x: f64, y: f64, z: f64| turn.mul_point(Point3::new(x, y, z));
    let o = at(0.0, 0.0, 0.0);
    let along = |x: f64, y: f64, z: f64| at(x, y, z) - o;
    let up = along(0.0, 0.0, 1.0);
    let mut rim = |x: f64, radius: f64, vertex: f64, frame: f64, z: f64| {
        let start = vertex + frame;
        let circle = Circle3D::with_axes(
            at(x, 0.0, z),
            up,
            radius,
            along(start.cos(), start.sin(), 0.0),
            along(-start.sin(), start.cos(), 0.0),
        )
        .unwrap();
        let on = Vertex::new(circle.evaluate(-frame), 1e-7);
        let on = topo.add_vertex(on);
        topo.add_edge(Edge::new(on, on, EdgeCurve::Circle(circle)))
    };
    let outer = [0.0, 5.0].map(|z| rim(0.0, 10.0, vertices.0, frames.0, z));
    let inner = [0.0, 5.0].map(|z| rim(hole_x, hole_radius, vertices.1, frames.1, z));
    let mut wire = |edge, forward| {
        let edge = OrientedEdge::new(edge, forward);
        topo.add_wire(Wire::new(vec![edge], true).unwrap())
    };
    let walls = [
        (wire(outer[0], true), wire(outer[1], false), 0.0, 10.0),
        (
            wire(inner[0], true),
            wire(inner[1], false),
            hole_x,
            hole_radius,
        ),
    ];
    let caps = [
        (wire(outer[0], false), wire(inner[0], true), -1.0, 0.0),
        (wire(outer[1], true), wire(inner[1], false), 1.0, 5.0),
    ];
    let mut faces = Vec::new();
    for (k, (low, high, x, radius)) in walls.into_iter().enumerate() {
        let wall = CylindricalSurface::new(at(x, 0.0, 0.0), up, radius).unwrap();
        let wall = FaceSurface::Cylinder(wall);
        faces.push(topo.add_face(if k == 0 {
            Face::new(low, vec![high], wall)
        } else {
            Face::new_reversed(low, vec![high], wall)
        }));
    }
    for (rim, hole, way, z) in caps {
        let normal = up * way;
        let d = normal.dot(at(0.0, 0.0, z) - Point3::new(0.0, 0.0, 0.0));
        faces.push(topo.add_face(Face::new(rim, vec![hole], FaceSurface::Plane { normal, d })));
    }
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, Vec::new()))
}

/// The rim's own samples can miss its vertex, so a hole's sample that welds to
/// the vertex, or lies a hair from it, is no sample of the rim's. Read as a
/// clearance, the hair asked for 2e8 samples.
#[test]
fn a_hole_touching_a_rim_beside_its_vertex_meshes_closed() {
    for k in 0..3 {
        let turn = Mat4::rotation_x(0.3 * f64::from(k)) * Mat4::rotation_z(0.7 * f64::from(k));
        for gap in [0.0, 1e-6] {
            for vertex in [0.0, 5e-8] {
                for frames in [(0.0, 0.0), (1.0, 0.0), (1.0, 0.7)] {
                    let mut topo = Topology::new();
                    let hole = (7.0 - gap, 3.0);
                    let solid = seamless_ring(&mut topo, turn, hole, (vertex, 0.0), frames);
                    let case = format!("turn {k}, gap {gap}, vertex {vertex}, frames {frames:?}");
                    let volume = 5.0 * 91.0 * std::f64::consts::PI;
                    assert_meshes_hold(&topo, solid, (volume, 0.02), 3, &case);
                }
            }
        }
    }
}

/// A side broken at the corner it passes folded the thin end on to itself, and
/// the prism's two ends were left out.
#[test]
fn a_prism_on_a_thin_outline_keeps_its_ends() {
    for turn in turns() {
        for corners in [
            [(0.0, 0.0), (20.0, 0.0), (11.0, 1e-5), (9.0, 1e-5)],
            // A triangle with a fourth point on its long side.
            [(0.0, 0.0), (7.0, 0.0), (20.0, 0.0), (10.0, 1e-5)],
        ] {
            let mut topo = Topology::new();
            let end = polygon(&mut topo, turn, &corners);
            let prism = extrude(&mut topo, end, turned_plane(turn).1, 5.0).unwrap();
            assert_meshes_closed(&topo, prism, 1e-5, &format!("{corners:?}"));
        }
    }
}

/// One spline runs both the side and the notch over it, so the notch's point
/// is a sample of the edge whose chord it lies beside.
#[test]
fn a_spline_outline_that_passes_its_own_notch_meshes_closed() {
    for turn in turns() {
        for gap in [3e-6, 1e-5] {
            let mut topo = Topology::new();
            let corners = [
                (0.0, 10.0),
                (0.0, 5.0),
                (0.0, 0.0),
                (20.0, 0.0),
                (20.0, 5.0),
                (20.0, 10.0),
                (13.0, 10.0),
                (10.0, gap),
                (7.0, 10.0),
            ]
            .map(|(x, y)| turn.mul_point(Point3::new(x, y, 0.0)));
            let knots = [0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 8.0];
            let spline =
                NurbsCurve::new(1, knots.to_vec(), corners.to_vec(), vec![1.0; 9]).unwrap();
            let [first, last] =
                [corners[0], corners[8]].map(|corner| topo.add_vertex(Vertex::new(corner, 1e-7)));
            let round = topo.add_edge(Edge::new(first, last, EdgeCurve::NurbsCurve(spline)));
            let back = topo.add_edge(Edge::new(last, first, EdgeCurve::Line));
            let edges = [round, back].map(|edge| OrientedEdge::new(edge, true));
            let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
            let plate = topo.add_face(Face::new(wire, Vec::new(), turned_plane(turn).0));
            let solid = extrude(&mut topo, plate, turned_plane(turn).1, 5.0).unwrap();
            assert_meshes_closed(&topo, solid, 1e-9, &format!("gap {gap}"));
        }
    }
}

/// A three-sided hole touches a disc's rim with one corner and stops a
/// hundredth short of it with another: the rim still bends round the second,
/// so the disc's mesh is the rim's own outline less the hole.
#[test]
fn a_hole_touching_a_rim_with_one_corner_stays_clear_with_another() {
    const TOUCH: f64 = 10.0 - 5e-8;
    for step in 0..12 {
        let mut topo = Topology::new();
        let seam = 0.013 + 0.0342 * f64::from(step);
        let rim = round_wire(&mut topo, Mat4::identity(), (0.0, 10.0, seam));
        let corners = [(0.0, TOUCH), (9.99, 0.0), (0.0, 8.0)];
        let hole = polygon(&mut topo, Mat4::identity(), &corners);
        let hole = topo.face(hole).unwrap().outer_wire();
        let up = Vec3::new(0.0, 0.0, 1.0);
        let disc = topo.add_face(Face::new(
            rim,
            vec![hole],
            FaceSurface::Plane { normal: up, d: 0.0 },
        ));
        let plate = extrude(&mut topo, disc, up, 1.0).unwrap();
        for deflection in [0.5, 0.1, 0.01] {
            let what = format!("seam {seam}, deflection {deflection}");
            let mesh = tessellate_solid(&topo, plate, deflection).unwrap();
            let on_top = |p: &Point3| (p.z() - 1.0).abs() < 1e-9;
            let mut covered = 0.0;
            for t in mesh.indices.chunks(3) {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]);
                if [a, b, c].iter().all(on_top) {
                    covered += 0.5 * (b - a).cross(c - a).length();
                }
            }
            let mut turns: Vec<f64> = mesh
                .positions
                .iter()
                .filter(|p| on_top(p) && p.x().hypot(p.y()) > 9.999)
                .map(|p| p.y().atan2(p.x()))
                .collect();
            turns.sort_by(f64::total_cmp);
            turns.dedup_by(|a, b| (*a - *b).abs() < 1e-7);
            let outline: f64 = (0..turns.len())
                .map(|k| 50.0 * (turns[(k + 1) % turns.len()] - turns[k]).sin())
                .sum();
            let want = outline - 0.5 * 9.99 * (TOUCH - 8.0);
            assert!(
                (covered - want).abs() < 1e-5,
                "{what}: the mesh covers {covered}, the disc {want}"
            );
            assert!(mesh.indices.len() < 6000, "{what}: {}", mesh.indices.len());
        }
    }
}

/// A file's edge can end off its vertex, within the vertex's tolerance. The
/// curve's end then lies beside the next edge's last chord, on the faces the
/// two share, and it is that chord's own corner: the face is not pinched there.
#[test]
fn an_edge_that_ends_short_of_its_corner_beside_the_next_edge_meshes_closed() {
    for short in [2e-5, 1e-3, 8e-3] {
        for beside in [-4e-6, 0.0, 4e-6] {
            for pose in 0..4 {
                let mut topo = Topology::new();
                let block = make_box(&mut topo, 20.0, 10.0, 5.0).unwrap();
                // Both long edges of the wall y = 10 stop at y = 10 - short.
                for edge in solid_edges(&topo, block).unwrap() {
                    let data = topo.edge(edge).unwrap();
                    let (start, end) = (data.start(), data.end());
                    let [a, b] = [start, end].map(|v| topo.vertex(v).unwrap().point());
                    if a.y().min(b.y()) < 9.0 || (a.x() - b.x()).abs() < 1.0 {
                        continue;
                    }
                    let off = |p: Point3| {
                        if p.x() < 1.0 {
                            Point3::new(beside, p.y() - short, p.z())
                        } else {
                            p
                        }
                    };
                    let line = NurbsCurve::new(
                        1,
                        vec![0.0, 0.0, 1.0, 1.0],
                        vec![off(a), off(b)],
                        vec![1.0; 2],
                    );
                    let edge = topo.edge_mut(edge).unwrap();
                    edge.set_curve(EdgeCurve::NurbsCurve(line.unwrap()));
                    let corner = if a.x() < 1.0 { start } else { end };
                    topo.vertex_mut(corner).unwrap().set_tolerance(1.1 * short);
                }
                let block = posed_one(&mut topo, pose, block);
                let case = format!("short {short}, beside {beside}, pose {pose}");
                assert_meshes_hold(&topo, block, (1000.0, 1e-3), 0, &case);
            }
        }
    }
}
