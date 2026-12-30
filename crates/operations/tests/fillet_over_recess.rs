//! A pocket whose mouth reaches under the round of an edge beside it.
//!
//! The pocket's sides slope, and its mouth comes within `NEAR` of the edge,
//! less than the round's radius: the round's contact with the top runs into
//! the mouth. The mouth is a hole in one level top, or straddles a crease
//! running back from the edge, the top falling away to one side of it: then
//! both pieces of the edge are rounded, and hand over inside the mouth. The
//! pocket's edges are lines, or the same lines as B-splines, as a loft
//! writes them.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::loft::loft;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

const LENGTH: f64 = 120.0;
const DEPTH: f64 = 60.0;
const HEIGHT: f64 = 40.0;
const R: f64 = 10.0;
/// How deep the pocket is, and how far its mouth is from the edge.
const POCKET: f64 = 8.0;
const NEAR: f64 = 6.0;
/// How long the mouth is along the edge, and how far across.
const MOUTH: (f64, f64) = (40.0, 28.0);
/// How far a side leans in, for each unit down.
const LEAN: f64 = 0.75;
/// Where along the edge the crease is, and the turn across it in degrees.
const CREASE: f64 = 60.0;
const FALL: f64 = 1.5;

fn cut(topo: &mut Topology, a: SolidId, b: SolidId) -> SolidId {
    let exact = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, BooleanOp::Cut, a, b, exact).unwrap()
}

/// How the pocket's sides and edges are written.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Sides {
    Planes,
    /// B-spline patches between lines.
    Patches,
    /// B-spline patches between straight B-splines.
    PatchesAndEdges,
}

/// The block with its pocket.
fn part(topo: &mut Topology, creased: bool, sides: Sides) -> SolidId {
    let mut block = make_box(topo, LENGTH, DEPTH, HEIGHT).unwrap();
    if creased {
        let above = make_box(topo, 1000.0, 500.0, 200.0).unwrap();
        let turn = Mat4::rotation_y(FALL.to_radians());
        let place = Mat4::translation(CREASE, -100.0, HEIGHT);
        transform_solid(topo, above, &(place * turn)).unwrap();
        block = cut(topo, block, above);
    }
    // The pocket's section at a height, its sides run on past the mouth.
    let mut section = |z: f64| {
        let grow = LEAN * (z - HEIGHT);
        let (x0, x1) = (40.0 - grow, 40.0 + MOUTH.0 + grow);
        let (y0, y1) = (NEAR - grow, NEAR + MOUTH.1 + grow);
        let ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
        make_planar_face(topo, &ring.map(|(x, y)| Point3::new(x, y, z)), 1e-7).unwrap()
    };
    let sections = [section(HEIGHT - POCKET), section(HEIGHT + 6.0)];
    let tool = loft(topo, &sections).unwrap();
    if sides != Sides::Planes {
        for face in solid_faces(topo, tool).unwrap() {
            let data = topo.face(face).unwrap();
            let normal = data.effective_plane_normal().unwrap();
            if normal.z().abs() > 0.99 {
                continue;
            }
            let normal = if data.is_reversed() { -normal } else { normal };
            let edges = topo.wire(data.outer_wire()).unwrap().edges();
            let mut at: Vec<Point3> = edges
                .iter()
                .map(|oe| topo.edge(oe.edge()).unwrap())
                .flat_map(|e| [e.start(), e.end()])
                .map(|v| topo.vertex(v).unwrap().point())
                .collect();
            at.sort_by(|p, q| {
                let key = |p: &Point3| (p.z(), p.x() + 3.0 * p.y());
                key(p).partial_cmp(&key(q)).unwrap()
            });
            at.dedup_by(|p, q| (*p - *q).length() < 1e-9);
            let mut net = vec![vec![at[0], at[1]], vec![at[2], at[3]]];
            if (at[1] - at[0]).cross(at[2] - at[0]).dot(normal) > 0.0 {
                for row in &mut net {
                    row.reverse();
                }
            }
            let ends = vec![0.0, 0.0, 1.0, 1.0];
            let patch =
                NurbsSurface::new(1, 1, ends.clone(), ends, net, vec![vec![1.0; 2]; 2]).unwrap();
            topo.face_mut(face)
                .unwrap()
                .set_surface(FaceSurface::Nurbs(patch));
        }
    }
    assert!(validate_solid(topo, tool).unwrap().is_valid());
    let part = cut(topo, block, tool);
    if sides == Sides::PatchesAndEdges {
        // The pocket's edges running down from its mouth, each a B-spline
        // that runs on past both ends of its edge.
        let corners: Vec<(EdgeId, Point3, Point3)> = solid_edges(topo, part)
            .unwrap()
            .into_iter()
            .map(|edge| {
                let e = topo.edge(edge).unwrap();
                let [a, b] = [e.start(), e.end()].map(|v| topo.vertex(v).unwrap().point());
                (edge, a, b)
            })
            .filter(|&(_, a, b)| {
                let run = b - a;
                (run.z().abs() - POCKET).abs() < 1.5 && run.x().abs() > 1.0
            })
            .collect();
        assert_eq!(corners.len(), 4);
        for (edge, a, b) in corners {
            let at = |k: i32| a + (b - a) * (f64::from(k) / 3.0);
            let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
            let line = NurbsCurve::new(3, knots, [-1, 1, 2, 4].map(at).to_vec(), vec![1.0; 4]);
            topo.edge_mut(edge)
                .unwrap()
                .set_curve(EdgeCurve::NurbsCurve(line.unwrap()));
        }
        assert!(validate_solid(topo, part).unwrap().is_valid());
    }
    part
}

/// The front's top edge, in one piece or two, on the part as built or mirrored in `x`.
fn front_top_edges(topo: &Topology, solid: SolidId) -> Vec<EdgeId> {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            [edge.start(), edge.end()].iter().all(|&v| {
                let p = topo.vertex(v).unwrap().point();
                p.y().abs() < 1e-6 && p.z() > HEIGHT / 2.0
            })
        })
        .collect()
}

/// What the rounds take off the part: what stands over them and is not in the
/// pocket already, summed over the top by the midpoint rule.
fn taken_off(creased: bool) -> f64 {
    const ALONG: u32 = 1200;
    const ACROSS: u32 = 1000;
    let step = (LENGTH / f64::from(ALONG), R / f64::from(ACROSS));
    let fall = if creased { FALL.to_radians() } else { 0.0 };
    let mut sum = 0.0;
    for j in 0..ACROSS {
        let y = (f64::from(j) + 0.5) * step.1;
        // How far the round lies under a top, square to it.
        let under = R - (R * R - (R - y) * (R - y)).sqrt();
        for i in 0..ALONG {
            let x = (f64::from(i) + 0.5) * step.0;
            let falling = HEIGHT - (x - CREASE) * fall.tan();
            let top = falling.min(HEIGHT);
            let round = (HEIGHT - under).min(falling - under / fall.cos());
            let pocket = [y - NEAR, x - 40.0, 40.0 + MOUTH.0 - x]
                .iter()
                .map(|inside| HEIGHT - inside / LEAN)
                .fold(HEIGHT - POCKET, f64::max);
            sum += (top.min(pocket) - round).max(0.0);
        }
    }
    sum * step.0 * step.1
}

fn check(creased: bool, sides: Sides) {
    for pose in ["as built", "turned", "mirrored"] {
        let case = format!("creased {creased}, {sides:?}, {pose}");
        let mut topo = Topology::new();
        let mut solid = part(&mut topo, creased, sides);
        if pose == "mirrored" {
            let (at, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
            solid = mirror(&mut topo, solid, at, normal).unwrap();
        }
        let edges = front_top_edges(&topo, solid);
        assert_eq!(edges.len(), if creased { 2 } else { 1 }, "{case}");
        if pose == "turned" {
            let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
            transform_solid(&mut topo, solid, &turn).unwrap();
        }
        let before = solid_volume(&topo, solid, 0.01).unwrap();
        let faces = solid_faces(&topo, solid).unwrap().len();
        let result = fillet_v2(&mut topo, solid, &edges, R).expect(&case);
        assert!(result.failed.is_empty(), "{case}: {:?}", result.failed);
        let rounded = result.solid;
        let report = validate_solid(&topo, rounded).unwrap();
        assert!(report.is_valid(), "{case}: {:?}", report.issues);
        let mesh = tessellate_solid(&topo, rounded, 0.05).unwrap();
        assert!(is_watertight(&mesh), "{case}: open mesh");
        let after = solid_faces(&topo, rounded).unwrap().len();
        assert_eq!(after, faces + edges.len(), "{case}: a face for each round");
        let taken = before - solid_volume(&topo, rounded, 0.01).unwrap();
        let expected = taken_off(creased);
        assert!(
            (taken - expected).abs() < 1e-3 * expected,
            "{case}: took off {taken}, expected {expected}"
        );
    }
}

#[test]
fn a_pocket_in_one_face() {
    check(false, Sides::Planes);
}

#[test]
fn a_pocket_across_a_crease() {
    check(true, Sides::Planes);
}

#[test]
fn a_pocket_with_spline_sides() {
    check(false, Sides::Patches);
}

#[test]
fn a_pocket_with_spline_sides_across_a_crease() {
    check(true, Sides::Patches);
}

#[test]
fn a_pocket_with_straight_spline_edges() {
    check(false, Sides::PatchesAndEdges);
}

#[test]
fn a_pocket_with_straight_spline_edges_across_a_crease() {
    check(true, Sides::PatchesAndEdges);
}
