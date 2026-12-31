//! A leaning rod cut away just past its axis, sunk into a block's rounded
//! edge.
//!
//! The rod's wall runs a hair over half round it between two ellipse arcs,
//! each longer than half a turn, and the block's top and its round cut the
//! wall between them.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::curves::Ellipse3D;
use brepkit_math::mat::Mat4;
use brepkit_math::surfaces::CylindricalSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const RADIUS: f64 = 2.5;
const LEAN: f64 = 0.52;
/// The piece's height over and under the block's top.
const HALF: f64 = 1.0;
/// The block's side beside the rod, and the round along its top.
const SIDE: f64 = 5.0;
const ROUND: f64 = 3.0;

fn exact(topo: &mut Topology, op: BooleanOp, a: SolidId, b: SolidId) -> SolidId {
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, op, a, b, options).unwrap()
}

/// A box about `x = 0`, `y` from `y0` to `y1` and `z` from `z0` to `z1`.
fn slab(topo: &mut Topology, y0: f64, y1: f64, z0: f64, z1: f64) -> SolidId {
    let solid = make_box(topo, 20.0, y1 - y0, z1 - z0).unwrap();
    let place = Mat4::translation(-10.0, y0, z0);
    transform_solid(topo, solid, &place).unwrap();
    solid
}

/// The rod from `past` its axis to its far side, over and under the top: its
/// wall's two arcs are one edge each.
fn half_rod(topo: &mut Topology, past: f64) -> SolidId {
    let side = (RADIUS * RADIUS - past * past).sqrt() / LEAN.cos();
    let slant = Vec3::new(LEAN.tan(), 0.0, 1.0);
    let up = Vec3::new(0.0, 0.0, 1.0);
    let mut ends = Vec::new();
    for z in [-HALF, HALF] {
        let middle = Point3::new(0.0, 0.0, 0.0) + slant * z;
        let [right, left] = [side, -side].map(|x| {
            let at = middle + Vec3::new(x, -past, 0.0);
            topo.add_vertex(Vertex::new(at, 1e-7))
        });
        let arc = Ellipse3D::with_axes(
            middle,
            up,
            RADIUS / LEAN.cos(),
            RADIUS,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap();
        let arc = topo.add_edge(Edge::new(right, left, EdgeCurve::Ellipse(arc)));
        let chord = topo.add_edge(Edge::new(left, right, EdgeCurve::Line));
        ends.push((right, left, arc, chord, z));
    }
    let (low, high) = (ends[0], ends[1]);
    let right = topo.add_edge(Edge::new(low.0, high.0, EdgeCurve::Line));
    let left = topo.add_edge(Edge::new(low.1, high.1, EdgeCurve::Line));
    let origin = Point3::new(0.0, 0.0, 0.0);
    let middle = Vec3::new(0.0, 1.0, 0.0);
    let wall = CylindricalSurface::with_ref_dir(origin, slant, RADIUS, middle).unwrap();
    let plane = |normal: Vec3, d| FaceSurface::Plane { normal, d };
    let faces = [
        (
            vec![(low.2, true), (left, true), (high.2, false), (right, false)],
            FaceSurface::Cylinder(wall),
        ),
        (
            vec![(low.3, true), (right, true), (high.3, false), (left, false)],
            plane(-middle, past),
        ),
        (vec![(high.2, true), (high.3, true)], plane(up, high.4)),
        (vec![(low.3, false), (low.2, false)], plane(-up, -low.4)),
    ]
    .map(|(ring, surface)| {
        let ring = ring
            .iter()
            .map(|&(e, way)| OrientedEdge::new(e, way))
            .collect();
        let wire = topo.add_wire(Wire::new(ring, true).unwrap());
        topo.add_face(Face::new(wire, vec![], surface))
    });
    let shell = topo.add_shell(Shell::new(faces.to_vec()).unwrap());
    let rod = topo.add_solid(Solid::new(shell, vec![]));
    let report = validate_solid(topo, rod).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    rod
}

fn block(topo: &mut Topology) -> SolidId {
    let block = slab(topo, -8.0, SIDE, -6.0, 0.0);
    let edge = solid_edges(topo, block)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            [edge.start(), edge.end()].iter().all(|&v| {
                let p = topo.vertex(v).unwrap().point();
                (p.y() - SIDE).abs() < 1e-9 && p.z().abs() < 1e-9
            })
        })
        .unwrap();
    fillet_v2(topo, block, &[edge], ROUND).unwrap().solid
}

/// The volume of the rod's piece inside the block: its section at each `y`,
/// level, is as long as the rod's chord there over the cosine of its lean.
fn sunk(past: f64) -> f64 {
    const FINE: u32 = 200_000;
    let step = (RADIUS + past) / f64::from(FINE);
    let slice = |k: u32| {
        let y = (f64::from(k) + 0.5).mul_add(step, -past);
        let chord = 2.0 * (RADIUS * RADIUS - y * y).sqrt() / LEAN.cos();
        let over = (y - (SIDE - ROUND)).max(0.0);
        let under = ROUND - (ROUND * ROUND - over * over).sqrt();
        chord * (HALF - under)
    };
    (0..FINE).map(slice).sum::<f64>() * step
}

#[test]
fn a_leaning_half_rod_sunk_in_a_rounded_edge() {
    for past in [0.0, 0.012, 0.3] {
        for pose in ["as built", "turned", "mirrored"] {
            let case = format!("{past} past the axis, {pose}");
            let mut topo = Topology::new();
            let mut rod = half_rod(&mut topo, past);
            let mut block = block(&mut topo);
            if pose == "mirrored" {
                let (at, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
                rod = mirror(&mut topo, rod, at, normal).unwrap();
                block = mirror(&mut topo, block, at, normal).unwrap();
            } else if pose == "turned" {
                let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
                transform_solid(&mut topo, rod, &turn).unwrap();
                transform_solid(&mut topo, block, &turn).unwrap();
            }
            let whole = solid_volume(&topo, block, 0.01).unwrap();
            let standing = solid_volume(&topo, rod, 0.01).unwrap();
            let sunk = sunk(past);
            for (op, expected) in [
                (BooleanOp::Cut, whole - sunk),
                (BooleanOp::Fuse, whole + standing - sunk),
                (BooleanOp::Intersect, sunk),
            ] {
                let result = exact(&mut topo, op, block, rod);
                let report = validate_solid(&topo, result).unwrap();
                assert!(report.is_valid(), "{case} {op:?}: {:?}", report.issues);
                let mesh = tessellate_solid(&topo, result, 0.05).unwrap();
                assert!(is_watertight(&mesh), "{case} {op:?}: open mesh");
                let volume = solid_volume(&topo, result, 0.01).unwrap();
                assert!(
                    (volume - expected).abs() < 1e-3 * sunk,
                    "{case} {op:?}: {volume}, expected {expected}"
                );
            }
        }
    }
}
