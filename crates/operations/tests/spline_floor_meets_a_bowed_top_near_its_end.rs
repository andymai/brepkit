//! A block under a bowed B-spline top, and a tool whose slanted B-spline floor
//! meets that top 0.01 before the block's end. The floor's edge in the block's
//! end face runs the whole width of that face, from corner to corner. In the
//! turned pose its last crossing with the face's outline came a rounding short
//! of the edge's end, so the whole run was read as a part of the edge, and its
//! chord, a straight line, took the place of the bowed edge: the common was
//! 250.08 instead of 283.98, valid and watertight, with no error.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const SLOPE: f64 = 0.6;
/// Where the tool's floor meets the block's top; the block ends at 10.
const MEET: f64 = 9.99;

/// The parabola 1 high over `x` from 10 to 0 in the plane at `y`, raised by `z`.
fn bow(y: f64, z: f64) -> [Point3; 3] {
    [(10.0, z), (5.0, z + 2.0), (0.0, z)].map(|(x, z)| Point3::new(x, y, z))
}

/// The outline through `low` and the bow, swept along `along`.
fn under_or_over(topo: &mut Topology, low: [Point3; 2], bow: [Point3; 3], along: Vec3) -> SolidId {
    let corners = [low[0], low[1], bow[0], bow[2]].map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let curve = NurbsCurve::new(2, knots, bow.to_vec(), vec![1.0; 3]).unwrap();
    let edges = (0..4)
        .map(|k| {
            let curve = if k == 2 {
                EdgeCurve::NurbsCurve(curve.clone())
            } else {
                EdgeCurve::Line
            };
            let edge = Edge::new(corners[k], corners[(k + 1) % 4], curve);
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, face, along, 1.0).unwrap()
}

/// The common is what stands less than `SLOPE * (MEET - y)` under the top:
/// over each `x` the whole height `H` of the block up to where the floor leaves
/// its bottom, then a triangle. `H` is 4 plus the parabola, with the mean 14/3
/// and the mean square 328/15.
#[test]
fn the_common_keeps_the_bowed_top_in_every_pose() {
    let common = 10.0 * (14.0 / 3.0 * MEET - 328.0 / 15.0 / (2.0 * SLOPE));
    let block_volume = 1400.0 / 3.0;
    for (name, pose) in [
        ("upright", Mat4::identity()),
        (
            "turned",
            Mat4::translation(13.0, -6.0, 4.0)
                * Mat4::rotation_x(0.7)
                * Mat4::rotation_y(-0.35)
                * Mat4::rotation_z(1.9),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ] {
        for (op, volume) in [
            (BooleanOp::Intersect, common),
            (BooleanOp::Cut, block_volume - common),
        ] {
            let mut topo = Topology::new();
            let block = under_or_over(
                &mut topo,
                [Point3::new(0.0, 0.0, -4.0), Point3::new(10.0, 0.0, -4.0)],
                bow(0.0, 0.0),
                Vec3::new(0.0, 10.0, 0.0),
            );
            let tool = under_or_over(
                &mut topo,
                [Point3::new(0.0, 0.0, 20.0), Point3::new(10.0, 0.0, 20.0)],
                bow(0.0, -SLOPE * MEET),
                Vec3::new(0.0, 12.0, SLOPE * 12.0),
            );
            for solid in [block, tool] {
                transform_solid(&mut topo, solid, &pose).unwrap();
            }
            let options = BooleanOptions {
                mesh_fallback: false,
                ..BooleanOptions::default()
            };
            let result = boolean_with_options(&mut topo, op, block, tool, options)
                .unwrap_or_else(|e| panic!("{name}, {op:?}: {e}"));
            assert!(
                validate_solid(&topo, result).unwrap().is_valid(),
                "{name}, {op:?}"
            );
            let got = solid_volume(&topo, result, 1e-3).unwrap();
            assert!(
                (got - volume).abs() < 1e-5,
                "{name}, {op:?}: {got}, not {volume}"
            );
        }
    }
}
