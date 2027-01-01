//! A rod whose rims are two half circles each, cut by a tool whose side
//! runs through the rims' four vertices.
//!
//! The section across each end disc is the disc's diameter, between the
//! vertices its two arcs share. It has the arcs' ends, but is no edge of
//! the disc.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_math::curves::Circle3D;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_box;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// A rod of radius 1 along z from 0 to 2, its rims halved at `x = ±1`.
fn rod(topo: &mut Topology) -> SolidId {
    let ends = [1.0, -1.0].map(|x| topo.add_vertex(Vertex::new(Point3::new(x, 0.0, 0.0), 1e-7)));
    let circle = Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
    let halves = [(ends[0], ends[1]), (ends[1], ends[0])]
        .map(|(a, b)| {
            let edge = Edge::new(a, b, EdgeCurve::Circle(circle.clone()));
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .to_vec();
    let wire = topo.add_wire(Wire::new(halves, true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap()
}

fn block(topo: &mut Topology, lo: [f64; 3], hi: [f64; 3]) -> SolidId {
    let solid = make_box(topo, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]).unwrap();
    transform_solid(topo, solid, &Mat4::translation(lo[0], lo[1], lo[2])).unwrap();
    solid
}

/// Cuts the block from `lo` to `hi`, which takes `taken` off the rod, as
/// built, turned and mirrored.
fn check(name: &str, lo: [f64; 3], hi: [f64; 3], taken: f64) {
    let turn = Mat4::translation(3.0, -2.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
    for pose in ["as built", "turned", "mirrored"] {
        let mut topo = Topology::new();
        let mut solids = [rod(&mut topo), block(&mut topo, lo, hi)];
        for s in &mut solids {
            match pose {
                "turned" => transform_solid(&mut topo, *s, &turn).unwrap(),
                "mirrored" => {
                    let (at, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
                    *s = mirror(&mut topo, *s, at, normal).unwrap();
                }
                _ => {}
            }
        }
        let opts = BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        };
        let cut = boolean_with_options(&mut topo, BooleanOp::Cut, solids[0], solids[1], opts)
            .unwrap_or_else(|e| panic!("{name}, {pose}: {e}"));
        let report = validate_solid(&topo, cut).unwrap();
        assert!(report.is_valid(), "{name}, {pose}: {:?}", report.issues);
        let volume = solid_volume(&topo, cut, 1e-3).unwrap();
        let want = 2.0 * PI - taken;
        assert!(
            (volume - want).abs() < 1e-9 * want,
            "{name}, {pose}: {volume} for {want}"
        );
    }
}

/// The tool runs past both ends of the rod.
#[test]
fn a_rod_halved_along_its_axis() {
    check("wide", [-2.0, -2.0, -1.0], [2.0, 0.0, 3.0], PI);
    check("as wide", [-1.0, -2.0, -1.0], [1.0, 0.0, 3.0], PI);
    check("wide one way", [-1.0, -2.0, -1.0], [2.0, 0.0, 3.0], PI);
}

/// The tool stops half way down the rod.
#[test]
fn half_a_rod_cut_away_from_one_end() {
    check("wide", [-2.0, -2.0, 1.0], [2.0, 0.0, 3.0], PI / 2.0);
    check("as wide", [-1.0, -2.0, 1.0], [1.0, 0.0, 3.0], PI / 2.0);
}

/// The tool's own edges run along the diameters.
#[test]
fn a_tool_flush_with_the_rod_s_ends() {
    check("wide", [-2.0, -2.0, 0.0], [2.0, 0.0, 2.0], PI);
    check("as wide", [-1.0, -1.0, 0.0], [1.0, 0.0, 2.0], PI);
}
