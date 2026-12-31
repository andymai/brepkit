//! A rim rounded with its corners sharp, and the corners rounded after, wider.
//!
//! The rim's rounds meet at each corner in a mitre. A ball of the corner's
//! radius does not fit in them, so the rim's round is run on round each
//! corner, as if the corners had been rounded first.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_check::properties::exact_face_volume;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::{make_planar_face_from_wire, make_polygon_wire};
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

const HEIGHT: f64 = 12.0;
/// The outline's sides stand this far from its middle.
const REACH: f64 = 10.0;

fn prism(topo: &mut Topology, sides: u32) -> SolidId {
    let turn = std::f64::consts::TAU / f64::from(sides);
    let out = REACH / (0.5 * turn).cos();
    let corners: Vec<Point3> = (0..sides)
        .map(|k| {
            let angle = (f64::from(k) + 0.5) * turn;
            Point3::new(out * angle.cos(), out * angle.sin(), 0.0)
        })
        .collect();
    let wire = make_polygon_wire(topo, &corners, 1e-7).unwrap();
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), HEIGHT).unwrap()
}

/// The edges whose middle and ends satisfy `keep`.
fn edges_where(
    topo: &Topology,
    solid: SolidId,
    keep: impl Fn(Point3, Point3) -> bool,
) -> Vec<EdgeId> {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
            keep(a, b)
        })
        .collect()
}

/// The prism's area `t` in from its sides, its corners rounded at `corner`.
fn area(sides: u32, t: f64, corner: f64) -> f64 {
    let half = std::f64::consts::PI / f64::from(sides);
    f64::from(sides) * (half.tan() * (REACH - t).powi(2) - (half.tan() - half) * corner.powi(2))
}

/// The prism's volume, `rims` of its rims rounded at `r` and its corners
/// at `corner`, read in slices.
fn volume(sides: u32, rims: f64, r: f64, corner: f64) -> f64 {
    const FINE: u32 = 20_000;
    let whole = area(sides, 0.0, corner) * rims.mul_add(-r, HEIGHT);
    // By the angle round the rim's section, where the slices are smooth.
    let step = std::f64::consts::FRAC_PI_2 / f64::from(FINE);
    let rim: f64 = (0..FINE)
        .map(|k| {
            let cos = ((f64::from(k) + 0.5) * step).cos();
            let t = r * (1.0 - cos);
            area(sides, t, corner - t) * r * cos * step
        })
        .sum();
    rims.mul_add(rim, whole)
}

/// The solid's volume, each face integrated along its own edges. `None` where
/// a face is one that integral does not read: a torus whose ring is smaller
/// than its tube.
fn exact_volume(topo: &Topology, solid: SolidId) -> Option<f64> {
    solid_faces(topo, solid)
        .unwrap()
        .into_iter()
        .map(|f| exact_face_volume(topo, f, Point3::new(0.0, 0.0, 0.0)).unwrap())
        .sum()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    /// A prism, its top rim rounded.
    Top,
    /// A prism, both its rims rounded.
    Both,
    /// A block with the prism for a pocket, the pocket's floor rounded.
    Pocket,
}

fn check(shape: Shape, sides: u32, r: f64, corner: f64) {
    for pose in ["as built", "turned", "mirrored"] {
        let case = format!("{shape:?}, {sides} sides, rim {r}, corners {corner}, {pose}");
        let mut topo = Topology::new();
        let mut solid = prism(&mut topo, sides);
        // The rounded rim's level: a prism's top, or the pocket's floor.
        let level = if shape == Shape::Pocket { 0.0 } else { HEIGHT };
        let mut block = 0.0;
        if shape == Shape::Pocket {
            let around = make_box(&mut topo, 40.0, 40.0, HEIGHT + 5.0).unwrap();
            transform_solid(&mut topo, around, &Mat4::translation(-20.0, -20.0, -5.0)).unwrap();
            block = 40.0 * 40.0 * (HEIGHT + 5.0);
            solid = boolean(&mut topo, BooleanOp::Cut, around, solid).unwrap();
        }
        let inside = |p: Point3| p.x().hypot(p.y()) < 1.9 * REACH;
        let rim = edges_where(&topo, solid, |a, b| {
            let at = |z: f64| (a.z() - z).abs() < 1e-9 && (b.z() - z).abs() < 1e-9;
            inside(a) && inside(b) && (at(level) || (shape == Shape::Both && at(0.0)))
        });
        let rims = if shape == Shape::Both { 2.0 } else { 1.0 };
        assert_eq!(rim.len(), sides as usize * rims as usize, "{case}");
        let rounded = fillet_v2(&mut topo, solid, &rim, r).expect(&case);
        assert!(rounded.failed.is_empty(), "{case}: {:?}", rounded.failed);
        solid = rounded.solid;
        // The edges up the corners, and the mitres they run on into.
        let corners = edges_where(&topo, solid, |a, b| {
            inside(a) && inside(b) && (a.z() - b.z()).abs() > 1e-6
        });
        assert_eq!(
            corners.len(),
            sides as usize * (1 + rims as usize),
            "{case}"
        );
        // The part in its pose, and the same edges there, by their ends.
        let pose_of = match pose {
            "turned" => Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1),
            "mirrored" => Mat4::scale(-1.0, 1.0, 1.0),
            _ => Mat4::identity(),
        };
        let ends: Vec<[Point3; 2]> = corners
            .iter()
            .map(|&e| {
                let edge = topo.edge(e).unwrap();
                [edge.start(), edge.end()]
                    .map(|v| pose_of.mul_point(topo.vertex(v).unwrap().point()))
            })
            .collect();
        if pose == "mirrored" {
            let origin = Point3::new(0.0, 0.0, 0.0);
            solid = mirror(&mut topo, solid, origin, Vec3::new(1.0, 0.0, 0.0)).unwrap();
        } else {
            transform_solid(&mut topo, solid, &pose_of).unwrap();
        }
        let near = |a: Point3, b: Point3| (a - b).length() < 1e-6;
        let picks = edges_where(&topo, solid, |a, b| {
            ends.iter()
                .any(|&[c, d]| (near(a, c) && near(b, d)) || (near(a, d) && near(b, c)))
        });
        assert_eq!(picks.len(), corners.len(), "{case}");
        let before = solid_faces(&topo, solid).unwrap().len();
        let given = solid_volume(&topo, solid, 0.01).unwrap();

        let result = fillet_v2(&mut topo, solid, &picks, corner).expect(&case);
        assert!(result.failed.is_empty(), "{case}: {:?}", result.failed);
        let made = result.solid;
        let report = validate_solid(&topo, made).unwrap();
        assert!(report.is_valid(), "{case}: {:?}", report.issues);
        for deflection in [0.5, 0.05] {
            let mesh = tessellate_solid(&topo, made, deflection).unwrap();
            assert!(is_watertight(&mesh), "{case}, deflection {deflection}");
        }
        let faces = solid_faces(&topo, made).unwrap();
        assert_eq!(
            faces.len(),
            before + sides as usize * (1 + rims as usize),
            "{case}"
        );
        let tori = faces
            .iter()
            .filter(|&&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Torus(_)))
            .count();
        assert_eq!(tori, sides as usize * rims as usize, "{case}");
        let mut expected = volume(sides, rims, r, corner);
        if shape == Shape::Pocket {
            expected = block - expected;
        }
        let found = exact_volume(&topo, made);
        assert_eq!(found.is_some(), corner > 2.0 * r, "{case}");
        if let Some(found) = found {
            assert!(
                (found - expected).abs() < 1e-7 * expected,
                "{case}: volume {found}, expected {expected}"
            );
        }
        // Its mesh, which only comes near the curved faces.
        let meshed = solid_volume(&topo, made, 0.002).unwrap();
        assert!(
            (meshed - expected).abs() < 1.5e-4 * expected,
            "{case}: meshed volume {meshed}, expected {expected}"
        );
        // The part given is left as it was.
        assert!(
            (solid_volume(&topo, solid, 0.01).unwrap() - given).abs() < 1e-9 * given,
            "{case}"
        );
    }
}

#[test]
fn a_box_s_corners_round_wider_than_its_rim() {
    check(Shape::Top, 4, 2.0, 2.5);
    check(Shape::Top, 4, 2.0, 7.0);
}

#[test]
fn a_hexagon_s_corners_round_wider_than_its_rim() {
    check(Shape::Top, 6, 2.0, 2.5);
}

#[test]
fn corners_between_two_rounded_rims_round() {
    check(Shape::Both, 4, 2.0, 3.0);
    check(Shape::Both, 6, 1.0, 4.0);
}

#[test]
fn a_pocket_s_corners_round_wider_than_its_floor() {
    check(Shape::Pocket, 4, 2.0, 2.5);
    check(Shape::Pocket, 6, 2.0, 3.0);
}
