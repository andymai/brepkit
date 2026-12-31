//! A rod's rim rounded under the foot of a plate that stands across its end.
//!
//! The round's contact with the end is a whole circle the plate reaches over
//! at both sides. The plate's walls carry on down to the band, and the end
//! falls into the two pieces beside the plate.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::{make_box, make_cone, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const ROD: f64 = 10.0;
const HEIGHT: f64 = 20.0;
/// The plate's half thickness, and its foot's half width.
const HALF: f64 = 3.0;
const WIDE: f64 = 8.0;
/// How far the plate runs on into the rod, and stands above it.
const INTO: f64 = 6.0;
const ABOVE: f64 = 5.0;

/// The plate's half width at the height `h` over the rod's end: its ends
/// upright, or bent like a trumpet.
fn half_width(flare: f64, h: f64) -> f64 {
    WIDE + flare * (h * 0.1 + h * h * 0.01)
}

/// The rod, its seam turned by `seam` from the plate's length, with the plate
/// standing on its end.
fn part(topo: &mut Topology, flare: f64, seam: f64) -> SolidId {
    let rod = make_cylinder(topo, ROD, HEIGHT).unwrap();
    transform_solid(topo, rod, &Mat4::rotation_z(seam)).unwrap();
    let low = -INTO;
    let corners = [
        (-half_width(flare, low), low),
        (half_width(flare, low), low),
        (half_width(flare, ABOVE), ABOVE),
        (-half_width(flare, ABOVE), ABOVE),
    ]
    .map(|(x, h)| topo.add_vertex(Vertex::new(Point3::new(x, -HALF, HEIGHT + h), 1e-7)));
    let side = |topo: &mut Topology, from: usize, to: usize, sign: f64| {
        let curve = if flare == 0.0 {
            EdgeCurve::Line
        } else {
            let mut points: Vec<Point3> = (0..=20)
                .map(|k| {
                    let h = low + (ABOVE - low) * f64::from(k) / 20.0;
                    Point3::new(sign * half_width(flare, h), -HALF, HEIGHT + h)
                })
                .collect();
            if sign < 0.0 {
                points.reverse();
            }
            EdgeCurve::NurbsCurve(interpolate(&points, 5).unwrap())
        };
        topo.add_edge(Edge::new(corners[from], corners[to], curve))
    };
    let right = side(topo, 1, 2, 1.0);
    let left = side(topo, 3, 0, -1.0);
    let bottom = topo.add_edge(Edge::new(corners[0], corners[1], EdgeCurve::Line));
    let top = topo.add_edge(Edge::new(corners[2], corners[3], EdgeCurve::Line));
    let wire = [bottom, right, top, left].map(|e| OrientedEdge::new(e, true));
    let wire = topo.add_wire(Wire::new(wire.to_vec(), true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    let plate = extrude(topo, face, Vec3::new(0.0, 1.0, 0.0), 2.0 * HALF).unwrap();
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, BooleanOp::Fuse, rod, plate, options).unwrap()
}

/// The rim at the rod's end.
fn rim(topo: &Topology, solid: SolidId, centre: Point3) -> EdgeId {
    let found: Vec<EdgeId> = solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            matches!(topo.edge(e).unwrap().curve(), EdgeCurve::Circle(c)
                if (c.center() - centre).length() < 1e-6)
        })
        .collect();
    assert_eq!(found.len(), 1);
    found[0]
}

/// The area of the rectangle `x` by `y` (its halves) outside a circle about
/// its middle.
fn outside(x: f64, y: f64, radius: f64) -> f64 {
    const FINE: u32 = 400;
    let dy = y / f64::from(FINE);
    let covered: f64 = (0..FINE)
        .map(|k| {
            let at = (f64::from(k) + 0.5) * dy;
            (radius * radius - at * at).max(0.0).sqrt().min(x) * dy
        })
        .sum();
    4.0 * (x * y - covered)
}

/// What the round takes off: the ring its section turns, less what lies in
/// the plate, or the slot, `half(h)` to either side at the depth `h`.
fn taken_off(r: f64, half: impl Fn(f64) -> f64) -> f64 {
    const FINE: u32 = 4000;
    let contact = ROD - r;
    let dh = r / f64::from(FINE);
    (0..FINE)
        .map(|k| {
            let h = (f64::from(k) + 0.5) * dh;
            // The solid's radius this far below the end.
            let left = contact + (r * r - (r - h) * (r - h)).sqrt();
            let ring = PI * (ROD * ROD - left * left);
            (ring - outside(half(h), HALF, left)) * dh
        })
        .sum()
}

fn check(flare: f64, r: f64, seam: f64) {
    let centre = Point3::new(0.0, 0.0, HEIGHT);
    for pose in ["as built", "turned", "mirrored"] {
        let case = format!("flare {flare}, r {r}, seam {seam}, {pose}");
        let mut topo = Topology::new();
        let mut solid = part(&mut topo, flare, seam);
        let mut at = centre;
        if pose == "turned" {
            let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
            transform_solid(&mut topo, solid, &turn).unwrap();
            at = turn.mul_point(centre);
        } else if pose == "mirrored" {
            let (on, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
            solid = mirror(&mut topo, solid, on, normal).unwrap();
            at = Point3::new(0.0, 0.0, -HEIGHT);
        }
        let edge = rim(&topo, solid, at);
        let before = solid_volume(&topo, solid, 0.01).unwrap();
        let faces = solid_faces(&topo, solid).unwrap().len();
        let result = fillet_v2(&mut topo, solid, &[edge], r).expect(&case);
        assert!(result.failed.is_empty(), "{case}: {:?}", result.failed);
        let rounded = result.solid;
        let report = validate_solid(&topo, rounded).unwrap();
        assert!(report.is_valid(), "{case}: {:?}", report.issues);
        // The band, and the end in two.
        assert_eq!(
            solid_faces(&topo, rounded).unwrap().len(),
            faces + 2,
            "{case}"
        );
        let mesh = tessellate_solid(&topo, rounded, 0.05).unwrap();
        assert!(is_watertight(&mesh), "{case}");
        let taken = before - solid_volume(&topo, rounded, 0.01).unwrap();
        let expected = taken_off(r, |h| half_width(flare, -h));
        assert!(
            (taken - expected).abs() < 1e-3 * expected,
            "{case}: took off {taken}, expected {expected}"
        );
    }
}

/// The seam of the rod under the plate's end, under its side and clear of it.
const SEAMS: [f64; 4] = [0.0, 0.3, 0.45, 1.5];

#[test]
fn an_upright_plate_reaches_down_to_the_round_of_a_rim() {
    for seam in SEAMS {
        check(0.0, 4.0, seam);
        // Its ring turns inside its own tube.
        check(0.0, 6.0, seam);
    }
}

#[test]
fn a_flared_plate_reaches_down_to_the_round_of_a_rim() {
    for seam in SEAMS {
        check(1.0, 4.0, seam);
        check(1.0, 6.0, seam);
    }
}

#[test]
fn a_rim_s_round_over_a_slot_in_the_end_is_not_a_wrong_solid() {
    // A slot down into the end, which the contact crosses, has no wall to
    // carry on down.
    let mut topo = Topology::new();
    let rod = make_cylinder(&mut topo, ROD, HEIGHT).unwrap();
    let bar = make_box(&mut topo, 16.0, 6.0, 9.0).unwrap();
    transform_solid(&mut topo, bar, &Mat4::translation(-8.0, -3.0, HEIGHT - 2.0)).unwrap();
    let solid = boolean_with_options(
        &mut topo,
        BooleanOp::Cut,
        rod,
        bar,
        BooleanOptions::default(),
    )
    .unwrap();
    let edge = rim(&topo, solid, Point3::new(0.0, 0.0, HEIGHT));
    let before = solid_volume(&topo, solid, 0.01).unwrap();
    let Ok(result) = fillet_v2(&mut topo, solid, &[edge], 4.0) else {
        return;
    };
    if !result.failed.is_empty() {
        return;
    }
    let taken = before - solid_volume(&topo, result.solid, 0.01).unwrap();
    let expected = taken_off(4.0, |h| if h < 2.0 { 8.0 } else { 0.0 });
    assert!(
        (taken - expected).abs() < 1e-3 * expected,
        "took off {taken}, expected {expected}"
    );
}

#[test]
fn a_foot_that_touches_the_contact_of_a_rim_makes_no_open_mesh() {
    // A drafted boss, its foot inside the contact but for one point.
    let r = 5.0;
    for reach in [1.0, 2.0] {
        for past in [0.0, 1e-9, 1e-7, 1e-6, 1e-5, 1e-4] {
            for seam in SEAMS {
                let case = format!("reach {reach}, past {past}, seam {seam}");
                let mut topo = Topology::new();
                let rod = make_cylinder(&mut topo, ROD, HEIGHT).unwrap();
                transform_solid(&mut topo, rod, &Mat4::rotation_z(seam)).unwrap();
                let boss = make_cone(&mut topo, reach, 0.7 * reach, ABOVE).unwrap();
                let place = Mat4::translation(0.0, past - (ROD - r - reach), HEIGHT);
                transform_solid(&mut topo, boss, &place).unwrap();
                let options = BooleanOptions {
                    mesh_fallback: false,
                    ..BooleanOptions::default()
                };
                let solid =
                    boolean_with_options(&mut topo, BooleanOp::Fuse, rod, boss, options).unwrap();
                let edge = rim(&topo, solid, Point3::new(0.0, 0.0, HEIGHT));
                let Ok(result) = fillet_v2(&mut topo, solid, &[edge], r) else {
                    continue;
                };
                if !result.failed.is_empty() {
                    continue;
                }
                let report = validate_solid(&topo, result.solid).unwrap();
                assert!(report.is_valid(), "{case}: {:?}", report.issues);
                let mesh = tessellate_solid(&topo, result.solid, 0.05).unwrap();
                assert!(is_watertight(&mesh), "{case}");
            }
        }
    }
}
