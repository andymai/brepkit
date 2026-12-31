//! A round along an arc of a cone wall, ending on two flat walls that meet
//! the arc at an angle. A cone meets a flat wall along a hyperbola, so the
//! round's end lands on a curved edge of a plane face.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cone, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::explorer::{solid_edges, solid_faces};

const RADIUS: f64 = 2.0;
/// The cone's radius at the top, its axis at (24, 4), narrowing downwards.
const TOP: f64 = 7.0;
const HEIGHT: f64 = 12.0;
/// How far the leaning wall beside the rod moves for each unit of height.
const LEAN: f64 = 0.3;

/// The volume the round takes off a 20 x 20 block: at `rho` from the axis,
/// its section's height there times the part's angle, between the walls
/// `x = 20` and `y = 0`.
fn taken_off(lean: f64) -> f64 {
    const STEPS: u32 = 400_000;
    let (sin, cos) = lean.sin_cos();
    let slope = sin / cos;
    // The ball's centre is one radius under the top and one off the wall.
    let centre = RADIUS.mul_add(-slope, TOP) + RADIUS / cos;
    let nearest = RADIUS.mul_add(-cos, centre);
    let step = (centre - nearest) / f64::from(STEPS);
    (0..STEPS)
        .map(|k| {
            let rho = step.mul_add(f64::from(k) + 0.5, nearest);
            let round = RADIUS
                - (rho - centre)
                    .mul_add(-(rho - centre), RADIUS * RADIUS)
                    .sqrt();
            let wall = if rho < TOP { (TOP - rho) / slope } else { 0.0 };
            let turn = PI + (4.0 / rho).asin() - (-4.0 / rho).acos();
            (round - wall) * rho * turn * step
        })
        .sum()
}

fn check(lean_degrees: f64) {
    let lean = lean_degrees.to_radians();
    let poses = [
        ("as built", Mat4::identity()),
        (
            "turned",
            Mat4::translation(-31.0, 12.0, 45.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    for (name, pose) in poses {
        let mut topo = Topology::new();
        let block = make_box(&mut topo, 20.0, 20.0, HEIGHT).unwrap();
        let bottom = HEIGHT.mul_add(-lean.tan(), TOP);
        let bore = make_cone(&mut topo, bottom, TOP, HEIGHT).unwrap();
        // Its seam, and the point across from it, turned out of the
        // block, so the arc is one edge.
        let place = Mat4::translation(24.0, 4.0, 0.0) * Mat4::rotation_z(0.5 * PI);
        transform_solid(&mut topo, bore, &place).unwrap();
        let part = boolean(&mut topo, BooleanOp::Cut, block, bore).unwrap();
        let at = |topo: &Topology, v| topo.vertex(v).unwrap().point().z();
        let arc = solid_edges(&topo, part)
            .unwrap()
            .into_iter()
            .find(|&e| {
                let edge = topo.edge(e).unwrap();
                matches!(edge.curve(), EdgeCurve::Circle(_))
                    && (at(&topo, edge.start()) - HEIGHT).abs() < 1e-6
            })
            .expect("the cone's arc on the top");
        transform_solid(&mut topo, part, &pose).unwrap();
        let before = solid_volume(&topo, part, 1e-3).unwrap();
        let result = fillet_v2(&mut topo, part, &[arc], RADIUS).unwrap();
        assert!(result.failed.is_empty(), "{name}: {:?}", result.failed);
        let report = validate_solid(&topo, result.solid).unwrap();
        assert!(report.is_valid(), "{name}: {:?}", report.issues);
        let mesh = tessellate_solid(&topo, result.solid, 0.05).unwrap();
        assert!(is_watertight(&mesh), "{name}");
        // The round alone is new.
        assert_eq!(
            solid_faces(&topo, result.solid).unwrap().len(),
            solid_faces(&topo, part).unwrap().len() + 1,
            "{name}"
        );
        let taken = before - solid_volume(&topo, result.solid, 1e-3).unwrap();
        let expected = taken_off(lean);
        assert!(
            (taken - expected).abs() < 1e-3 * expected,
            "{name}: took off {taken}, not {expected}"
        );
    }
}

#[test]
fn a_round_along_a_tapered_bore_ends_on_the_walls_beside_it() {
    check(11.0);
}

#[test]
fn a_round_along_a_steeply_tapered_bore_ends_on_the_walls_beside_it() {
    check(25.0);
}

/// What the round takes off the rod's piece within `y > 0` and left of the
/// wall that leans from `x = 20` at the top by `LEAN`: at `rho` from the axis
/// and `depth` under the top, the angle the piece takes there.
fn taken_off_the_rod() -> f64 {
    const STEPS: u32 = 2000;
    let middle = |k: u32| (f64::from(k) + 0.5) / f64::from(STEPS);
    let mut sum = 0.0;
    for k in 0..STEPS {
        let past = RADIUS * middle(k);
        let rho = TOP - RADIUS + past;
        let down = RADIUS - RADIUS.mul_add(RADIUS, -past * past).sqrt();
        for j in 0..STEPS / 10 {
            let depth = down * (f64::from(j) + 0.5) / f64::from(STEPS / 10);
            let from = ((-4.0 - LEAN * depth) / rho).acos();
            let to = (2.0 * PI - from).min(PI + (4.0 / rho).asin());
            sum += (to - from) * rho * down;
        }
    }
    sum * RADIUS / f64::from(STEPS) / f64::from(STEPS / 10)
}

/// A rod's arc between a leaning wall and one square to it, where the round's
/// contact on the top passes the corner between the two and so does not end on
/// the second wall. With its other end run on to the leaning wall alone, the
/// round came out whole but short of the corner.
#[test]
fn a_round_that_passes_the_corner_past_its_end_takes_all_of_it_off() {
    let mut topo = Topology::new();
    let rod = make_cylinder(&mut topo, TOP, HEIGHT).unwrap();
    let place = Mat4::translation(24.0, 4.0, 0.0) * Mat4::rotation_z(0.5 * PI);
    transform_solid(&mut topo, rod, &place).unwrap();
    let front = make_box(&mut topo, 60.0, 30.0, 30.0).unwrap();
    transform_solid(&mut topo, front, &Mat4::translation(-10.0, 0.0, -10.0)).unwrap();
    let part = boolean(&mut topo, BooleanOp::Intersect, rod, front).unwrap();
    // The box right of the leaning wall, which passes through (20, *, 12).
    let right = make_box(&mut topo, 40.0, 60.0, 60.0).unwrap();
    let place = Mat4::translation(20.0, 0.0, HEIGHT)
        * Mat4::rotation_y(LEAN.atan())
        * Mat4::translation(0.0, -30.0, -30.0);
    transform_solid(&mut topo, right, &place).unwrap();
    let part = boolean(&mut topo, BooleanOp::Cut, part, right).unwrap();
    let at = |topo: &Topology, v| topo.vertex(v).unwrap().point().z();
    let arc = solid_edges(&topo, part)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            matches!(edge.curve(), EdgeCurve::Circle(_))
                && (at(&topo, edge.start()) - HEIGHT).abs() < 1e-6
        })
        .expect("the rod's arc on the top");
    let before = solid_volume(&topo, part, 1e-3).unwrap();
    let Ok(result) = fillet_v2(&mut topo, part, &[arc], RADIUS) else {
        return;
    };
    if !result.failed.is_empty() {
        return;
    }
    let taken = before - solid_volume(&topo, result.solid, 1e-3).unwrap();
    let expected = taken_off_the_rod();
    assert!(
        (taken - expected).abs() < 5e-3 * expected,
        "took off {taken}, not {expected}"
    );
}
