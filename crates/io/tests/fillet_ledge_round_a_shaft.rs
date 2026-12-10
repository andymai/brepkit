//! A drum with a shaft standing on its top, the shaft a little narrower
//! than the drum and off its axis, so the drum's top is a narrow ledge round
//! the shaft's foot, wider on one side than the other. The drum's top rim is
//! rounded wider than the ledge: the ball rests on the drum's wall and
//! pivots on the shaft's foot, the ledge goes, and the round meets the shaft
//! along its foot. The result is valid, its mesh is watertight, and the
//! volume the round takes off is the corner between the wall and the ledge
//! outside the ball, integrated round the drum's axis. The part is read
//! back through STEP, its rims starting at their walls' seams.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::TAU;

use brepkit_io::step::reader::read_step;
use brepkit_io::step::writer::write_step;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_cylinder;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};

const DRUM: f64 = 11.0;
const DRUM_HEIGHT: f64 = 20.0;
const SHAFT: f64 = 10.5;
const SHAFT_HEIGHT: f64 = 15.0;

/// The drum with its shaft `offset` off the drum's axis along y, in
/// `pose`, read back through STEP as a file would bring it (each rim
/// starting at its wall's seam).
fn drum_and_shaft(
    topo: &mut Topology,
    offset: f64,
    pose: &Mat4,
) -> brepkit_topology::solid::SolidId {
    let mut built = Topology::new();
    let drum = make_cylinder(&mut built, DRUM, DRUM_HEIGHT).unwrap();
    let shaft = make_cylinder(&mut built, SHAFT, SHAFT_HEIGHT).unwrap();
    transform_solid(
        &mut built,
        shaft,
        &Mat4::translation(0.0, offset, DRUM_HEIGHT),
    )
    .unwrap();
    let solid = boolean(&mut built, BooleanOp::Fuse, drum, shaft).unwrap();
    transform_solid(&mut built, solid, pose).unwrap();
    let step = write_step(&built, &[solid]).unwrap();
    read_step(&step, topo).unwrap()[0]
}

/// The drum's top rim: the circle of the drum's radius at its top.
fn drum_rim(topo: &Topology, solid: brepkit_topology::solid::SolidId, pose: &Mat4) -> Vec<EdgeId> {
    let centre = pose.mul_point(Point3::new(0.0, 0.0, DRUM_HEIGHT));
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            matches!(edge.curve(), EdgeCurve::Circle(c)
                if (c.radius() - DRUM).abs() < 1e-9 && (c.center() - centre).length() < 1e-9)
        })
        .collect()
}

/// The volume a ball of radius `r` takes off the drum's top rim, resting on
/// its wall and pivoting on the shaft's foot in each plane through the
/// drum's axis: there the ledge is `w` wide, the ball's centre `r` in from
/// the wall and `h = sqrt(r² - (r - w)²)` below the top, and at `x` in from
/// the wall the corner keeps down to the ball's top, `h - sqrt(r² - (r -
/// x)²)` below the top, at a distance `R - x` from the axis.
fn removal(offset: f64, r: f64) -> f64 {
    let turns = 4000;
    let steps = 2000;
    let mut total = 0.0;
    for i in 0..turns {
        let theta = TAU * (f64::from(i) + 0.5) / f64::from(turns);
        // The shaft's foot along the ray from the drum's axis at `theta`.
        let along = offset * theta.sin();
        let foot = along + (SHAFT * SHAFT - offset * offset + along * along).sqrt();
        let w = DRUM - foot;
        let h = (r * r - (r - w) * (r - w)).sqrt();
        // Simpson's rule in x over [0, w].
        let dx = w / f64::from(steps);
        let mut sum = 0.0;
        for k in 0..=steps {
            let x = f64::from(k) * dx;
            let depth = (h - (r * r - (r - x) * (r - x)).max(0.0).sqrt()).max(0.0);
            let weight = if k == 0 || k == steps {
                1.0
            } else if k % 2 == 1 {
                4.0
            } else {
                2.0
            };
            sum += weight * depth * (DRUM - x);
        }
        total += sum * dx / 3.0 * TAU / f64::from(turns);
    }
    total
}

fn round(offset: f64, r: f64, pose: &Mat4, what: &str) {
    let mut topo = Topology::new();
    let solid = drum_and_shaft(&mut topo, offset, pose);
    let before = solid_volume(&topo, solid, 1e-3).unwrap();
    let rim = drum_rim(&topo, solid, pose);
    assert!(!rim.is_empty(), "{what}: no drum rim");
    let result = fillet_v2(&mut topo, solid, &rim, r).unwrap();
    assert!(result.failed.is_empty(), "{what}: {:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{what}: {:?}", report.issues);
    // The ledge goes: the drum's bottom and wall, the round, the shaft's
    // wall and top.
    assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), 5, "{what}");
    for deflection in [0.5, 0.05] {
        let mesh = tessellate_solid(&topo, result.solid, deflection).unwrap();
        assert!(is_watertight(&mesh), "{what}: open mesh at {deflection}");
    }
    let after = solid_volume(&topo, result.solid, 1e-3).unwrap();
    let removed = removal(offset, r);
    assert!(
        ((before - after) - removed).abs() < 1e-4 * removed,
        "{what}: took off {}, the round takes {removed}",
        before - after
    );
}

#[test]
fn a_ledge_round_an_offset_shaft_is_swallowed() {
    let turned = Mat4::translation(1.0, -2.0, 0.5) * Mat4::rotation_x(0.6) * Mat4::rotation_z(0.4);
    for (pose, name) in [(Mat4::identity(), "upright"), (turned, "turned")] {
        round(0.4, 8.0, &pose, &format!("{name}, offset 0.4"));
    }
}
