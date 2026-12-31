//! A slanted blind hole whose mouth reaches under the round of an edge
//! beside it.
//!
//! The hole's walls all run one way, leaning in under the part away from the
//! edge, down to a floor square to them. Its mouth comes within `NEAR` of the
//! edge, less than the round's radius, so the round's contact with the top
//! runs into the mouth.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;

const LENGTH: f64 = 60.0;
const DEPTH: f64 = 50.0;
const HEIGHT: f64 = 40.0;
const R: f64 = 6.0;
/// How far the mouth is from the edge at the nearest.
const NEAR: f64 = 3.5;
/// How far the walls lean, in radians, and how long they are below the top.
const LEAN: f64 = 0.5;
const LONG: f64 = 25.0;
/// The middle of the mouth along the edge.
const MIDDLE: f64 = 30.0;
/// The hole's size: half a slot's length, or a rod's radius.
const HALF: f64 = 5.0;

/// A slot, or a rod with a flat `past` its axis on the side away from the
/// edge.
#[derive(Clone, Copy, Debug)]
enum Hole {
    Slot,
    Flatted { past: f64 },
}

fn exact(topo: &mut Topology, op: BooleanOp, a: SolidId, b: SolidId) -> SolidId {
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, op, a, b, options).unwrap()
}

/// Whether the hole's section square to its walls holds a point `x` along the
/// edge from its middle and `y` across from its nearest line to the edge.
fn holds(hole: Hole, x: f64, y: f64) -> bool {
    match hole {
        Hole::Slot => x.abs() < HALF && y > 0.0 && y < 2.0 * HALF,
        Hole::Flatted { past } => x.hypot(y - HALF) < HALF && y < HALF + past,
    }
}

fn part(topo: &mut Topology, hole: Hole) -> SolidId {
    let block = make_box(topo, LENGTH, DEPTH, HEIGHT).unwrap();
    let tall = LONG + 20.0;
    let across = match hole {
        Hole::Slot => 2.0 * HALF,
        Hole::Flatted { past } => HALF + past,
    };
    let mut tool = make_box(topo, 2.0 * HALF + 2.0, across, tall).unwrap();
    let place = Mat4::translation(-HALF - 1.0, 0.0, -LONG);
    transform_solid(topo, tool, &place).unwrap();
    let around = match hole {
        Hole::Slot => make_box(topo, 2.0 * HALF, 40.0, tall + 2.0).unwrap(),
        Hole::Flatted { .. } => make_cylinder(topo, HALF, tall + 2.0).unwrap(),
    };
    let place = match hole {
        Hole::Slot => Mat4::translation(-HALF, -10.0, -LONG - 1.0),
        // The rod's seam lies on the side its flat takes away.
        Hole::Flatted { .. } => {
            Mat4::translation(0.0, HALF, -LONG - 1.0)
                * Mat4::rotation_z(std::f64::consts::FRAC_PI_2)
        }
    };
    transform_solid(topo, around, &place).unwrap();
    tool = exact(topo, BooleanOp::Intersect, tool, around);
    let lean = Mat4::translation(MIDDLE, NEAR, HEIGHT) * Mat4::rotation_x(LEAN);
    transform_solid(topo, tool, &lean).unwrap();
    exact(topo, BooleanOp::Cut, block, tool)
}

/// What the round takes off: what stands over it and is not in the hole,
/// summed over the section square to the edge by the midpoint rule.
fn taken_off(hole: Hole) -> f64 {
    const FINE: u32 = 300;
    let along = 2.0 * HALF / f64::from(FINE);
    let step = R / f64::from(FINE);
    let mut sum = 0.0;
    for i in 0..FINE {
        let y = (f64::from(i) + 0.5) * step;
        for j in 0..FINE {
            let under = (f64::from(j) + 0.5) * step;
            if (R - y).hypot(R - under) <= R {
                continue;
            }
            // Square to the walls from the mouth's nearest line.
            let across = (y - NEAR) * LEAN.cos() - under * LEAN.sin();
            let open = (0..FINE)
                .filter(|&k| holds(hole, (f64::from(k) + 0.5) * along - HALF, across))
                .count();
            #[allow(clippy::cast_precision_loss)]
            let open = open as f64 * along;
            sum += LENGTH - open;
        }
    }
    sum * step * step
}

fn check(hole: Hole) {
    for pose in ["as built", "turned", "mirrored"] {
        let case = format!("{hole:?}, {pose}");
        let mut topo = Topology::new();
        let mut solid = part(&mut topo, hole);
        if pose == "mirrored" {
            let (at, normal) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
            solid = mirror(&mut topo, solid, at, normal).unwrap();
        }
        let edges: Vec<_> = solid_edges(&topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                let edge = topo.edge(e).unwrap();
                [edge.start(), edge.end()].iter().all(|&v| {
                    let p = topo.vertex(v).unwrap().point();
                    p.y().abs() < 1e-6 && (p.z() - HEIGHT).abs() < 1e-6
                })
            })
            .collect();
        assert_eq!(edges.len(), 1, "{case}");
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
        assert_eq!(after, faces + 1, "{case}: one face more, the round");
        let taken = before - solid_volume(&topo, rounded, 0.01).unwrap();
        let expected = taken_off(hole);
        assert!(
            (taken - expected).abs() < 2e-3 * expected,
            "{case}: took off {taken}, expected {expected}"
        );
    }
}

#[test]
fn a_slanted_slot() {
    check(Hole::Slot);
}

#[test]
fn a_slanted_rod_with_a_flat() {
    check(Hole::Flatted { past: 2.0 });
}

/// The slice's wall runs just over half round the rod.
#[test]
fn a_slanted_rod_cut_just_past_its_axis() {
    check(Hole::Flatted { past: 0.03 });
}

/// A block with a straight bore beside its front top edge.
#[derive(Clone, Copy, Debug)]
struct Bored {
    /// Along the edge, away from it, and up to it.
    size: [f64; 3],
    bore: f64,
    /// From the edge to the bore's axis.
    away: f64,
    deep: f64,
    /// Where the bore's seam stands, in degrees from the edge's direction.
    seam: f64,
    /// How high over the top a jaw of the same part stands.
    gap: Option<f64>,
}

/// Rounds the front top edge of `block` at `radius`. The rounds may be
/// refused; a solid must be the right one.
fn refused_or_right(block: Bored, radius: f64) {
    let case = format!("{block:?}, radius {radius}");
    let Bored {
        size: [length, depth, height],
        bore: across,
        away,
        deep,
        seam,
        gap,
    } = block;
    let mut topo = Topology::new();
    let tall = height + gap.map_or(0.0, |gap| gap + 10.0);
    let mut solid = make_box(&mut topo, length, depth, tall).unwrap();
    if let Some(gap) = gap {
        let open = make_box(&mut topo, length + 10.0, depth - 10.0, gap).unwrap();
        let place = Mat4::translation(-5.0, -5.0, height);
        transform_solid(&mut topo, open, &place).unwrap();
        solid = exact(&mut topo, BooleanOp::Cut, solid, open);
    }
    let over = gap.unwrap_or(4.0) / 2.0;
    let bore = make_cylinder(&mut topo, across, deep + over).unwrap();
    let place =
        Mat4::translation(length / 2.0, away, height - deep) * Mat4::rotation_z(seam.to_radians());
    transform_solid(&mut topo, bore, &place).unwrap();
    solid = exact(&mut topo, BooleanOp::Cut, solid, bore);
    let edges: Vec<_> = solid_edges(&topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            [edge.start(), edge.end()].iter().all(|&v| {
                let p = topo.vertex(v).unwrap().point();
                p.y().abs() < 1e-6 && (p.z() - height).abs() < 1e-6
            })
        })
        .collect();
    assert_eq!(edges.len(), 1, "{case}");
    let before = solid_volume(&topo, solid, 0.01).unwrap();
    let Ok(result) = fillet_v2(&mut topo, solid, &edges, radius) else {
        return;
    };
    if !result.failed.is_empty() {
        return;
    }
    let taken = before - solid_volume(&topo, result.solid, 0.01).unwrap();
    let fine = 1000;
    let step = radius / f64::from(fine);
    let mut expected = 0.0;
    for i in 0..fine {
        let y = (f64::from(i) + 0.5) * step;
        let chord = 2.0 * (across * across - (y - away).powi(2)).max(0.0).sqrt();
        for j in 0..fine {
            let under = (f64::from(j) + 0.5) * step;
            if (radius - y).hypot(radius - under) > radius {
                expected += (length - if under < deep { chord } else { 0.0 }) * step * step;
            }
        }
    }
    assert!(
        (taken - expected).abs() < 2e-3 * expected,
        "{case}: took off {taken}, expected {expected}"
    );
}

/// The round comes down through the floor of the slice that is filled, into
/// the hole under it.
#[test]
fn a_round_deeper_than_the_slice_makes_no_wrong_solid() {
    let small = Bored {
        size: [LENGTH, DEPTH, HEIGHT],
        bore: 3.0,
        away: 4.0,
        deep: 5.0,
        seam: 0.0,
        gap: None,
    };
    for deep in [5.0, 6.0, 8.0, 10.0, 20.0] {
        refused_or_right(Bored { deep, ..small }, 10.0);
    }
    // The rim's nearest point to the edge lies between the points that an
    // even reading of it from its seam takes.
    let wide = Bored {
        size: [200.0, 150.0, 40.0],
        bore: 20.0,
        ..small
    };
    for (away, deep) in [(22.0, 7.0), (21.0, 9.0), (23.0, 5.4)] {
        for seam in [0.0, 15.0, 22.5] {
            let block = Bored {
                away,
                deep,
                seam,
                ..wide
            };
            refused_or_right(block, 10.0);
        }
    }
}

/// The tool that cuts the slice out again reaches the jaw over the mouth.
#[test]
fn a_part_that_stands_over_the_mouth_keeps_its_jaw() {
    let small = Bored {
        size: [LENGTH, DEPTH, HEIGHT],
        bore: 3.0,
        away: 5.0,
        deep: 20.0,
        seam: 0.0,
        gap: None,
    };
    for gap in [2.0, 6.0, 9.0, 12.0].map(Some) {
        refused_or_right(Bored { gap, ..small }, 6.0);
    }
    // What the tool takes out of the jaw is little beside a wide part.
    let wide = Bored {
        size: [1000.0, 1000.0, 40.0],
        bore: 1.5,
        away: 2.5,
        deep: 10.0,
        gap: Some(4.0),
        ..small
    };
    refused_or_right(wide, 3.0);
}
