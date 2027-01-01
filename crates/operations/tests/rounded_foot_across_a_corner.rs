//! A slot-shaped tool whose rounded foot stands flush with a box's bottom,
//! across two of the box's sides at a corner.
//!
//! The bottom's plane meets each end's round in a circle, which runs along
//! the tool's own rim there. The rim is stored as a B-spline: one arc in two
//! forms, both on the round's face, and rounding set which one the face was
//! split along.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::{all_blended, fillet_v2};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::solid::SolidId;

const SIZE: [f64; 3] = [20.0, 16.0, 8.0];
/// The tool's half length between its ends' axes, their radius, its height.
const REACH: f64 = 3.0;
const END: f64 = 3.0;
const HIGH: f64 = 12.0;

fn exact(topo: &mut Topology, op: BooleanOp, a: SolidId, b: SolidId) -> Option<SolidId> {
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, op, a, b, options).ok()
}

/// The tool about the origin, its bottom outline rounded at `r`.
fn tool(topo: &mut Topology, r: f64) -> SolidId {
    let middle = make_box(topo, 2.0 * REACH, 2.0 * END, HIGH).unwrap();
    transform_solid(topo, middle, &Mat4::translation(-REACH, -END, 0.0)).unwrap();
    let mut tool = middle;
    for x in [-REACH, REACH] {
        let end = make_cylinder(topo, END, HIGH).unwrap();
        transform_solid(topo, end, &Mat4::translation(x, 0.0, 0.0)).unwrap();
        tool = exact(topo, BooleanOp::Fuse, tool, end).unwrap();
    }
    let low = |topo: &Topology, edge| {
        let edge = topo.edge(edge).unwrap();
        let [a, b] = [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
        a.z().abs() < 1e-9 && b.z().abs() < 1e-9
    };
    let edges: Vec<_> = solid_edges(topo, tool)
        .unwrap()
        .into_iter()
        .filter(|&edge| low(topo, edge))
        .collect();
    all_blended(fillet_v2(topo, tool, &edges, r).unwrap()).unwrap()
}

/// The volume of the tool at `(x, y)` inside the box: slice by slice up the
/// round, then the straight part over it.
fn shared(r: f64, x: f64, y: f64) -> f64 {
    const STEPS: u32 = 2000;
    let slice = |end: f64| -> f64 {
        // Across the tool, by the angle at which an end's circle is met.
        let low = (-y / end).clamp(-1.0, 1.0).asin();
        let high = ((SIZE[1] - y) / end).clamp(-1.0, 1.0).asin();
        let step = (high - low) / f64::from(STEPS);
        (0..STEPS)
            .map(|k| {
                let angle = (f64::from(k) + 0.5) * step + low;
                let out = REACH + end * angle.cos();
                ((x + out).min(SIZE[0]) - (x - out)) * end * angle.cos() * step
            })
            .sum()
    };
    let step = std::f64::consts::FRAC_PI_2 / f64::from(STEPS);
    let round: f64 = (0..STEPS)
        .map(|k| {
            let angle = (f64::from(k) + 0.5) * step;
            slice(END - r + r * angle.sin()) * r * angle.sin() * step
        })
        .sum();
    round + slice(END) * (SIZE[2] - r)
}

fn check(name: &str, place: impl Fn(&mut Topology, SolidId) -> SolidId) {
    let mut wrong = Vec::new();
    for (r, x, y) in [
        (1.0, 16.5, 0.5),
        (1.0, 16.4, 0.5),
        (1.0, 16.5, 0.6),
        (0.5, 16.5, 0.6),
        (0.5, 16.5, 0.5),
        (0.5, 15.0, 0.5),
    ] {
        let common = shared(r, x, y);
        for op in [BooleanOp::Cut, BooleanOp::Intersect, BooleanOp::Fuse] {
            let label = format!("{name}, r {r} at ({x}, {y}), {op:?}");
            let mut topo = Topology::new();
            let part = make_box(&mut topo, SIZE[0], SIZE[1], SIZE[2]).unwrap();
            let tool = tool(&mut topo, r);
            transform_solid(&mut topo, tool, &Mat4::translation(x, y, 0.0)).unwrap();
            let (part, tool) = (place(&mut topo, part), place(&mut topo, tool));
            let [a, b] = [part, tool].map(|s| solid_volume(&topo, s, 1e-3).unwrap());
            let want = match op {
                BooleanOp::Cut => a - common,
                BooleanOp::Intersect => common,
                BooleanOp::Fuse => a + b - common,
            };
            let Some(made) = exact(&mut topo, op, part, tool) else {
                wrong.push(format!("{label}: refused"));
                continue;
            };
            let report = validate_solid(&topo, made).unwrap();
            assert!(report.is_valid(), "{label}: {:?}", report.issues);
            let mesh = tessellate_solid(&topo, made, 0.02).unwrap();
            assert!(is_watertight(&mesh), "{label}: open");
            let got = solid_volume(&topo, made, 1e-3).unwrap();
            if (got - want).abs() > 1e-4 {
                wrong.push(format!("{label}: {got}, not {want}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn as_built() {
    check("as built", |_, s| s);
}

#[test]
fn turned() {
    check("turned", |topo, s| {
        let place =
            Mat4::translation(3.0, -2.0, 5.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1);
        transform_solid(topo, s, &place).unwrap();
        s
    });
}

#[test]
fn mirrored() {
    check("mirrored", |topo, s| {
        let (on, across) = (Point3::new(0.5, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        mirror(topo, s, on, across).unwrap()
    });
}
