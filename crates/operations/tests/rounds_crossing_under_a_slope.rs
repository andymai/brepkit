//! Two rounds of a block's top edges, cut one after the other, that meet at
//! a corner a slope has cut away but for its tip. The rounds' section is an
//! ellipse whose top the slope's edge grazes: a stretch of it a few hundredths
//! long lies on both rounds, alone or beside a longer one lower down.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::curves::Circle3D;
use brepkit_math::frame::Frame3;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::{make_planar_face, make_planar_face_from_wire};
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const SIDE: f64 = 10.0;
const TOP: f64 = 20.0;
const RADIUS: f64 = 2.0;

/// What a round of the block's top edge along x (or y) takes off.
fn round_bar(topo: &mut Topology, along_x: bool) -> SolidId {
    let at = |across: f64, z: f64| {
        if along_x {
            Point3::new(-1.0, across, z)
        } else {
            Point3::new(across, -1.0, z)
        }
    };
    let ball = at(RADIUS, TOP - RADIUS);
    let points = [at(0.0, TOP), at(0.0, TOP - RADIUS), at(RADIUS, TOP)];
    let normal = (points[1] - ball)
        .cross(points[2] - ball)
        .normalize()
        .unwrap();
    let arc = Circle3D::new(ball, normal, RADIUS).unwrap();
    let [corner, wall, top] = points.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let edges = [
        (corner, wall, EdgeCurve::Line),
        (wall, top, EdgeCurve::Circle(arc)),
        (top, corner, EdgeCurve::Line),
    ]
    .map(|(a, b, curve)| OrientedEdge::new(topo.add_edge(Edge::new(a, b, curve)), true));
    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
    let face = make_planar_face_from_wire(topo, wire).unwrap();
    let along = if along_x {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    extrude(topo, face, along, SIDE + 2.0).unwrap()
}

/// What a slope takes off: all above the plane falling `rise` a unit along x
/// and along y towards the corner, level with the top `tip` short of where
/// the rounds' contacts cross.
fn slope(topo: &mut Topology, rise: f64, tip: f64) -> SolidId {
    let on = Point3::new(RADIUS - tip, RADIUS - tip, TOP);
    let up = Vec3::new(-rise, -rise, 1.0).normalize().unwrap();
    let frame = Frame3::from_normal(on, up).unwrap();
    let corners = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
        .map(|(x, y)| on + frame.x * (30.0 * x) + frame.y * (30.0 * y));
    let face = make_planar_face(topo, &corners, 1e-7).unwrap();
    extrude(topo, face, up, 30.0).unwrap()
}

/// The part's volume, summed from its height over each point of its floor.
fn volume(rise: f64, tip: f64) -> f64 {
    const N: u32 = 1500;
    let step = SIDE / f64::from(N);
    let round = |across: f64| {
        let off = (RADIUS - across).max(0.0);
        TOP - RADIUS + (RADIUS * RADIUS - off * off).sqrt()
    };
    let mut sum = 0.0;
    for i in 0..N {
        let x = (f64::from(i) + 0.5) * step;
        for j in 0..N {
            let y = (f64::from(j) + 0.5) * step;
            let slope = TOP + rise * (x + y - 2.0 * (RADIUS - tip));
            sum += slope.min(round(x)).min(round(y));
        }
    }
    sum * step * step
}

#[test]
fn a_short_stretch_of_the_rounds_section_is_kept_and_ends_on_its_corners() {
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let poses = [
        ("as built", Mat4::identity()),
        (
            "turned",
            Mat4::translation(-31.0, 12.0, 45.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    // At 0.2 and 0.3 the slope lets the section out again lower down; at 0.5
    // only at the section's other end; at 0.8 not at all.
    for rise in [0.2, 0.3, 0.5, 0.8] {
        for tip in [0.02, 0.06, 0.3] {
            let expected = volume(rise, tip);
            for (name, pose) in &poses {
                let mut topo = Topology::new();
                let mut part = make_box(&mut topo, SIDE, SIDE, TOP).unwrap();
                let tools = [
                    slope(&mut topo, rise, tip),
                    round_bar(&mut topo, true),
                    round_bar(&mut topo, false),
                ];
                transform_solid(&mut topo, part, pose).unwrap();
                for tool in tools {
                    transform_solid(&mut topo, tool, pose).unwrap();
                    let cut = boolean_with_options(&mut topo, BooleanOp::Cut, part, tool, options);
                    assert!(cut.is_ok(), "{name}, rise {rise}, tip {tip}: {cut:?}");
                    part = cut.unwrap();
                }
                let report = validate_solid(&topo, part).unwrap();
                assert!(
                    report.is_valid(),
                    "{name}, rise {rise}, tip {tip}: {:?}",
                    report.issues
                );
                let left = solid_volume(&topo, part, 1e-4).unwrap();
                assert!(
                    (left - expected).abs() < 5e-3,
                    "{name}, rise {rise}, tip {tip}: {left}, not {expected}"
                );
            }
        }
    }
}

/// All within 60 past the plane `normal . p = d`.
fn beyond(topo: &mut Topology, normal: Vec3, d: f64) -> SolidId {
    let on = Point3::new(0.0, 0.0, 0.0) + normal * d;
    let frame = Frame3::from_normal(on, normal).unwrap();
    let corners = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
        .map(|(x, y)| on + frame.x * (60.0 * x) + frame.y * (60.0 * y));
    let face = make_planar_face(topo, &corners, 1e-7).unwrap();
    extrude(topo, face, normal, 60.0).unwrap()
}

/// A rod along x or y, its axis 1 above the origin.
fn rod(topo: &mut Topology, along_x: bool) -> SolidId {
    let quarter = std::f64::consts::FRAC_PI_2;
    let rod = make_cylinder(topo, 3.0, 24.0).unwrap();
    let lay = if along_x {
        Mat4::translation(-12.0, 0.0, 1.0) * Mat4::rotation_y(quarter)
    } else {
        Mat4::translation(0.0, -12.0, 1.0) * Mat4::rotation_x(-quarter)
    };
    transform_solid(topo, rod, &lay).unwrap();
    rod
}

/// Two grooves that cross between two slopes: the section of their walls has
/// a stretch 0.15 long, shorter than a sampling step, with a recorded crossing
/// at one of its ends only. Both ends took it, and the stretch was lost.
#[test]
fn a_stretch_with_one_recorded_crossing_keeps_both_its_ends() {
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let slopes = [
        (
            Vec3::new(-0.521_944_273, -0.649_612_243, 0.552_791_199),
            -0.406_507_275,
        ),
        (
            Vec3::new(-0.999_801_502, 0.015_173_541, -0.012_912_010),
            -1.954_251_494,
        ),
    ]
    .map(|(normal, d)| (normal.normalize().unwrap(), d));
    let poses = [
        ("as built", Mat4::identity()),
        (
            "turned",
            Mat4::translation(-31.0, 12.0, 45.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    for (name, pose) in &poses {
        let mut topo = Topology::new();
        let mut part = make_box(&mut topo, 20.0, 20.0, 8.0).unwrap();
        transform_solid(&mut topo, part, &Mat4::translation(-10.0, -10.0, -8.0)).unwrap();
        let mut tool = rod(&mut topo, false);
        let mut cuts = vec![rod(&mut topo, true)];
        cuts.extend(slopes.map(|(normal, d)| beyond(&mut topo, normal, d)));
        let last = beyond(&mut topo, slopes[1].0, slopes[1].1);
        for solid in [part, tool, last].iter().chain(&cuts) {
            transform_solid(&mut topo, *solid, pose).unwrap();
        }
        let make = |topo: &mut Topology, op, a, b| {
            let made = boolean_with_options(topo, op, a, b, options);
            assert!(made.is_ok(), "{name}, {op:?}: {made:?}");
            let made = made.unwrap();
            let report = validate_solid(topo, made).unwrap();
            assert!(report.is_valid(), "{name}, {op:?}: {:?}", report.issues);
            (made, solid_volume(topo, made, 1e-4).unwrap())
        };
        for cut in cuts {
            part = make(&mut topo, BooleanOp::Cut, part, cut).0;
        }
        tool = make(&mut topo, BooleanOp::Cut, tool, last).0;
        let both = [part, tool].map(|solid| solid_volume(&topo, solid, 1e-4).unwrap());
        let cut = make(&mut topo, BooleanOp::Cut, part, tool).1;
        let fuse = make(&mut topo, BooleanOp::Fuse, part, tool).1;
        let common = make(&mut topo, BooleanOp::Intersect, part, tool).1;
        assert!(
            (common - 3.960_956).abs() < 1e-6,
            "{name}: common {common}, not 3.960956"
        );
        assert!(
            (cut + common - both[0]).abs() < 1e-7,
            "{name}: cut {cut} and common {common} of {}",
            both[0]
        );
        assert!(
            (fuse + common - both[0] - both[1]).abs() < 1e-7,
            "{name}: fuse {fuse} and common {common} of {both:?}"
        );
    }
}
