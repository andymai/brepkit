//! Cuts of the bar an arc's round takes off a tapered bore's rim, where the
//! bar's contacts come to the part's own edges at a hair's angle: read from
//! STEP, a crossing found twice lies up to a few 1e-5 from itself.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;

/// The part less the tool and the tool's share of it, exact and whole, add up
/// to the part, and the share is `taken` (by another kernel's common of the
/// two, and by points sampled in both) in every pose.
fn check(part: &str, tool: &str, taken: f64) {
    for (name, pose) in [
        ("as read", Mat4::identity()),
        (
            "turned",
            Mat4::translation(-31.0, 12.0, 45.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ] {
        let mut volumes = Vec::new();
        for op in [BooleanOp::Cut, BooleanOp::Intersect] {
            let mut topo = Topology::new();
            let part = read_step(part, &mut topo).unwrap()[0];
            let tool = read_step(tool, &mut topo).unwrap()[0];
            transform_solid(&mut topo, part, &pose).unwrap();
            transform_solid(&mut topo, tool, &pose).unwrap();
            volumes.push(solid_volume(&topo, part, 1e-4).unwrap());
            let options = BooleanOptions {
                mesh_fallback: false,
                ..BooleanOptions::default()
            };
            let result = boolean_with_options(&mut topo, op, part, tool, options).unwrap();
            let report = validate_solid(&topo, result).unwrap();
            assert!(report.is_valid(), "{name} {op:?}: {:?}", report.issues);
            assert!(solid_faces(&topo, result).unwrap().len() < 20, "{name}");
            volumes.push(solid_volume(&topo, result, 1e-4).unwrap());
        }
        let [whole, cut, _, share] = volumes[..] else {
            unreachable!()
        };
        assert!(
            (cut + share - whole).abs() < 1e-3 * share,
            "{name}: {cut} and {share} do not make {whole}"
        );
        assert!(
            (share - taken).abs() < 2e-3 * taken,
            "{name}: the tool holds {share} of the part, not {taken}"
        );
    }
}

/// The part's own round ends where the tool's does, and an ellipse of the
/// part's lies in the tool's end plane.
#[test]
fn a_round_s_bar_cut_beside_another_round() {
    check(
        include_str!("data/round_beside_round_part.step"),
        include_str!("data/round_beside_round_tool.step"),
        1.119_596,
    );
}

/// The tool's end touches the bore's wall along its edge.
#[test]
fn a_round_s_bar_cut_along_a_cone() {
    check(
        include_str!("data/round_beside_cone_part.step"),
        include_str!("data/round_beside_cone_tool.step"),
        1.683_607,
    );
}

/// The tool's round is tangent to its end plane, where an edge of the part
/// lies: that edge grazes the round at the corner the two make. Its crossing
/// stands 2e-7 to 3e-7 from the corner, by the pose's rounding.
#[test]
fn a_round_s_foot_on_a_wall_keeps_its_corner_whole() {
    let (part, tool) = (
        include_str!("data/round_foot_on_a_wall_part.step"),
        include_str!("data/round_foot_on_a_wall_tool.step"),
    );
    check(part, tool, 9.239_827);
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    for k in 1..=20 {
        let nudge = 1.1e-9 * f64::from(k);
        let pose = Mat4::translation(nudge, -0.7 * nudge, 0.9 * nudge);
        let mut topo = Topology::new();
        let part = read_step(part, &mut topo).unwrap()[0];
        let tool = read_step(tool, &mut topo).unwrap()[0];
        transform_solid(&mut topo, part, &pose).unwrap();
        transform_solid(&mut topo, tool, &pose).unwrap();
        let whole = solid_volume(&topo, part, 1e-4).unwrap();
        let cut = boolean_with_options(&mut topo, BooleanOp::Cut, part, tool, options);
        assert!(cut.is_ok(), "moved {k} times 1.1e-9: {cut:?}");
        let taken = whole - solid_volume(&topo, cut.unwrap(), 1e-4).unwrap();
        assert!((taken - 9.239_827).abs() < 1e-5, "moved {k}: {taken}");
    }
}

/// As above, with another corner close by the one the edge grazes at, on the
/// round but off the edge.
#[test]
fn a_corner_beside_the_grazing_one_is_not_taken_for_it() {
    let (part, tool) = (
        include_str!("data/round_beside_a_corner_part.step"),
        include_str!("data/round_beside_a_corner_tool.step"),
    );
    check(part, tool, 1.188_105);
    for (name, pose) in [
        (
            "moved",
            Mat4::translation(1.1e-9 * 5.0, -0.7e-9 * 5.0, 0.9e-9 * 5.0),
        ),
        ("turned", Mat4::rotation_y(1e-9 * 37.0)),
    ] {
        let mut topo = Topology::new();
        let part = read_step(part, &mut topo).unwrap()[0];
        let tool = read_step(tool, &mut topo).unwrap()[0];
        transform_solid(&mut topo, part, &pose).unwrap();
        transform_solid(&mut topo, tool, &pose).unwrap();
        let options = BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        };
        let cut = boolean_with_options(&mut topo, BooleanOp::Cut, part, tool, options);
        assert!(cut.is_ok(), "{name}: {cut:?}");
    }
}
