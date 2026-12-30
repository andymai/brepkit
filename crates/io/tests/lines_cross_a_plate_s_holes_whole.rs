//! Two parts whose plane faces meet across round holes, so that a straight
//! section crosses a hole's rim. Such a section was cut at the rim, as a
//! B-spline one must be. The plane face's own reading of its holes takes a
//! line or a circle whole, and the pieces inside the hole then stayed: the
//! face split wrongly, and the result fell back to a mesh.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_io::step::reader::read_step;
use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{
    BooleanOp, BooleanOptions, boolean_with_options, mesh_fallback_count,
};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;

/// Runs `op` on the file's two solids upright, turned and mirrored. `volume`
/// is a reference kernel's for the same two solids.
fn exact_in_every_pose(file: &str, op: BooleanOp, volume: f64, faces: usize) {
    let poses = [
        ("upright", Mat4::identity()),
        (
            "turned",
            Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::translation(3.0, -2.0, 5.0),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    let merged = BooleanOptions {
        unify_faces: true,
        ..BooleanOptions::default()
    };
    for (name, pose) in poses {
        let mut topo = Topology::new();
        let solids = read_step(file, &mut topo).unwrap();
        let [a, b] = solids[..] else {
            panic!("the file holds two solids");
        };
        for solid in [a, b] {
            transform_solid(&mut topo, solid, &pose).unwrap();
        }
        let before = mesh_fallback_count();
        let result = boolean_with_options(&mut topo, op, a, b, merged).unwrap();
        assert_eq!(mesh_fallback_count(), before, "{name}: mesh fallback");
        let report = validate_solid(&topo, result).unwrap();
        assert!(report.is_valid(), "{name}: {:?}", report.issues);
        assert_eq!(solid_faces(&topo, result).unwrap().len(), faces, "{name}");
        let got = solid_volume(&topo, result, 1e-3).unwrap();
        assert!(
            (got - volume).abs() < 1e-6 * volume,
            "{name}: volume {got}, not {volume}"
        );
        let mesh = tessellate_solid(&topo, result, 0.05).unwrap();
        assert!(is_watertight(&mesh), "{name}: open mesh");
    }
}

#[test]
fn a_foot_fused_across_a_drilled_plate_is_exact() {
    let file = include_str!("data/drilled_plate_and_foot.step");
    exact_in_every_pose(file, BooleanOp::Fuse, 13_856.728_2, 36);
}

#[test]
fn a_sleeve_kept_inside_a_drilled_part_is_exact() {
    let file = include_str!("data/drilled_part_and_sleeve.step");
    exact_in_every_pose(file, BooleanOp::Intersect, 1_867.105_6, 15);
}
