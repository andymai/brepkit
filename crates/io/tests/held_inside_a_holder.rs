//! A part lying wholly inside a holder: an oblong link round an oblong slot
//! through the holder, its own slot's walls on the slot's. The outer faces'
//! proof declines the slot's walls, which the part wraps round: no plane of
//! them has the part on one side, and no gauge covers a cylinder with the
//! material outside it. The full boolean then fails on the walls the two
//! share, and the intersect fell back to a mesh. With every exact path
//! failed, the containment answers it, proved with the slot's walls read
//! as a hole's: the bores by their axes, and each flat wall by the part's
//! own wall it lies on. The intersect is the part, the fuse the holder, and
//! the cut of the part by the holder is empty, upright, turned and mirrored.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::reader::read_step;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::OperationsError;
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::solid::SolidId;

fn load(topo: &mut Topology, name: &str, pose: &Mat4) -> SolidId {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    let solid = read_step(&std::fs::read_to_string(path).unwrap(), topo).unwrap()[0];
    transform_solid(topo, solid, pose).unwrap();
    solid
}

fn poses() -> [(&'static str, Mat4); 3] {
    [
        ("upright", Mat4::identity()),
        (
            "turned",
            Mat4::translation(3.0, -2.0, 1.0) * Mat4::rotation_x(0.4) * Mat4::rotation_z(0.6),
        ),
        (
            "mirrored",
            Mat4::translation(1.0, 0.5, -2.0) * Mat4::scale(-1.0, 1.0, 1.0),
        ),
    ]
}

#[test]
fn a_part_held_inside_a_holder_intersects_to_itself() {
    // The slot's axis through the part, a point in the part's link beside
    // the slot and past each end of it, and one in the slot.
    let (x, y) = (-15.176_605_690_34, 8.428_833_808_072);
    let link = [
        Point3::new(x + 4.0, y, -2.0),
        Point3::new(x, y + 8.0, -2.0),
        Point3::new(x, y - 8.0, -2.0),
    ];
    let slot = Point3::new(x, y, -2.0);
    for (name, pose) in poses() {
        let mut topo = Topology::new();
        let part = load(&mut topo, "held_part.step", &pose);
        let holder = load(&mut topo, "held_holder.step", &pose);
        for p in link {
            let p = pose.mul_point(p);
            for solid in [part, holder] {
                let read = classify_point(&topo, solid, p, 0.01, 1e-7).unwrap();
                assert_eq!(read, PointClassification::Inside, "{name}: {p:?}");
            }
        }
        for solid in [part, holder] {
            let read = classify_point(&topo, solid, pose.mul_point(slot), 0.01, 1e-7).unwrap();
            assert_eq!(read, PointClassification::Outside, "{name}: the slot");
        }
        for (op, want_part) in [(BooleanOp::Intersect, true), (BooleanOp::Fuse, false)] {
            let mut topo = topo.clone();
            let want = solid_volume(&topo, if want_part { part } else { holder }, 0.001).unwrap();
            let before = mesh_fallback_count();
            let out = boolean(&mut topo, op, part, holder).unwrap();
            assert_eq!(
                mesh_fallback_count(),
                before,
                "{name}, {op:?}: mesh fallback"
            );
            let report = validate_solid(&topo, out).unwrap();
            assert!(report.is_valid(), "{name}, {op:?}: {:?}", report.issues);
            let volume = solid_volume(&topo, out, 0.001).unwrap();
            assert!(
                (volume - want).abs() < 1e-9 * want,
                "{name}, {op:?}: {volume} vs {want}"
            );
            // The faces chosen, not only their volume: the link kept and the
            // slot open.
            for p in link {
                let read = classify_point(&topo, out, pose.mul_point(p), 0.01, 1e-7).unwrap();
                assert_eq!(read, PointClassification::Inside, "{name}, {op:?}: {p:?}");
            }
            let read = classify_point(&topo, out, pose.mul_point(slot), 0.01, 1e-7).unwrap();
            assert_eq!(
                read,
                PointClassification::Outside,
                "{name}, {op:?}: the slot"
            );
        }
        assert!(
            matches!(
                boolean(&mut topo, BooleanOp::Cut, part, holder),
                Err(OperationsError::EmptyResult { .. })
            ),
            "{name}: cut"
        );
    }
}
