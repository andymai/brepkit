//! A 60 x 60 x 10 plate with a round hole, and a 40 x 40 pocket sunk 3 into
//! its top round the hole, which lies near the pocket's corner: the pocket's
//! floor holds the hole. Then a square post with a round bore near its corner
//! standing on a plate: the plate's top under the bore is a disc inside the
//! post's foot.
//!
//! Each boolean runs upright, turned and mirrored.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeMap;
use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::solid::SolidId;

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

/// The box from `lo` to `hi`, placed by `pose`.
fn block(topo: &mut Topology, pose: &Mat4, lo: [f64; 3], hi: [f64; 3]) -> SolidId {
    let block = make_box(topo, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]).unwrap();
    transform_solid(
        topo,
        block,
        &(*pose * Mat4::translation(lo[0], lo[1], lo[2])),
    )
    .unwrap();
    block
}

/// A rod of radius `r` up from `at`, `height` long, placed by `pose`.
fn rod(topo: &mut Topology, pose: &Mat4, r: f64, at: [f64; 3], height: f64) -> SolidId {
    let rod = make_cylinder(topo, r, height).unwrap();
    transform_solid(topo, rod, &(*pose * Mat4::translation(at[0], at[1], at[2]))).unwrap();
    rod
}

fn exact(topo: &mut Topology, op: BooleanOp, a: SolidId, b: SolidId, what: &str) -> SolidId {
    let options = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, op, a, b, options).unwrap_or_else(|e| panic!("{what}: {e}"))
}

fn assert_exact(
    topo: &Topology,
    solid: SolidId,
    (volume, planes): (f64, usize),
    pose: &Mat4,
    probes: &[(Point3, bool)],
    what: &str,
) {
    let report = validate_solid(topo, solid).unwrap();
    assert!(report.is_valid(), "{what}: {:?}", report.issues);
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for f in solid_faces(topo, solid).unwrap() {
        *kinds
            .entry(topo.face(f).unwrap().surface().type_tag())
            .or_default() += 1;
    }
    assert_eq!(
        kinds,
        BTreeMap::from([("cylinder", 1), ("plane", planes)]),
        "{what}"
    );
    let measured = solid_volume(topo, solid, 1e-4).unwrap();
    assert!(
        (measured - volume).abs() <= 1e-9 * volume,
        "{what}: volume {measured}, expected {volume}"
    );
    assert!(
        is_watertight(&tessellate_solid(topo, solid, 0.01).unwrap()),
        "{what}: open mesh"
    );
    for &(p, inside) in probes {
        let want = if inside {
            PointClassification::Inside
        } else {
            PointClassification::Outside
        };
        let read = classify_point(topo, solid, pose.mul_point(p), 0.01, 1e-7).unwrap();
        assert_eq!(read, want, "{what}: at {p:?}");
    }
}

#[test]
fn a_pocket_whose_corner_lies_near_a_hole_cuts_exactly() {
    for (name, pose) in poses() {
        for (x, y) in [(5.0, 5.0), (3.0, 3.0), (36.0, 4.0), (20.0, 20.0)] {
            let what = format!("{name}, hole at ({x}, {y})");
            let mut topo = Topology::new();
            let plate = block(&mut topo, &pose, [-10.0, -10.0, 0.0], [50.0, 50.0, 10.0]);
            let drill = rod(&mut topo, &pose, 2.0, [x, y, -1.0], 12.0);
            let drilled = exact(&mut topo, BooleanOp::Cut, plate, drill, &what);
            let tool = block(&mut topo, &pose, [0.0, 0.0, 7.0], [40.0, 40.0, 11.0]);
            let cut = exact(&mut topo, BooleanOp::Cut, drilled, tool, &what);
            let volume = 36000.0 - 4800.0 - PI * 4.0 * 7.0;
            let probes = [
                (Point3::new(x, y, 5.0), false),
                (Point3::new(x + 2.2, y, 6.5), true),
                (Point3::new(x + 2.2, y, 7.5), false),
                (Point3::new(-5.0, -5.0, 9.0), true),
            ];
            assert_exact(&topo, cut, (volume, 11), &pose, &probes, &what);
        }
    }
}

#[test]
fn a_bored_post_near_whose_corner_the_bore_lies_cuts_a_pocket_with_a_pin() {
    for (name, pose) in poses() {
        let mut topo = Topology::new();
        let post = block(&mut topo, &pose, [0.0, 0.0, 7.0], [40.0, 40.0, 20.0]);
        let drill = rod(&mut topo, &pose, 2.0, [5.0, 5.0, 6.0], 15.0);
        let post = exact(&mut topo, BooleanOp::Cut, post, drill, name);
        let plate = block(&mut topo, &pose, [-10.0, -10.0, 0.0], [50.0, 50.0, 10.0]);
        let part = exact(&mut topo, BooleanOp::Cut, plate, post, name);
        let volume = 36000.0 - 4800.0 + PI * 4.0 * 3.0;
        let probes = [
            (Point3::new(5.0, 5.0, 9.0), true),
            (Point3::new(1.0, 1.0, 9.0), false),
            (Point3::new(1.0, 1.0, 6.0), true),
        ];
        assert_exact(&topo, part, (volume, 12), &pose, &probes, name);
    }
}
