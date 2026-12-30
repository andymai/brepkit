//! A small tapered part, two B-spline walls between a plane top and a plane
//! foot, cut by a block whose leaning side runs down across both walls. The
//! block's side meets each wall in a fitted section that runs on about 1e-4
//! past the wall's top rim. That end came as a piece of its own, both its
//! ends on the rim's one vertex, and stayed in the result as an edge run out
//! and back. The vertex could not cover the piece's far end, so the exact
//! cut read as invalid, and the cut came back as a mesh of 279 flat faces
//! with 3% of its volume missing.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_io::step::reader::read_step;
use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::measure::{solid_bounding_box, solid_volume};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::{solid_edges, solid_faces};

/// The volume left, from a reference kernel's cut of the same two solids.
const LEFT: f64 = 36.7432;

#[test]
fn a_section_running_past_a_rim_leaves_no_crumb() {
    let poses = [
        ("upright", Mat4::identity()),
        (
            "turned",
            Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::translation(3.0, -2.0, 5.0),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    for (name, pose) in poses {
        let mut topo = Topology::new();
        let solids =
            read_step(include_str!("data/tapered_part_and_block.step"), &mut topo).unwrap();
        let [part, block] = solids[..] else {
            panic!("the file holds two solids");
        };
        for solid in [part, block] {
            transform_solid(&mut topo, solid, &pose).unwrap();
        }
        let cut = boolean(&mut topo, BooleanOp::Cut, part, block).unwrap();
        let report = validate_solid(&topo, cut).unwrap();
        assert!(report.is_valid(), "{name}: {:?}", report.issues);

        let faces = solid_faces(&topo, cut).unwrap().len();
        assert_eq!(faces, 4, "{name}: two walls, the top and the cut");
        for edge in solid_edges(&topo, cut).unwrap() {
            let edge = topo.edge(edge).unwrap();
            assert_ne!(edge.start(), edge.end(), "{name}: no edge is a loop here");
        }
        let left = solid_volume(&topo, cut, 1e-3).unwrap();
        assert!(
            (left - LEFT).abs() < 1e-3 * LEFT,
            "{name}: volume {left}, not {LEFT}"
        );
        assert!(is_watertight(&tessellate_solid(&topo, cut, 0.01).unwrap()));

        // A grid of points off the faces: in the cut where in the part and
        // out of the block.
        let bounds = solid_bounding_box(&topo, part).unwrap();
        let (low, size) = (bounds.min, bounds.max - bounds.min);
        let mut read = 0;
        for k in 0..343 {
            let at = |n: i32| (f64::from(n) + 0.43) / 7.0;
            let p = low
                + brepkit_math::vec::Vec3::new(
                    size.x() * at(k % 7),
                    size.y() * at(k / 7 % 7),
                    size.z() * at(k / 49),
                );
            let inside = |solid| match classify_point(&topo, solid, p, 1e-3, 1e-6).unwrap() {
                PointClassification::Inside => Some(true),
                PointClassification::Outside => Some(false),
                PointClassification::OnBoundary => None,
            };
            if let (Some(a), Some(b), Some(c)) = (inside(part), inside(block), inside(cut)) {
                assert_eq!(c, a && !b, "{name}: {p:?}");
                read += 1;
            }
        }
        assert!(read > 300, "{name}: {read} points read");
    }
}
