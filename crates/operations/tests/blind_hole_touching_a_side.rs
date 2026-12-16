//! A blind hole whose rim touches the side of the block it is cut from, and
//! tools whose end lies on the wall they cut through: the face there gets the
//! tool's rim twice.

#![allow(missing_docs, clippy::unwrap_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{
    boundary_edge_count, non_manifold_edge_count, tessellate_solid,
};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::solid::SolidId;

fn exact() -> BooleanOptions {
    BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    }
}

/// `solid` less all that stands above the plane `z = 5 - x tan 0.5`.
fn sloped_off(topo: &mut Topology, solid: SolidId) -> SolidId {
    let above = make_box(topo, 60.0, 60.0, 60.0).unwrap();
    let lean = Mat4::translation(0.0, 0.0, 5.0)
        * Mat4::rotation_y(0.5)
        * Mat4::translation(-30.0, -30.0, 0.0);
    transform_solid(topo, above, &lean).unwrap();
    boolean_with_options(topo, BooleanOp::Cut, solid, above, exact()).unwrap()
}

/// The pin's slanted end lies in the block's slanted top, so the top gets the
/// pin's rim twice: from the pin's wall and from its end. The two copies are
/// cut at different points, and by where the pin's seam faces, the traversal
/// ran the hole's loop twice, the result closed without the hole, and the cut
/// returned the whole block.
#[test]
fn a_blind_hole_touching_a_side_is_cut_wherever_its_seam_faces() {
    let depth = 13.0 - 9.0 * 0.5_f64.tan();
    for seam in [0.0, 1.0, 2.5, 3.5] {
        for pose in 0..3 {
            let mut topo = Topology::new();
            let block = make_box(&mut topo, 20.0, 20.0, 30.0).unwrap();
            let low = Mat4::translation(-10.0, -10.0, -10.0);
            transform_solid(&mut topo, block, &low).unwrap();
            let mut part = sloped_off(&mut topo, block);
            let rod = make_cylinder(&mut topo, 1.0, 30.0).unwrap();
            let stand = Mat4::translation(9.0, 0.0, -8.0) * Mat4::rotation_z(seam);
            transform_solid(&mut topo, rod, &stand).unwrap();
            let mut pin = sloped_off(&mut topo, rod);
            let mut within = Point3::new(9.0, 0.0, depth - 9.0);
            if pose == 1 {
                let m = Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::rotation_y(0.3);
                transform_solid(&mut topo, part, &m).unwrap();
                transform_solid(&mut topo, pin, &m).unwrap();
                within = m.mul_point(within);
            } else if pose == 2 {
                let at = Point3::new(0.3, 0.0, 0.0);
                let n = Vec3::new(1.0, 0.2, 0.1).normalize().unwrap();
                part = mirror(&mut topo, part, at, n).unwrap();
                pin = mirror(&mut topo, pin, at, n).unwrap();
                within = within - n * (2.0 * (within - at).dot(n));
            }
            for (op, want) in [
                (BooleanOp::Cut, 6000.0 - PI * depth),
                (BooleanOp::Intersect, PI * depth),
                (BooleanOp::Fuse, 6000.0),
            ] {
                let case = format!("seam {seam}, pose {pose}, {op:?}");
                let out = boolean_with_options(&mut topo, op, part, pin, exact())
                    .unwrap_or_else(|e| panic!("{case}: {e}"));
                assert!(validate_solid(&topo, out).unwrap().is_valid(), "{case}");
                let mesh = tessellate_solid(&topo, out, 0.01).unwrap();
                assert_eq!(boundary_edge_count(&mesh), 0, "{case}");
                assert_eq!(non_manifold_edge_count(&mesh), 0, "{case}");
                let volume = solid_volume(&topo, out, 1e-3).unwrap();
                assert!((volume - want).abs() < 1e-9 * want, "{case}: {volume}");
                let expected = if op == BooleanOp::Cut {
                    PointClassification::Outside
                } else {
                    PointClassification::Inside
                };
                let found = classify_point(&topo, out, within, 0.01, 1e-7).unwrap();
                assert_eq!(found, expected, "{case}");
            }
        }
    }
}

/// A pad and a pin whose outer ends lie on the rod's wall, so the wall gets
/// their rims twice, each cut where its own seam faces. The wall's seam runs
/// through the rim, beside it, or at its corner, and both sides of it must
/// keep their part of the rim.
#[test]
fn a_tool_whose_end_lies_on_a_rods_wall_cuts_across_its_seam() {
    for seam in [0.0, 0.1, 0.2, 2.0] {
        for own in [0.0, 0.1] {
            for pad in [true, false] {
                let mut topo = Topology::new();
                let rod = make_cylinder(&mut topo, 5.0, 20.0).unwrap();
                transform_solid(&mut topo, rod, &Mat4::rotation_z(seam)).unwrap();
                let around = make_cylinder(&mut topo, 5.0, 20.0).unwrap();
                transform_solid(&mut topo, around, &Mat4::rotation_z(own)).unwrap();
                let (long, place) = if pad {
                    let long = make_box(&mut topo, 10.0, 3.0, 10.0).unwrap();
                    (long, Mat4::translation(2.0, -1.3, 5.0))
                } else {
                    let long = make_cylinder(&mut topo, 1.0, 10.0).unwrap();
                    let lie = Mat4::rotation_y(std::f64::consts::FRAC_PI_2);
                    (long, Mat4::translation(0.0, 0.0, 10.0) * lie)
                };
                transform_solid(&mut topo, long, &place).unwrap();
                let tool =
                    boolean_with_options(&mut topo, BooleanOp::Intersect, long, around, exact())
                        .unwrap();
                let taken = solid_volume(&topo, tool, 1e-3).unwrap();
                for (op, want) in [
                    (BooleanOp::Cut, 500.0 * PI - taken),
                    (BooleanOp::Intersect, taken),
                ] {
                    let case = format!("seam {seam}, own {own}, pad {pad}, {op:?}");
                    let out = boolean_with_options(&mut topo, op, rod, tool, exact())
                        .unwrap_or_else(|e| panic!("{case}: {e}"));
                    assert!(validate_solid(&topo, out).unwrap().is_valid(), "{case}");
                    let mesh = tessellate_solid(&topo, out, 0.01).unwrap();
                    assert_eq!(boundary_edge_count(&mesh), 0, "{case}");
                    assert_eq!(non_manifold_edge_count(&mesh), 0, "{case}");
                    let volume = solid_volume(&topo, out, 1e-3).unwrap();
                    assert!((volume - want).abs() < 1e-7 * want, "{case}: {volume}");
                }
            }
        }
    }
}
