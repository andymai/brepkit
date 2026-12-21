//! Tools whose ends lie on the wall of a rod or a cone, fused on to it. The
//! wall keeps the tool's outline in it, so it is no rectangle in its own
//! parameters, and no plane beside it tells.

#![allow(missing_docs, clippy::unwrap_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::{solid_center_of_mass, solid_surface_area, solid_volume};
use brepkit_operations::primitives::{make_box, make_cone, make_cylinder};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::solid::SolidId;

const HEIGHT: f64 = 20.0;

fn boolean(topo: &mut Topology, op: BooleanOp, a: SolidId, b: SolidId) -> SolidId {
    let exact = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    boolean_with_options(topo, op, a, b, exact).unwrap()
}

/// A rod or a cone standing at the origin, its radius 5 at the foot and `top`
/// at the head, turned by `seam`.
fn body(topo: &mut Topology, top: f64, seam: f64) -> SolidId {
    let solid = if top < 5.0 {
        make_cone(topo, 5.0, top, HEIGHT).unwrap()
    } else {
        make_cylinder(topo, 5.0, HEIGHT).unwrap()
    };
    transform_solid(topo, solid, &Mat4::rotation_z(seam)).unwrap();
    solid
}

/// A leaning pad and a pin that end on the wall lie within the body, so the
/// body fused with either measures as the body alone.
#[test]
fn a_tool_within_a_body_up_to_its_wall_adds_nothing() {
    for (top, seams) in [(5.0, [0.0, 0.1, 2.0]), (3.0, [0.0, 0.1, 2.0])] {
        let volume = PI * HEIGHT / 3.0 * (25.0 + 5.0 * top + top * top);
        let slant = HEIGHT.hypot(5.0 - top);
        let area = PI * (25.0 + top * top + (5.0 + top) * slant);
        let middle =
            0.25 * HEIGHT * (25.0 + 10.0 * top + 3.0 * top * top) / (25.0 + 5.0 * top + top * top);
        for seam in seams {
            for pad in [true, false] {
                let case = format!("head {top}, seam {seam}, pad {pad}");
                let mut topo = Topology::new();
                let solid = body(&mut topo, top, seam);
                let around = body(&mut topo, top, 2.4);
                let (long, place) = if pad {
                    let long = make_box(&mut topo, 10.0, 3.0, 6.0).unwrap();
                    (
                        long,
                        Mat4::translation(2.0, -1.3, 7.0) * Mat4::rotation_x(0.3),
                    )
                } else {
                    let long = make_cylinder(&mut topo, 1.0, 10.0).unwrap();
                    let lie = Mat4::rotation_y(std::f64::consts::FRAC_PI_2);
                    (long, Mat4::translation(0.0, 0.0, 10.0) * lie)
                };
                transform_solid(&mut topo, long, &place).unwrap();
                let tool = boolean(&mut topo, BooleanOp::Intersect, long, around);
                let fused = boolean(&mut topo, BooleanOp::Fuse, solid, tool);
                assert!(validate_solid(&topo, fused).unwrap().is_valid(), "{case}");

                let read = solid_volume(&topo, fused, 1e-3).unwrap();
                assert!(
                    (read - volume).abs() < 1e-7 * volume,
                    "{case}: volume {read}, not {volume}"
                );
                let read = solid_surface_area(&topo, fused, 1e-3).unwrap();
                assert!(
                    (read - area).abs() < 1e-7 * area,
                    "{case}: area {read}, not {area}"
                );
                let read = solid_center_of_mass(&topo, fused, 1e-3).unwrap();
                let want = Point3::new(0.0, 0.0, middle);
                assert!(
                    (read - want).length() < 1e-3,
                    "{case}: centre {read:?}, not {want:?}"
                );
            }
        }
    }
}
