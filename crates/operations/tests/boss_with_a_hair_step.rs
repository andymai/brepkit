//! A boss fused on the top of a plate, its side stepping by 9e-5: the strip
//! under the step is covered twice, by a sliver wound against the face
//! around it, and the merge of flush faces takes the two apart again.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::extrude::extrude;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_polygon_wire;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{Face, FaceSurface};

#[test]
fn a_boss_whose_side_steps_by_a_hair_fuses_with_its_plate() {
    let turned = Mat4::translation(3.0, -7.0, 11.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9);
    for (pose, to, boss_first) in [
        ("as built", Mat4::identity(), false),
        ("turned", turned, false),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0), false),
        ("as built, the boss first", Mat4::identity(), true),
        ("turned, the boss first", turned, true),
    ] {
        let mut topo = Topology::new();
        let plate = make_box(&mut topo, 20.0, 20.0, 3.0).unwrap();
        transform_solid(&mut topo, plate, &Mat4::translation(-10.0, -10.0, -3.0)).unwrap();
        let outline = [
            (0.0, 0.0),
            (2.0, 0.0),
            (2.0, 9e-5),
            (5.0, 9e-5),
            (5.0, 4.0),
            (0.0, 4.0),
        ]
        .map(|(x, y)| Point3::new(x, y, 0.0));
        let up = Vec3::new(0.0, 0.0, 1.0);
        let wire = make_polygon_wire(&mut topo, &outline, 1e-7).unwrap();
        let plane = FaceSurface::Plane { normal: up, d: 0.0 };
        let profile = topo.add_face(Face::new(wire, vec![], plane));
        let boss = extrude(&mut topo, profile, up, 1.5).unwrap();
        for solid in [plate, boss] {
            transform_solid(&mut topo, solid, &to).unwrap();
        }
        let (a, b) = if boss_first {
            (boss, plate)
        } else {
            (plate, boss)
        };
        let exact = BooleanOptions {
            mesh_fallback: false,
            ..BooleanOptions::default()
        };
        let fused = boolean_with_options(&mut topo, BooleanOp::Fuse, a, b, exact).unwrap();
        let report = validate_solid(&topo, fused).unwrap();
        assert!(report.is_valid(), "{pose}: {:?}", report.issues);
        assert_eq!(solid_faces(&topo, fused).unwrap().len(), 13, "{pose}");
        let volume = solid_volume(&topo, fused, 0.01).unwrap();
        let expected = 1200.0 + 1.5 * (20.0 - 3.0 * 9e-5);
        assert!((volume - expected).abs() < 1e-6, "{pose}: {volume}");
        let mesh = tessellate_solid(&topo, fused, 0.01).unwrap();
        assert!(is_watertight(&mesh), "{pose}");
    }
}
