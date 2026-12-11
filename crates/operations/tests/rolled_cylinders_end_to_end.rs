//! Cylinders of one radius end to end on one axis, each turned about it: their
//! rims are one circle, with a seam vertex of each on it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_cylinder;
use brepkit_operations::tessellate::{boundary_edge_count, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;

#[test]
fn cylinders_end_to_end_fuse_at_once_however_they_are_turned() {
    let (radius, length) = (0.9, 10.0);
    for roll in [0.0, 0.3, 1.0, PI] {
        for count in [2_u32, 3] {
            let mut topo = Topology::new();
            let rods: Vec<_> = (0..count)
                .map(|k| {
                    let rod = make_cylinder(&mut topo, radius, length).unwrap();
                    let at = Mat4::translation(0.0, 0.0, length * f64::from(k))
                        * Mat4::rotation_z(roll * f64::from(k));
                    transform_solid(&mut topo, rod, &at).unwrap();
                    rod
                })
                .collect();
            let name = format!("{count} rods turned {roll}");
            let fused = brepkit_algo::gfa::fuse_n(&mut topo, &rods)
                .map_err(|e| format!("{name}: {e}"))
                .unwrap();
            let report = validate_solid(&topo, fused).unwrap();
            assert!(report.is_valid(), "{name}: {:?}", report.issues);
            let planes = solid_faces(&topo, fused)
                .unwrap()
                .into_iter()
                .filter(|&f| topo.face(f).unwrap().surface().is_planar())
                .count();
            assert_eq!(planes, 2, "{name}");
            let mesh = tessellate_solid(&topo, fused, 0.005).unwrap();
            assert_eq!(boundary_edge_count(&mesh), 0, "{name}: open mesh");
            let expected = PI * radius * radius * length * f64::from(count);
            let volume = solid_volume(&topo, fused, 0.0005).unwrap();
            assert!(
                (volume - expected).abs() < 1e-6 * expected,
                "{name}: volume {volume} should be {expected}"
            );
        }
    }
}
