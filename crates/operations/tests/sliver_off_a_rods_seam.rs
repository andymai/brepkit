//! A block a hair inside a rod's wall, cut off it across the rod's seam.

#![allow(missing_docs, clippy::unwrap_used)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::{face_area, solid_volume};
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::tessellate::{
    boundary_edge_count, non_manifold_edge_count, tessellate_solid,
};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::FaceSurface;

/// The block's side cuts the rod's wall along two rulings, either side of
/// the seam. The flat between them is bounded by the rim's short arcs, which
/// its plane sees edge on: their angles about the rim's centre read there as
/// 0 or half a turn, by rounding, and half a turn added half of the rim's
/// disc to the flat. The solid's volume read up to 68% too large.
#[test]
fn a_sliver_cut_off_a_rod_across_its_seam_measures_right() {
    for (r, chord) in [(25.0_f64, 0.01_f64), (7.0, 0.0025), (3.0, 0.0025)] {
        let half = 0.5 * chord;
        let side = (r * r - half * half).sqrt();
        let turn = 2.0 * (half / r).asin();
        let sliver = 0.5 * r * r * (turn - turn.sin());
        let want = 10.0 * (PI * r * r - sliver);
        for pose in 0..3 {
            for seam in [0.0, 2.0] {
                let mut topo = Topology::new();
                let mut rod = make_cylinder(&mut topo, r, 10.0).unwrap();
                transform_solid(&mut topo, rod, &Mat4::rotation_z(seam)).unwrap();
                let mut block = make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
                transform_solid(&mut topo, block, &Mat4::translation(side, -5.0, 0.0)).unwrap();
                if pose == 1 {
                    let m = Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::rotation_y(0.3);
                    transform_solid(&mut topo, rod, &m).unwrap();
                    transform_solid(&mut topo, block, &m).unwrap();
                } else if pose == 2 {
                    let (at, n) = (Point3::new(0.3, 0.0, 0.0), Vec3::new(1.0, 0.2, 0.1));
                    rod = mirror(&mut topo, rod, at, n).unwrap();
                    block = mirror(&mut topo, block, at, n).unwrap();
                }
                let exact = BooleanOptions {
                    mesh_fallback: false,
                    ..BooleanOptions::default()
                };
                let cut =
                    boolean_with_options(&mut topo, BooleanOp::Cut, rod, block, exact).unwrap();
                let case = format!("r {r}, pose {pose}, seam {seam}");
                assert!(validate_solid(&topo, cut).unwrap().is_valid(), "{case}");
                let mesh = tessellate_solid(&topo, cut, 0.01).unwrap();
                assert_eq!(boundary_edge_count(&mesh), 0, "{case}");
                assert_eq!(non_manifold_edge_count(&mesh), 0, "{case}");
                let volume = solid_volume(&topo, cut, 1e-3).unwrap();
                assert!((volume - want).abs() < 1e-9 * want, "{case}: {volume}");
                let flats: Vec<f64> = solid_faces(&topo, cut)
                    .unwrap()
                    .into_iter()
                    .filter(|&f| {
                        matches!(topo.face(f).unwrap().surface(), FaceSurface::Plane { .. })
                    })
                    .map(|f| face_area(&topo, f, 1e-3).unwrap())
                    .collect();
                let least = flats.iter().copied().fold(f64::INFINITY, f64::min);
                assert_eq!(flats.len(), 3, "{case}");
                assert!((least - 10.0 * chord).abs() < 1e-8, "{case}: {least}");
            }
        }
    }
}
