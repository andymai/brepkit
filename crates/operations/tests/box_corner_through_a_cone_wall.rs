//! A box whose upright corner pokes out through a cone's wall below the box's
//! top.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cone};
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::FaceSurface;

/// The box's two sides and its top bound a patch of the cone's wall that
/// touches neither the rim, the apex nor the seam.
#[test]
fn a_box_corner_through_a_cone_wall_parts_a_patch_from_it() {
    for turn in [0.0, 1.0] {
        let mut volumes = [0.0; 3];
        let mut operands = [0.0; 2];
        for (k, op) in [BooleanOp::Fuse, BooleanOp::Cut, BooleanOp::Intersect]
            .into_iter()
            .enumerate()
        {
            let mut topo = Topology::new();
            let cone = make_cone(&mut topo, 2.5, 0.0, 5.5).unwrap();
            let block = make_box(&mut topo, 4.2, 4.2, 3.5).unwrap();
            let pose = Mat4::rotation_z(turn) * Mat4::translation(-3.0, -3.0, -1.0);
            transform_solid(&mut topo, block, &pose).unwrap();
            operands = [cone, block].map(|s| solid_volume(&topo, s, 0.01).unwrap());

            let before = mesh_fallback_count();
            let solid = boolean(&mut topo, op, cone, block).unwrap();
            assert_eq!(mesh_fallback_count(), before, "{op:?}, turn {turn}");
            let walls = solid_faces(&topo, solid)
                .unwrap()
                .into_iter()
                .filter(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Cone(_)))
                .count();
            assert!(walls > 0, "{op:?}, turn {turn}: the wall is a cone");
            volumes[k] = solid_volume(&topo, solid, 0.01).unwrap();
        }
        let [cone, block] = operands;
        let [fused, cut, common] = volumes;
        assert!(
            (cut + common - cone).abs() < 1e-9,
            "turn {turn}: cut {cut} and common {common} are not the cone {cone}"
        );
        assert!(
            (fused - block - cut).abs() < 1e-9,
            "turn {turn}: fused {fused} is not the block {block} and the cut {cut}"
        );
    }
}
