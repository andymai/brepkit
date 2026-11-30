//! A block standing in a ring plate, its inner end across the ring a little
//! outside the bore. The plate is a disc with two flats, each notched in to
//! the ring, so its outline's arcs have chords across the ring. On the plate's underside the
//! block's inner end is a section lying wholly inside the ring, and its line
//! crosses those chords and the notches' sides only beyond one of its ends; the clip read the
//! crossings as the outermost pair, clamped them to nothing and dropped the
//! section. The underside then split into nothing and the fuse fell back to
//! a mesh. The fuse is exact, valid and at its closed-form volume.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::solid::SolidId;

const R: f64 = 48.0;
const FLAT: f64 = 46.315;
const BORE: f64 = 29.45;
const BOTTOM: f64 = 13.0;
const TOP: f64 = 20.0;
const INNER: f64 = 29.838;
const OUTER: f64 = 47.714;
const HALF_WIDTH: f64 = 2.87;
const BLOCK_TOP: f64 = 15.0;

fn placed_box(topo: &mut Topology, lo: [f64; 3], hi: [f64; 3]) -> SolidId {
    let b = make_box(topo, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]).unwrap();
    transform_solid(topo, b, &Mat4::translation(lo[0], lo[1], lo[2])).unwrap();
    b
}

fn ring_plate(topo: &mut Topology, seam: f64) -> SolidId {
    let disc = make_cylinder(topo, R, TOP - BOTTOM).unwrap();
    // The disc's seam on a flat, so each arc of the outline is whole.
    let on_a_flat = Mat4::translation(0.0, 0.0, BOTTOM) * Mat4::rotation_z(seam.to_radians());
    transform_solid(topo, disc, &on_a_flat).unwrap();
    let slab = placed_box(topo, [-50.0, -FLAT, 12.0], [50.0, FLAT, 21.0]);
    let flatted = boolean(topo, BooleanOp::Intersect, disc, slab).unwrap();
    let bore = make_cylinder(topo, BORE, 10.0).unwrap();
    transform_solid(topo, bore, &Mat4::translation(0.0, 0.0, 12.0)).unwrap();
    let mut plate = boolean(topo, BooleanOp::Cut, flatted, bore).unwrap();
    for (lo, hi) in [(-50.0, -INNER), (INNER, 50.0)] {
        let notch = placed_box(topo, [-HALF_WIDTH, lo, 12.0], [HALF_WIDTH, hi, 21.0]);
        plate = boolean(topo, BooleanOp::Cut, plate, notch).unwrap();
    }
    plate
}

fn plate_volume() -> f64 {
    let segment = R * R * (FLAT / R).acos() - FLAT * (R * R - FLAT * FLAT).sqrt();
    let notches = 2.0 * 2.0 * HALF_WIDTH * (FLAT - INNER);
    (PI * R * R - 2.0 * segment - PI * BORE * BORE - notches) * (TOP - BOTTOM)
}

#[test]
fn a_block_whose_end_crosses_a_ring_beside_its_bore_fuses_exactly() {
    let footprint = (OUTER - INNER) * 2.0 * HALF_WIDTH;
    let want = plate_volume() + footprint * BLOCK_TOP - footprint * (BLOCK_TOP - BOTTOM);
    for (seam, turn) in [90.0_f64, 270.0]
        .into_iter()
        .flat_map(|seam| [45.0_f64, 135.0, 225.0, 315.0].map(|turn| (seam, turn)))
    {
        let mut topo = Topology::new();
        let plate = ring_plate(&mut topo, seam);
        let block = placed_box(
            &mut topo,
            [INNER, -HALF_WIDTH, 0.0],
            [OUTER, HALF_WIDTH, BLOCK_TOP],
        );
        transform_solid(&mut topo, block, &Mat4::rotation_z(turn.to_radians())).unwrap();

        let before = mesh_fallback_count();
        let fused = boolean(&mut topo, BooleanOp::Fuse, plate, block).unwrap();
        assert_eq!(
            mesh_fallback_count(),
            before,
            "mesh fallback, seam {seam}, block at {turn} degrees"
        );
        let report = validate_solid(&topo, fused).unwrap();
        assert!(
            report.is_valid(),
            "seam {seam}, block at {turn} degrees: {:?}",
            report.issues
        );
        let volume = solid_volume(&topo, fused, 0.001).unwrap();
        assert!(
            (volume - want).abs() < 1e-6 * want,
            "seam {seam}, block at {turn} degrees: volume {volume}, want {want}"
        );
    }
}
