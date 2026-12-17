//! A pin whose end is rounded into a flat, cut by a part whose wall lies
//! flush with that flat and runs out across the round.
//!
//! The round is a torus touching the flat's plane along one circle, the
//! torus's rim with the flat. The tool's wall, in that plane, meets the
//! torus along that circle, cut between the wall's straight edges. Each arc
//! was refitted as a B-spline, which no edge of the torus (the exact rim
//! circle it runs along) could be proved one with: the torus face was
//! walked with both, read apart by their headings, the face came out whole
//! and the cut fell back to the mesh.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;

const PART: &str = include_str!("data/pin_rounded_flush_with_a_wall_part.step");
const TOOL: &str = include_str!("data/pin_rounded_flush_with_a_wall_tool.step");

#[test]
fn a_pin_rounded_flush_with_a_wall_cuts_exactly() {
    let mut topo = Topology::new();
    let part = read_step(PART, &mut topo).unwrap()[0];
    let tool = read_step(TOOL, &mut topo).unwrap()[0];
    let before = mesh_fallback_count();
    let cut = boolean(&mut topo, BooleanOp::Cut, part, tool).unwrap();
    assert_eq!(
        mesh_fallback_count(),
        before,
        "the cut fell back to the mesh"
    );
    let report = validate_solid(&topo, cut).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    // A second engine's result for the same cut agrees with this volume to
    // a thousandth.
    let volume = solid_volume(&topo, cut, 1e-3).unwrap();
    assert!(
        (volume - 2026.4768).abs() < 1e-5 * 2026.4768,
        "volume {volume} for 2026.4768"
    );
}
