//! A slab cut by a second slab of the same outline, overlapping it along
//! their extrusion: two parts drawn from one sketch and written to a file
//! each, so their B-spline walls agree only to the files' digits (a corner
//! of one stands 5.2e-7 off the other's).
//!
//! The tool's end cap lies inside the part, and its sections with the
//! part's walls run along the cap's own edges, on the tool's copies of
//! those walls. Where a wall's corner differs, a section ends that far from
//! the cap's corner vertex at another vertex (where the tool's straight
//! edge crosses the cap), so it was never linked to the cap's edge it runs
//! along: the cap was walked with both, which leave its corner along one
//! tangent, and the walk took the wrong one (the face kept whole, its loop
//! open) and the cut fell back to the mesh.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;

const PART: &str = include_str!("data/slabs_flush_to_file_digits_part.step");
const TOOL: &str = include_str!("data/slabs_flush_to_file_digits_tool.step");

#[test]
fn a_slab_cut_by_one_of_its_outline_off_by_a_file_s_digits_stays_exact() {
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
    // A reference kernel's volume of the same cut.
    let volume = solid_volume(&topo, cut, 1e-3).unwrap();
    assert!(
        (volume - 9_676_979.888).abs() < 1e-6 * 9_676_979.888,
        "volume {volume}, a reference kernel's 9676979.888"
    );
}
