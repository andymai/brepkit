//! A body whose wall is a large B-spline face, cut by a tool whose face's
//! section with the wall ends where one of the wall's boundary edges
//! crosses the tool's face. The section, marched, ends 4.3e-3 short of that
//! crossing; phase FF ends it at the crossing's vertex all the same, growing
//! the vertex's tolerance to hold it. The face splitter read the section's
//! ends from its curve, though, trusting a crossing vertex only within 1e-3,
//! so the section's end missed the boundary's split there, dangled, and the
//! wall split into nothing: the cut fell back to a mesh. A crossing vertex
//! within its own tolerance of the curve's end is now the section's end.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;

const BODY: &str = include_str!("data/spline_body.step");
const CUTTER: &str = include_str!("data/spline_body_cutter.step");

#[test]
fn a_cut_whose_section_ends_at_a_crossing_stays_exact() {
    let mut topo = Topology::new();
    let body = read_step(BODY, &mut topo).unwrap()[0];
    let cutter = read_step(CUTTER, &mut topo).unwrap()[0];
    let before = solid_volume(&topo, body, 0.01).unwrap();
    let cutter_volume = solid_volume(&topo, cutter, 0.01).unwrap();
    let opts = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let result = boolean_with_options(&mut topo, BooleanOp::Cut, body, cutter, opts)
        .expect("the exact cut succeeds");
    let report = validate_solid(&topo, result).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let removed = before - solid_volume(&topo, result, 0.01).unwrap();
    assert!(
        removed > 0.0 && removed < cutter_volume,
        "took off {removed} for a cutter of {cutter_volume}"
    );
}
