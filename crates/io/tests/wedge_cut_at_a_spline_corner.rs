//! A rail whose corner is a small B-spline face, cut by a wedge of planes
//! whose edge crosses the rail's B-spline edge at the corner. The wedge's
//! edge crosses the rail's edge (an edge-edge crossing) and the rail's edge
//! crosses the wedge's two faces meeting along that edge (two edge-face
//! crossings): three vertices for one point, which landed up to 1.5e-7
//! apart, each within its own tolerance (1e-7) of the crossing but not
//! within 1e-7 of each other. The rail's edge was split twice there, the
//! zero-length piece between left the B-spline face's loop broken, and the
//! cut fell back to a mesh. Two paves are one point now when their vertices
//! lie within their tolerances of each other.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;

const RAIL: &str = include_str!("data/rail_spline_corner.step");
const WEDGE: &str = include_str!("data/rail_corner_wedge.step");

#[test]
fn a_wedge_cut_at_a_spline_corner_stays_exact() {
    let mut topo = Topology::new();
    let rail = read_step(RAIL, &mut topo).unwrap()[0];
    let wedge = read_step(WEDGE, &mut topo).unwrap()[0];
    let before = solid_volume(&topo, rail, 0.001).unwrap();
    let wedge_volume = solid_volume(&topo, wedge, 0.001).unwrap();
    let opts = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let result = boolean_with_options(&mut topo, BooleanOp::Cut, rail, wedge, opts)
        .expect("the exact cut succeeds");
    let report = validate_solid(&topo, result).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let removed = before - solid_volume(&topo, result, 0.001).unwrap();
    assert!(
        removed > 0.0 && removed < wedge_volume,
        "took off {removed} for a wedge of {wedge_volume}"
    );
}
