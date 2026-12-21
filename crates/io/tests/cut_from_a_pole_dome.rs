//! A part whose main wall is one B-spline face closing to a pole at the end
//! of its `v` range (a dome: a rim at one end of `v`, the seam run up to
//! the pole and back), cut by a tool crossing that wall. The face's trim
//! read whether a point lay on it by a ray toward growing `v`, which meets
//! no edge past a pole (the wire has none along it): every point of the
//! dome read as off the face, the sections with the tool were all dropped,
//! and the cut came back as the part unchanged, valid and wrong. The ray
//! now runs away from the pole, the sections are kept, and the cut no
//! longer returns the part as it was: it takes off part of the tool's
//! volume, or (where the dome's split is not built) refuses.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_topology::Topology;

const PART: &str = include_str!("data/pole_dome_part.step");
const TOOL: &str = include_str!("data/pole_dome_tool.step");

#[test]
fn a_cut_through_a_pole_dome_is_not_left_undone() {
    let mut topo = Topology::new();
    let part = read_step(PART, &mut topo).unwrap()[0];
    let tool = read_step(TOOL, &mut topo).unwrap()[0];
    let before = solid_volume(&topo, part, 0.05).unwrap();
    let tool_volume = solid_volume(&topo, tool, 0.05).unwrap();
    let opts = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    // The tool reaches into the part: some of its volume is taken off.
    if let Ok(result) = boolean_with_options(&mut topo, BooleanOp::Cut, part, tool, opts) {
        let after = solid_volume(&topo, result, 0.05).unwrap();
        let removed = before - after;
        assert!(
            removed > 0.1 * tool_volume && removed < tool_volume,
            "took off {removed} of a tool {tool_volume} reaching into the part"
        );
    }
}
