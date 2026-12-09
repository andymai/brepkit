//! A part swept along a spline rail, read from a file whose curves end a
//! little off their vertices (2.7e-4 on edges 1.6 long, more than a
//! ten-thousandth of them), cut by a tool. The reader covers those gaps with
//! the vertices' tolerances. The cut keeps the part's edges as they are but
//! builds its own vertices at the linear tolerance, so the result read as
//! invalid ("its curve misses its start vertex") though no edge moved. A
//! result vertex now takes a gap within the largest tolerance an input
//! vertex held: the cut is valid.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;

#[test]
fn a_cut_keeps_the_vertex_gaps_its_inputs_held() {
    let mut topo = Topology::new();
    let part = read_step(include_str!("data/swept_spline_rail_part.step"), &mut topo).unwrap()[0];
    let tool = read_step(include_str!("data/swept_spline_rail_tool.step"), &mut topo).unwrap()[0];
    assert!(
        validate_solid(&topo, part).unwrap().is_valid(),
        "the part reads valid"
    );
    let cut = boolean(&mut topo, BooleanOp::Cut, part, tool).unwrap();
    let report = validate_solid(&topo, cut).unwrap();
    assert!(
        report.is_valid(),
        "{:?}",
        report
            .issues
            .iter()
            .map(|i| &i.description)
            .collect::<Vec<_>>()
    );
}
