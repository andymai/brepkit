//! A bracket cut out of a frame whose wall is a fitted B-spline. The cut's
//! section across the wall is a fitted curve, split in pieces where it meets
//! the bracket's edges, and the faces either side walk some pieces
//! backwards. Each piece is a window of the section, cut to its span, so its
//! edge must hold its vertices in the curve's order: built in the walk's
//! order, a piece's domain read as running from the vertex its curve ends
//! at, and the edge missed both its vertices by its length. The pieces' ends
//! also sit a fitting error (6e-5 on a piece 8 long) off the vertices they
//! were merged to, which those vertices' tolerances now cover. The cut is
//! valid and takes off the bracket's overlap with the frame.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;

#[test]
fn a_cut_through_a_spline_wall_leaves_its_section_pieces_on_their_vertices() {
    let mut topo = Topology::new();
    let frame = read_step(
        include_str!("data/frame_with_a_spline_wall.step"),
        &mut topo,
    )
    .unwrap()[0];
    let bracket = read_step(
        include_str!("data/bracket_cut_from_a_spline_wall.step"),
        &mut topo,
    )
    .unwrap()[0];
    let before = solid_volume(&topo, frame, 0.01).unwrap();
    let cut = boolean(&mut topo, BooleanOp::Cut, frame, bracket).unwrap();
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
    // A reference kernel takes 293.7 off (1038030.2 to 1037736.5); the
    // meshed measure of the B-spline wall reads within a few tenths of that.
    let taken = before - solid_volume(&topo, cut, 0.01).unwrap();
    assert!((taken - 293.7).abs() < 2.0, "took off {taken}");
}
