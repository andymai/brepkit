//! A part cut by a tool whose pins stand in its sockets, a pin's cap lying
//! flush on a plane face of the part. The pin's wall meets that face along
//! the cap's rim, a closed circle, and the coplanar phase cuts the same rim
//! into arcs at its half turns. Traced twice, the disc the rim bounds came
//! out twice, the result's Euler characteristic went wrong, and the cut fell
//! back to a mesh. Both operands are read from STEP; the cut is exact,
//! valid, and at the part's volume less its overlap with the tool.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::reader::read_step;
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::solid::SolidId;

fn load(topo: &mut Topology, name: &str) -> SolidId {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    read_step(&std::fs::read_to_string(path).unwrap(), topo).unwrap()[0]
}

#[test]
fn a_part_cut_by_pins_flush_in_its_sockets_is_exact() {
    let mut topo = Topology::new();
    let part = load(&mut topo, "flush_pin_part.step");
    let tool = load(&mut topo, "flush_pin_tool.step");
    let part_volume = solid_volume(&topo, part, 0.001).unwrap();
    let common = boolean(&mut topo, BooleanOp::Intersect, part, tool).unwrap();
    let overlap = solid_volume(&topo, common, 0.001).unwrap();
    assert!(overlap > 1.0, "the tool overlaps the part by {overlap}");

    let before = mesh_fallback_count();
    let cut = boolean(&mut topo, BooleanOp::Cut, part, tool).unwrap();
    assert_eq!(mesh_fallback_count(), before, "mesh fallback");
    let report = validate_solid(&topo, cut).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let want = part_volume - overlap;
    let volume = solid_volume(&topo, cut, 0.001).unwrap();
    assert!(
        (volume - want).abs() < 1e-6 * part_volume,
        "volume {volume}, want {want}"
    );
}
