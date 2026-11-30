//! A part lying wholly inside a holder whose bores pass near it. Every
//! containment test holds but the outer faces' proof, which declines a
//! bore's wall near the part (no gauge covers a cylinder with the material
//! outside it). The full boolean then fails on the walls the two share, and
//! the intersect fell back to a mesh. With every exact path failed, the
//! containment answers it: the intersect is the part, the fuse the holder,
//! and the cut of the part by the holder is empty.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::reader::read_step;
use brepkit_operations::OperationsError;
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
fn a_part_held_inside_a_holder_intersects_to_itself() {
    for (op, want_part) in [(BooleanOp::Intersect, true), (BooleanOp::Fuse, false)] {
        let mut topo = Topology::new();
        let part = load(&mut topo, "held_part.step");
        let holder = load(&mut topo, "held_holder.step");
        let want = solid_volume(&topo, if want_part { part } else { holder }, 0.001).unwrap();
        let before = mesh_fallback_count();
        let out = boolean(&mut topo, op, part, holder).unwrap();
        assert_eq!(mesh_fallback_count(), before, "{op:?}: mesh fallback");
        let report = validate_solid(&topo, out).unwrap();
        assert!(report.is_valid(), "{op:?}: {:?}", report.issues);
        let volume = solid_volume(&topo, out, 0.001).unwrap();
        assert!(
            (volume - want).abs() < 1e-9 * want,
            "{op:?}: {volume} vs {want}"
        );
    }
    let mut topo = Topology::new();
    let part = load(&mut topo, "held_part.step");
    let holder = load(&mut topo, "held_holder.step");
    assert!(matches!(
        boolean(&mut topo, BooleanOp::Cut, part, holder),
        Err(OperationsError::EmptyResult { .. })
    ));
}
