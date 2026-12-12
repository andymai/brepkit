//! A slab intersected with a mandrel whose side is one B-spline face closed
//! round its `v` (swept round the mandrel's axis), not its `u`. The slab's
//! two faces cut the wall along two loops round it, so the wall splits into
//! bands. The band splitters take a wall closed round `u`; this one was cut
//! by sections and split into nothing, and the intersect fell back to a
//! mesh. The wall is now read with its parameters swapped (the same surface,
//! closed round `u`), its pieces turned round to keep their side; its seam
//! is a B-spline curve and one rim is four arcs, which the band stack takes.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_operations::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;

const SLAB: &str = include_str!("data/slab_round_a_mandrel.step");
const MANDREL: &str = include_str!("data/mandrel_closed_round_v.step");

#[test]
fn a_slab_intersected_with_a_wall_closed_round_v_stays_exact() {
    let mut topo = Topology::new();
    let slab = read_step(SLAB, &mut topo).unwrap()[0];
    let mandrel = read_step(MANDREL, &mut topo).unwrap()[0];
    let opts = BooleanOptions {
        mesh_fallback: false,
        ..BooleanOptions::default()
    };
    let result = boolean_with_options(&mut topo, BooleanOp::Intersect, slab, mandrel, opts)
        .expect("the exact intersect succeeds");
    let report = validate_solid(&topo, result).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    // A reference kernel's volume of the same intersect.
    let volume = solid_volume(&topo, result, 0.01).unwrap();
    assert!(
        (volume - 529.5918).abs() < 0.05,
        "volume {volume}, a reference kernel's 529.5918"
    );
}
