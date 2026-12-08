//! A tube whose wall is one closed B-spline surface, seamed along a
//! ruling, its elliptic end rim rounded at r = 76.2.
//!
//! The walk starts where the rim crosses the wall's seam, and the round's
//! contact on the wall lies a hair past the seam. Each Newton step at the
//! start crossed the seam and was moved a whole turn to the wall's far end,
//! whose points the file leaves a hair apart from the near end's; the next
//! step crossed back, and the solve swung across the seam without
//! converging ("no start solution"). Newton now carries a parameter on a
//! hair past its closed range and wraps it only past a thousandth of a turn.
//!
//! Read from STEP, written by brepkit's own writer.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::reader::read_step;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};

#[test]
fn a_rim_rounded_from_the_wall_s_seam_starts() {
    let mut topo = Topology::new();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/rim_start_on_wall_seam.step");
    let tube = read_step(&std::fs::read_to_string(path).unwrap(), &mut topo).unwrap()[0];
    // The rim: the ellipse on the end plane y = 792.48.
    let rim: Vec<EdgeId> = solid_edges(&topo, tube)
        .unwrap()
        .into_iter()
        .filter(|&e| {
            let edge = topo.edge(e).unwrap();
            matches!(edge.curve(), EdgeCurve::Ellipse(_))
                && (topo.vertex(edge.start()).unwrap().point().y() - 792.48).abs() < 1e-3
        })
        .collect();
    assert_eq!(rim.len(), 1);
    let result = fillet_v2(&mut topo, tube, &rim, 76.2).unwrap();
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), 6);
    // As a reference kernel measures it, within 1e-4.
    let volume = solid_volume(&topo, result.solid, 0.1).unwrap();
    let expected = 39_186_631.25;
    assert!(
        (volume - expected).abs() < 1e-4 * expected,
        "volume {volume}, expected {expected}"
    );
}
