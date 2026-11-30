//! A plate 36 thick whose outline is one closed B-spline meeting itself at
//! a convex corner of 2.6 degrees, its wall split at half height into two
//! faces, each closed round the outline with its seam down from the corner.
//! Both rims rounded at r = 6.
//!
//! The sections a round walked once round a rim starts and ends with are
//! square to the outline's two tangents at the corner, so its band closed
//! on neither and the result came out open. Each rim is now two rounds,
//! the wall cut along its ruling halfway round, mitred at the corner.
//! Read from STEP, as a file gives the part.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;
use std::path::Path;

use brepkit_io::step::reader::read_step;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;

const R: f64 = 6.0;
const HALF: f64 = 18.0;

fn load(topo: &mut Topology) -> SolidId {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/kinked_spline_plate.step");
    read_step(&std::fs::read_to_string(path).unwrap(), topo).unwrap()[0]
}

/// The plate's closed B-spline rim at height `z`, and the angle its
/// tangents meet at.
fn rim_at(topo: &Topology, solid: SolidId, z: f64) -> (EdgeId, f64) {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find_map(|e| {
            let edge = topo.edge(e).unwrap();
            let EdgeCurve::NurbsCurve(nurbs) = edge.curve() else {
                return None;
            };
            if edge.start() != edge.end()
                || (topo.vertex(edge.start()).unwrap().point().z() - z).abs() > 1e-6
            {
                return None;
            }
            let (u0, u1) = nurbs.domain();
            let start = nurbs.derivatives(u0, 1)[1].normalize().unwrap();
            let end = nurbs.derivatives(u1, 1)[1].normalize().unwrap();
            Some((e, start.dot(end).acos()))
        })
        .expect("a closed rim at that height")
}

/// The length of the closed B-spline edge `edge`, summed from fine chords.
fn length(topo: &Topology, edge: EdgeId) -> f64 {
    let EdgeCurve::NurbsCurve(nurbs) = topo.edge(edge).unwrap().curve() else {
        panic!("edge {edge:?} is not a B-spline");
    };
    let (u0, u1) = nurbs.domain();
    let n: u32 = 200_000;
    let at = |k: u32| nurbs.evaluate((u1 - u0).mul_add(f64::from(k) / f64::from(n), u0));
    (0..n).map(|k| (at(k + 1) - at(k)).length()).sum()
}

/// Away from the corner each rim's round takes off its section,
/// `r^2 (1 - pi / 4)`, swept along the path of its centroid, `c` in from
/// the wall: `L - 2 pi c` round the outline of length `L` (Pappus; the
/// wall stands square to the plate, so `L` is the length of either rim).
/// The corner's own share differs from that by under `r^3` times its angle.
#[test]
fn a_plate_whose_outline_meets_itself_at_a_corner_is_rounded_on_both_rims() {
    let mut topo = Topology::new();
    let solid = load(&mut topo);
    let ((bottom, kink), (top, _)) = (rim_at(&topo, solid, -HALF), rim_at(&topo, solid, HALF));
    let perimeter = length(&topo, bottom);
    let centroid = R * 3.0f64.mul_add(-PI, 10.0) / (3.0 * (4.0 - PI));
    let removed = 2.0 * R * R * (1.0 - PI / 4.0) * 2.0f64.mul_add(-PI * centroid, perimeter);

    assert!(kink > 0.04, "the outline meets itself at {kink} only");
    let before = solid_volume(&topo, solid, 1e-3).unwrap();
    let result = fillet_v2(&mut topo, solid, &[bottom, top], R).unwrap();
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    assert_eq!(
        solid_faces(&topo, result.solid).unwrap().len(),
        10,
        "the two caps, the two walls each cut in two, and each rim's two rounds"
    );
    let mesh = tessellate_solid(&topo, result.solid, 0.05).unwrap();
    assert!(is_watertight(&mesh), "mesh not watertight");
    let lost = before - solid_volume(&topo, result.solid, 1e-3).unwrap();
    let allowance = 2.0 * R * R * R * kink;
    assert!(
        (lost - removed).abs() <= allowance,
        "lost {lost}, the smooth round {removed}, allowed {allowance}"
    );
}
