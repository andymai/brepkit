//! A boss standing on a plate, its top face's whole outline rounded at
//! r = 10: six edges, all meeting smoothly but one, each between the top
//! face and a different wall. Round the boss's foot the walls are B-spline
//! faces tangent to the plate and to each other, so the rounds of the
//! outline's edges run on into each other there, their walls meeting
//! tangentially along edges the fillet leaves as they are.
//!
//! Where such an edge does not lie in the corner's cross-section plane, the
//! ball's contact crosses it off that section: each round walked alone to
//! the corner ran its contact past its wall, on the wall's surface carried
//! on beyond the face, and the walls' trim failed. The rounds now hand the
//! ball over on the section through the crossing, one round cut back to it
//! and the other carried on to it.
//!
//! Read from STEP, written by brepkit's own writer.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_io::step::reader::read_step;
use brepkit_math::vec::Point3;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::solid::SolidId;

fn load(topo: &mut Topology) -> SolidId {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/boss_outline_tangent_walls.step");
    read_step(&std::fs::read_to_string(path).unwrap(), topo).unwrap()[0]
}

/// The edge of `solid` passing nearest `p`.
fn edge_through(topo: &Topology, solid: SolidId, p: Point3) -> EdgeId {
    let off = |e: EdgeId| {
        let edge = topo.edge(e).unwrap();
        let (a, b) = (
            topo.vertex(edge.start()).unwrap().point(),
            topo.vertex(edge.end()).unwrap().point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
        (0..=20_000)
            .map(|k| {
                let t = (t1 - t0).mul_add(f64::from(k) / 20_000.0, t0);
                (edge.curve().evaluate_with_endpoints(t, a, b) - p).length()
            })
            .fold(f64::MAX, f64::min)
    };
    let edges = solid_edges(topo, solid).unwrap();
    let best = edges
        .iter()
        .copied()
        .min_by(|&a, &b| off(a).total_cmp(&off(b)))
        .unwrap();
    assert!(off(best) < 0.5, "no edge through {p:?}: {}", off(best));
    best
}

#[test]
fn rounds_hand_over_where_their_walls_meet_tangentially() {
    let mut topo = Topology::new();
    let boss = load(&mut topo);
    let picks = [
        Point3::new(365.784_619_906_399_6, -762.967_444_793_517_6, -51.0),
        Point3::new(390.697_364_793_304, -686.371_467_280_731, -60.5),
        Point3::new(
            378.326_468_020_556,
            -740.503_492_123_927_2,
            -100.265_014_122_300_04,
        ),
        Point3::new(332.753_074_685_135_35, -783.020_301_574_135_9, -120.0),
        Point3::new(
            280.357_335_114_280_8,
            -780.719_565_749_724_4,
            -103.839_788_838_275_95,
        ),
        Point3::new(
            265.145_458_784_158_85,
            -773.677_186_923_331,
            -57.562_238_534_049_83,
        ),
    ]
    .map(|p| edge_through(&topo, boss, p));
    let result = fillet_v2(&mut topo, boss, &picks, 10.0).unwrap();
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    // The input's 34 faces, the six bands and two more at the outline's one
    // sharp corner.
    assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), 42);
    // As a reference kernel measures it, within 3e-5.
    let volume = solid_volume(&topo, result.solid, 0.1).unwrap();
    let expected = 42_049_288.75;
    assert!(
        (volume - expected).abs() < 3e-5 * expected,
        "volume {volume}, expected {expected}"
    );
}
