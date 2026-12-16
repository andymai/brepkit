//! A body with a B-spline top over walls that turn 10 degrees part way
//! along, rounded at r = 140 all round its top and down its tilted end.
//!
//! At each end of the tilted end face three rounds meet: the top's round
//! (walked, along the B-spline) and the end face's two straight rounds
//! (exact cylinders). The convex corner set back to the ball took all
//! walked rounds or all analytic ones, so these corners took neither, and
//! the top's contact ran past the top patch's end (a trimming failure).
//! Where the walls turn 10 degrees, the top's two rounds each ended on its
//! own section, and one's wall contact ran on past the walls' edge (an
//! outline crossing itself). Now a corner of mixed rounds is set back to
//! the ball as the walked ones are, and where the fillet is not made whole
//! otherwise the rounds hand over at kinks of up to 2 degrees and then 12,
//! after the corners are set back, with sections bridging each round's
//! last walked one to the common section.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_math::vec::Point3;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::solid::SolidId;

const BODY: &str = include_str!("data/body_with_spline_top_and_kinked_walls.step");

/// A point on each picked edge.
const PICKS: [(f64, f64, f64); 10] = [
    (-1490.059, 300.0, 690.749),
    (-1568.473, 247.177, 193.362),
    (-1148.697, 269.621, 320.648),
    (-1111.434, 300.0, 594.689),
    (-1097.598, 0.0, 696.442),
    (-1490.059, -300.0, 690.749),
    (-1568.473, -247.177, 193.36),
    (-1148.697, -269.621, 320.648),
    (-1111.434, -300.0, 594.689),
    (-1172.124, 0.0, 148.36),
];

/// The edge of `solid` passing nearest `p`, read at sampled points.
fn edge_near(topo: &Topology, solid: SolidId, p: Point3) -> EdgeId {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .map(|edge_id| {
            let edge = topo.edge(edge_id).unwrap();
            let (a, b) = (
                topo.vertex(edge.start()).unwrap().point(),
                topo.vertex(edge.end()).unwrap().point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            let near = (0..=200)
                .map(|k| {
                    let t = t0 + (t1 - t0) * f64::from(k) / 200.0;
                    (edge.curve().evaluate_with_endpoints(t, a, b) - p).length()
                })
                .fold(f64::INFINITY, f64::min);
            (edge_id, near)
        })
        .min_by(|x, y| x.1.total_cmp(&y.1))
        .unwrap()
        .0
}

#[test]
fn a_round_over_a_spline_top_and_kinked_walls_builds() {
    let mut topo = Topology::new();
    let body = read_step(BODY, &mut topo).unwrap()[0];
    let edges: Vec<EdgeId> = PICKS
        .iter()
        .map(|&(x, y, z)| edge_near(&topo, body, Point3::new(x, y, z)))
        .collect();
    let result = fillet_v2(&mut topo, body, &edges, 140.0).expect("the fillet builds");
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    // A reference kernel's precise volume of the same round.
    let volume = solid_volume(&topo, result.solid, 0.5).unwrap();
    assert!(
        (volume - 162_425_493.2).abs() < 1e-4 * 162_425_493.2,
        "volume {volume}, a reference kernel's 162425493.2"
    );
}
