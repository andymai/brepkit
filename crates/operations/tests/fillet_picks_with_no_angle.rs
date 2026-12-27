//! A pick of a fillet can name an edge that has no angle to round. An edge
//! where two surfaces meet smoothly, such as the line where a round runs out
//! on its wall, is a request that cannot be met, and the result names it as
//! failed. An edge inside one surface, such as a wall's seam, asks for
//! nothing: with an edge that has an angle it is passed over, and alone it
//! fails, since the fillet has nothing to do.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::{FRAC_PI_4, PI};

use brepkit_blend::BlendResult;
use brepkit_blend::radius_law::RadiusLaw;
use brepkit_operations::OperationsError;
use brepkit_operations::blend_ops::{all_blended, fillet_v2, fillet_v2_variable};
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cylinder};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::solid::SolidId;

type Fillet = fn(&mut Topology, SolidId, &[EdgeId]) -> Result<BlendResult, OperationsError>;

const RADIUS: f64 = 1.0;

const FILLETS: [(&str, Fillet); 2] = [
    ("at one radius", |topo, solid, edges| {
        fillet_v2(topo, solid, edges, RADIUS)
    }),
    ("by laws", |topo, solid, edges| {
        let laws = edges
            .iter()
            .map(|&edge| (edge, RadiusLaw::Constant(RADIUS)))
            .collect();
        fillet_v2_variable(topo, solid, laws)
    }),
];

/// The edge of `solid` with an end at each of two points.
fn edge_between(topo: &Topology, solid: SolidId, ends: [[f64; 3]; 2]) -> EdgeId {
    let is = |v, p: [f64; 3]| {
        let q = topo.vertex(v).unwrap().point();
        (q.x() - p[0]).hypot(q.y() - p[1]).hypot(q.z() - p[2]) < 1e-6
    };
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            let (a, b) = (edge.start(), edge.end());
            (is(a, ends[0]) && is(b, ends[1])) || (is(a, ends[1]) && is(b, ends[0]))
        })
        .unwrap()
}

/// A block with one upright edge rounded by 3, its opposite upright edge, and
/// the line where the round runs out on the front face.
fn rounded_block(topo: &mut Topology) -> (SolidId, EdgeId, EdgeId) {
    let block = make_box(topo, 20.0, 20.0, 10.0).unwrap();
    let corner = edge_between(topo, block, [[0.0; 3], [0.0, 0.0, 10.0]]);
    let rounded = all_blended(fillet_v2(topo, block, &[corner], 3.0).unwrap()).unwrap();
    let sharp = edge_between(topo, rounded, [[20.0, 20.0, 0.0], [20.0, 20.0, 10.0]]);
    let smooth = edge_between(topo, rounded, [[3.0, 0.0, 0.0], [3.0, 0.0, 10.0]]);
    (rounded, sharp, smooth)
}

/// Two boxes fused into an L, the upright edge at the end of one arm, and a
/// line where the boxes' tops meet in one plane.
fn fused_l(topo: &mut Topology) -> (SolidId, EdgeId, EdgeId) {
    let a = make_box(topo, 10.0, 4.0, 3.0).unwrap();
    let b = make_box(topo, 4.0, 10.0, 3.0).unwrap();
    let l = boolean(topo, BooleanOp::Fuse, a, b).unwrap();
    let sharp = edge_between(topo, l, [[10.0, 0.0, 0.0], [10.0, 0.0, 3.0]]);
    let seam = edge_between(topo, l, [[4.0, 0.0, 3.0], [4.0, 4.0, 3.0]]);
    (l, sharp, seam)
}

fn failed(result: &BlendResult) -> Vec<EdgeId> {
    result.failed.iter().map(|(edge, _)| *edge).collect()
}

#[test]
fn a_smooth_edge_picked_with_a_sharp_one_is_named_as_failed() {
    for (name, fillet) in FILLETS {
        let mut topo = Topology::new();
        let (block, sharp, smooth) = rounded_block(&mut topo);
        let result = fillet(&mut topo, block, &[sharp, smooth]).unwrap();
        assert_eq!(result.succeeded, [sharp], "{name}");
        assert_eq!(failed(&result), [smooth], "{name}");
        assert!(result.is_partial, "{name}");
        let before = solid_volume(&topo, block, 0.001).unwrap();
        let after = solid_volume(&topo, result.solid, 0.001).unwrap();
        let taken = (1.0 - FRAC_PI_4) * RADIUS * RADIUS * 10.0;
        assert!((before - after - taken).abs() < 1e-6, "{name}: {after}");
        assert!(all_blended(result).is_err(), "{name}");
    }
}

/// Two rounds over the flat seams at an L's inside corner, which are made on
/// a copy without the seams, with the line where another round runs out.
#[test]
fn a_smooth_edge_picked_with_rounds_over_flat_seams_is_named_as_failed() {
    for (name, fillet) in FILLETS {
        let mut topo = Topology::new();
        let (l, corner, _) = fused_l(&mut topo);
        let l = all_blended(fillet_v2(&mut topo, l, &[corner], 1.0).unwrap()).unwrap();
        let smooth = edge_between(&topo, l, [[9.0, 0.0, 0.0], [9.0, 0.0, 3.0]]);
        let inside = [
            edge_between(&topo, l, [[4.0, 4.0, 3.0], [10.0, 4.0, 3.0]]),
            edge_between(&topo, l, [[4.0, 4.0, 3.0], [4.0, 10.0, 3.0]]),
        ];
        let alone = fillet(&mut topo, l, &inside).unwrap();
        assert_eq!(alone.succeeded.len(), 2, "{name}");
        assert!(alone.failed.is_empty() && !alone.is_partial, "{name}");
        let with = fillet(&mut topo, l, &[inside[0], smooth, inside[1]]).unwrap();
        assert_eq!(with.succeeded, inside, "{name}");
        assert_eq!(failed(&with), [smooth], "{name}");
        assert!(with.is_partial, "{name}");
        let volumes =
            [alone.solid, with.solid].map(|solid| solid_volume(&topo, solid, 0.001).unwrap());
        assert!(
            (volumes[0] - volumes[1]).abs() < 1e-9,
            "{name}: {volumes:?}"
        );
    }
}

#[test]
fn an_edge_with_no_angle_picked_alone_fails_and_leaves_the_solid() {
    for (name, fillet) in FILLETS {
        let mut topo = Topology::new();
        let (block, _, smooth) = rounded_block(&mut topo);
        let (l, _, seam) = fused_l(&mut topo);
        for (solid, edge) in [(block, smooth), (l, seam)] {
            let result = fillet(&mut topo, solid, &[edge]).unwrap();
            assert_eq!(result.solid, solid, "{name}");
            assert!(result.succeeded.is_empty(), "{name}");
            assert_eq!(failed(&result), [edge], "{name}");
        }
    }
}

#[test]
fn a_seam_picked_with_a_sharp_edge_is_passed_over() {
    for (name, fillet) in FILLETS {
        let mut topo = Topology::new();
        let (l, sharp, seam) = fused_l(&mut topo);
        let rod = make_cylinder(&mut topo, 5.0, 10.0).unwrap();
        let all = solid_edges(&topo, rod).unwrap();
        assert_eq!(all.len(), 3);
        let area = (1.0 - FRAC_PI_4) * RADIUS * RADIUS;
        let off_wall = RADIUS * (10.0 - 3.0 * PI) / (12.0 - 3.0 * PI);
        for (solid, picks, rounded, taken) in [
            (l, vec![seam, sharp], 1, area * 3.0),
            (rod, all, 2, 2.0 * area * 2.0 * PI * (5.0 - off_wall)),
        ] {
            let result = fillet(&mut topo, solid, &picks).unwrap();
            assert_eq!(result.succeeded.len(), rounded, "{name}");
            assert!(result.failed.is_empty() && !result.is_partial, "{name}");
            let before = solid_volume(&topo, solid, 0.001).unwrap();
            let after = solid_volume(&topo, result.solid, 0.001).unwrap();
            assert!((before - after - taken).abs() < 1e-6, "{name}: {after}");
        }
    }
}

/// A pick the fillet cannot read as a whole, for an edge of another solid in
/// it, still passes over a wall's seam and names a smooth edge.
#[test]
fn a_foreign_edge_in_the_pick_is_named_and_no_seam_with_it() {
    for (name, fillet) in FILLETS {
        let mut topo = Topology::new();
        let rod = make_cylinder(&mut topo, 5.0, 10.0).unwrap();
        let (rims, seams): (Vec<_>, Vec<_>) = solid_edges(&topo, rod)
            .unwrap()
            .into_iter()
            .partition(|&e| {
                let edge = topo.edge(e).unwrap();
                edge.start() == edge.end()
            });
        let (block, sharp, smooth) = rounded_block(&mut topo);
        let foreign = edge_between(&topo, block, [[20.0, 0.0, 0.0], [20.0, 0.0, 10.0]]);
        let result = fillet(&mut topo, rod, &[rims[0], seams[0], foreign]).unwrap();
        assert_eq!(result.succeeded, [rims[0]], "{name}");
        assert_eq!(failed(&result), [foreign], "{name}");

        let result = fillet(&mut topo, block, &[sharp, smooth, rims[0]]).unwrap();
        assert_eq!(result.succeeded, [sharp], "{name}");
        let mut named = failed(&result);
        named.sort_unstable_by_key(|edge| edge.index());
        let mut unmet = [smooth, rims[0]];
        unmet.sort_unstable_by_key(|edge| edge.index());
        assert_eq!(named, unmet, "{name}");
    }
}
