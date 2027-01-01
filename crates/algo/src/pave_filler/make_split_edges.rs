//! Create topology edges from finalized pave blocks.
//!
//! This is the single point where `&mut Topology` is written during the
//! PaveFiller pipeline. For each leaf pave block that does not yet have a
//! `split_edge`, a new [`Edge`] is created in the topology.
//!
//! **CommonBlock-aware:** When a PaveBlock belongs to a CommonBlock, a single
//! edge is created for the entire group. All PBs in the CB reference the
//! same edge entity.

use std::collections::HashSet;

use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};

use crate::ds::{CommonBlockId, GfaArena, PaveBlockId};
use crate::error::AlgoError;

/// Create topology edges for all leaf pave blocks.
///
/// For each pave block without children (leaf) and without an existing
/// `split_edge`, a new [`Edge`] is created in the topology. The curve
/// type is inherited from the original edge.
///
/// **CommonBlock handling:** When a PB belongs to a CommonBlock that has
/// already been processed, the existing edge is reused. When processing
/// a CB for the first time, the canonical PB creates the edge and all
/// members share it.
///
/// # Errors
///
/// Returns [`AlgoError`] if a topology lookup fails.
pub fn perform(topo: &mut Topology, arena: &mut GfaArena) -> Result<(), AlgoError> {
    // Track processed CommonBlocks to avoid creating duplicate edges
    let mut processed_cbs: HashSet<CommonBlockId> = HashSet::new();

    let leaf_ids: Vec<_> = arena
        .pave_blocks
        .iter()
        .filter(|(_, pb)| pb.children.is_empty() && pb.split_edge.is_none())
        .map(|(id, _)| id)
        .collect();

    for pb_id in leaf_ids {
        if let Some(&cb_id) = arena.pb_to_cb.get(&pb_id) {
            if !processed_cbs.insert(cb_id) {
                // CB already processed — reuse its split edge
                let split_edge = arena.common_blocks.get(cb_id).and_then(|cb| cb.split_edge);
                if let Some(edge_id) = split_edge
                    && let Some(pb) = arena.pave_blocks.get_mut(pb_id)
                {
                    pb.split_edge = Some(edge_id);
                }
                continue;
            }

            // First PB in this CB — use canonical PB to create the edge
            let canonical_pb_id = arena
                .common_blocks
                .get(cb_id)
                .and_then(|cb| cb.pave_blocks.first().copied())
                .unwrap_or(pb_id);

            let edge_id = create_split_edge(topo, arena, canonical_pb_id)?;

            // Set split_edge on the CB and ALL PBs in the group
            let all_pbs: Vec<PaveBlockId> = arena
                .common_blocks
                .get(cb_id)
                .map(|cb| cb.pave_blocks.clone())
                .unwrap_or_default();

            // The one edge stands for every block of the group: it holds the
            // largest of their edges' tolerances, and where any has one, the
            // tolerance the group was proved one curve within.
            let mut held: Option<f64> = None;
            for &member in &all_pbs {
                if let Some(pb) = arena.pave_blocks.get(member)
                    && let Some(t) = topo.edge(pb.original_edge)?.tolerance()
                {
                    held = Some(held.map_or(t, |h| h.max(t)));
                }
            }
            if let Some(t) = held {
                let proved = arena
                    .common_blocks
                    .get(cb_id)
                    .map_or(0.0, |cb| cb.tolerance);
                topo.edge_mut(edge_id)?.set_tolerance(Some(t.max(proved)));
            }

            if let Some(cb) = arena.common_blocks.get_mut(cb_id) {
                cb.split_edge = Some(edge_id);
            }
            for &member_pb in &all_pbs {
                if let Some(pb) = arena.pave_blocks.get_mut(member_pb) {
                    pb.split_edge = Some(edge_id);
                }
            }

            if log::log_enabled!(log::Level::Debug) {
                let members: Vec<String> = all_pbs
                    .iter()
                    .filter_map(|&m| arena.pave_blocks.get(m).map(|pb| (m, pb)))
                    .map(|(m, pb)| {
                        format!(
                            "{m:?} of {:?} t=[{:.4},{:.4}]",
                            pb.original_edge, pb.start.parameter, pb.end.parameter
                        )
                    })
                    .collect();
                log::debug!(
                    "MakeSplitEdges: created edge {edge_id:?} for CommonBlock {cb_id:?} \
                     ({} PaveBlocks: {})",
                    all_pbs.len(),
                    members.join("; ")
                );
            }
        } else {
            let edge_id = create_split_edge(topo, arena, pb_id)?;
            if let Some(pb) = arena.pave_blocks.get_mut(pb_id) {
                pb.split_edge = Some(edge_id);
            }
            if log::log_enabled!(log::Level::Debug)
                && let Some(pb) = arena.pave_blocks.get(pb_id)
                && let Ok(e) = topo.edge(edge_id)
                && let (Ok(a), Ok(b)) = (topo.vertex(e.start()), topo.vertex(e.end()))
            {
                let (a, b) = (a.point(), b.point());
                log::debug!(
                    "MakeSplitEdges: created edge {edge_id:?} for pave block {pb_id:?} of {:?} t=[{:.4},{:.4}] ({:.3},{:.3},{:.3})->({:.3},{:.3},{:.3})",
                    pb.original_edge,
                    pb.start.parameter,
                    pb.end.parameter,
                    a.x(),
                    a.y(),
                    a.z(),
                    b.x(),
                    b.y(),
                    b.z()
                );
            } else {
                log::debug!("MakeSplitEdges: created edge {edge_id:?} for pave block {pb_id:?}");
            }
        }
    }

    Ok(())
}

/// Create a single split edge from a pave block's data.
fn create_split_edge(
    topo: &mut Topology,
    arena: &GfaArena,
    pb_id: PaveBlockId,
) -> Result<EdgeId, AlgoError> {
    let (original_edge_id, start_vertex, end_vertex, span) = {
        let pb = arena.pave_blocks.get(pb_id).ok_or_else(|| {
            AlgoError::FaceSplitFailed(format!(
                "MakeSplitEdges: pave block {pb_id:?} not found in arena"
            ))
        })?;
        let start_v = arena.resolve_vertex(pb.start.vertex);
        let end_v = arena.resolve_vertex(pb.end.vertex);
        (
            pb.original_edge,
            start_v,
            end_v,
            (pb.start.parameter, pb.end.parameter),
        )
    };

    // A piece of an edge holds no less than the edge: its tolerance bounds
    // the edge's distance from its faces over its whole span.
    let original = topo.edge(original_edge_id)?;
    let tolerance = original.tolerance();
    let curve = match original.curve() {
        EdgeCurve::NurbsCurve(n) => {
            let (a, b) = (
                topo.vertex(start_vertex)?.point(),
                topo.vertex(end_vertex)?.point(),
            );
            piece_of_spline(n, span, (a, b), tolerance.unwrap_or(0.0))
                .unwrap_or_else(|| original.curve().clone())
        }
        other => other.clone(),
    };
    let new_edge = Edge::with_tolerance(start_vertex, end_vertex, curve, tolerance);
    Ok(topo.add_edge(new_edge))
}

/// The part of a B-spline edge's curve between two of its paves, when a
/// vertex of the piece stands off the curve past what an edge's ends are
/// read within (1e-4) but within the edge's own tolerance: a crossing a file's
/// edge passes within its recorded gap is a vertex off the curve, and a piece
/// keeping the whole curve, its ends read by projection, reads as the whole
/// edge. So is a piece of a closed curve that ends where it closes and is read
/// as the rest of it, run backward (one of more than half the curve, whose
/// end projects to the curve's start). Cut to the piece, the curve's own ends
/// are its ends, and it runs from `a`, also where the span runs down the
/// curve.
fn piece_of_spline(
    n: &brepkit_math::nurbs::curve::NurbsCurve,
    (t0, t1): (f64, f64),
    (a, b): (brepkit_math::vec::Point3, brepkit_math::vec::Point3),
    tolerance: f64,
) -> Option<EdgeCurve> {
    const READ_BAND: f64 = 1e-4;
    let off = |p: brepkit_math::vec::Point3, t: f64| (n.evaluate(t) - p).length();
    let (oa, ob) = (off(a, t0), off(b, t1));
    let on_curve = oa.max(ob) <= READ_BAND;
    if on_curve && !reads_as_the_rest(n, (t0, t1), (a, b)) || oa.max(ob) > tolerance.max(READ_BAND)
    {
        return None;
    }
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    let (d0, d1) = (
        n.knots()[n.degree()],
        n.knots()[n.knots().len() - n.degree() - 1],
    );
    let eps = 1e-9 * (d1 - d0);
    if hi - lo <= eps {
        return None;
    }
    let mut piece = n.clone();
    if hi < d1 - eps {
        piece = brepkit_math::nurbs::knot_ops::curve_split(&piece, hi)
            .ok()?
            .0;
    }
    if lo > d0 + eps {
        piece = brepkit_math::nurbs::knot_ops::curve_split(&piece, lo)
            .ok()?
            .1;
    }
    log::debug!(
        "MakeSplitEdges: B-spline piece [{lo:.6}, {hi:.6}] cut from its curve (ends {oa:.2e}, {ob:.2e} off it)"
    );
    let piece = EdgeCurve::NurbsCurve(piece);
    if t0 > t1 {
        piece.reversed().ok()
    } else {
        Some(piece)
    }
}

/// Whether an edge from `a` to `b` keeping the whole of a closed curve is read
/// the other way round it than from `t0` to `t1`.
fn reads_as_the_rest(
    n: &brepkit_math::nurbs::curve::NurbsCurve,
    (t0, t1): (f64, f64),
    (a, b): (brepkit_math::vec::Point3, brepkit_math::vec::Point3),
) -> bool {
    let (d0, d1) = n.domain();
    if (n.evaluate(d0) - n.evaluate(d1)).length() > 1e-6 || (a - b).length() <= 1e-9 {
        return false;
    }
    let (s0, s1) = EdgeCurve::NurbsCurve(n.clone()).domain_with_endpoints(a, b);
    (s1 - s0) * (t1 - t0) < 0.0
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::vec::{Point3, Vec3};

    /// A piece whose two vertices both stand off its curve is read by the
    /// curve's own ends alone: they run from the piece's first vertex to its
    /// second, whichever way its span runs.
    #[test]
    fn a_piece_cut_from_a_spline_runs_from_its_first_vertex() {
        let points = [(0.0, 0.0), (1.0, 2.0), (3.0, 2.0), (4.0, 0.0)];
        let curve = NurbsCurve::new(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            points.map(|(x, y)| Point3::new(x, y, 0.0)).to_vec(),
            vec![1.0; 4],
        )
        .unwrap();
        let off = Vec3::new(0.0, 0.0, 1e-3);
        for (t0, t1) in [(0.2, 0.8), (0.8, 0.2)] {
            let (a, b) = (curve.evaluate(t0) + off, curve.evaluate(t1) + off);
            let piece = piece_of_spline(&curve, (t0, t1), (a, b), 2e-3).unwrap();
            let (s0, s1) = piece.domain_with_endpoints(a, b);
            for (s, p) in [(s0, a), (s1, b)] {
                let gap = (piece.evaluate_with_endpoints(s, a, b) - p).length();
                assert!(
                    (gap - 1e-3).abs() < 1e-9,
                    "{t0} to {t1}: {gap} off its vertex"
                );
            }
        }
    }

    /// Each of two pieces of a closed curve cut off its closing point keeps
    /// its own span, the one over half the curve too.
    #[test]
    fn a_piece_of_over_half_a_closed_spline_keeps_its_span() {
        let ring = [
            (1.0, 0.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
            (1.0, -1.0),
            (1.0, 0.0),
        ];
        let curve = NurbsCurve::new(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 0.3, 0.7, 1.0, 1.0, 1.0, 1.0],
            ring.map(|(x, y)| Point3::new(x, y, 0.0)).to_vec(),
            vec![1.0; 6],
        )
        .unwrap();
        for cut in [0.2, 0.4, 0.6, 0.8] {
            for (t0, t1) in [(0.0, cut), (cut, 1.0), (cut, 0.0), (1.0, cut)] {
                let (a, b) = (curve.evaluate(t0), curve.evaluate(t1));
                let piece = piece_of_spline(&curve, (t0, t1), (a, b), 0.0)
                    .unwrap_or_else(|| EdgeCurve::NurbsCurve(curve.clone()));
                let (s0, s1) = piece.domain_with_endpoints(a, b);
                let middle = piece.evaluate_with_endpoints(0.5 * (s0 + s1), a, b);
                let gap = (middle - curve.evaluate(0.5 * (t0 + t1))).length();
                assert!(gap < 1e-9, "{t0} to {t1}: its middle {gap} off");
            }
        }
    }
}
