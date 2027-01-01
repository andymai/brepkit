//! Rounds that together leave nothing of the face between them, in places.
//!
//! Two sides of a tapering face rounded wider than half its thin end: the
//! walking engine builds both rounds off the face between them, and has
//! nowhere to end them where it runs out. Built by turns, the first round is
//! a face like any other when the second comes to it, which
//! [`crate::fillet_cut_off`] cuts off there, so the two meet in a ridge.

use std::collections::{HashMap, HashSet};

use brepkit_math::madd::Madd;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{edge_to_face_map, solid_edges, solid_faces};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::VertexId;

use crate::OperationsError;
use crate::blend_ops::{is_convex, rounded_directly};
use crate::fillet_cut_off::fillet_cut_off;

/// More rounds than this are not built by turns.
const MOST_ROUNDS: usize = 8;

/// Edges leaving a shared vertex within this many radians of opposite ways
/// run on smoothly.
const SMOOTH: f64 = 1e-3;

/// How near an edge of the part an edge of the rounded one lies that is what
/// is left of it.
const SAME: f64 = 1e-5;

/// `edges` of `solid` rounded at `radius` one smooth run after another, in
/// the order given or the other way round. `None` where there is but one
/// run, one does not round after the others, or they meet at a corner that
/// closes on more than the ridge between them.
///
/// # Errors
///
/// Topology lookups and failed checks.
pub fn fillet_by_turns(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    let mut runs: Vec<Vec<EdgeId>> = Vec::new();
    for &edge in edges {
        if runs.iter().any(|run| run.contains(&edge)) {
            continue;
        }
        let mut run = crate::query::tangent_chain(topo, solid, &[edge], SMOOTH)?;
        run.retain(|e| edges.contains(e));
        runs.push(run);
    }
    if !(2..=MOST_ROUNDS).contains(&runs.len()) || !ridges_at_corners(topo, solid, edges, &runs)? {
        return Ok(None);
    }
    for turn in 0..2 {
        if turn > 0 {
            runs.reverse();
        }
        if let Some(rounded) = in_order(topo, solid, &runs, radius)?
            && faces_between_stay(topo, solid, &runs, rounded)?
        {
            return Ok(Some(rounded));
        }
    }
    Ok(None)
}

/// Each of `runs` rounded on what the ones before it leave, cut off at their
/// rounds.
fn in_order(
    topo: &mut Topology,
    solid: SolidId,
    runs: &[Vec<EdgeId>],
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    let mut rounded = solid;
    for run in runs {
        let left = left_of(topo, rounded, run)?;
        if left.is_empty() {
            log::debug!("fillet by turns: nothing is left of {run:?}");
            return Ok(None);
        }
        // The walking engine closes a round off square where it comes to one
        // made before: only the first is left to it.
        let first = if rounded == solid {
            rounded_directly(topo, rounded, &left, radius)
        } else {
            None
        };
        let next = match first {
            Some(next) => Some(next),
            None => fillet_cut_off(topo, rounded, &left, radius)?.map(|(solid, _)| solid),
        };
        let Some(next) = next else {
            log::debug!("fillet by turns: {run:?} does not round after the others");
            return Ok(None);
        };
        rounded = next;
    }
    Ok(Some(rounded))
}

/// The edges of `solid` that lie along `run`, edges of the part it was made
/// from.
fn left_of(
    topo: &Topology,
    solid: SolidId,
    run: &[EdgeId],
) -> Result<Vec<EdgeId>, OperationsError> {
    let all = solid_edges(topo, solid)?;
    if run.iter().all(|e| all.contains(e)) {
        return Ok(run.to_vec());
    }
    let mut left = Vec::new();
    for edge in all {
        let data = topo.edge(edge)?;
        let a = topo.vertex(data.start())?.point();
        let b = topo.vertex(data.end())?.point();
        let (t0, t1) = data.curve().domain_with_endpoints(a, b);
        let points = [0.2, 0.5, 0.8].map(|f| {
            data.curve()
                .evaluate_with_endpoints((t1 - t0).madd(f, t0), a, b)
        });
        for &of in run {
            let of = topo.edge(of)?;
            let a = topo.vertex(of.start())?.point();
            let b = topo.vertex(of.end())?.point();
            let on = points
                .iter()
                .all(|&p| crate::loft::edge_distance(of.curve(), a, b, p) < SAME);
            if on {
                left.push(edge);
                break;
            }
        }
    }
    Ok(left)
}

/// Whether every face of `solid` beside two or more of `runs` still has a
/// face of `rounded` on its surface. One that is gone altogether was too
/// narrow for the rounds all along: each overruns the other's contact.
fn faces_between_stay(
    topo: &Topology,
    solid: SolidId,
    runs: &[Vec<EdgeId>],
    rounded: SolidId,
) -> Result<bool, OperationsError> {
    let beside = edge_to_face_map(topo, solid)?;
    let mut seen: HashMap<FaceId, usize> = HashMap::new();
    for run in runs {
        let faces: HashSet<FaceId> = run
            .iter()
            .filter_map(|e| beside.get(&e.index()))
            .flatten()
            .copied()
            .collect();
        for face in faces {
            *seen.entry(face).or_default() += 1;
        }
    }
    for (face, _) in seen.into_iter().filter(|&(_, runs)| runs > 1) {
        if !on_a_face(topo, rounded, topo.face(face)?.surface())? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether wherever two of `runs` share a vertex just one edge more leaves
/// it, a convex one: the rounds run into each other there. Three rounds close
/// on a ball, and two pivot on a concave edge.
fn ridges_at_corners(
    topo: &Topology,
    solid: SolidId,
    edges: &[EdgeId],
    runs: &[Vec<EdgeId>],
) -> Result<bool, OperationsError> {
    let mut at: HashMap<VertexId, Vec<EdgeId>> = HashMap::new();
    for edge in solid_edges(topo, solid)? {
        let data = topo.edge(edge)?;
        for v in [data.start(), data.end()] {
            let there = at.entry(v).or_default();
            if !there.contains(&edge) {
                there.push(edge);
            }
        }
    }
    let beside = edge_to_face_map(topo, solid)?;
    for there in at.values() {
        let meeting = runs
            .iter()
            .filter(|run| run.iter().any(|e| there.contains(e)))
            .count();
        if meeting < 2 {
            continue;
        }
        let others: Vec<EdgeId> = there
            .iter()
            .copied()
            .filter(|e| !edges.contains(e))
            .collect();
        let (&[other], 3) = (others.as_slice(), there.len()) else {
            return Ok(false);
        };
        let Some(on) = beside.get(&other.index()) else {
            return Ok(false);
        };
        let &[a, b] = on.as_slice() else {
            return Ok(false);
        };
        if !is_convex(topo, other, a, b)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether `solid` has a face on `surface`.
fn on_a_face(
    topo: &Topology,
    solid: SolidId,
    surface: &FaceSurface,
) -> Result<bool, OperationsError> {
    for face in solid_faces(topo, solid)? {
        if crate::cavities::same_surface(topo.face(face)?.surface(), surface) {
            return Ok(true);
        }
    }
    Ok(false)
}
