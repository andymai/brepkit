//! Thin wrappers around `brepkit-blend` for the operations API.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use brepkit_blend::BlendResult;
use brepkit_blend::chamfer_builder::ChamferBuilder;
use brepkit_blend::fillet_builder::FilletBuilder;
use brepkit_blend::radius_law::RadiusLaw;
use brepkit_math::madd::Madd;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::VertexId;

use crate::OperationsError;

/// The blended solid, when every requested edge was blended.
///
/// A [`BlendResult`] that left edges out still carries a closed solid (the
/// input itself when none was blended), which a caller expecting the whole
/// request would take for success.
///
/// # Errors
/// Returns [`OperationsError::InvalidInput`] naming how many edges failed
/// and why the first did, if any edge failed.
pub fn all_blended(result: BlendResult) -> Result<SolidId, OperationsError> {
    match result.failed.first() {
        None => Ok(result.solid),
        Some((edge, error)) => Err(OperationsError::InvalidInput {
            reason: format!(
                "{} edge(s) could not be blended (edge {}: {error})",
                result.failed.len(),
                edge.index()
            ),
        }),
    }
}

/// `result` as a solid of its own: the walking builders share the input's
/// unchanged edges and its cavity shells with the result, which would move
/// with it under an in-place transform of either. A blend reaching a cavity
/// is refused.
fn own_cavities(
    topo: &mut Topology,
    solid: SolidId,
    mut result: BlendResult,
    what: &str,
) -> Result<BlendResult, OperationsError> {
    if result.solid == solid {
        return Ok(result);
    }
    result.solid = crate::cavities::detach_walked(topo, solid, result.solid, what)?;
    Ok(result)
}

/// A walking-engine chamfer's result as a solid of its own, refused where
/// it is not a valid solid: the builder does not read what else lies in the
/// regions its chamfers cut, such as a hole in the triangle an end takes
/// from its end face, which it would leave outside that face. A pcurve the
/// chamfer gave an edge must also follow that edge on its face, which the
/// solid's checks do not read.
fn valid_chamfer(
    topo: &mut Topology,
    solid: SolidId,
    built: BlendResult,
) -> Result<BlendResult, OperationsError> {
    if built.solid != solid
        && let Some(issue) = pcurve_off_its_edge(topo, solid, built.solid)?
    {
        return Err(OperationsError::InvalidInput {
            reason: format!("the chamfer leaves an invalid solid: {issue}"),
        });
    }
    let result = own_cavities(topo, solid, built, "chamfer")?;
    if result.solid != solid {
        let report = crate::validate::validate_solid(topo, result.solid)?;
        if let Some(issue) = report
            .issues
            .iter()
            .find(|issue| issue.severity == crate::validate::Severity::Error)
        {
            return Err(OperationsError::InvalidInput {
                reason: format!("the chamfer leaves an invalid solid: {}", issue.description),
            });
        }
    }
    Ok(result)
}

/// The first edge of `result` that `source` does not have, whose pcurve on
/// a curved face of `result`, read through that face's surface, strays from
/// the edge: by more than a hundred times the fit the blend engine builds a
/// pcurve to, and not less than the solid checks' own `1e-4`.
fn pcurve_off_its_edge(
    topo: &Topology,
    source: SolidId,
    result: SolidId,
) -> Result<Option<String>, OperationsError> {
    let old: HashSet<EdgeId> = brepkit_topology::explorer::solid_edges(topo, source)?
        .into_iter()
        .collect();
    let size = crate::measure::solid_bounding_box(topo, result)
        .map_or(0.0, |aabb| (aabb.max - aabb.min).length());
    let tolerance = 1e-5_f64.madd(size, 1e-5).max(1e-4);
    for face in solid_faces(topo, result)? {
        let data = topo.face(face)?;
        for wire in std::iter::once(data.outer_wire()).chain(data.inner_wires().iter().copied()) {
            for oe in topo.wire(wire)?.edges() {
                if old.contains(&oe.edge()) {
                    continue;
                }
                let found = brepkit_check::validate::check_edge_same_parameter(
                    topo,
                    oe.edge(),
                    face,
                    tolerance,
                )
                .map_err(|e| OperationsError::InvalidInput {
                    reason: e.to_string(),
                })?;
                if let Some(issue) = found.first() {
                    return Ok(Some(format!(
                        "the pcurve of edge {} on face {}: {}",
                        oe.edge().index(),
                        face.index(),
                        issue.description
                    )));
                }
            }
        }
    }
    Ok(None)
}

/// Fillet edges with constant radius — the production engine.
///
/// Runs the corrected [`FilletBuilder`]: one ordered contour per G1 run,
/// canonical boundary-registry ownership, ordered-fan junction corners, and
/// closed periodic bands for circular rims. This is the engine the WASM
/// dispatch prefers; the deprecated `fillet_rolling_ball` remains callable
/// only as an explicit reference implementation.
///
/// A result with a fault the builder does not read (a face whose outline
/// crosses itself, a hole across or outside its face's outline, or two plane
/// faces over one area) is refused: the solid comes back with each edge
/// named in `failed`. Where the fillet fails on a solid that keeps flat
/// seams at the picked edges (faces of one plane left in pieces by a
/// boolean), it is made again on a copy with those faces merged; and where an
/// edge at a pick's end stands off its faces by a file's tolerance, on a copy
/// with that edge redrawn where the faces cross.
///
/// An edge inside one surface ([`crate::query::edges_in_one_surface`]), such
/// as a wall's seam, is passed over: picked with an edge that has an angle, it
/// is in neither list. An edge where two surfaces meet smoothly has no angle
/// to round either, and is in `failed`.
///
/// # Errors
/// Returns `OperationsError` if radius is non-positive, edges are empty,
/// or the blend computation fails.
pub fn fillet_v2(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<BlendResult, OperationsError> {
    if radius <= 0.0 {
        return Err(OperationsError::InvalidInput {
            reason: "radius must be positive".into(),
        });
    }
    if edges.is_empty() {
        return Err(OperationsError::InvalidInput {
            reason: "no edges specified".into(),
        });
    }
    // Rounds wider than a wall beside them is tall, rolled on to the face
    // past the wall. The walking engine keeps to the wall's plane, and leaves
    // a fin standing off that face, so it is not asked first.
    match crate::fillet_swallowed_wall::fillet_swallowed_wall(topo, solid, edges, radius) {
        Ok(Some(result)) => return name_smooth_edges(topo, solid, edges, result),
        Ok(None) => {}
        Err(e) => log::debug!("fillet over a swallowed wall: {e}"),
    }
    let mut result = fillet_some_way(topo, solid, edges, radius);
    if !result.as_ref().is_ok_and(|result| result.failed.is_empty()) {
        match fillet_with_redrawn_edges(topo, solid, edges, radius) {
            Ok(Some(rounded)) => result = Ok(rounded),
            Ok(None) => {}
            Err(e) => log::debug!("fillet with edges redrawn on their faces: {e}"),
        }
    }
    // Rounds past a corner that bends tighter than their radius, cut off at a
    // crease there.
    if !result.as_ref().is_ok_and(|result| result.failed.is_empty()) {
        match crate::fillet_tight_corner::fillet_past_tight_corners(topo, solid, edges, radius) {
            Ok(Some(rounded)) => {
                result = Ok(BlendResult {
                    solid: rounded,
                    succeeded: edges.to_vec(),
                    failed: Vec::new(),
                    is_partial: false,
                });
            }
            Ok(None) => {}
            Err(e) => log::debug!("fillet past tight corners: {e}"),
        }
    }
    name_smooth_edges(topo, solid, edges, result?)
}

/// `edges` rounded on a copy of `solid` whose edges at the picks' ends are
/// redrawn where their faces cross (see [`crate::redrawn_edges`]). `None`
/// where no such edge stands off its faces, or where a pick is still not
/// rounded.
fn fillet_with_redrawn_edges(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<BlendResult>, OperationsError> {
    let Some((copy, on_copy)) = crate::redrawn_edges::with_redrawn_edges(topo, solid, edges)?
    else {
        return Ok(None);
    };
    let targets: Option<Vec<EdgeId>> = edges.iter().map(|e| on_copy.get(e).copied()).collect();
    let Some(targets) = targets else {
        return Ok(None);
    };
    let result = fillet_some_way(topo, copy, &targets, radius)?;
    Ok(all_rounded(copy, edges, &targets, result))
}

/// `result`, a fillet of the edges `targets` of `copy`, as a fillet of the
/// edges `edges` they copy. `None` where one was not rounded.
fn all_rounded(
    copy: SolidId,
    edges: &[EdgeId],
    targets: &[EdgeId],
    result: BlendResult,
) -> Option<BlendResult> {
    if result.solid == copy || !result.failed.is_empty() {
        return None;
    }
    let rounded: HashSet<EdgeId> = result.succeeded.into_iter().collect();
    Some(BlendResult {
        solid: result.solid,
        succeeded: edges
            .iter()
            .zip(targets)
            .filter(|(_, target)| rounded.contains(target))
            .map(|(&edge, _)| edge)
            .collect(),
        failed: Vec::new(),
        is_partial: false,
    })
}

/// `result`, a fillet of `edges` of `solid`, with each edge it names nowhere
/// in `failed`, but for those inside one surface.
fn name_smooth_edges(
    topo: &Topology,
    solid: SolidId,
    edges: &[EdgeId],
    mut result: BlendResult,
) -> Result<BlendResult, OperationsError> {
    let mut named: HashSet<EdgeId> = result.succeeded.iter().copied().collect();
    named.extend(result.failed.iter().map(|(edge, _)| *edge));
    let left_out: Vec<EdgeId> = edges
        .iter()
        .copied()
        .filter(|&edge| named.insert(edge))
        .collect();
    let inside = crate::query::edges_in_one_surface(topo, solid, &left_out)?;
    for edge in left_out {
        if !inside.contains(&edge.index()) {
            result
                .failed
                .push((edge, brepkit_blend::BlendError::no_angle()));
            result.is_partial = true;
        }
    }
    Ok(result)
}

/// [`fillet_v2`] by the first of its engines that rounds every edge with an
/// angle, else the direct fillet's result.
fn fillet_some_way(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<BlendResult, OperationsError> {
    // The bore path only takes a round it builds exactly: one it declines, or
    // fails on, is left to the direct fillet, which reports its own errors.
    match fillet_over_bores(topo, solid, edges, radius) {
        Ok(Some(result)) => return Ok(result),
        Ok(None) => {}
        Err(e) => log::debug!("fillet over bores: {e}"),
    }
    // The corners of a rim rounded tighter before, their mitres with them:
    // the rim's round is run on round each corner. A ball of the wider
    // radius fits nowhere in the rim's rounds, so the walk is not asked.
    match crate::fillet_mitred_rim::fillet_under_mitres(topo, solid, edges, radius) {
        Ok(Some(rounded)) => {
            return Ok(BlendResult {
                solid: rounded,
                succeeded: edges.to_vec(),
                failed: Vec::new(),
                is_partial: false,
            });
        }
        Ok(None) => {}
        Err(e) => log::debug!("fillet under a rim's mitres: {e}"),
    }
    // A rim that ends on two tighter rounds, with the edges at its ends: no
    // ball of the wider radius rolls along those.
    match crate::fillet_between_rounds::fillet_between_rounds(topo, solid, edges, radius) {
        Ok(Some(rounded)) => {
            return Ok(BlendResult {
                solid: rounded,
                succeeded: edges.to_vec(),
                failed: Vec::new(),
                is_partial: false,
            });
        }
        Ok(None) => {}
        Err(e) => log::debug!("fillet between rounds: {e}"),
    }
    // An edge that ends at a step narrower than the round: the walk ends the
    // round there, a wall across it left standing, so it is not asked.
    if let &[edge] = edges {
        match crate::fillet_past_step::fillet_past_step(topo, solid, edge, radius) {
            Ok(Some(rounded)) => {
                return Ok(BlendResult {
                    solid: rounded,
                    succeeded: edges.to_vec(),
                    failed: Vec::new(),
                    is_partial: false,
                });
            }
            Ok(None) => {}
            Err(e) => log::debug!("fillet past a step: {e}"),
        }
    }
    let direct = fillet_directly(topo, solid, edges, radius);
    if direct.as_ref().is_ok_and(|result| result.failed.is_empty()) {
        return direct;
    }
    match fillet_across_flat_seams(topo, solid, edges, radius) {
        Ok(Some(result)) => return Ok(result),
        Ok(None) => {}
        Err(e) => log::debug!("fillet across flat seams: {e}"),
    }
    if let Some(result) = fillet_at_kinks(topo, solid, edges, radius)? {
        return Ok(result);
    }
    // Straight edges between planes and cylinders along them, rounded by
    // cutting each one's prism in turn: rounds the walking engine refuses as
    // overlapping (both sides of a strip narrower than their radii) meet
    // along the earlier round's contact.
    match crate::fillet_prism::fillet_by_prisms(topo, solid, edges, radius) {
        Ok(Some(rounded)) => {
            return Ok(BlendResult {
                solid: rounded,
                succeeded: edges.to_vec(),
                failed: Vec::new(),
                is_partial: false,
            });
        }
        Ok(None) => {}
        Err(e) => log::debug!("fillet by prisms: {e}"),
    }
    // A circular rim (whole, or an arc) between a plane cap and a coaxial
    // wall, rounded by cutting the ring its section sweeps.
    match crate::fillet_rim_ring::fillet_rim_by_ring(topo, solid, edges, radius) {
        Ok(Some(rounded)) => {
            return Ok(BlendResult {
                solid: rounded,
                succeeded: edges.to_vec(),
                failed: Vec::new(),
                is_partial: false,
            });
        }
        Ok(None) => {}
        Err(e) => log::debug!("fillet rim by ring: {e}"),
    }
    // A hole with straight walls whose mouth reaches under the rounds: filled
    // just under its mouth, the edges rounded, and the filling cut out again.
    match crate::fillet_over_mouth::fillet_over_mouths(topo, solid, edges, radius) {
        Ok(Some(rounded)) => {
            return Ok(BlendResult {
                solid: rounded,
                succeeded: edges.to_vec(),
                failed: Vec::new(),
                is_partial: false,
            });
        }
        Ok(None) => {}
        Err(e) => log::debug!("fillet over mouths: {e}"),
    }
    // A lug on a wall beside the edges, standing over the rounds: taken off,
    // the edges rounded, and the lug fused back, carried on inward.
    match crate::fillet_over_lug::fillet_over_lugs(topo, solid, edges, radius) {
        Ok(Some(rounded)) => {
            return Ok(BlendResult {
                solid: rounded,
                succeeded: edges.to_vec(),
                failed: Vec::new(),
                is_partial: false,
            });
        }
        Ok(None) => {}
        Err(e) => log::debug!("fillet over lugs: {e}"),
    }
    // A recess whose mouth reaches under the rounds: filled, the edges
    // rounded, and the recess cut out again.
    match crate::fillet_over_recess::fillet_over_recess(topo, solid, edges, radius) {
        Ok(Some(rounded)) => {
            return Ok(BlendResult {
                solid: rounded,
                succeeded: edges.to_vec(),
                failed: Vec::new(),
                is_partial: false,
            });
        }
        Ok(None) => {}
        Err(e) => log::debug!("fillet over a recess: {e}"),
    }
    direct
}

/// Rounds along walls meeting at a slight kink, each ended on its own
/// section, can leave a face whose outline crosses itself. This makes them
/// again ending on one section through the walls' edge, where that rounds
/// every edge.
fn fillet_at_kinks(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<BlendResult>, OperationsError> {
    if brepkit_blend::fillet_builder::run_on_at_a_kink(topo, edges)? {
        // At each width, rounds kept to their ball up to the hand-over, then,
        // where no such build holds, rounds bridged to it in even steps.
        for &degrees in &brepkit_blend::fillet_builder::KINK_STEPS {
            for evenly in [false, true] {
                let mut build = || fillet_built(topo, solid, edges, radius, degrees);
                let built = if evenly {
                    brepkit_blend::fillet_builder::with_even_bridges(build)
                } else {
                    build()
                };
                if let Ok(result) = built
                    && result.failed.is_empty()
                {
                    return Ok(Some(result));
                }
            }
        }
    }
    Ok(None)
}

/// [`rounded_directly`], or with rounds handed over at slight kinks.
pub(crate) fn rounded_with_kinks(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    if let Some(rounded) = rounded_directly(topo, solid, edges, radius) {
        return Ok(Some(rounded));
    }
    Ok(fillet_at_kinks(topo, solid, edges, radius)?.map(|result| result.solid))
}

/// `edges` of `solid` rounded together by the walking engine, where it
/// rounds them all.
fn rounded_directly(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Option<SolidId> {
    fillet_directly(topo, solid, edges, radius)
        .ok()
        .filter(|result| result.failed.is_empty())
        .map(|result| result.solid)
}

/// `edges` of `solid` rounded by the walking engine as they are.
pub(crate) fn fillet_directly(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<BlendResult, OperationsError> {
    let (built, allowed) =
        brepkit_blend::spine::with_ends(false, || fillet_built(topo, solid, edges, radius, 0.0));
    if !allowed || built.as_ref().is_ok_and(|result| result.failed.is_empty()) {
        return built;
    }
    // A file's corner can stand off its faces, and the edges there end at the
    // corner. Where the trim does not find on them a round made with an
    // allowance for that, one made with the corner as drawn is kept.
    let (drawn, _) =
        brepkit_blend::spine::with_ends(true, || fillet_built(topo, solid, edges, radius, 0.0));
    match drawn {
        Ok(result) if result.failed.is_empty() => Ok(result),
        _ => built,
    }
}

/// [`fillet_directly`], with rounds meeting along walls at a slight kink
/// handed over on one section where `kinks` (see
/// [`FilletBuilder::hand_over_at_kinks`]).
fn fillet_built(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
    kinks: f64,
) -> Result<BlendResult, OperationsError> {
    let mut builder = FilletBuilder::new(topo, solid);
    builder.add_edges(edges, radius);
    if kinks > 0.0 {
        builder.hand_over_at_kinks(kinks);
    }
    let built = match builder.build() {
        Ok(built) => built,
        // A prism's whole cap rim on walls shorter than the radius: the
        // ball rolls over the floor's rim instead.
        Err(e) => {
            match crate::fillet_short_wall::fillet_over_short_walls(topo, solid, edges, radius) {
                Ok(Some(result)) => return Ok(result),
                Ok(None) => return Err(e.into()),
                Err(short) => {
                    log::debug!("fillet over short walls: {short}");
                    return Err(e.into());
                }
            }
        }
    };
    // Read before the cavities are detached: the detached copy takes new
    // edges throughout, and the faces the fillet did not touch are known by
    // the input's edges they keep.
    let built = valid_fillet(topo, solid, built)?;
    let built = own_cavities(topo, solid, built, "fillet")?;
    merge_planes_the_fillet_left_apart(topo, solid, built.solid)?;
    Ok(built)
}

/// Merge plane faces of a fillet's result that lie in one plane, facing one
/// way, across an edge the fillet made between them.
///
/// A round ending on its own section across a corner where its end plane is
/// carried on by two faces (a pocket's wall below, a block's foot above)
/// closes its end with a patch in that plane between them: the part takes
/// that plane as one face there. A straight edge between two such faces is
/// merged away only where it lies on no input edge whose own two faces
/// already lay in one plane (a flat seam the input kept is kept).
fn merge_planes_the_fillet_left_apart(
    topo: &mut Topology,
    input: SolidId,
    result: SolidId,
) -> Result<(), OperationsError> {
    use brepkit_heal::upgrade::unify_same_domain::{UnifyOptions, unify_face_groups};
    use brepkit_topology::face::FaceSurface;
    let tol = Tolerance::new();
    let plane_of = |topo: &Topology, face: FaceId| -> Option<(Vec3, f64)> {
        let face = topo.face(face).ok()?;
        match face.surface() {
            FaceSurface::Plane { normal, d } => Some(if face.is_reversed() {
                (-*normal, -*d)
            } else {
                (*normal, *d)
            }),
            FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_)
            | FaceSurface::Nurbs(_) => None,
        }
    };
    let one_plane = |a: (Vec3, f64), b: (Vec3, f64)| {
        // The cross product reads the angle itself: a crease of 1e-6 rad
        // passes a test of the dot product.
        a.0.dot(b.0) > 0.0
            && a.0.cross(b.0).length() <= tol.angular
            && (a.1 - b.1).abs() < tol.linear
    };
    // The input's flat seams: straight edges between two faces of one plane.
    let input_uses = brepkit_topology::explorer::edge_to_face_map(topo, input)?;
    let by_index = |edges: Vec<EdgeId>| -> HashMap<usize, EdgeId> {
        edges.into_iter().map(|edge| (edge.index(), edge)).collect()
    };
    let input_edges = by_index(brepkit_topology::explorer::solid_edges(topo, input)?);
    let mut seams: Vec<(Point3, Point3)> = Vec::new();
    for (&edge_index, faces) in &input_uses {
        let &[f1, f2] = faces.as_slice() else {
            continue;
        };
        let (Some(a), Some(b)) = (plane_of(topo, f1), plane_of(topo, f2)) else {
            continue;
        };
        if !one_plane(a, b) {
            continue;
        }
        let Some(&edge) = input_edges.get(&edge_index) else {
            continue;
        };
        let edge = topo.edge(edge)?;
        if !matches!(edge.curve(), EdgeCurve::Line) {
            continue;
        }
        seams.push((
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        ));
    }
    // An edge from `p` to `q` that runs along a seam: its middle on the seam,
    // its ends on the seam's line. One that only crosses it is no part of it.
    let along_a_seam = |p: Point3, q: Point3| {
        seams.iter().any(|&(a, b)| {
            let ab = b - a;
            let along = |x: Point3| (x - a).dot(ab) / ab.dot(ab);
            let off = |x: Point3, t: f64| (a + ab * t - x).length();
            let middle = p + (q - p) * 0.5;
            off(middle, along(middle).clamp(0.0, 1.0)) <= 1e-6
                && off(p, along(p)) <= 1e-6
                && off(q, along(q)) <= 1e-6
        })
    };
    let uses = brepkit_topology::explorer::edge_to_face_map(topo, result)?;
    let order = solid_faces(topo, result)?;
    // Pairs of faces to join, and pairs an edge to keep runs between: a
    // group's faces lose every edge between them, so no two of the latter
    // may come into one group, not even by way of a third face.
    let mut joined: Vec<(FaceId, FaceId)> = Vec::new();
    let mut apart: HashSet<(FaceId, FaceId)> = HashSet::new();
    let mut edges: Vec<_> = uses.iter().collect();
    edges.sort_by_key(|(index, _)| **index);
    let result_edges = by_index(brepkit_topology::explorer::solid_edges(topo, result)?);
    for (&edge_index, faces) in edges {
        let &[f1, f2] = faces.as_slice() else {
            continue;
        };
        if f1 == f2 {
            continue;
        }
        let (Some(a), Some(b)) = (plane_of(topo, f1), plane_of(topo, f2)) else {
            continue;
        };
        if !one_plane(a, b) {
            continue;
        }
        let Some(&edge) = result_edges.get(&edge_index) else {
            continue;
        };
        let data = topo.edge(edge)?;
        let (p, q) = (
            topo.vertex(data.start())?.point(),
            topo.vertex(data.end())?.point(),
        );
        // Only a straight edge: a round's end patch meets the faces it
        // carries on along the spoke and the cap's edge, both straight.
        if !matches!(data.curve(), EdgeCurve::Line) || along_a_seam(p, q) {
            apart.extend([(f1, f2), (f2, f1)]);
        } else {
            joined.push((f1, f2));
        }
    }
    let mut group_of: HashMap<FaceId, usize> = HashMap::new();
    let mut groups: Vec<Vec<FaceId>> = Vec::new();
    for (f1, f2) in joined {
        let [g, h] = [f1, f2].map(|face| {
            *group_of.entry(face).or_insert_with(|| {
                groups.push(vec![face]);
                groups.len() - 1
            })
        });
        let kept_between = groups[g]
            .iter()
            .any(|&a| groups[h].iter().any(|&b| apart.contains(&(a, b))));
        if g == h || kept_between {
            continue;
        }
        let moved = std::mem::take(&mut groups[h]);
        for &face in &moved {
            group_of.insert(face, g);
        }
        groups[g].extend(moved);
    }
    groups.retain(|group| group.len() > 1);
    if groups.is_empty() {
        return Ok(());
    }
    for group in &mut groups {
        group.sort_by_key(|face| order.iter().position(|f| f == face));
    }
    let merged =
        unify_face_groups(topo, result, &groups, &UnifyOptions::default()).map_err(|e| {
            OperationsError::InvalidInput {
                reason: format!("joining a fillet's faces of one plane: {e}"),
            }
        })?;
    log::debug!("fillet: {merged} faces of one plane merged");
    Ok(())
}

/// `edges` rounded on a copy of `solid` with the flat seams at the picks
/// gone (see [`without_flat_seams`]). `None` where there is no such copy,
/// or where the fillet of the copy fails or leaves an invalid solid.
fn fillet_across_flat_seams(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<BlendResult>, OperationsError> {
    let Some(merged) = without_flat_seams(topo, solid, edges)? else {
        return Ok(None);
    };
    let result = match fillet_directly(topo, merged.copy, &merged.targets, radius) {
        Ok(result) => result,
        Err(e) => {
            log::debug!("fillet across flat seams: the joined solid's fillet fails: {e}");
            return Ok(None);
        }
    };
    Ok(merged.whole(result))
}

/// A copy of a solid with the flat seams at some picked edges merged away,
/// and the picks on it.
pub(crate) struct WithoutFlatSeams {
    pub(crate) copy: SolidId,
    /// The picks that are not seams, each once, in the order given.
    pub(crate) picks: Vec<EdgeId>,
    /// The copy's edge for each of `picks`.
    pub(crate) targets: Vec<EdgeId>,
    /// The copy's face for each face of the solid, before the merge: a
    /// merged face's entry names a face that the copy no longer has.
    pub(crate) faces: HashMap<FaceId, FaceId>,
}

impl WithoutFlatSeams {
    /// A blend of the copy as a blend of the picks whose edges on the copy
    /// it blended, or `None` where it left the copy as it was or failed at
    /// an edge.
    fn whole(self, result: BlendResult) -> Option<BlendResult> {
        if result.solid == self.copy || !result.failed.is_empty() {
            return None;
        }
        let blended: HashSet<EdgeId> = result.succeeded.into_iter().collect();
        Some(BlendResult {
            solid: result.solid,
            succeeded: self
                .picks
                .into_iter()
                .zip(self.targets)
                .filter(|(_, target)| blended.contains(target))
                .map(|(pick, _)| pick)
                .collect(),
            failed: Vec::new(),
            is_partial: false,
        })
    }
}

/// A copy of `solid` with the flat seams at the picks gone. A boolean can
/// keep two faces of one plane as pieces that meet in a flat seam. The corner
/// solver finds the face two blends share by its identity, so two blends
/// that meet where a seam cuts that face find none. On the copy, the plane
/// faces that a seam at an end of a pick divides are merged: faces of one
/// plane within the linear tolerance ([`crate::query::edges_in_one_surface`])
/// and facing one way. No edge is joined to another, so each pick is its
/// own edge on the copy.
///
/// A picked seam is passed over, as the walking engine passes it over. `None`
/// where a pick is not an edge of `solid`, or where no flat seam meets a
/// pick.
pub(crate) fn without_flat_seams(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
) -> Result<Option<WithoutFlatSeams>, OperationsError> {
    use brepkit_heal::upgrade::unify_same_domain::{UnifyOptions, unify_face_groups};
    let all = brepkit_topology::explorer::solid_edges(topo, solid)?;
    let known: HashSet<EdgeId> = all.iter().copied().collect();
    if edges.iter().any(|edge| !known.contains(edge)) {
        return Ok(None);
    }
    let in_one_surface = crate::query::edges_in_one_surface(topo, solid, &all)?;
    let mut picks: Vec<EdgeId> = Vec::with_capacity(edges.len());
    for &edge in edges {
        if !in_one_surface.contains(&edge.index()) && !picks.contains(&edge) {
            picks.push(edge);
        }
    }
    if picks.is_empty() {
        return Ok(None);
    }
    let mut reached: HashSet<VertexId> = HashSet::new();
    for &edge in &picks {
        let data = topo.edge(edge)?;
        reached.extend([data.start(), data.end()]);
    }
    let uses = brepkit_topology::explorer::edge_to_face_map(topo, solid)?;
    let mut seams: Vec<(FaceId, FaceId)> = Vec::new();
    for &edge in &all {
        let data = topo.edge(edge)?;
        if !in_one_surface.contains(&edge.index())
            || !(reached.contains(&data.start()) || reached.contains(&data.end()))
        {
            continue;
        }
        let Some(&[f1, f2]) = uses.get(&edge.index()).map(std::ops::Deref::deref) else {
            continue;
        };
        let (Some(n1), Some(n2)) = (
            topo.face(f1)?.effective_plane_normal(),
            topo.face(f2)?.effective_plane_normal(),
        ) else {
            continue;
        };
        if f1 != f2 && n1.dot(n2) > 0.0 {
            seams.push((f1, f2));
        }
    }
    if seams.is_empty() {
        return Ok(None);
    }
    let copy = crate::copy::copy_solid(topo, solid)?;
    let (face_map, edge_map) = copy_maps(topo, solid, copy)?;
    let order = solid_faces(topo, copy)?;
    let mut group_of: HashMap<FaceId, usize> = order.iter().map(|&f| (f, usize::MAX)).collect();
    let mut groups: Vec<Vec<FaceId>> = Vec::new();
    for (a, b) in seams {
        let (Some(&a), Some(&b)) = (face_map.get(&a), face_map.get(&b)) else {
            return Ok(None);
        };
        let at = |face: &FaceId| group_of.get(face).copied().unwrap_or(usize::MAX);
        match (at(&a), at(&b)) {
            (usize::MAX, usize::MAX) => {
                group_of.insert(a, groups.len());
                group_of.insert(b, groups.len());
                groups.push(vec![a, b]);
            }
            (g, usize::MAX) => {
                group_of.insert(b, g);
                groups[g].push(b);
            }
            (usize::MAX, g) => {
                group_of.insert(a, g);
                groups[g].push(a);
            }
            (g, h) if g != h => {
                let moved = std::mem::take(&mut groups[h]);
                for &face in &moved {
                    group_of.insert(face, g);
                }
                groups[g].extend(moved);
            }
            _ => {}
        }
    }
    groups.retain(|group| !group.is_empty());
    for group in &mut groups {
        group.sort_by_key(|face| order.iter().position(|f| f == face));
    }
    let merged = unify_face_groups(topo, copy, &groups, &UnifyOptions::default()).map_err(|e| {
        OperationsError::InvalidInput {
            reason: format!("joining the faces of one plane: {e}"),
        }
    })?;
    if merged == 0 {
        return Ok(None);
    }
    let targets: Vec<EdgeId> = picks
        .iter()
        .filter_map(|edge| edge_map.get(edge).copied())
        .collect();
    if targets.len() != picks.len() {
        return Ok(None);
    }
    Ok(Some(WithoutFlatSeams {
        copy,
        picks,
        targets,
        faces: face_map,
    }))
}

/// A copy's faces and edges, keyed by those of the solid they copy.
pub(crate) type CopyMaps = (HashMap<FaceId, FaceId>, HashMap<EdgeId, EdgeId>);

/// The faces and edges of `copy`, a [`crate::copy::copy_solid`] of `solid`,
/// by those of `solid` they copy: the copy keeps the order of the shells,
/// faces, wires and edges.
pub(crate) fn copy_maps(
    topo: &Topology,
    solid: SolidId,
    copy: SolidId,
) -> Result<CopyMaps, OperationsError> {
    let lost = || OperationsError::InvalidInput {
        reason: "the copy does not match its solid".into(),
    };
    let (from, to) = (solid_faces(topo, solid)?, solid_faces(topo, copy)?);
    if from.len() != to.len() {
        return Err(lost());
    }
    let mut faces = HashMap::with_capacity(from.len());
    let mut edges = HashMap::new();
    for (&a, &b) in from.iter().zip(&to) {
        faces.insert(a, b);
        let wires = |face: FaceId| -> Result<Vec<brepkit_topology::wire::WireId>, OperationsError> {
            let data = topo.face(face)?;
            Ok(std::iter::once(data.outer_wire())
                .chain(data.inner_wires().iter().copied())
                .collect())
        };
        let (wa, wb) = (wires(a)?, wires(b)?);
        if wa.len() != wb.len() {
            return Err(lost());
        }
        for (wa, wb) in wa.into_iter().zip(wb) {
            let (ea, eb) = (topo.wire(wa)?.edges(), topo.wire(wb)?.edges());
            if ea.len() != eb.len() {
                return Err(lost());
            }
            for (oa, ob) in ea.iter().zip(eb) {
                edges.insert(oa.edge(), ob.edge());
            }
        }
    }
    Ok((faces, edges))
}

/// A walking-engine fillet's result, or `solid` with every edge the
/// builder rounded reported as failed where the result has a fault the
/// builder does not read (see [`fillet_fault`]). The builder checks how its
/// faces share edges, not where the faces lie: two rounds that meet at a
/// corner the corner solver does not model can leave a face whose outline
/// crosses itself.
fn valid_fillet(
    topo: &Topology,
    solid: SolidId,
    result: BlendResult,
) -> Result<BlendResult, OperationsError> {
    if result.solid == solid {
        return Ok(result);
    }
    let Some(fault) = fillet_fault(topo, solid, result.solid)? else {
        return Ok(result);
    };
    let reason = format!("the fillet leaves an invalid solid: {fault}");
    let mut failed = result.failed;
    failed.extend(result.succeeded.into_iter().map(|edge| {
        (
            edge,
            brepkit_blend::BlendError::PlanningFailure {
                reason: reason.clone(),
            },
        )
    }));
    Ok(BlendResult {
        solid,
        succeeded: Vec::new(),
        failed,
        is_partial: true,
    })
}

/// The first fault of `result` in the faces a fillet of `input` made or
/// trimmed (those with an edge `input` does not have): a wire that crosses
/// itself or runs round its surface more than once, a hole that crosses or
/// leaves its face's outline, or a plane face that covers the area of
/// another. These are the checks of [`crate::validate::validate_solid`]
/// that read where faces lie; the builder's own audit reads how they share
/// edges. Faces the fillet left as they were are not read again.
fn fillet_fault(
    topo: &Topology,
    input: SolidId,
    result: SolidId,
) -> Result<Option<String>, OperationsError> {
    use brepkit_check::validate::face_overlap::check_faces_overlap_among;
    use brepkit_check::validate::face_wires::{
        check_face_wire_turns, check_face_wires_apart, check_face_wires_simple,
    };
    // The tolerance `validate_solid` reads these at.
    const TOL: f64 = 1e-6;
    let checked = |found: Result<Vec<brepkit_check::validate::checks::ValidationIssue>, _>| {
        found.map_err(
            |e: brepkit_check::CheckError| OperationsError::InvalidInput {
                reason: e.to_string(),
            },
        )
    };
    let old: HashSet<EdgeId> = brepkit_topology::explorer::solid_edges(topo, input)?
        .into_iter()
        .collect();
    let mut made = HashSet::new();
    for face in solid_faces(topo, result)? {
        if !brepkit_topology::explorer::face_edges(topo, face)?
            .iter()
            .any(|edge| !old.contains(edge))
        {
            continue;
        }
        made.insert(face);
        let mut found = checked(check_face_wires_simple(topo, face, TOL))?;
        found.extend(checked(check_face_wires_apart(topo, face, TOL))?);
        found.extend(checked(check_face_wire_turns(topo, face))?);
        if let Some(issue) = found.first() {
            return Ok(Some(format!(
                "face {}: {}",
                face.index(),
                issue.description
            )));
        }
    }
    let overlaps = checked(check_faces_overlap_among(topo, result, TOL, &made))?;
    Ok(overlaps.first().map(|issue| issue.description.clone()))
}

/// A straight through-bore: a cylinder wall with the material round it, from
/// a circle that is a hole in one plane face to a circle that is a hole in
/// another. The wall may be in pieces split along whole circles (a part fused
/// from two halves has its bores split where the halves meet).
struct Bore {
    walls: Vec<FaceId>,
    mouths: [(FaceId, brepkit_topology::wire::WireId); 2],
    centres: [Point3; 2],
    radius: f64,
}

/// The through-bores with a mouth on one of `faces`.
#[allow(clippy::too_many_lines)]
fn bores_opening_on(
    topo: &Topology,
    solid: SolidId,
    faces: &HashSet<FaceId>,
) -> Result<Vec<Bore>, OperationsError> {
    use brepkit_topology::face::FaceSurface;
    // Each single-circle hole of a plane face, by its edge.
    let mut holes = HashMap::new();
    let all = solid_faces(topo, solid)?;
    for &face_id in &all {
        let face = topo.face(face_id)?;
        if !matches!(face.surface(), FaceSurface::Plane { .. }) {
            continue;
        }
        for &wire_id in face.inner_wires() {
            let wire = topo.wire(wire_id)?;
            if let [oe] = wire.edges()
                && let EdgeCurve::Circle(circle) = topo.edge(oe.edge())?.curve()
            {
                holes.insert(
                    oe.edge(),
                    (face_id, wire_id, circle.center(), circle.radius()),
                );
            }
        }
    }
    // Each piece of wall: a cylinder face between two whole circles, joined
    // by lines (its seam).
    let mut pieces: HashMap<FaceId, ([EdgeId; 2], Point3, Vec3, f64)> = HashMap::new();
    let mut by_circle: HashMap<EdgeId, Vec<FaceId>> = HashMap::new();
    for &face_id in &all {
        let face = topo.face(face_id)?;
        let FaceSurface::Cylinder(cylinder) = face.surface() else {
            continue;
        };
        if !face.inner_wires().is_empty() {
            continue;
        }
        let mut circles = Vec::new();
        let mut other = false;
        for oe in topo.wire(face.outer_wire())?.edges() {
            match topo.edge(oe.edge())?.curve() {
                EdgeCurve::Circle(_) => circles.push(oe.edge()),
                EdgeCurve::Line => {}
                EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => other = true,
            }
        }
        let [a, b] = circles[..] else { continue };
        if other || a == b {
            continue;
        }
        pieces.insert(
            face_id,
            (
                [a, b],
                cylinder.origin(),
                cylinder.axis(),
                cylinder.radius(),
            ),
        );
        by_circle.entry(a).or_default().push(face_id);
        by_circle.entry(b).or_default().push(face_id);
    }
    let mut bores = Vec::new();
    let mut taken: HashSet<FaceId> = HashSet::new();
    for &face_id in &all {
        let Some(&([a, b], origin, axis, radius)) = pieces.get(&face_id) else {
            continue;
        };
        if taken.contains(&face_id) {
            continue;
        }
        // Start from a piece with a mouth, and walk the wall piece by piece
        // across the circles it is split along to the other mouth.
        let (mouth_edge, mut across) = if holes.contains_key(&a) {
            (a, b)
        } else if holes.contains_key(&b) {
            (b, a)
        } else {
            continue;
        };
        let tol_axis = Tolerance::loose().angular;
        let mut walls = vec![face_id];
        let mut current = face_id;
        let mut far = None;
        for _ in 0..pieces.len() {
            if holes.contains_key(&across) {
                far = Some(across);
                break;
            }
            let next = by_circle.get(&across).and_then(|fs| {
                fs.iter().copied().find(|&f| {
                    f != current
                        && !walls.contains(&f)
                        && pieces.get(&f).is_some_and(|&(_, o, ax, r)| {
                            let tol = Tolerance::new().linear * (1.0 + radius);
                            (r - radius).abs() <= tol
                                && ax.cross(axis).length() <= tol_axis
                                && (o - origin).cross(axis).length() <= tol
                        })
                })
            });
            let Some(next) = next else { break };
            let [na, nb] = pieces[&next].0;
            across = if na == across { nb } else { na };
            walls.push(next);
            current = next;
        }
        let Some(far) = far else { continue };
        let (Some(&ha), Some(&hb)) = (holes.get(&mouth_edge), holes.get(&far)) else {
            continue;
        };
        if !(faces.contains(&ha.0) || faces.contains(&hb.0)) {
            continue;
        }
        let along = hb.2 - ha.2;
        let tol = Tolerance::new().linear * (1.0 + radius + along.length());
        if (ha.3 - radius).abs() > tol
            || (hb.3 - radius).abs() > tol
            || along.cross(axis).length() > tol
            || along.length() <= tol
        {
            continue;
        }
        // A pin or a hub meets its faces in circles too, with its material
        // inside its wall: a bore's wall faces its axis.
        let on_wall = topo.vertex(topo.edge(mouth_edge)?.start())?.point();
        if outward_normal_at(topo, face_id, on_wall)?.is_none_or(|n| n.dot(on_wall - ha.2) >= 0.0) {
            continue;
        }
        taken.extend(walls.iter().copied());
        bores.push(Bore {
            walls,
            mouths: [(ha.0, ha.1), (hb.0, hb.1)],
            centres: [ha.2, hb.2],
            radius,
        });
    }
    Ok(bores)
}

/// How far past each mouth the cut back runs, in bore radii.
const MOUTH_MARGIN: f64 = 0.1;

/// Whether the band of a round of `radius` along one of `edges` reaches
/// over one of the bore's mouths, on a face of that edge.
fn band_reaches_a_mouth(
    topo: &Topology,
    bore: &Bore,
    edges: &[EdgeId],
    faces_of: &HashMap<EdgeId, Vec<FaceId>>,
    radius: f64,
) -> Result<bool, OperationsError> {
    let tol = Tolerance::new().linear;
    for (&(mouth, _), &centre) in bore.mouths.iter().zip(&bore.centres) {
        for edge in edges {
            let Some(adjacent) = faces_of.get(edge) else {
                continue;
            };
            if !adjacent.contains(&mouth) {
                continue;
            }
            let &[a, b] = adjacent.as_slice() else {
                return Ok(true);
            };
            let other = if a == mouth { b } else { a };
            let (nearest, exact) = nearest_on_edge(topo, *edge, centre)?;
            let gap = (centre - nearest).length() - bore.radius;
            if gap <= reach_over(topo, mouth, other, nearest, exact, radius)? + tol {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The point of `edge_id` nearest `point`, and whether it is exact: a
/// line's and a circle's are, an ellipse's or a spline's is found
/// numerically.
fn nearest_on_edge(
    topo: &Topology,
    edge_id: EdgeId,
    point: Point3,
) -> Result<(Point3, bool), OperationsError> {
    use brepkit_geometry::extrema::point_to_curve;
    let edge = topo.edge(edge_id)?;
    let (start, end) = (
        topo.vertex(edge.start())?.point(),
        topo.vertex(edge.end())?.point(),
    );
    let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    Ok(match edge.curve() {
        EdgeCurve::Line => {
            let along = end - start;
            let length_sq = along.dot(along);
            let s = if length_sq > 0.0 {
                ((point - start).dot(along) / length_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (start + along * s, true)
        }
        EdgeCurve::Circle(circle) => {
            let t = lo + (circle.project(point) - lo).rem_euclid(std::f64::consts::TAU);
            let nearest = if t <= hi {
                circle.evaluate(t)
            } else if (point - start).length() <= (point - end).length() {
                start
            } else {
                end
            };
            (nearest, true)
        }
        EdgeCurve::Ellipse(ellipse) => (point_to_curve(point, ellipse, lo, hi).point, false),
        EdgeCurve::NurbsCurve(curve) => (point_to_curve(point, curve, lo, hi).point, false),
    })
}

/// How far a round of `radius` reaches over the plane face `mouth` from
/// the point `at` of its edge, `other` the edge's other face. The ball
/// touches the plane `r tan(b / 2)` off the edge, `b` the turn between the
/// faces' outward normals, wherever the other face's section across the
/// edge is straight: a plane, or a cylinder or cone square to the plane.
/// Where it curves, or `at` is not exact, the reach is uncertain, and taken
/// as at least four radii.
fn reach_over(
    topo: &Topology,
    mouth: FaceId,
    other: FaceId,
    at: Point3,
    exact: bool,
    radius: f64,
) -> Result<f64, OperationsError> {
    use brepkit_topology::face::FaceSurface;
    let (Some(n_mouth), Some(n_other)) = (
        outward_normal_at(topo, mouth, at)?,
        outward_normal_at(topo, other, at)?,
    ) else {
        return Ok(f64::INFINITY);
    };
    let cos = n_mouth.dot(n_other);
    let reach = if 1.0 + cos <= Tolerance::new().angular {
        f64::INFINITY
    } else {
        radius * n_mouth.cross(n_other).length() / (1.0 + cos)
    };
    let square = |axis: Vec3| axis.cross(n_mouth).length() <= Tolerance::loose().angular;
    let straight = match topo.face(other)?.surface() {
        FaceSurface::Plane { .. } => true,
        FaceSurface::Cylinder(cylinder) => square(cylinder.axis()),
        FaceSurface::Cone(cone) => square(cone.axis()),
        FaceSurface::Sphere(_) | FaceSurface::Torus(_) | FaceSurface::Nurbs(_) => false,
    };
    Ok(if exact && straight {
        reach
    } else {
        reach.max(4.0 * radius)
    })
}

/// The outward unit normal of `face_id` at `point`, on it.
fn outward_normal_at(
    topo: &Topology,
    face_id: FaceId,
    point: Point3,
) -> Result<Option<Vec3>, OperationsError> {
    let face = topo.face(face_id)?;
    let surface = face.surface();
    let (u, v) = surface.project_point(point).unwrap_or((0.0, 0.0));
    let normal = surface.normal(u, v).normalize().ok();
    Ok(normal.map(|n| if face.is_reversed() { -n } else { n }))
}

/// Points along an edge at which its convexity is read.
const CONVEXITY_SAMPLES: u32 = 8;

/// Whether the solid is convex all along `edge_id` between its faces `a`
/// and `b`: at each sample, each face runs off the edge to the material's
/// side of the other's tangent plane.
pub(crate) fn is_convex(
    topo: &Topology,
    edge_id: EdgeId,
    a: FaceId,
    b: FaceId,
) -> Result<bool, OperationsError> {
    let edge = topo.edge(edge_id)?;
    let (start, end) = (
        topo.vertex(edge.start())?.point(),
        topo.vertex(edge.end())?.point(),
    );
    let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
    let tol = Tolerance::new().angular;
    for i in 0..CONVEXITY_SAMPLES {
        let t = t0 + (t1 - t0) * (f64::from(i) + 0.5) / f64::from(CONVEXITY_SAMPLES);
        let point = edge.curve().evaluate_with_endpoints(t, start, end);
        let tangent = edge.curve().tangent_with_endpoints(t, start, end);
        let along = if t1 < t0 { -tangent } else { tangent };
        let (Some(into_a), Some(into_b), Some(out_a), Some(out_b)) = (
            into_face(topo, a, edge_id, point, along)?,
            into_face(topo, b, edge_id, point, along)?,
            outward_normal_at(topo, a, point)?,
            outward_normal_at(topo, b, point)?,
        ) else {
            return Ok(false);
        };
        if into_b.dot(out_a) >= -tol || into_a.dot(out_b) >= -tol {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The unit direction from `point` on `edge_id` into `face_id`, square to the
/// edge in the face's tangent plane, where `along` is the edge's direction
/// from its start to its end. `None` where no wire of the face runs the edge.
fn into_face(
    topo: &Topology,
    face_id: FaceId,
    edge_id: EdgeId,
    point: Point3,
    along: Vec3,
) -> Result<Option<Vec3>, OperationsError> {
    let face = topo.face(face_id)?;
    let mut forward = None;
    for wire_id in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        if let Some(oe) = topo
            .wire(wire_id)?
            .edges()
            .iter()
            .find(|oe| oe.edge() == edge_id)
        {
            forward = Some(oe.is_forward());
            break;
        }
    }
    let Some(forward) = forward else {
        return Ok(None);
    };
    let along = if forward { along } else { -along };
    // A wire winds about its surface's normal, and a reversed face turns
    // both, so the face lies to the left of its wire about the surface
    // normal either way.
    let surface = face.surface();
    let (u, v) = surface.project_point(point).unwrap_or((0.0, 0.0));
    Ok(surface.normal(u, v).cross(along).normalize().ok())
}

/// Whether a seam of `solid` (an edge that one wire runs both ways) may pass
/// through the bore's cutter: the cut makes a hole across the seam but
/// leaves the seam whole, so it runs through the hole, and the solid is
/// valid but its face's outline crosses its hole.
fn cutter_meets_a_seam(
    topo: &Topology,
    solid: SolidId,
    bore: &Bore,
) -> Result<bool, OperationsError> {
    let cutter = Cutter::of(bore.centres, bore.radius)?;
    for face_id in solid_faces(topo, solid)? {
        let face = topo.face(face_id)?;
        for wire_id in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
        {
            let edges = topo.wire(wire_id)?.edges();
            for (i, oe) in edges.iter().enumerate() {
                if !edges[i + 1..].iter().any(|later| later.edge() == oe.edge()) {
                    continue;
                }
                let edge = topo.edge(oe.edge())?;
                let (a, b) = (
                    topo.vertex(edge.start())?.point(),
                    topo.vertex(edge.end())?.point(),
                );
                if cutter.may_meet(edge.curve(), a, b) {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// A bore's cutter in its own frame: a point's coordinates are its offsets
/// along `x` and `y`, across the axis, and along `axis` from `base`. The
/// cutter is the points at most `radius` from the axis with an axial
/// coordinate from 0 to `length`, each grown by `tol`.
struct Cutter {
    base: Point3,
    x: Vec3,
    y: Vec3,
    axis: Vec3,
    length: f64,
    radius: f64,
    tol: f64,
}

impl Cutter {
    /// The cutter of a bore from mouth centre to mouth centre, `MOUTH_MARGIN`
    /// radii past each.
    fn of(centres: [Point3; 2], radius: f64) -> Result<Self, OperationsError> {
        let [start, end] = centres;
        let axis = (end - start).normalize()?;
        let (x, y) = square_to(axis)?;
        let margin = MOUTH_MARGIN * radius;
        Ok(Self {
            base: start - axis * margin,
            x,
            y,
            axis,
            length: (end - start).length() + 2.0 * margin,
            radius,
            tol: Tolerance::new().linear,
        })
    }

    fn coords(&self, p: Point3) -> [f64; 3] {
        let d = p - self.base;
        [d.dot(self.x), d.dot(self.y), d.dot(self.axis)]
    }

    /// Whether a curve from `a` to `b` may meet the cutter: exactly for a
    /// segment, and by a box in the cutter's frame that holds the curve for
    /// the others.
    fn may_meet(&self, curve: &EdgeCurve, a: Point3, b: Point3) -> bool {
        let span = || {
            let (t0, t1) = curve.domain_with_endpoints(a, b);
            (t0.min(t1), t0.max(t1))
        };
        match curve {
            EdgeCurve::Line => self.segment_meets(a, b),
            EdgeCurve::Circle(circle) => self.box_meets(self.arc_box(
                circle.center(),
                circle.u_axis() * circle.radius(),
                circle.v_axis() * circle.radius(),
                span(),
            )),
            EdgeCurve::Ellipse(ellipse) => self.box_meets(self.arc_box(
                ellipse.center(),
                ellipse.u_axis() * ellipse.semi_major(),
                ellipse.v_axis() * ellipse.semi_minor(),
                span(),
            )),
            // A curve with positive weights lies in its control points'
            // hull; with any other weight, nothing bounds it here.
            EdgeCurve::NurbsCurve(nurbs) => {
                !nurbs.weights().iter().all(|&w| w > 0.0)
                    || self.box_meets(self.points_box(nurbs.control_points()))
            }
        }
    }

    /// Whether a set lying in the box `[lo, hi]` of the cutter's frame may
    /// meet the cutter: its axial span meets the cutter's, and the box's
    /// span across the axis comes within the radius of it.
    fn box_meets(&self, (lo, hi): ([f64; 3], [f64; 3])) -> bool {
        if hi[2] < -self.tol || lo[2] > self.length + self.tol {
            return false;
        }
        let off = |k: usize| lo[k].max(-hi[k]).max(0.0);
        off(0).hypot(off(1)) <= self.radius + self.tol
    }

    fn points_box(&self, points: &[Point3]) -> ([f64; 3], [f64; 3]) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &p in points {
            for (k, c) in self.coords(p).into_iter().enumerate() {
                lo[k] = lo[k].min(c);
                hi[k] = hi[k].max(c);
            }
        }
        (lo, hi)
    }

    /// The box in the cutter's frame of the arc `centre + u cos t + v sin t`
    /// for `t` in `span`: each coordinate is `c + p cos t + q sin t`, which
    /// is `c + m cos(t - f)` with `m = hypot(p, q)` and `f = atan2(q, p)`, so
    /// its extremes are at the ends of the span and at each `t` in it where
    /// `t - f` is a whole number of half turns.
    fn arc_box(&self, centre: Point3, u: Vec3, v: Vec3, span: (f64, f64)) -> ([f64; 3], [f64; 3]) {
        use std::f64::consts::{PI, TAU};
        let c = self.coords(centre);
        let (t0, t1) = span;
        let mut lo = [0.0; 3];
        let mut hi = [0.0; 3];
        for (k, w) in [self.x, self.y, self.axis].into_iter().enumerate() {
            let (p, q) = (u.dot(w), v.dot(w));
            let at = |t: f64| c[k] + p * t.cos() + q * t.sin();
            let (mut low, mut high) = (at(t0).min(at(t1)), at(t0).max(at(t1)));
            let (m, f) = (p.hypot(q), q.atan2(p));
            for (turn, value) in [(f, c[k] + m), (f + PI, c[k] - m)] {
                if t0 + (turn - t0).rem_euclid(TAU) <= t1 {
                    low = low.min(value);
                    high = high.max(value);
                }
            }
            lo[k] = low;
            hi[k] = high;
        }
        (lo, hi)
    }

    /// Whether the segment from `a` to `b` meets the cutter: the part of it
    /// within the cutter's axial span, then the point of that part nearest
    /// the axis.
    fn segment_meets(&self, a: Point3, b: Point3) -> bool {
        let p = self.coords(a);
        let q = self.coords(b);
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let (low, high) = (-self.tol, self.length + self.tol);
        let (mut s0, mut s1) = (0.0_f64, 1.0_f64);
        if d[2].abs() > 0.0 {
            let (e0, e1) = ((low - p[2]) / d[2], (high - p[2]) / d[2]);
            s0 = s0.max(e0.min(e1));
            s1 = s1.min(e0.max(e1));
            if s0 > s1 {
                return false;
            }
        } else if p[2] < low || p[2] > high {
            return false;
        }
        let across = d[0] * d[0] + d[1] * d[1];
        let s = if across > 0.0 {
            (-(p[0] * d[0] + p[1] * d[1]) / across).clamp(s0, s1)
        } else {
            s0
        };
        (p[0] + d[0] * s).hypot(p[1] + d[1] * s) <= self.radius + self.tol
    }
}

/// Two unit directions square to `axis` and to each other.
fn square_to(axis: Vec3) -> Result<(Vec3, Vec3), OperationsError> {
    let x = axis
        .cross(if axis.x().abs() < 0.9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        })
        .normalize()?;
    Ok((x, axis.cross(x)))
}

/// Whether the cut back carved material past one of the bore's mouths: a
/// vertex of the cut `solid` lies in the cutter's stretch past a mouth (past
/// the mouth's plane, up to the cutter's end, within its radius). Material
/// carved there leaves the cut's boundary on the cutter's wall or end there,
/// and each edge of that boundary has a vertex, a closed edge too. A vertex
/// there that no carve made bounds material that was there already.
fn carved_past_a_mouth(
    topo: &Topology,
    solid: SolidId,
    bore: &Bore,
) -> Result<bool, OperationsError> {
    use brepkit_topology::explorer::solid_vertices;
    let [start, end] = bore.centres;
    let axis = (end - start).normalize()?;
    let margin = MOUTH_MARGIN * bore.radius;
    let linear = Tolerance::new().linear;
    for vertex_id in solid_vertices(topo, solid)? {
        let vertex = topo.vertex(vertex_id)?;
        let tol = linear.max(vertex.tolerance());
        for (centre, out) in [(start, -axis), (end, axis)] {
            let from = vertex.point() - centre;
            let past = from.dot(out);
            if past > tol
                && past <= margin + tol
                && (from - out * past).length() <= bore.radius + tol
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// A fillet over through-bores, as when the bores were filled: a round
/// running over a bore's mouth (a bracket's edge rounded past a hole near
/// it) trims the face round the hole, which the trimmer refuses, or, where
/// the hole straddles the round's contact, crosses the trimmed outline.
/// Each bore whose mouth the round's band reaches, on a face of a picked
/// edge, is filled, the solid rounded, and the bore cut back through the
/// round.
/// `None` when there is no such bore, a picked edge is not convex, a cut
/// back would cross a seam or carves material past a mouth, or the round or
/// the cut does not build exactly.
fn fillet_over_bores(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<BlendResult>, OperationsError> {
    use brepkit_topology::explorer::face_edges;
    use brepkit_topology::face::Face;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let picked: HashSet<EdgeId> = edges.iter().copied().collect();
    let mut faces_of: HashMap<EdgeId, Vec<FaceId>> = HashMap::new();
    for face_id in solid_faces(topo, solid)? {
        for edge in face_edges(topo, face_id)? {
            if picked.contains(&edge) {
                let faces = faces_of.entry(edge).or_default();
                if !faces.contains(&face_id) {
                    faces.push(face_id);
                }
            }
        }
    }
    let beside: HashSet<FaceId> = faces_of.values().flatten().copied().collect();
    let mut bores = Vec::new();
    for bore in bores_opening_on(topo, solid, &beside)? {
        if band_reaches_a_mouth(topo, &bore, edges, &faces_of, radius)? {
            bores.push(bore);
        }
    }
    if bores.is_empty() {
        return Ok(None);
    }
    log::debug!("fillet over bores: {} bore(s) in reach", bores.len());
    // A concave round adds material over a mouth, past where the cut back
    // ends. A convex one only takes material off, so its filled solid has
    // none in the bore past either mouth.
    for &edge in edges {
        let convex = match faces_of.get(&edge).map(Vec::as_slice) {
            Some(&[a, b]) => is_convex(topo, edge, a, b)?,
            _ => false,
        };
        if !convex {
            log::debug!("fillet over bores: edge {} is not convex", edge.index());
            return Ok(None);
        }
    }
    // The solid with the bores filled: their walls left out, their mouths
    // no longer holes.
    let walls: HashSet<FaceId> = bores.iter().flat_map(|b| b.walls.iter().copied()).collect();
    let mut filled: HashMap<FaceId, Vec<_>> = HashMap::new();
    for bore in &bores {
        for &(face, wire) in &bore.mouths {
            filled.entry(face).or_default().push(wire);
        }
    }
    let (outer, inner) = {
        let data = topo.solid(solid)?;
        (data.outer_shell(), data.inner_shells().to_vec())
    };
    let mut shell_faces = Vec::new();
    for face_id in topo.shell(outer)?.faces().to_vec() {
        if walls.contains(&face_id) {
            continue;
        }
        let Some(gone) = filled.get(&face_id) else {
            shell_faces.push(face_id);
            continue;
        };
        let face = topo.face(face_id)?;
        let holes: Vec<_> = face
            .inner_wires()
            .iter()
            .copied()
            .filter(|w| !gone.contains(w))
            .collect();
        let mut plain = Face::new(face.outer_wire(), holes, face.surface().clone());
        plain.set_reversed(face.is_reversed());
        shell_faces.push(topo.add_face(plain));
    }
    if shell_faces.len() + walls.len() != topo.shell(outer)?.faces().len() {
        // A bore's wall in a cavity shell: left alone.
        return Ok(None);
    }
    let shell = topo.add_shell(Shell::new(shell_faces)?);
    let plugged = topo.add_solid(Solid::new(shell, inner));

    // The trimmer drops each pcurve of an edge it splits, whatever face
    // holds it, and the builder puts back only the filled solid's. The
    // faces the filled solid leaves out share its edges, so their pcurves
    // are put back here, whatever the round comes to.
    let left_out: HashSet<FaceId> = walls.iter().chain(filled.keys()).copied().collect();
    let mut saved = Vec::new();
    for &face in &left_out {
        for (edge, pcurve) in topo.pcurves().pcurves_for_face(face) {
            saved.push((edge, face, pcurve.clone()));
        }
    }
    let mut builder = FilletBuilder::new(topo, plugged);
    builder.add_edges(edges, radius);
    let built = builder.build();
    topo.pcurves_mut().remove_faces(&left_out);
    for (edge, face, pcurve) in saved {
        topo.pcurves_mut().set(edge, face, pcurve);
    }
    let built = match built {
        Ok(built) if built.failed.is_empty() => built,
        Ok(built) => {
            log::debug!(
                "fillet over bores: the filled solid's round failed: {:?}",
                built.failed.first()
            );
            return Ok(None);
        }
        Err(e) => {
            log::debug!("fillet over bores: the filled solid's round failed: {e}");
            return Ok(None);
        }
    };
    let succeeded = built.succeeded.clone();
    let built = own_cavities(topo, plugged, built, "fillet")?;
    for bore in &bores {
        if cutter_meets_a_seam(topo, built.solid, bore)? {
            log::debug!("fillet over bores: a bore's cut back would cross a seam");
            return Ok(None);
        }
    }

    // Each bore cut back, a little past both mouths.
    let mut result = built.solid;
    for bore in &bores {
        let [start, end] = bore.centres;
        let length = (end - start).length();
        let axis = (end - start).normalize()?;
        let margin = MOUTH_MARGIN * bore.radius;
        let tool = crate::primitives::make_cylinder(topo, bore.radius, length + 2.0 * margin)?;
        let (x, y) = square_to(axis)?;
        let base = start - axis * margin;
        let frame = brepkit_math::mat::Mat4([
            [x.x(), y.x(), axis.x(), base.x()],
            [x.y(), y.y(), axis.y(), base.y()],
            [x.z(), y.z(), axis.z(), base.z()],
            [0.0, 0.0, 0.0, 1.0],
        ]);
        crate::transform::transform_solid(topo, tool, &frame)?;
        let opts = crate::boolean::BooleanOptions {
            mesh_fallback: false,
            unify_faces: false,
            ..crate::boolean::BooleanOptions::default()
        };
        let (cut, repair_declined) = crate::boolean::without_repair_unify(|| {
            crate::boolean::boolean_with_options(
                topo,
                crate::boolean::BooleanOp::Cut,
                result,
                tool,
                opts,
            )
        });
        match cut {
            Ok(cut) if !repair_declined => result = cut,
            Ok(_) => {
                log::debug!("fillet over bores: the bore's cut needs its faces unified");
                return Ok(None);
            }
            Err(e) => {
                log::debug!("fillet over bores: the bore's cut failed: {e}");
                return Ok(None);
            }
        }
    }
    for bore in &bores {
        if carved_past_a_mouth(topo, result, bore)? {
            log::debug!("fillet over bores: the cut back carved material past a mouth");
            return Ok(None);
        }
    }
    // A cut that leaves the solid unsound (faces disagreeing about an edge's
    // sense where the bore runs through a band) is not taken; the round is
    // then made as it is.
    if !crate::validate::validate_solid(topo, result)?.is_valid() {
        log::debug!("fillet over bores: the cut back is not a valid solid");
        return Ok(None);
    }
    Ok(Some(BlendResult {
        solid: result,
        succeeded,
        failed: Vec::new(),
        is_partial: false,
    }))
}

/// How the corner where three rounds meet is closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CornerKind {
    /// A ball rolled between the three faces, unless the corner is set back.
    Rolling,
    /// A patch curving like each round where it meets it, which needs room: with
    /// no set-back given, each round stops one radius past where the ball stops it.
    G2,
}

/// Corner options for one vertex where three rounds meet.
#[derive(Debug, Clone)]
pub struct FilletCorner {
    /// The vertex the rounds meet at.
    pub vertex: VertexId,
    /// How far from the vertex each meeting edge's round stops. Either none or
    /// one for each of the three edges. A corner set back is always closed by the
    /// patch [`CornerKind::G2`] names, since no ball fits between its rounds.
    pub setbacks: Vec<(EdgeId, f64)>,
    /// How the corner is closed.
    pub kind: CornerKind,
}

fn other_end_direction(
    topo: &Topology,
    edge: EdgeId,
    vertex: VertexId,
) -> Result<Vec3, OperationsError> {
    let data = topo.edge(edge)?;
    if !matches!(data.curve(), EdgeCurve::Line) {
        return Err(OperationsError::InvalidInput {
            reason: "corner options need straight edges meeting at the vertex".into(),
        });
    }
    let far = if data.start() == vertex {
        data.end()
    } else {
        data.start()
    };
    Ok((topo.vertex(far)?.point() - topo.vertex(vertex)?.point()).normalize()?)
}

/// A corner's position and each meeting edge's direction and given set-back.
type CornerPlan = (Point3, [Vec3; 3], Option<[f64; 3]>);

fn plan_corner(
    topo: &Topology,
    edges: &[EdgeId],
    corner: &FilletCorner,
) -> Result<CornerPlan, OperationsError> {
    let mut meeting = Vec::new();
    for &edge in edges {
        let data = topo.edge(edge)?;
        if data.start() == corner.vertex || data.end() == corner.vertex {
            meeting.push(edge);
        }
    }
    let [a, b, c] = meeting.as_slice() else {
        return Err(OperationsError::InvalidInput {
            reason: format!(
                "corner options need three rounds meeting at the vertex, and {} do",
                meeting.len()
            ),
        });
    };
    let meeting = [*a, *b, *c];
    let mut directions = [Vec3::new(0.0, 0.0, 0.0); 3];
    for (direction, &edge) in directions.iter_mut().zip(&meeting) {
        *direction = other_end_direction(topo, edge, corner.vertex)?;
    }
    let distances = if corner.setbacks.is_empty() {
        None
    } else {
        if corner.setbacks.len() != 3 {
            return Err(OperationsError::InvalidInput {
                reason: format!(
                    "a corner takes a set-back for each of its three edges, not {}",
                    corner.setbacks.len()
                ),
            });
        }
        let mut distances = [0.0; 3];
        for (slot, edge) in distances.iter_mut().zip(meeting) {
            let &(_, distance) = corner
                .setbacks
                .iter()
                .find(|(given, _)| *given == edge)
                .ok_or_else(|| OperationsError::InvalidInput {
                    reason: "a corner's set-backs must name each edge meeting there".into(),
                })?;
            *slot = distance;
        }
        Some(distances)
    };
    Ok((topo.vertex(corner.vertex)?.point(), directions, distances))
}

/// Fillet edges with constant radius, with options at the corners where three
/// of them meet: how far back along each edge its round stops, and what closes
/// the hole that leaves.
///
/// A set-back corner is two faces meeting along a seam, tangent to each other,
/// to the three rounds and to the three flat faces, with the rounds' own
/// curvature where they meet it. Its rounds and flat faces keep their exact
/// surfaces, and each flat face gains a link between its two rounds' contact
/// lines, tangent to both.
///
/// # Errors
/// Returns `OperationsError` if the fillet fails, if a corner is not three
/// straight rounds rolled between flat faces, if a set-back is not past where
/// the ball stops its round or not short of its edge's far end, or if the
/// result does not validate.
pub fn fillet_v2_with_corners(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
    corners: &[FilletCorner],
) -> Result<SolidId, OperationsError> {
    let mut plans = Vec::with_capacity(corners.len());
    for corner in corners {
        plans.push((corner.kind, plan_corner(topo, edges, corner)?));
    }
    let mut result = all_blended(fillet_v2(topo, solid, edges, radius)?)?;
    for (kind, (at, directions, given)) in plans {
        let rolling =
            brepkit_blend::setback_corner::rolling_distances(topo, result, at, &directions)?
                .ok_or_else(|| OperationsError::InvalidInput {
                    reason: "corner options need a ball corner between three flat faces".into(),
                })?;
        let distances = match (given, kind) {
            (Some(distances), _) => distances,
            (None, CornerKind::Rolling) => continue,
            (None, CornerKind::G2) => rolling.map(|distance| distance + radius),
        };
        let setbacks = [
            (directions[0], distances[0]),
            (directions[1], distances[1]),
            (directions[2], distances[2]),
        ];
        let before: HashSet<FaceId> = solid_faces(topo, result)?.into_iter().collect();
        let (set_back, reach) =
            brepkit_blend::setback_corner::set_back_corner(topo, result, at, &setbacks)?;
        result = set_back;
        // The patches take off more than the fillet's own check of the cavities
        // saw. The rounds and flat faces rebuilt around them reach far past what
        // changed, so the cavities are read against `reach` alone.
        let made: Vec<FaceId> = solid_faces(topo, result)?
            .into_iter()
            .filter(|face| !before.contains(face))
            .collect();
        crate::cavities::clear_of_own_cavities_within(
            topo,
            result,
            &made,
            &[reach],
            "fillet corner",
        )?;
    }
    if !crate::validate::validate_solid(topo, result)?.is_valid() {
        return Err(OperationsError::NonManifoldResult);
    }
    Ok(result)
}

/// Chamfer edges with two distances (v2 engine), `d1` on each edge's first
/// face in the solid's face order and `d2` on its other face.
///
/// A pick of closed circular rims, or of chains of lines and arcs (see
/// [`crate::chamfer_chain::chamfer_tangent_chains`]), is cut exactly by
/// those paths first; any other pick goes to the walking engine. Where the
/// walking chamfer fails on a solid that keeps flat seams at the picked
/// edges (faces of one plane left in pieces by a boolean), it is made again
/// on a copy with those faces merged.
///
/// # Errors
/// Returns `OperationsError` if distances are non-positive, edges are empty,
/// a rim's distance consumes its cap or wall, or the blend computation
/// fails.
pub fn chamfer_v2(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    d1: f64,
    d2: f64,
) -> Result<BlendResult, OperationsError> {
    if d1 <= 0.0 || d2 <= 0.0 {
        return Err(OperationsError::InvalidInput {
            reason: "distances must be positive".into(),
        });
    }
    if edges.is_empty() {
        return Err(OperationsError::InvalidInput {
            reason: "no edges specified".into(),
        });
    }
    if let Some(pairs) = on_first_faces(topo, solid, edges)?
        && let Some(result) = crate::chamfer::chamfer_exactly_on(topo, solid, &pairs, d1, d2)?
    {
        return Ok(chamfered_whole(result, &pairs));
    }
    chamfer_v2_walking(topo, solid, edges, d1, d2)
}

/// [`chamfer_v2`] by the walking engine alone. Where it fails on a solid
/// that keeps flat seams at the picked edges, it is made again on a copy
/// with those faces merged, as in [`chamfer_across_flat_seams`].
pub(crate) fn chamfer_v2_walking(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    d1: f64,
    d2: f64,
) -> Result<BlendResult, OperationsError> {
    let mut builder = ChamferBuilder::new(topo, solid);
    builder.add_edges_asymmetric(edges, d1, d2);
    let direct = builder
        .build()
        .map_err(OperationsError::from)
        .and_then(|built| valid_chamfer(topo, solid, built));
    let pairs = on_first_faces(topo, solid, edges)?;
    or_across_flat_seams(topo, solid, direct, pairs.as_deref(), d1, d2)
}

/// `direct` where it chamfered every edge, else the chamfer of `pairs`
/// across the flat seams at them where that one chamfers every edge
/// ([`chamfer_across_flat_seams`]), else `direct`.
fn or_across_flat_seams(
    topo: &mut Topology,
    solid: SolidId,
    direct: Result<BlendResult, OperationsError>,
    pairs: Option<&[(EdgeId, FaceId)]>,
    d1: f64,
    d2: f64,
) -> Result<BlendResult, OperationsError> {
    if direct.as_ref().is_ok_and(|result| result.failed.is_empty()) {
        return direct;
    }
    let Some(pairs) = pairs else {
        return direct;
    };
    match chamfer_across_flat_seams(topo, solid, pairs, d1, d2) {
        Ok(Some(result)) => Ok(result),
        Ok(None) => direct,
        Err(e) => {
            log::debug!("chamfer across flat seams: {e}");
            direct
        }
    }
}

/// The walking chamfer of `pairs` (each edge with the face its `d1` is
/// read from) on a copy of `solid` with the flat seams at the edges gone
/// (see [`without_flat_seams`]). A chamfer's end closes on the one face
/// through each end of its edge, which a seam there leaves in pieces.
/// `None` where there is no such copy, or where the chamfer of the copy
/// fails, leaves an edge out, or leaves an invalid solid.
fn chamfer_across_flat_seams(
    topo: &mut Topology,
    solid: SolidId,
    pairs: &[(EdgeId, FaceId)],
    d1: f64,
    d2: f64,
) -> Result<Option<BlendResult>, OperationsError> {
    let edges: Vec<EdgeId> = pairs.iter().map(|&(edge, _)| edge).collect();
    let Some(merged) = without_flat_seams(topo, solid, &edges)? else {
        return Ok(None);
    };
    let original = topo.build_adjacency(solid)?;
    let copied = topo.build_adjacency(merged.copy)?;
    let mut on_copy: Vec<(EdgeId, FaceId)> = Vec::with_capacity(merged.picks.len());
    for (&pick, &target) in merged.picks.iter().zip(&merged.targets) {
        let Some(&(_, reference)) = pairs.iter().find(|&&(edge, _)| edge == pick) else {
            return Ok(None);
        };
        let Some(face) = reference_on_copy(
            topo,
            &merged.faces,
            original.faces_for_edge(pick),
            copied.faces_for_edge(target),
            reference,
        )?
        else {
            return Ok(None);
        };
        on_copy.push((target, face));
    }
    let mut builder = ChamferBuilder::new(topo, merged.copy);
    builder.add_edges_asymmetric_on(&on_copy, d1, d2);
    let result = match builder
        .build()
        .map_err(OperationsError::from)
        .and_then(|built| valid_chamfer(topo, merged.copy, built))
    {
        Ok(result) => result,
        Err(e) => {
            log::debug!("chamfer across flat seams: the joined solid's chamfer fails: {e}");
            return Ok(None);
        }
    };
    Ok(merged.whole(result))
}

/// The copy's face on a pick that stands for `reference`, one of the pick's
/// two faces `around` on the solid; `beside` are the copy's two faces on the
/// pick. A face the merge kept is its own copy. Where the merge took
/// `reference` into a larger face, that face is the one of `beside` that is
/// not the copy of the pick's other face; where it took both, the one whose
/// plane faces the way `reference` faces. `None` where none of these holds.
fn reference_on_copy(
    topo: &Topology,
    faces: &HashMap<FaceId, FaceId>,
    around: &[FaceId],
    beside: &[FaceId],
    reference: FaceId,
) -> Result<Option<FaceId>, OperationsError> {
    let ([a, b], [g, h]) = (around, beside) else {
        return Ok(None);
    };
    let other = match (*a == reference, *b == reference) {
        (true, false) => *b,
        (false, true) => *a,
        _ => return Ok(None),
    };
    if let Some(&copy) = faces.get(&reference)
        && (copy == *g || copy == *h)
    {
        return Ok(Some(copy));
    }
    if let Some(&copy) = faces.get(&other)
        && (copy == *g || copy == *h)
    {
        return Ok(Some(if copy == *g { *h } else { *g }));
    }
    let Some(normal) = topo.face(reference)?.effective_plane_normal() else {
        return Ok(None);
    };
    for &face in [g, h] {
        if topo
            .face(face)?
            .effective_plane_normal()
            .is_some_and(|n| n.dot(normal) > 1.0 - 1e-9)
        {
            return Ok(Some(face));
        }
    }
    Ok(None)
}

/// Chamfer edges with two distances (v2 engine), `d1` on each edge's
/// reference face and `d2` on its other face.
///
/// Rims and chains of lines and arcs are cut exactly first, and flat seams
/// are merged where the walking chamfer fails at them, as in
/// [`chamfer_v2`].
///
/// # Errors
/// Returns `OperationsError` if distances are non-positive, edges are empty,
/// an edge has two different reference faces, a reference face does not
/// border its edge, a rim's distance consumes its cap or wall, or the blend
/// computation fails.
pub fn chamfer_v2_on(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[(EdgeId, FaceId)],
    d1: f64,
    d2: f64,
) -> Result<BlendResult, OperationsError> {
    if d1 <= 0.0 || d2 <= 0.0 {
        return Err(OperationsError::InvalidInput {
            reason: "distances must be positive".into(),
        });
    }
    if edges.is_empty() {
        return Err(OperationsError::InvalidInput {
            reason: "no edges specified".into(),
        });
    }
    let mut pairs: Vec<(EdgeId, FaceId)> = Vec::with_capacity(edges.len());
    for &(edge, face) in edges {
        match pairs.iter().find(|&&(e, _)| e == edge) {
            Some(&(_, other)) if other != face => {
                return Err(OperationsError::InvalidInput {
                    reason: format!("chamfer edge {edge:?} has two reference faces"),
                });
            }
            Some(_) => {}
            None => pairs.push((edge, face)),
        }
    }
    // A reference off its edge, or an edge off the outer shell, goes to the
    // walking engine, which refuses it.
    let adjacency = topo.build_adjacency(solid)?;
    let bordered = pairs.iter().all(|&(edge, face)| {
        let around = adjacency.faces_for_edge(edge);
        around.len() == 2 && around.contains(&face)
    });
    if bordered
        && let Some(result) = crate::chamfer::chamfer_exactly_on(topo, solid, &pairs, d1, d2)?
    {
        return Ok(chamfered_whole(result, &pairs));
    }
    let mut builder = ChamferBuilder::new(topo, solid);
    builder.add_edges_asymmetric_on(edges, d1, d2);
    let direct = builder
        .build()
        .map_err(OperationsError::from)
        .and_then(|built| valid_chamfer(topo, solid, built));
    let pairs = bordered.then_some(pairs.as_slice());
    or_across_flat_seams(topo, solid, direct, pairs, d1, d2)
}

/// Chamfer edges with distance and angle (v2 engine): `distance` on each
/// edge's first face in the solid's face order, and `distance * tan(angle)`
/// on its other face, as [`chamfer_v2`] takes them.
///
/// # Errors
/// Returns `OperationsError` if distance is non-positive, angle is out of
/// range (0, pi/2), edges are empty, a rim's distance consumes its cap or
/// wall, or the blend computation fails.
pub fn chamfer_distance_angle(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    distance: f64,
    angle: f64,
) -> Result<BlendResult, OperationsError> {
    if distance <= 0.0 {
        return Err(OperationsError::InvalidInput {
            reason: "distance must be positive".into(),
        });
    }
    if angle <= 0.0 || angle >= std::f64::consts::FRAC_PI_2 {
        return Err(OperationsError::InvalidInput {
            reason: "angle must be between 0 and \u{03c0}/2".into(),
        });
    }
    if edges.is_empty() {
        return Err(OperationsError::InvalidInput {
            reason: "no edges specified".into(),
        });
    }
    let other = distance * angle.tan();
    let pairs = on_first_faces(topo, solid, edges)?;
    if let Some(pairs) = &pairs
        && let Some(result) =
            crate::chamfer::chamfer_exactly_on(topo, solid, pairs, distance, other)?
    {
        return Ok(chamfered_whole(result, pairs));
    }
    let mut builder = ChamferBuilder::new(topo, solid);
    builder.add_edges_distance_angle(edges, distance, angle);
    let direct = builder
        .build()
        .map_err(OperationsError::from)
        .and_then(|built| valid_chamfer(topo, solid, built));
    or_across_flat_seams(topo, solid, direct, pairs.as_deref(), distance, other)
}

/// Each edge, once, with its first face in the outer shell's face order,
/// the face the walking chamfer sets `d1` on. `None` when an edge does not
/// lie between two faces of the outer shell.
fn on_first_faces(
    topo: &Topology,
    solid: SolidId,
    edges: &[EdgeId],
) -> Result<Option<Vec<(EdgeId, FaceId)>>, OperationsError> {
    let adjacency = topo.build_adjacency(solid)?;
    let mut pairs: Vec<(EdgeId, FaceId)> = Vec::with_capacity(edges.len());
    for &edge in edges {
        if pairs.iter().any(|&(e, _)| e == edge) {
            continue;
        }
        let [first, _] = adjacency.faces_for_edge(edge) else {
            return Ok(None);
        };
        pairs.push((edge, *first));
    }
    Ok(Some(pairs))
}

/// An exact chamfer of every edge in `pairs` as a blend result.
fn chamfered_whole(solid: SolidId, pairs: &[(EdgeId, FaceId)]) -> BlendResult {
    BlendResult {
        solid,
        succeeded: pairs.iter().map(|&(e, _)| e).collect(),
        failed: Vec::new(),
        is_partial: false,
    }
}

/// Fillet edges with per-edge radius laws (v2 walking engine).
///
/// A result is refused, a fillet failing at flat seams made again with them
/// merged, and an edge with no angle to round reported, as in [`fillet_v2`].
///
/// # Errors
/// Returns `OperationsError` if `edge_laws` is empty or the blend
/// computation fails.
pub fn fillet_v2_variable(
    topo: &mut Topology,
    solid: SolidId,
    edge_laws: Vec<(EdgeId, RadiusLaw)>,
) -> Result<BlendResult, OperationsError> {
    if edge_laws.is_empty() {
        return Err(OperationsError::InvalidInput {
            reason: "no edges specified".into(),
        });
    }
    // A law is used again for the retry, and a custom law cannot be copied,
    // so each attempt gets a law that reads the shared one.
    let shared: Vec<(EdgeId, Arc<RadiusLaw>)> = edge_laws
        .into_iter()
        .map(|(edge, law)| (edge, Arc::new(law)))
        .collect();
    let edges: Vec<EdgeId> = shared.iter().map(|&(edge, _)| edge).collect();
    let mut result = fillet_by_laws(topo, solid, laws_of(&shared));
    if !result.as_ref().is_ok_and(|result| result.failed.is_empty()) {
        match fillet_by_laws_across_flat_seams(topo, solid, &shared) {
            Ok(Some(merged)) => result = Ok(merged),
            Ok(None) => {}
            Err(e) => log::debug!("variable fillet across flat seams: {e}"),
        }
    }
    name_smooth_edges(topo, solid, &edges, result?)
}

/// Each law of `shared` as a law of its own.
fn laws_of(shared: &[(EdgeId, Arc<RadiusLaw>)]) -> Vec<(EdgeId, RadiusLaw)> {
    shared
        .iter()
        .map(|(edge, law)| (*edge, law_reading(law)))
        .collect()
}

/// A law equal to `law`: the same law where it is a closed form, else one
/// that reads it.
fn law_reading(law: &Arc<RadiusLaw>) -> RadiusLaw {
    match **law {
        RadiusLaw::Constant(r) => RadiusLaw::Constant(r),
        RadiusLaw::Linear { start, end } => RadiusLaw::Linear { start, end },
        RadiusLaw::SCurve { start, end } => RadiusLaw::SCurve { start, end },
        RadiusLaw::Custom(_) => {
            let law = Arc::clone(law);
            RadiusLaw::Custom(Box::new(move |t| law.evaluate(t)))
        }
    }
}

/// The edges of `shared` rounded by their laws on a copy of `solid` with
/// the flat seams at them gone (see [`without_flat_seams`]). `None` where
/// there is no such copy, where an edge is given more than one law, or
/// where the fillet of the copy fails or leaves an invalid solid.
fn fillet_by_laws_across_flat_seams(
    topo: &mut Topology,
    solid: SolidId,
    shared: &[(EdgeId, Arc<RadiusLaw>)],
) -> Result<Option<BlendResult>, OperationsError> {
    let edges: Vec<EdgeId> = shared.iter().map(|&(edge, _)| edge).collect();
    let Some(merged) = without_flat_seams(topo, solid, &edges)? else {
        return Ok(None);
    };
    let mut laws = Vec::with_capacity(merged.picks.len());
    for (pick, &target) in merged.picks.iter().zip(&merged.targets) {
        let mut given = shared.iter().filter(|(edge, _)| edge == pick);
        let (Some((_, law)), None) = (given.next(), given.next()) else {
            return Ok(None);
        };
        laws.push((target, law_reading(law)));
    }
    let result = match fillet_by_laws(topo, merged.copy, laws) {
        Ok(result) => result,
        Err(e) => {
            log::debug!("variable fillet across flat seams: the joined solid's fillet fails: {e}");
            return Ok(None);
        }
    };
    Ok(merged.whole(result))
}

/// `edge_laws` of `solid` rounded by the walking engine as they are.
fn fillet_by_laws(
    topo: &mut Topology,
    solid: SolidId,
    edge_laws: Vec<(EdgeId, RadiusLaw)>,
) -> Result<BlendResult, OperationsError> {
    // Group tangent-continuous runs with an identical constant radius into
    // one edge set. The builder still computes per-edge stripes inside a
    // set, so grouping does not remove in-run junctions by itself; it keeps
    // each run under one radius law and gives downstream corner handling a
    // consistent picture of which junctions are true radius-change or
    // angular corners.
    let mut remaining: Vec<(EdgeId, RadiusLaw)> = edge_laws;
    let mut chains: Vec<(Vec<EdgeId>, RadiusLaw)> = Vec::new();
    while let Some((seed, law)) = remaining.pop() {
        let seed_r = match law {
            RadiusLaw::Constant(r) => Some(r),
            _ => None,
        };
        let mut chain = vec![seed];
        if let Some(r) = seed_r {
            loop {
                let mut grew = false;
                let mut i = 0;
                while i < remaining.len() {
                    let RadiusLaw::Constant(cand_r) = remaining[i].1 else {
                        i += 1;
                        continue;
                    };
                    if (cand_r - r).abs() > 1e-9 {
                        i += 1;
                        continue;
                    }
                    if chain_extends_tangently(topo, &chain, remaining[i].0) {
                        chain.push(remaining[i].0);
                        remaining.swap_remove(i);
                        grew = true;
                    } else {
                        i += 1;
                    }
                }
                if !grew {
                    break;
                }
            }
        }
        chains.push((chain, law));
    }
    let mut builder = FilletBuilder::new(topo, solid);
    for (chain, law) in chains {
        builder.add_edges_with_law(&chain, law);
    }
    let built = builder.build()?;
    let built = valid_fillet(topo, solid, built)?;
    let built = own_cavities(topo, solid, built, "fillet")?;
    merge_planes_the_fillet_left_apart(topo, solid, built.solid)?;
    Ok(built)
}

/// Whether `cand` shares an endpoint with some chain edge and meets it
/// tangentially (G1) there.
fn chain_extends_tangently(topo: &Topology, chain: &[EdgeId], cand: EdgeId) -> bool {
    use brepkit_math::vec::{Point3, Vec3};
    let ends = |eid: EdgeId| -> Option<(Point3, Point3, brepkit_topology::edge::EdgeCurve)> {
        let e = topo.edge(eid).ok()?;
        Some((
            topo.vertex(e.start()).ok()?.point(),
            topo.vertex(e.end()).ok()?.point(),
            e.curve().clone(),
        ))
    };
    let Some((cs, ce, cc)) = ends(cand) else {
        return false;
    };
    let tangent_at = |curve: &brepkit_topology::edge::EdgeCurve,
                      s: Point3,
                      e: Point3,
                      at_start: bool|
     -> Option<Vec3> {
        curve
            .tangent_with_endpoints(if at_start { 0.0 } else { 1.0 }, s, e)
            .normalize()
            .ok()
    };
    for &eid in chain {
        let Some((s, e, curve)) = ends(eid) else {
            continue;
        };
        for (cp, c_at_start) in [(cs, true), (ce, false)] {
            for (p, at_start) in [(s, true), (e, false)] {
                if (cp - p).length() > 1e-6 {
                    continue;
                }
                let (Some(t_chain), Some(t_cand)) = (
                    tangent_at(&curve, s, e, at_start),
                    tangent_at(&cc, cs, ce, c_at_start),
                ) else {
                    continue;
                };
                // Traversal directions at a shared vertex oppose when the
                // curves continue smoothly through it exactly when one is
                // at its start and the other at its end.
                let aligned = if at_start == c_at_start {
                    -t_chain.dot(t_cand)
                } else {
                    t_chain.dot(t_cand)
                };
                if aligned > 0.999 {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use brepkit_math::curves::{Circle3D, Ellipse3D};
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_topology::Topology;
    use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
    use brepkit_topology::vertex::Vertex;

    use super::{Cutter, nearest_on_edge};

    fn edge(topo: &mut Topology, a: Point3, b: Point3, curve: EdgeCurve) -> EdgeId {
        let a = topo.add_vertex(Vertex::new(a, 1e-7));
        let b = if b == topo.vertex(a).unwrap().point() {
            a
        } else {
            topo.add_vertex(Vertex::new(b, 1e-7))
        };
        topo.add_edge(Edge::new(a, b, curve))
    }

    /// A block whose top a flat seam halves, and the same block with a strip
    /// across both halves: the strip joins one of them, and the seam between
    /// the two stays.
    #[test]
    fn a_face_beside_two_halves_of_a_plane_keeps_the_seam_between_them() {
        use crate::imprint::{ImprintTool, imprint_faces};
        let mut topo = Topology::new();
        let block = crate::primitives::make_box(&mut topo, 10.0, 10.0, 5.0).unwrap();
        let across = |topo: &mut Topology, solid, a: [f64; 2], b: [f64; 2]| {
            let [a, b] = [a, b].map(|[x, y]| Point3::new(x, y, 5.0));
            let mark = edge(topo, a, b, EdgeCurve::Line);
            imprint_faces(topo, solid, &[ImprintTool::Edge(mark)]).unwrap()
        };
        let halved = across(&mut topo, block, [5.0, 0.0], [5.0, 10.0]);
        let strip = across(&mut topo, block, [0.0, 4.0], [10.0, 4.0]);
        let result = across(&mut topo, strip, [5.0, 4.0], [5.0, 10.0]);
        let faces = |topo: &Topology, solid| super::solid_faces(topo, solid).unwrap().len();
        assert_eq!((faces(&topo, halved), faces(&topo, result)), (7, 8));
        super::merge_planes_the_fillet_left_apart(&mut topo, halved, result).unwrap();
        assert_eq!(faces(&topo, result), 7);
        super::merge_planes_the_fillet_left_apart(&mut topo, block, result).unwrap();
        assert_eq!(faces(&topo, result), 6);
        // The strip's own edge crosses the seam at the middle of both.
        super::merge_planes_the_fillet_left_apart(&mut topo, halved, strip).unwrap();
        assert_eq!(faces(&topo, strip), 6);
        // A seam along an arc is no seam along the arc's chord.
        let (from, to) = (Point3::new(5.0, 10.0, 5.0), Point3::new(5.0, 0.0, 5.0));
        let center = Point3::new(10.0, 5.0, 5.0);
        let up = Vec3::new(0.0, 0.0, 1.0);
        let out = from - center;
        let circle = Circle3D::new_with_ref(center, up, out.length(), out).unwrap();
        let arc = edge(&mut topo, from, to, EdgeCurve::Circle(circle));
        let arced = imprint_faces(&mut topo, block, &[ImprintTool::Edge(arc)]).unwrap();
        assert_eq!(faces(&topo, arced), 7);
        super::merge_planes_the_fillet_left_apart(&mut topo, arced, halved).unwrap();
        assert_eq!(faces(&topo, halved), 6);
    }

    fn assert_nearest(topo: &Topology, edge: EdgeId, point: [f64; 2], want: [f64; 2]) {
        let (nearest, exact) =
            nearest_on_edge(topo, edge, Point3::new(point[0], point[1], 0.0)).unwrap();
        assert!(exact);
        let want = Point3::new(want[0], want[1], 0.0);
        assert!(
            (nearest - want).length() < 1e-12,
            "{point:?}: {nearest:?}, want {want:?}"
        );
    }

    /// A line's nearest point is clamped to its ends, and an arc's, past
    /// its span, is the nearer of its ends.
    #[test]
    fn the_nearest_point_of_an_edge_lies_on_the_edge() {
        let mut topo = Topology::new();
        let o = Point3::new(0.0, 0.0, 0.0);
        let line = edge(&mut topo, o, Point3::new(10.0, 0.0, 0.0), EdgeCurve::Line);
        assert_nearest(&topo, line, [4.0, 3.0], [4.0, 0.0]);
        assert_nearest(&topo, line, [12.0, 3.0], [10.0, 0.0]);

        let z = Vec3::new(0.0, 0.0, 1.0);
        let circle = Circle3D::new_with_ref(o, z, 5.0, Vec3::new(1.0, 0.0, 0.0)).unwrap();
        let rim = Point3::new(5.0, 0.0, 0.0);
        let closed = edge(&mut topo, rim, rim, EdgeCurve::Circle(circle.clone()));
        assert_nearest(&topo, closed, [0.0, -2.0], [0.0, -5.0]);

        let top = Point3::new(0.0, 5.0, 0.0);
        let arc = edge(&mut topo, rim, top, EdgeCurve::Circle(circle));
        let diagonal = 5.0 * std::f64::consts::FRAC_1_SQRT_2;
        assert_nearest(&topo, arc, [1.0, 1.0], [diagonal, diagonal]);
        assert_nearest(&topo, arc, [0.0, -2.0], [5.0, 0.0]);
        assert_nearest(&topo, arc, [-2.0, 0.5], [0.0, 5.0]);
    }

    fn p(x: f64, y: f64, z: f64) -> Point3 {
        Point3::new(x, y, z)
    }

    /// A law read for a second attempt keeps its kind, which the grouping of
    /// constant runs reads, and gives the radii of the law it reads.
    #[test]
    fn a_law_read_again_keeps_its_kind_and_radii() {
        use brepkit_blend::radius_law::RadiusLaw;
        let laws = [
            RadiusLaw::Constant(0.5),
            RadiusLaw::Linear {
                start: 0.2,
                end: 0.8,
            },
            RadiusLaw::SCurve {
                start: 0.8,
                end: 0.3,
            },
            RadiusLaw::Custom(Box::new(|t| 0.3 + t * t)),
        ];
        for law in laws {
            let shared = std::sync::Arc::new(law);
            let read = super::law_reading(&shared);
            assert_eq!(
                std::mem::discriminant(&read),
                std::mem::discriminant(&*shared)
            );
            for k in 0..=8 {
                let t = f64::from(k) / 8.0;
                assert!((read.evaluate(t) - shared.evaluate(t)).abs() < 1e-15);
            }
        }
    }

    /// A cutter of radius 0.5 standing on (0, 10) from z = -0.05 to 10.05.
    fn upright_cutter() -> Cutter {
        Cutter::of([p(0.0, 10.0, 0.0), p(0.0, 10.0, 10.0)], 0.5).unwrap()
    }

    /// A polyline spline along y = 0 at z = 5 from x = -32 to 32, with a
    /// spike out to `tip` over the parameters 0.501 to 0.503.
    fn spiked(tip: Point3) -> (EdgeCurve, Point3, Point3) {
        let (a, b) = (p(-32.0, 0.0, 5.0), p(32.0, 0.0, 5.0));
        let points = vec![a, p(-0.1, 0.0, 5.0), tip, p(0.1, 0.0, 5.0), b];
        let knots = vec![0.0, 0.0, 0.501, 0.502, 0.503, 1.0, 1.0];
        let curve = NurbsCurve::new(1, knots, points, vec![1.0; 5]).unwrap();
        (EdgeCurve::NurbsCurve(curve), a, b)
    }

    /// The spike reaches the cutter's axis between two of 65 even samples,
    /// each farther from the axis than the radius and the longest chord
    /// between samples together. The spline's control points bound it, so
    /// it is found; a spike that stops short of the cutter is not.
    #[test]
    fn a_spline_seam_through_the_cutter_between_samples_meets_it() {
        let cutter = upright_cutter();
        let (seam, a, b) = spiked(p(0.0, 10.0, 5.0));
        let (t0, t1) = seam.domain_with_endpoints(a, b);
        let samples: Vec<Point3> = (0..=64)
            .map(|k| seam.evaluate_with_endpoints(t0 + (t1 - t0) * f64::from(k) / 64.0, a, b))
            .collect();
        let chord = samples
            .windows(2)
            .map(|pair| (pair[1] - pair[0]).length())
            .fold(0.0, f64::max);
        let off_axis = |q: Point3| q.x().hypot(q.y() - 10.0);
        assert!(samples.iter().all(|&q| off_axis(q) > 0.5 + chord));
        assert!(cutter.may_meet(&seam, a, b));

        let (seam, a, b) = spiked(p(0.0, 5.0, 5.0));
        assert!(!cutter.may_meet(&seam, a, b));
    }

    /// A segment meets the cutter exactly where some point of it lies within
    /// the radius of the axis inside the cutter's length.
    #[test]
    fn a_line_seam_meets_the_cutter_exactly() {
        let cutter = upright_cutter();
        let line = EdgeCurve::Line;
        assert!(cutter.may_meet(&line, p(-5.0, 10.0, 5.0), p(5.0, 10.0, 5.0)));
        assert!(!cutter.may_meet(&line, p(-5.0, 10.6, 2.0), p(5.0, 10.6, 8.0)));
        assert!(cutter.may_meet(&line, p(-5.0, 10.4, 2.0), p(5.0, 10.4, 8.0)));
        assert!(!cutter.may_meet(&line, p(-5.0, 10.0, 11.0), p(5.0, 10.0, 12.0)));
        assert!(cutter.may_meet(&line, p(0.0, 10.0, 12.0), p(0.0, 10.3, -3.0)));
    }

    /// A rod's top rim rounded by 2: the band's seam is the quarter circle
    /// about (3, 0, 4) from (5, 0, 4) to (3, 0, 6). A cutter on (4.2, 0)
    /// crosses it, one a radian round the rod does not, and one on (1.8, 0)
    /// meets the whole circle but not the quarter.
    #[test]
    fn a_circle_seam_meets_the_cutter_within_its_span() {
        let rim = Circle3D::new(p(3.0, 0.0, 4.0), Vec3::new(0.0, 1.0, 0.0), 2.0).unwrap();
        let (a, b) = (p(5.0, 0.0, 4.0), p(3.0, 0.0, 6.0));
        let quarter =
            if (rim.evaluate(rim.project(a) + std::f64::consts::FRAC_PI_2) - b).length() < 1e-9 {
                (EdgeCurve::Circle(rim), a, b)
            } else {
                (EdgeCurve::Circle(rim), b, a)
            };
        let cutter = |x: f64, y: f64| Cutter::of([p(x, y, 0.0), p(x, y, 6.0)], 0.3).unwrap();
        let (seam, a, b) = quarter;
        assert!(cutter(4.2, 0.0).may_meet(&seam, a, b));
        assert!(!cutter(4.2 * 1.0_f64.cos(), 4.2 * 1.0_f64.sin()).may_meet(&seam, a, b));
        assert!(!cutter(1.8, 0.0).may_meet(&seam, a, b));
    }

    /// A closed ellipse in the plane x = 0 about a point on the cutter's axis
    /// crosses the axis, and one in z = 5 whose centre is 4 off the axis, its
    /// semi-major axis 3, stays clear.
    #[test]
    fn an_ellipse_seam_meets_the_cutter_by_its_box() {
        let cutter = upright_cutter();
        let across = Ellipse3D::new(p(0.0, 10.0, 5.0), Vec3::new(1.0, 0.0, 0.0), 3.0, 1.0).unwrap();
        let at = across.evaluate(0.0);
        assert!(cutter.may_meet(&EdgeCurve::Ellipse(across), at, at));
        let beside = Ellipse3D::new(p(0.0, 14.0, 5.0), Vec3::new(0.0, 0.0, 1.0), 3.0, 1.0).unwrap();
        let at = beside.evaluate(0.0);
        assert!(!cutter.may_meet(&EdgeCurve::Ellipse(beside), at, at));
    }

    /// A cylinder of radius 3 and height 4 with its wall in its B-spline
    /// form, and its bottom rim chamfered 0.4 and 0.25 by the builder.
    fn chamfered_b_spline_rim(topo: &mut Topology) -> (super::SolidId, super::BlendResult) {
        let solid = crate::primitives::make_cylinder(topo, 3.0, 4.0).unwrap();
        let rim = brepkit_topology::explorer::solid_edges(topo, solid)
            .unwrap()
            .into_iter()
            .find(|&e| {
                matches!(topo.edge(e).unwrap().curve(),
                    EdgeCurve::Circle(c) if c.center().z().abs() < 1e-9)
            })
            .unwrap();
        for face in super::solid_faces(topo, solid).unwrap() {
            if topo.face(face).unwrap().surface().is_planar() {
                continue;
            }
            let wall = brepkit_heal::custom::convert_to_bspline::face_bspline_surface(topo, face)
                .unwrap()
                .unwrap();
            topo.face_mut(face)
                .unwrap()
                .set_surface(brepkit_topology::face::FaceSurface::Nurbs(wall));
        }
        let mut builder = super::ChamferBuilder::new(topo, solid);
        builder.add_edges_asymmetric(&[rim], 0.4, 0.25);
        let built = builder.build().unwrap();
        assert!(built.failed.is_empty(), "{:?}", built.failed);
        (solid, built)
    }

    /// A chamfer's contact whose pcurve on the B-spline wall runs from u = 1
    /// to 2 on the knot domain 0 to 1, a whole turn off: read through the
    /// wall, it strays far from its edge. The solid checks report the
    /// result, and the chamfer's gate refuses it. The result as built passes
    /// both.
    #[test]
    fn a_chamfer_whose_pcurve_leaves_its_edge_is_refused() {
        use brepkit_math::curves2d::{Curve2D, Line2D, NurbsCurve2D};
        use brepkit_math::vec::Vec2;
        use brepkit_topology::face::FaceSurface;
        use brepkit_topology::pcurve::PCurve;

        let mut topo = Topology::new();
        let (solid, built) = chamfered_b_spline_rim(&mut topo);
        super::valid_chamfer(&mut topo, solid, built).unwrap();

        let (solid, built) = chamfered_b_spline_rim(&mut topo);
        let old: std::collections::HashSet<EdgeId> =
            brepkit_topology::explorer::solid_edges(&topo, solid)
                .unwrap()
                .into_iter()
                .collect();
        let mut moved = None;
        'faces: for face in super::solid_faces(&topo, built.solid).unwrap() {
            let f = topo.face(face).unwrap();
            let FaceSurface::Nurbs(wall) = f.surface() else {
                continue;
            };
            if !wall.is_periodic_u() || wall.degree_v() != 1 {
                continue;
            }
            let (u0, u1) = wall.domain_u();
            let turn = Vec2::new(u1 - u0, 0.0);
            for oe in topo.wire(f.outer_wire()).unwrap().edges() {
                let Some(pcurve) = topo.pcurves().get(oe.edge(), face) else {
                    continue;
                };
                if old.contains(&oe.edge()) {
                    continue;
                }
                let curve = match pcurve.curve() {
                    Curve2D::Line(line) => {
                        Curve2D::Line(Line2D::new(line.origin() + turn, line.direction()).unwrap())
                    }
                    Curve2D::Nurbs(nurbs) => Curve2D::Nurbs(
                        NurbsCurve2D::new(
                            nurbs.degree(),
                            nurbs.knots().to_vec(),
                            nurbs.control_points().iter().map(|&q| q + turn).collect(),
                            nurbs.weights().to_vec(),
                        )
                        .unwrap(),
                    ),
                    Curve2D::Circle(_) | Curve2D::Ellipse(_) => continue,
                };
                moved = Some((
                    oe.edge(),
                    face,
                    PCurve::new(curve, pcurve.t_start(), pcurve.t_end()),
                ));
                break 'faces;
            }
        }
        let (edge, face, pcurve) = moved.expect("a contact's pcurve on the wall");
        topo.pcurves_mut().set(edge, face, pcurve);
        let report = crate::validate::validate_solid(&topo, built.solid).unwrap();
        assert!(
            report
                .issues
                .iter()
                .any(|issue| issue.description.contains("pcurve")),
            "{report:?}"
        );
        let error = super::valid_chamfer(&mut topo, solid, built)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(error.contains("pcurve"), "the gate gave {error:?}");
    }
}
