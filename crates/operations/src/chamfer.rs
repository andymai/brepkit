//! Edge chamfering (cutting edges at an angle).
//!
//! Chamfer replaces each target edge with a flat bevel face. The algorithm
//! works by rebuilding face polygons with offset vertices and inserting new
//! quadrilateral chamfer faces, then assembling the result using the same
//! spatial-hash dedup pattern as [`crate::boolean`].

use std::collections::{BTreeMap, HashMap, HashSet};

use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::VertexId;

use crate::boolean::{FaceSpec, assemble_solid_mixed};
use crate::dot_normal_point;

/// Chamfer one or more edges of a solid.
///
/// Each target edge is replaced by a flat bevel face. The `distance`
/// parameter controls how far from each vertex the bevel is placed
/// along the adjacent edges.
///
/// # Errors
///
/// Returns an error if:
/// - `distance` is zero or negative
/// - any edge is not shared by exactly two faces in the solid
/// - on a body with a curved edge (other than closed circular rims or
///   chains of lines and arcs, see
///   [`crate::chamfer_chain::chamfer_tangent_chains`]), or for an edge of a
///   face's hole, the blend engine's chamfer fails on an edge
/// - a chamfered edge reaches a face's hole
/// - the result cannot be assembled into a valid solid
pub fn chamfer(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    distance: f64,
) -> Result<SolidId, crate::OperationsError> {
    if distance <= 0.0 {
        return Err(crate::OperationsError::InvalidInput {
            reason: format!("chamfer distance must be positive, got {distance}"),
        });
    }
    if edges.is_empty() {
        return Err(crate::OperationsError::InvalidInput {
            reason: "no edges specified for chamfer".into(),
        });
    }
    if let Some(result) =
        chamfer_circular_rims(topo, solid, edges, &|_, _, _| (distance, distance))?
    {
        return Ok(result);
    }
    if let Some(result) =
        crate::chamfer_chain::chamfer_tangent_chains(topo, solid, edges, distance)?
    {
        return Ok(result);
    }
    // The flat-bevel rebuild writes every face from its corners, so a body
    // with a curved edge anywhere (a hole, a rounded side) goes to the blend
    // engine's chamfer, which keeps the faces it does not touch as they are.
    // The rebuild sets back an outer wire only, so an edge of a face's hole
    // (a pocket's rim) goes there too.
    let faces = brepkit_topology::explorer::solid_faces(topo, solid)?;
    if has_curved_edge(topo, &faces)? || on_a_hole(topo, &faces, edges)? {
        let blended = crate::blend_ops::chamfer_v2_walking(topo, solid, edges, distance, distance)
            .and_then(crate::blend_ops::all_blended);
        return match blended {
            Ok(result) => Ok(result),
            // The convex arcs of a cylinder's rim, ending on the walls of
            // a block standing on its top, are cut as their bevel rings;
            // separate straight edges between planes, each ending on a plane
            // square to it, as their bevels' prisms.
            Err(error) => {
                let picks: Vec<_> = edges.iter().map(|&e| (e, None)).collect();
                if let Some(result) =
                    crate::chamfer_arcs::chamfer_rim_arcs(topo, solid, &picks, distance, distance)?
                {
                    return Ok(result);
                }
                crate::chamfer_prism::chamfer_by_prisms(topo, solid, &picks, distance, distance)?
                    .ok_or(error)
            }
        };
    }
    chamfer_planar(topo, solid, edges, ChamferDistances::Symmetric(distance))
}

/// Chamfer `edges` exactly, `d1` into each edge's reference face and `d2`
/// into its other face, when they are closed circular rims or chains of
/// lines and arcs (see [`crate::chamfer_chain::chamfer_tangent_chains`]).
/// `None` for any other pick. Each reference face must border its edge.
pub(crate) fn chamfer_exactly_on(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[(EdgeId, FaceId)],
    d1: f64,
    d2: f64,
) -> Result<Option<SolidId>, crate::OperationsError> {
    if let Some(result) = rims_on(topo, solid, edges, d1, d2)? {
        return Ok(Some(result));
    }
    crate::chamfer_chain::chamfer_tangent_chains_on(topo, solid, edges, d1, d2)
}

/// [`chamfer_circular_rims`] with `d1` into each rim's reference face and
/// `d2` into its other face, on any shell of the solid.
fn rims_on(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[(EdgeId, FaceId)],
    d1: f64,
    d2: f64,
) -> Result<Option<SolidId>, crate::OperationsError> {
    let ids: Vec<EdgeId> = edges.iter().map(|&(e, _)| e).collect();
    let on_wall = |edge: EdgeId, wall: FaceId| edges.iter().any(|&(e, f)| e == edge && f == wall);
    let split = |edge: EdgeId, _cap: FaceId, wall: FaceId| {
        if on_wall(edge, wall) {
            (d2, d1)
        } else {
            (d1, d2)
        }
    };
    chamfer_circular_rims(topo, solid, &ids, &split)
}

/// Asymmetric chamfer: `d1` on the first adjacent face, `d2` on the second.
///
/// Each target edge is replaced by a flat bevel face. Unlike [`chamfer()`],
/// the two adjacent faces can have different setback distances, producing
/// a non-symmetric bevel.
///
/// # Errors
///
/// Returns an error if:
/// - either distance is zero or negative
/// - any edge is not shared by exactly two faces in the solid
/// - a face has a curved edge, or a chamfered edge reaches a face's hole
/// - the result cannot be assembled into a valid solid
pub fn chamfer_asymmetric(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    d1: f64,
    d2: f64,
) -> Result<SolidId, crate::OperationsError> {
    if d1 <= 0.0 || d2 <= 0.0 {
        return Err(crate::OperationsError::InvalidInput {
            reason: format!("chamfer distances must be positive, got d1={d1}, d2={d2}"),
        });
    }
    if edges.is_empty() {
        return Err(crate::OperationsError::InvalidInput {
            reason: "no edges specified for chamfer".into(),
        });
    }
    chamfer_planar(topo, solid, edges, ChamferDistances::Asymmetric { d1, d2 })
}

/// Two-distance chamfer, `d1` on each edge's reference face and `d2` on its
/// other face.
///
/// A distance-and-angle chamfer is `d2 = d1 * tan(angle)`. Closed circular
/// rims between a cap and a coaxial wall (a hole's mouth, a rod's end) and
/// chains of lines and arcs are cut exactly; other edges go to the blend
/// engine's chamfer, which keeps the faces it does not touch, holes and
/// curves included. One call takes rims or other edges, not both.
///
/// # Errors
///
/// Returns an error if either distance is zero or negative, no edges are
/// given, a reference face does not border its edge, an edge has two
/// different reference faces, the edges mix rims with other edges, a
/// distance consumes a face, or the blend engine fails on an edge.
pub fn chamfer_two_on(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[(EdgeId, FaceId)],
    d1: f64,
    d2: f64,
) -> Result<SolidId, crate::OperationsError> {
    if d1 <= 0.0 || d2 <= 0.0 {
        return Err(crate::OperationsError::InvalidInput {
            reason: format!("chamfer distances must be positive, got d1={d1}, d2={d2}"),
        });
    }
    if edges.is_empty() {
        return Err(crate::OperationsError::InvalidInput {
            reason: "no edges specified for chamfer".into(),
        });
    }
    let faces = brepkit_topology::explorer::solid_faces(topo, solid)?;
    let adjacency = brepkit_topology::adjacency::AdjacencyIndex::build_from_faces(topo, &faces)?;
    let mut reference: HashMap<EdgeId, FaceId> = HashMap::with_capacity(edges.len());
    for &(edge, face) in edges {
        if !adjacency.faces_for_edge(edge).contains(&face) {
            return Err(crate::OperationsError::InvalidInput {
                reason: format!("chamfer reference face {face:?} does not border edge {edge:?}"),
            });
        }
        if reference
            .insert(edge, face)
            .is_some_and(|other| other != face)
        {
            return Err(crate::OperationsError::InvalidInput {
                reason: format!("chamfer edge {edge:?} has two reference faces"),
            });
        }
    }
    let joined = join_picked_pieces(topo, solid, edges)?;
    let (solid, edges) = match &joined {
        Some((copy, picks)) => (*copy, picks.as_slice()),
        None => (solid, edges),
    };
    let ids: Vec<EdgeId> = edges.iter().map(|&(e, _)| e).collect();
    // The rim chamfer takes a selection only when every edge is a rim, and
    // the blend engine cannot close a rim, so a mixed selection has no path.
    let mut rims = 0;
    for &edge in &ids {
        if find_rim(topo, solid, edge)?.is_some() {
            rims += 1;
        }
    }
    if rims > 0 && rims < ids.len() {
        return Err(crate::OperationsError::InvalidInput {
            reason: "closed circular rims cannot be chamfered together with other edges".into(),
        });
    }
    // A cavity's rim as well: the v2 chamfers read the outer shell alone.
    if let Some(result) = rims_on(topo, solid, edges, d1, d2)? {
        return Ok(result);
    }
    let blended = crate::blend_ops::chamfer_v2_on(topo, solid, edges, d1, d2)
        .and_then(crate::blend_ops::all_blended);
    // The blend engine's chamfer cannot close two chamfers meeting at a
    // corner (a box's top edges all chamfered). A body of planes alone is
    // rebuilt with flat bevels instead, as the equal chamfer rebuilds it,
    // each edge taking `d1` on its reference face.
    match blended {
        Ok(result) => Ok(result),
        Err(error) => {
            // Separate straight edges between planes, each ending on a
            // plane square to it, are cut as their bevels' prisms.
            let picks: Vec<_> = edges.iter().map(|&(e, f)| (e, Some(f))).collect();
            let faces = brepkit_topology::explorer::solid_faces(topo, solid)?;
            if has_curved_edge(topo, &faces)? {
                return crate::chamfer_prism::chamfer_by_prisms(topo, solid, &picks, d1, d2)?
                    .ok_or(error);
            }
            let reference = edges.iter().map(|&(e, f)| (e.index(), f)).collect();
            if let Ok(result) = chamfer_planar(
                topo,
                solid,
                &ids,
                ChamferDistances::Referenced { d1, d2, reference },
            ) {
                return Ok(result);
            }
            // A hole's whole rim, its bevels meeting at its inside corners,
            // is cut as the frustum they bound.
            if let Some(result) =
                crate::chamfer_prism::chamfer_hole_rim(topo, solid, &picks, d1, d2)?
            {
                return Ok(result);
            }
            crate::chamfer_prism::chamfer_by_prisms(topo, solid, &picks, d1, d2)?.ok_or(error)
        }
    }
}

/// The copy whose pieced edges were joined, and each pick on it.
type JoinedPicks = (SolidId, Vec<(EdgeId, FaceId)>);

/// A straight edge left in pieces (as a fuse can leave it) picked piece by
/// piece would take a chamfer per piece, the chamfers meeting end to end
/// with no face to close them against. When two picked edges are collinear
/// pieces sharing a vertex and the same two faces, the split edges of a copy
/// of the solid are joined, and each pick moves to the copy's edge holding
/// it, with its reference face. The caller's solid keeps its edges, so the
/// edge ids it holds stay on it. `None` when no picks are pieces.
#[allow(clippy::too_many_lines)]
fn join_picked_pieces(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[(EdgeId, FaceId)],
) -> Result<Option<JoinedPicks>, crate::OperationsError> {
    use brepkit_topology::edge::EdgeCurve;
    let segment =
        |topo: &Topology, e: EdgeId| -> Result<Option<(Point3, Point3)>, crate::OperationsError> {
            let edge = topo.edge(e)?;
            if !matches!(edge.curve(), EdgeCurve::Line) {
                return Ok(None);
            }
            Ok(Some((
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            )))
        };
    let adjacency = topo.build_adjacency(solid)?;
    let faces_of = |e: EdgeId| {
        let mut f: Vec<usize> = adjacency
            .faces_for_edge(e)
            .iter()
            .map(|f| f.index())
            .collect();
        f.sort_unstable();
        f
    };
    let mut pieces = false;
    'pairs: for (i, &(a, _)) in edges.iter().enumerate() {
        let Some((a0, a1)) = segment(topo, a)? else {
            continue;
        };
        for &(b, _) in &edges[i + 1..] {
            let Some((b0, b1)) = segment(topo, b)? else {
                continue;
            };
            let (ea, eb) = (topo.edge(a)?, topo.edge(b)?);
            let shared = [ea.start(), ea.end()]
                .iter()
                .any(|v| *v == eb.start() || *v == eb.end());
            let (da, db) = ((a1 - a0).at_unit_size(), (b1 - b0).at_unit_size());
            let collinear = da.cross(db).length() <= 1e-9 * da.length() * db.length();
            if shared && collinear && faces_of(a) == faces_of(b) {
                pieces = true;
                break 'pairs;
            }
        }
    }
    if !pieces {
        return Ok(None);
    }
    let lost = || crate::OperationsError::InvalidInput {
        reason: "a picked chamfer edge was lost joining its pieces".into(),
    };
    let midpoint = |topo: &Topology, e: EdgeId| -> Result<Point3, crate::OperationsError> {
        let edge = topo.edge(e)?;
        let (p, q) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(p, q);
        Ok(edge
            .curve()
            .evaluate_with_endpoints(f64::midpoint(t0, t1), p, q))
    };
    let face_edges = |topo: &Topology, f: FaceId| -> Result<Vec<EdgeId>, crate::OperationsError> {
        let face = topo.face(f)?;
        let mut out = Vec::new();
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            out.extend(
                topo.wire(wid)?
                    .edges()
                    .iter()
                    .map(brepkit_topology::OrientedEdge::edge),
            );
        }
        Ok(out)
    };
    let originals = brepkit_topology::explorer::solid_faces(topo, solid)?;
    let copy = crate::copy::copy_solid(topo, solid)?;
    let copies = brepkit_topology::explorer::solid_faces(topo, copy)?;
    if copies.len() != originals.len() {
        return Err(lost());
    }
    let face_in_copy: HashMap<FaceId, FaceId> = originals.into_iter().zip(copies).collect();
    // Each pick moves to the copy's edge on its reference face's copy that
    // has its curve kind and passes through its midpoint: two arcs closing
    // a round hole share both ends, but not their middles.
    let mut picks: Vec<(EdgeId, Point3, FaceId)> = Vec::with_capacity(edges.len());
    for &(e, f) in edges {
        let face = *face_in_copy.get(&f).ok_or_else(lost)?;
        let mid = midpoint(topo, e)?;
        let kind = std::mem::discriminant(topo.edge(e)?.curve());
        let scale = mid.x().abs().max(mid.y().abs()).max(mid.z().abs()).max(1.0);
        let mut hit = None;
        for c in face_edges(topo, face)? {
            if std::mem::discriminant(topo.edge(c)?.curve()) == kind
                && (midpoint(topo, c)? - mid).length() <= 1e-9 * scale
            {
                hit = Some(c);
                break;
            }
        }
        picks.push((hit.ok_or_else(lost)?, mid, face));
    }
    let opts = brepkit_heal::upgrade::unify_same_domain::UnifyOptions {
        unify_faces: false,
        ..Default::default()
    };
    let (copy, _) = brepkit_heal::upgrade::unify_same_domain::unify_same_domain(topo, copy, &opts)
        .map_err(|e| crate::OperationsError::InvalidInput {
            reason: format!("joining a picked edge's pieces: {e}"),
        })?;
    let mut out: Vec<(EdgeId, FaceId)> = Vec::new();
    for (edge, mid, face) in picks {
        let on_face = face_edges(topo, face)?;
        // Only straight edges are joined; an edge the joining left alone
        // is still on its face.
        let hit = if on_face.contains(&edge) {
            Some(edge)
        } else {
            let mut hit = None;
            for c in on_face {
                let Some((p, q)) = segment(topo, c)? else {
                    continue;
                };
                let d = q - p;
                let t = (mid - p).dot(d) / d.dot(d).max(1e-300);
                if (0.0..=1.0).contains(&t)
                    && (p + d * t - mid).length() <= 1e-7 * d.length().max(1.0)
                {
                    hit = Some(c);
                    break;
                }
            }
            hit
        };
        let e = hit.ok_or_else(lost)?;
        match out.iter().find(|&&(o, _)| o == e) {
            Some(&(_, other)) if other != face => {
                return Err(crate::OperationsError::InvalidInput {
                    reason: format!(
                        "the pieces of chamfer edge {e:?} have two different reference faces"
                    ),
                });
            }
            Some(_) => {}
            None => out.push((e, face)),
        }
    }
    Ok(Some((copy, out)))
}

/// [`chamfer_core`] of `edges`, or where it fails, of the same edges on a
/// copy of `solid` with the flat seams at them merged away (see
/// [`crate::blend_ops::without_flat_seams`]). The rebuild sets back the
/// corners of each face on its own, so two bevels that meet where a seam
/// cuts their face (an L's inside corner, its top in pieces after a fuse)
/// leave a gap between the pieces. The first error is the one returned.
fn chamfer_planar(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    distances: ChamferDistances,
) -> Result<SolidId, crate::OperationsError> {
    let error = match chamfer_core(topo, solid, edges, distances.clone()) {
        Ok(result) => return Ok(result),
        Err(error) => error,
    };
    let Some(merged) = crate::blend_ops::without_flat_seams(topo, solid, edges)? else {
        return Err(error);
    };
    let Some(distances) = distances_on_copy(topo, solid, &merged, distances)? else {
        return Err(error);
    };
    chamfer_core(topo, merged.copy, &merged.targets, distances).map_err(|_| error)
}

/// `distances` for the picks moved to the copy of `solid` in `merged`. A
/// face each pick's distance is read from (its reference face, or its first
/// face) becomes the copy's face on that pick of the same outward normal.
/// `None` when a pick has no such face.
fn distances_on_copy(
    topo: &Topology,
    solid: SolidId,
    merged: &crate::blend_ops::WithoutFlatSeams,
    distances: ChamferDistances,
) -> Result<Option<ChamferDistances>, crate::OperationsError> {
    let (d1, d2, read_from) = match distances {
        ChamferDistances::Symmetric(d) => return Ok(Some(ChamferDistances::Symmetric(d))),
        ChamferDistances::Asymmetric { d1, d2 } => {
            let first: HashMap<usize, FaceId> =
                brepkit_topology::explorer::edge_to_face_map(topo, solid)?
                    .into_iter()
                    .filter_map(|(edge, faces)| faces.first().map(|&face| (edge, face)))
                    .collect();
            (d1, d2, first)
        }
        ChamferDistances::Referenced { d1, d2, reference } => (d1, d2, reference),
    };
    let uses = brepkit_topology::explorer::edge_to_face_map(topo, merged.copy)?;
    let mut reference = HashMap::with_capacity(merged.picks.len());
    for (&pick, &target) in merged.picks.iter().zip(&merged.targets) {
        let Some(&face) = read_from.get(&pick.index()) else {
            return Ok(None);
        };
        let Some(normal) = topo.face(face)?.effective_plane_normal() else {
            return Ok(None);
        };
        let mut on_copy = None;
        for &f in uses
            .get(&target.index())
            .map_or(&[][..], |faces| faces.as_slice())
        {
            if topo
                .face(f)?
                .effective_plane_normal()
                .is_some_and(|n| n.dot(normal) > 1.0 - 1e-9)
            {
                on_copy = Some(f);
            }
        }
        let Some(f) = on_copy else {
            return Ok(None);
        };
        reference.insert(target.index(), f);
    }
    Ok(Some(ChamferDistances::Referenced { d1, d2, reference }))
}

/// How chamfer distances are assigned to edges.
#[derive(Clone)]
enum ChamferDistances {
    /// Same distance on both adjacent faces.
    Symmetric(f64),
    /// `d1` on face\[0\], `d2` on face\[1\] (per `edge_to_faces` order).
    Asymmetric { d1: f64, d2: f64 },
    /// `d1` on each edge's reference face (by edge index), `d2` on its other.
    Referenced {
        d1: f64,
        d2: f64,
        reference: HashMap<usize, FaceId>,
    },
}

impl ChamferDistances {
    /// Resolve the chamfer distance for a specific edge on a specific face.
    fn distance_for(
        &self,
        edge_index: usize,
        face_id: FaceId,
        edge_to_faces: &HashMap<usize, Vec<FaceId>>,
    ) -> f64 {
        match self {
            Self::Symmetric(d) => *d,
            Self::Asymmetric { d1, d2 } => {
                if let Some(faces) = edge_to_faces.get(&edge_index)
                    && faces.len() == 2
                {
                    if faces[0] == face_id {
                        return *d1;
                    }
                    if faces[1] == face_id {
                        return *d2;
                    }
                }
                // Fallback (shouldn't happen for filtered manifold edges).
                *d1
            }
            Self::Referenced { d1, d2, reference } => {
                if reference.get(&edge_index) == Some(&face_id) {
                    *d1
                } else {
                    *d2
                }
            }
        }
    }

    /// Maximum distance across all faces (used for side-face corner offsets).
    fn max_distance(&self) -> f64 {
        match self {
            Self::Symmetric(d) => *d,
            Self::Asymmetric { d1, d2 } | Self::Referenced { d1, d2, .. } => d1.max(*d2),
        }
    }
}

/// Whether any of `edges` lies on a hole of one of the faces.
fn on_a_hole(
    topo: &Topology,
    faces: &[FaceId],
    edges: &[EdgeId],
) -> Result<bool, crate::OperationsError> {
    for &face_id in faces {
        for &wire in topo.face(face_id)?.inner_wires() {
            if topo
                .wire(wire)?
                .edges()
                .iter()
                .any(|oe| edges.contains(&oe.edge()))
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Whether any of the faces is bounded by an edge other than a line.
fn has_curved_edge(topo: &Topology, faces: &[FaceId]) -> Result<bool, crate::OperationsError> {
    for &face_id in faces {
        let face = topo.face(face_id)?;
        for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wire)?.edges() {
                if !matches!(
                    topo.edge(oe.edge())?.curve(),
                    brepkit_topology::edge::EdgeCurve::Line
                ) {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

#[allow(clippy::too_many_lines)]
fn chamfer_core(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    distances: ChamferDistances,
) -> Result<SolidId, crate::OperationsError> {
    let tol = Tolerance::new();

    let solid_data = topo.solid(solid)?;
    let shell = topo.shell(solid_data.outer_shell())?;
    let shell_face_ids: Vec<FaceId> = shell.faces().to_vec();

    // This rebuild writes each face from its corners, as straight sides. A
    // curved edge would come back as its chord, which reads as a valid solid
    // of the wrong volume.
    if has_curved_edge(topo, &shell_face_ids)? {
        return Err(crate::OperationsError::InvalidInput {
            reason: "the planar chamfer cannot rebuild a curved edge".into(),
        });
    }

    let mut edge_to_faces: HashMap<usize, Vec<FaceId>> = HashMap::new();
    let mut face_polygons: HashMap<usize, FacePolygon> = HashMap::new();

    for &face_id in &shell_face_ids {
        let face = topo.face(face_id)?;

        let wire = topo.wire(face.outer_wire())?;
        let mut vertex_ids = Vec::with_capacity(wire.edges().len());
        let mut positions = Vec::with_capacity(wire.edges().len());
        let mut wire_edge_ids = Vec::with_capacity(wire.edges().len());

        for oe in wire.edges() {
            let edge = topo.edge(oe.edge())?;
            let vid = oe.oriented_start(edge);
            vertex_ids.push(vid);
            positions.push(topo.vertex(vid)?.point());
            wire_edge_ids.push(oe.edge());

            edge_to_faces
                .entry(oe.edge().index())
                .or_default()
                .push(face_id);
        }

        // Include inner wire edges in adjacency map so hole-boundary
        // edges are correctly counted as shared by 2 faces.
        for &inner_wire_id in face.inner_wires() {
            let inner_wire = topo.wire(inner_wire_id)?;
            for oe in inner_wire.edges() {
                edge_to_faces
                    .entry(oe.edge().index())
                    .or_default()
                    .push(face_id);
            }
        }

        // Only build polygon data for planar faces. Non-planar faces
        // will be passed through unchanged if they don't contain target edges.
        let normal = match face.surface() {
            FaceSurface::Plane { normal, .. } => *normal,
            _ => continue,
        };
        // The rebuilt face has no flag to turn it over, so a reversed face
        // (a boolean's hole wall) is read as it faces: its normal flipped and
        // its loop run backward, each edge still following its vertex.
        let normal = if face.is_reversed() {
            vertex_ids.reverse();
            positions.reverse();
            wire_edge_ids.reverse();
            wire_edge_ids.rotate_left(1);
            -normal
        } else {
            normal
        };

        face_polygons.insert(
            face_id.index(),
            FacePolygon {
                vertex_ids,
                positions,
                wire_edge_ids,
                normal,
            },
        );
    }

    // Like fillet, silently skip non-manifold edges (shared by != 2 faces)
    // which commonly occur in boolean operation output.
    let filtered_edges: Vec<EdgeId> = edges
        .iter()
        .copied()
        .filter(|edge_id| {
            edge_to_faces
                .get(&edge_id.index())
                .is_some_and(|faces| faces.len() == 2)
        })
        .collect();

    if filtered_edges.is_empty() {
        return Err(crate::OperationsError::InvalidInput {
            reason: "no manifold edges to chamfer (all edges are boundary or missing)".into(),
        });
    }

    let target_set: HashSet<usize> = filtered_edges.iter().map(|e| e.index()).collect();

    // Each bevel lands on its faces at its distance from the edge: a face
    // reaching no farther than that from the edge has no room for it (a box
    // 20 high chamfered 25 along its top would land below its sides), and
    // the rebuild would come back as a valid solid of the wrong volume.
    for &edge_id in &filtered_edges {
        let edge = topo.edge(edge_id)?;
        let (a, b) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let Ok(along) = (b - a).normalize() else {
            continue;
        };
        for &face_id in edge_to_faces
            .get(&edge_id.index())
            .map_or(&[][..], Vec::as_slice)
        {
            let Some(poly) = face_polygons.get(&face_id.index()) else {
                continue;
            };
            let reach = poly
                .positions
                .iter()
                .map(|&p| {
                    let d = p - a;
                    (d - along * d.dot(along)).length()
                })
                .fold(0.0_f64, f64::max);
            let distance = distances.distance_for(edge_id.index(), face_id, &edge_to_faces);
            if reach < distance + tol.linear {
                return Err(crate::OperationsError::InvalidInput {
                    reason: format!(
                        "chamfer distance {distance} does not fit on face {}: it reaches {reach:.6} from the edge",
                        face_id.index()
                    ),
                });
            }
        }
    }

    // Vertices at endpoints of chamfered edges (used to detect side-face corners).
    let mut vertex_chamfer_endpoints: HashSet<usize> = HashSet::new();
    // For side-face corners, compute max distance from any chamfered edge meeting
    // at each vertex so the offset stays consistent with the largest adjacent bevel.
    let mut vertex_max_distance: HashMap<usize, f64> = HashMap::new();
    // The chamfered edges ending at each vertex.
    let mut vertex_chamfered_edges: HashMap<usize, Vec<usize>> = HashMap::new();
    for &edge_id in &filtered_edges {
        let edge = topo.edge(edge_id)?;
        let max_d = distances.max_distance();
        for vid in [edge.start(), edge.end()] {
            vertex_chamfered_edges
                .entry(vid.index())
                .or_default()
                .push(edge_id.index());
            vertex_chamfer_endpoints.insert(vid.index());
            let entry = vertex_max_distance.entry(vid.index()).or_insert(0.0_f64);
            if max_d > *entry {
                *entry = max_d;
            }
        }
    }

    // A hole the chamfer leaves alone goes through as its corners. One it
    // reaches would need its own set-back, which the rebuild only does for an
    // outer wire: a hole's own edge or vertex being chamfered, or a hole lying
    // within a bevel's set-back of a chamfered edge or corner on its face. An
    // edge sets back by its own distance on this face. A corner is held to the
    // larger distance, since it moves along the faces either side.
    let reach = distances.max_distance() + tol.linear;
    let mut holes: HashMap<usize, Vec<Vec<Point3>>> = HashMap::new();
    for &face_id in &shell_face_ids {
        let face = topo.face(face_id)?;
        let planar = face_polygons.get(&face_id.index());
        for &wire in face.inner_wires() {
            let mut corners = Vec::new();
            for oe in topo.wire(wire)?.edges() {
                let edge = topo.edge(oe.edge())?;
                let vertex = oe.oriented_start(edge);
                if target_set.contains(&oe.edge().index())
                    || vertex_chamfer_endpoints.contains(&vertex.index())
                {
                    return Err(crate::OperationsError::InvalidInput {
                        reason: "the planar chamfer cannot reach a face's hole".into(),
                    });
                }
                corners.push(topo.vertex(vertex)?.point());
            }
            if let Some(poly) = planar {
                let n = poly.positions.len();
                for i in 0..n {
                    let (p, q) = (poly.positions[i], poly.positions[(i + 1) % n]);
                    let edge_index = poly.wire_edge_ids[i].index();
                    let edge_cut = target_set.contains(&edge_index);
                    let edge_reach =
                        distances.distance_for(edge_index, face_id, &edge_to_faces) + tol.linear;
                    let corner_cut = vertex_chamfer_endpoints.contains(&poly.vertex_ids[i].index());
                    for j in 0..corners.len() {
                        let (a, b) = (corners[j], corners[(j + 1) % corners.len()]);
                        let within = |u: Point3, v: Point3, reach: f64| {
                            brepkit_geometry::extrema::segment_segment_distance(u, v, a, b).0
                                <= reach
                        };
                        if (edge_cut && within(p, q, edge_reach))
                            || (corner_cut && within(p, p, reach))
                        {
                            return Err(crate::OperationsError::InvalidInput {
                                reason: "the planar chamfer cannot reach a face's hole".into(),
                            });
                        }
                    }
                }
                // A rebuilt plane reads as it faces, as its outer wire does.
                if face.is_reversed() {
                    corners.reverse();
                }
            }
            holes.entry(face_id.index()).or_default().push(corners);
        }
    }

    let mut chamfer_data: HashMap<usize, ChamferEdgeData> = HashMap::new();
    let mut result_specs: Vec<FaceSpec> = Vec::new();

    // Track corner vertices where all adjacent edges are chamfered.
    // Maps vertex_id → (original_position, Vec<(face_id, intersection_point)>).
    // The corner faces are made in this map's order, so it must not depend
    // on a hash seed.
    let mut corner_data: BTreeMap<usize, (Point3, Vec<(FaceId, Point3)>)> = BTreeMap::new();

    // Count how many faces reference each vertex (to detect full-corner chamfer).
    let mut vertex_face_count: HashMap<usize, usize> = HashMap::new();
    for poly in face_polygons.values() {
        for vid in &poly.vertex_ids {
            *vertex_face_count.entry(vid.index()).or_default() += 1;
        }
    }

    for &face_id in &shell_face_ids {
        // Non-planar faces pass through unchanged.
        let Some(poly) = face_polygons.get(&face_id.index()) else {
            let face = topo.face(face_id)?;
            let verts = crate::boolean::face_polygon(topo, face_id)?;
            result_specs.push(FaceSpec::Surface {
                vertices: verts,
                surface: face.surface().clone(),
                reversed: face.is_reversed(),
                inner_wires: holes.remove(&face_id.index()).unwrap_or_default(),
            });
            continue;
        };
        let n = poly.positions.len();
        let mut new_verts: Vec<Point3> = Vec::with_capacity(n + target_set.len());

        for i in 0..n {
            let prev_i = if i == 0 { n - 1 } else { i - 1 };
            let next_i = (i + 1) % n;

            // Edge before vertex i: wire_edge_ids[prev_i] connects V[prev_i]→V[i]
            // Edge after vertex i:  wire_edge_ids[i]      connects V[i]→V[next_i]
            let before_chamfered = target_set.contains(&poly.wire_edge_ids[prev_i].index());
            let after_chamfered = target_set.contains(&poly.wire_edge_ids[i].index());

            let pos = poly.positions[i];
            let prev_pos = poly.positions[prev_i];
            let next_pos = poly.positions[next_i];

            let at_chamfer_endpoint =
                vertex_chamfer_endpoints.contains(&poly.vertex_ids[i].index());

            match (before_chamfered, after_chamfered, at_chamfer_endpoint) {
                (false, false, false) => {
                    // No chamfer at this vertex — keep as-is.
                    new_verts.push(pos);
                }
                (false, false, true) => {
                    // Side face corner: vertex is at a chamfered edge endpoint
                    // but neither adjacent edge of THIS face is chamfered.
                    // Split into two offset points along the face's own edges.
                    // Use the max distance from any chamfered edge at this vertex
                    // so the side-face split stays consistent with the largest bevel.
                    let side_dist = vertex_max_distance
                        .get(&poly.vertex_ids[i].index())
                        .copied()
                        .unwrap_or_else(|| distances.max_distance());
                    // With one chamfered edge ending here, each of this face's
                    // edges at the vertex runs along one of that edge's faces,
                    // and the bevel meets it at that face's own distance, the
                    // point that face's polygon takes. The largest distance on
                    // both left wedges on an asymmetric chamfer's ends.
                    let along = |side_edge: EdgeId| -> f64 {
                        let Some(&[chamfered]) = vertex_chamfered_edges
                            .get(&poly.vertex_ids[i].index())
                            .map(Vec::as_slice)
                        else {
                            return side_dist;
                        };
                        let across = edge_to_faces
                            .get(&side_edge.index())
                            .and_then(|fs| fs.iter().find(|&&f| f != face_id));
                        match (across, edge_to_faces.get(&chamfered)) {
                            (Some(&f), Some(fs)) if fs.contains(&f) => {
                                distances.distance_for(chamfered, f, &edge_to_faces)
                            }
                            _ => side_dist,
                        }
                    };

                    let dir_prev = (prev_pos - pos).normalize()?;
                    new_verts.push(pos + dir_prev * along(poly.wire_edge_ids[prev_i]));

                    let dir_next = (next_pos - pos).normalize()?;
                    new_verts.push(pos + dir_next * along(poly.wire_edge_ids[i]));
                }
                (true, false, _) => {
                    // Only the edge before is chamfered. Offset toward V[next].
                    let dist = distances.distance_for(
                        poly.wire_edge_ids[prev_i].index(),
                        face_id,
                        &edge_to_faces,
                    );
                    let dir = (next_pos - pos).normalize()?;
                    let c = pos + dir * dist;
                    new_verts.push(c);

                    record_chamfer_point(
                        &mut chamfer_data,
                        poly.wire_edge_ids[prev_i].index(),
                        poly.vertex_ids[i],
                        face_id,
                        c,
                    );
                }
                (false, true, _) => {
                    // Only the edge after is chamfered. Offset toward V[prev].
                    let dist = distances.distance_for(
                        poly.wire_edge_ids[i].index(),
                        face_id,
                        &edge_to_faces,
                    );
                    let dir = (prev_pos - pos).normalize()?;
                    let c = pos + dir * dist;
                    new_verts.push(c);

                    record_chamfer_point(
                        &mut chamfer_data,
                        poly.wire_edge_ids[i].index(),
                        poly.vertex_ids[i],
                        face_id,
                        c,
                    );
                }
                (true, true, _) => {
                    // Both adjacent edges are chamfered. Compute a single
                    // intersection point where the two trim planes meet on
                    // this face, rather than two separate offset points.
                    let dist_after = distances.distance_for(
                        poly.wire_edge_ids[i].index(),
                        face_id,
                        &edge_to_faces,
                    );
                    let dist_before = distances.distance_for(
                        poly.wire_edge_ids[prev_i].index(),
                        face_id,
                        &edge_to_faces,
                    );

                    let dir_next = (next_pos - pos).normalize()?;
                    let dir_from_prev = (pos - prev_pos).normalize()?;

                    // Inward perpendiculars within the face plane.
                    // For CCW winding (matching outward normal), inward = n × d.
                    let p1 = poly.normal.cross(dir_next);
                    let p2 = poly.normal.cross(dir_from_prev);

                    let cos_angle = p1.dot(p2);
                    let denom = 1.0 + cos_angle;

                    let intersection = if denom.abs() < 1e-12 {
                        // Nearly antiparallel — fall back to midpoint.
                        let mid = Point3::new(
                            (prev_pos.x() + next_pos.x()) * 0.5,
                            (prev_pos.y() + next_pos.y()) * 0.5,
                            (prev_pos.z() + next_pos.z()) * 0.5,
                        );
                        let dir = (mid - pos).normalize()?;
                        let avg_dist = (dist_before + dist_after) * 0.5;
                        pos + dir * avg_dist
                    } else {
                        // General asymmetric case: find intersection of two
                        // offset lines in the face plane.
                        //
                        // Trim line from "after" edge: pos + dist_after * p1 + t * dir_next
                        // Trim line from "before" edge: pos + dist_before * p2 + s * (-dir_from_prev)
                        //
                        // Equating and solving in the 2D face-plane basis
                        // (p1, dir_next) vs (p2, dir_from_prev):
                        //
                        // For the symmetric case (dist_after == dist_before == d):
                        //   intersection = pos + d * (p1 + p2) / (1 + cos_angle)
                        //
                        // For asymmetric, we solve the 2×2 system directly.
                        // The offset vectors from `pos` are:
                        //   a = dist_after * p1 (point on after-trim-line)
                        //   b = dist_before * p2 (point on before-trim-line)
                        // The directions along the trim lines are:
                        //   u = dir_next (along after-edge direction)
                        //   v = -dir_from_prev (along before-edge direction, toward prev)
                        //
                        // We need: a + t*u = b + s*v
                        //   => t*u - s*v = b - a
                        //
                        // Using cross products (projected onto face normal) to solve:
                        let a = p1 * dist_after;
                        let b = p2 * dist_before;
                        let diff = b - a;
                        let v = dir_from_prev * (-1.0); // direction along before-trim-line

                        // t = (diff × v) · n / (u × v) · n
                        let u_cross_v = dir_next.cross(v);
                        let det = u_cross_v.dot(poly.normal);

                        if det.abs() < 1e-12 {
                            // Parallel trim lines — use weighted average.
                            pos + (a + b) * 0.5
                        } else {
                            let diff_cross_v = diff.cross(v);
                            let t = diff_cross_v.dot(poly.normal) / det;
                            pos + a + dir_next * t
                        }
                    };

                    new_verts.push(intersection);

                    // Record this point for both adjacent chamfered edges.
                    record_chamfer_point(
                        &mut chamfer_data,
                        poly.wire_edge_ids[i].index(),
                        poly.vertex_ids[i],
                        face_id,
                        intersection,
                    );
                    record_chamfer_point(
                        &mut chamfer_data,
                        poly.wire_edge_ids[prev_i].index(),
                        poly.vertex_ids[i],
                        face_id,
                        intersection,
                    );

                    // Track for corner triangle generation.
                    corner_data
                        .entry(poly.vertex_ids[i].index())
                        .or_insert_with(|| (pos, Vec::new()))
                        .1
                        .push((face_id, intersection));
                }
            }
        }

        // Recompute plane d from the (possibly shifted) polygon.
        // Normal stays the same since vertices only moved within the face plane.
        let new_d = dot_normal_point(poly.normal, new_verts[0]);
        result_specs.push(FaceSpec::Planar {
            vertices: new_verts,
            normal: poly.normal,
            d: new_d,
            inner_wires: holes.remove(&face_id.index()).unwrap_or_default(),
        });
    }

    for &edge_id in &filtered_edges {
        let data = chamfer_data.get(&edge_id.index()).ok_or_else(|| {
            crate::OperationsError::InvalidInput {
                reason: format!(
                    "failed to compute chamfer data for edge {}",
                    edge_id.index()
                ),
            }
        })?;

        let edge = topo.edge(edge_id)?;
        let v_start = edge.start();
        let v_end = edge.end();

        let face_list = &edge_to_faces[&edge_id.index()];
        let f1 = face_list[0];
        let f2 = face_list[1];

        let c1_start = data.get_point(f1, v_start)?;
        let c1_end = data.get_point(f1, v_end)?;
        let c2_start = data.get_point(f2, v_start)?;
        let c2_end = data.get_point(f2, v_end)?;

        // Build the chamfer quad. Check orientation against the average
        // of the two adjacent face normals to ensure outward winding.
        let n1 = face_polygons[&f1.index()].normal;
        let n2 = face_polygons[&f2.index()].normal;
        let avg_normal = n1 + n2;

        let edge_a = c2_start - c1_start;
        let edge_b = c1_end - c1_start;
        let raw_normal = edge_a.cross(edge_b);

        let (quad, normal) = if raw_normal.dot(avg_normal) >= 0.0 {
            (
                vec![c1_start, c2_start, c2_end, c1_end],
                raw_normal.normalize()?,
            )
        } else {
            let flipped = edge_b.cross(edge_a);
            (
                vec![c1_start, c1_end, c2_end, c2_start],
                flipped.normalize()?,
            )
        };

        let d = dot_normal_point(normal, quad[0]);
        result_specs.push(FaceSpec::Planar {
            vertices: quad,
            normal,
            d,
            inner_wires: vec![],
        });
    }

    // At each original vertex where ALL adjacent edges are chamfered,
    // the trim-plane intersections from each face create a polygonal gap
    // (triangle for box vertices, k-gon for degree-k vertices).
    // Compute an approximate solid center for outward normal orientation.
    let solid_center = {
        let mut cx = 0.0;
        let mut cy = 0.0;
        let mut cz = 0.0;
        let mut count = 0.0;
        for poly in shell_face_ids
            .iter()
            .filter_map(|f| face_polygons.get(&f.index()))
        {
            for p in &poly.positions {
                cx += p.x();
                cy += p.y();
                cz += p.z();
                count += 1.0;
            }
        }
        Point3::new(cx / count, cy / count, cz / count)
    };

    for (vid, (orig_pos, entries)) in corner_data {
        // Only create a corner face if ALL faces at this vertex contributed
        // (i.e. all edges at this vertex are chamfered).
        let expected = vertex_face_count.get(&vid).copied().unwrap_or(0);
        if entries.len() != expected || entries.len() < 3 {
            continue;
        }

        // Order the corner vertices for consistent winding.
        // Use the original vertex position to compute outward direction.
        let outward = (orig_pos - solid_center)
            .normalize()
            .unwrap_or(Vec3::new(0.0, 0.0, 1.0));

        // For a triangle (3 entries), compute the normal and ensure it
        // points outward (away from solid center).
        let pts: Vec<Point3> = entries.iter().map(|(_, p)| *p).collect();
        let e1 = pts[1] - pts[0];
        let e2 = pts[2] - pts[0];
        let tri_normal = e1.cross(e2);

        let mut corner_verts: Vec<Point3> = if tri_normal.dot(outward) >= 0.0 {
            pts
        } else {
            let mut rev = pts;
            rev.reverse();
            rev
        };

        // For k > 3 corner faces, sort by angle around the outward axis.
        if corner_verts.len() > 3 {
            let center = Point3::new(
                corner_verts.iter().map(|p| p.x()).sum::<f64>() / corner_verts.len() as f64,
                corner_verts.iter().map(|p| p.y()).sum::<f64>() / corner_verts.len() as f64,
                corner_verts.iter().map(|p| p.z()).sum::<f64>() / corner_verts.len() as f64,
            );
            // Pick a reference direction in the corner face plane.
            let ref_dir = (corner_verts[0] - center)
                .normalize()
                .unwrap_or(Vec3::new(1.0, 0.0, 0.0));
            let binormal = outward.cross(ref_dir);
            corner_verts.sort_by(|a, b| {
                let da = *a - center;
                let db = *b - center;
                let angle_a = da.dot(binormal).atan2(da.dot(ref_dir));
                let angle_b = db.dot(binormal).atan2(db.dot(ref_dir));
                angle_a
                    .partial_cmp(&angle_b)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            // Re-check winding after sort.
            let se1 = corner_verts[1] - corner_verts[0];
            let se2 = corner_verts[2] - corner_verts[0];
            if se1.cross(se2).dot(outward) < 0.0 {
                corner_verts.reverse();
            }
        }

        let cn = {
            let ce1 = corner_verts[1] - corner_verts[0];
            let ce2 = corner_verts[2] - corner_verts[0];
            ce1.cross(ce2)
                .normalize()
                .unwrap_or(Vec3::new(0.0, 0.0, 1.0))
        };
        let cd = dot_normal_point(cn, corner_verts[0]);
        result_specs.push(FaceSpec::Planar {
            vertices: corner_verts,
            normal: cn,
            d: cd,
            inner_wires: vec![],
        });
    }

    // Every cut sets back at most `max_distance` along its faces from a
    // chamfered edge, so the material taken off lies that near one.
    let result = assemble_solid_mixed(topo, &result_specs, tol)?;
    let result = crate::cavities::keep_cavities(topo, solid, result, "chamfer")?;
    // The faces are rebuilt one at a time from their own corners, and the
    // shell is assembled from where those corners lie. Where two faces set
    // a shared corner back to different points, the shell does not close.
    let report = crate::validate::validate_solid(topo, result)?;
    if let Some(issue) = report
        .issues
        .iter()
        .find(|issue| issue.severity == crate::validate::Severity::Error)
    {
        return Err(crate::OperationsError::InvalidInput {
            reason: format!("the chamfer leaves an invalid solid: {}", issue.description),
        });
    }
    Ok(result)
}

/// Per-face polygon data collected from the solid.
struct FacePolygon {
    vertex_ids: Vec<VertexId>,
    positions: Vec<Point3>,
    /// The `EdgeId` for each wire edge: `wire_edge_ids[i]` connects
    /// `vertex_ids[i]` to `vertex_ids[(i+1) % n]`.
    wire_edge_ids: Vec<EdgeId>,
    normal: Vec3,
}

/// Chamfer point data collected during polygon rebuilding.
///
/// Maps `(face_index, vertex_index)` → chamfer point position.
struct ChamferEdgeData {
    points: HashMap<(usize, usize), Point3>,
}

impl ChamferEdgeData {
    fn new() -> Self {
        Self {
            points: HashMap::new(),
        }
    }

    fn insert(&mut self, face_id: FaceId, vertex_id: VertexId, point: Point3) {
        self.points
            .insert((face_id.index(), vertex_id.index()), point);
    }

    fn get_point(
        &self,
        face_id: FaceId,
        vertex_id: VertexId,
    ) -> Result<Point3, crate::OperationsError> {
        self.points
            .get(&(face_id.index(), vertex_id.index()))
            .copied()
            .ok_or_else(|| crate::OperationsError::InvalidInput {
                reason: format!(
                    "missing chamfer point for face {} vertex {}",
                    face_id.index(),
                    vertex_id.index()
                ),
            })
    }
}

/// Record a chamfer point for a target edge at a specific face and vertex.
fn record_chamfer_point(
    data: &mut HashMap<usize, ChamferEdgeData>,
    edge_index: usize,
    vertex_id: VertexId,
    face_id: FaceId,
    point: Point3,
) {
    data.entry(edge_index)
        .or_insert_with(ChamferEdgeData::new)
        .insert(face_id, vertex_id, point);
}

/// A closed circular rim between a cap plane and a coaxial cylinder or cone
/// wall, located in a solid.
struct Rim {
    edge: EdgeId,
    circle: brepkit_math::curves::Circle3D,
    cap: FaceId,
    wall: FaceId,
}

/// The rim `edge` of `solid`, when it is a closed circle bounding a cap
/// plane and a cylinder or cone wall that share its axis.
fn find_rim(
    topo: &Topology,
    solid: SolidId,
    edge: EdgeId,
) -> Result<Option<Rim>, crate::OperationsError> {
    use brepkit_topology::edge::EdgeCurve;
    let data = topo.edge(edge)?;
    let EdgeCurve::Circle(circle) = data.curve() else {
        return Ok(None);
    };
    if data.start() != data.end() {
        return Ok(None);
    }
    let mut faces = Vec::new();
    for fid in brepkit_topology::explorer::solid_faces(topo, solid)? {
        let face = topo.face(fid)?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            if topo.wire(wid)?.edges().iter().any(|oe| oe.edge() == edge) {
                faces.push(fid);
            }
        }
    }
    let [a, b] = faces[..] else {
        return Ok(None);
    };
    let (cap, wall) = match (topo.face(a)?.surface(), topo.face(b)?.surface()) {
        (FaceSurface::Plane { .. }, FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) => (a, b),
        (FaceSurface::Cylinder(_) | FaceSurface::Cone(_), FaceSurface::Plane { .. }) => (b, a),
        _ => return Ok(None),
    };
    let (origin, axis) = match topo.face(wall)?.surface() {
        FaceSurface::Cylinder(c) => (c.origin(), c.axis()),
        FaceSurface::Cone(c) => (c.apex(), c.axis()),
        _ => return Ok(None),
    };
    let FaceSurface::Plane { normal, .. } = topo.face(cap)?.surface() else {
        return Ok(None);
    };
    if !plain_wall(topo, wall, edge)? || !cap_edges_bounded(topo, cap)? {
        return Ok(None);
    }
    let offset = circle.center() - origin;
    let off_axis = (offset - axis * offset.dot(axis)).length();
    let coaxial = circle.normal().dot(axis).abs() > 1.0 - 1e-9
        && normal.dot(axis).abs() > 1.0 - 1e-9
        && off_axis < 1e-9 * circle.radius().max(1.0);
    Ok(coaxial.then(|| Rim {
        edge,
        circle: circle.clone(),
        cap,
        wall,
    }))
}

/// Whether `wall` is a band of its surface between the rim `edge` and one
/// other closed circle (or the cone's apex), joined by a seam line. The far
/// rim may also come in arcs of circles about the wall's axis (where the
/// wall runs on into a torus round its end, say): it then still lies at one
/// height on the wall, which the chamfer leaves alone.
fn plain_wall(topo: &Topology, wall: FaceId, edge: EdgeId) -> Result<bool, crate::OperationsError> {
    use brepkit_topology::edge::EdgeCurve;
    let face = topo.face(wall)?;
    if !face.inner_wires().is_empty() {
        return Ok(false);
    }
    let (origin, axis) = match face.surface() {
        FaceSurface::Cylinder(c) => (c.origin(), c.axis()),
        FaceSurface::Cone(c) => (c.apex(), c.axis()),
        _ => return Ok(false),
    };
    let about_axis = |c: &brepkit_math::curves::Circle3D| {
        let offset = c.center() - origin;
        let off_axis = (offset - axis * offset.dot(axis)).length();
        c.normal().dot(axis).abs() > 1.0 - 1e-9 && off_axis < 1e-9 * c.radius().max(1.0)
    };
    let mut circles = 0;
    let mut arcs = 0;
    let mut seams = HashSet::new();
    for oe in topo.wire(face.outer_wire())?.edges() {
        let data = topo.edge(oe.edge())?;
        match data.curve() {
            EdgeCurve::Circle(_) if data.start() == data.end() => {
                if oe.edge() != edge {
                    circles += 1;
                }
            }
            EdgeCurve::Circle(c) if about_axis(c) => arcs += 1,
            EdgeCurve::Line => {
                seams.insert(oe.edge());
            }
            _ => return Ok(false),
        }
    }
    Ok(circles + usize::from(arcs > 0) <= 1 && seams.len() == 1)
}

/// Whether every edge of `cap` is a line, a circle or a B-spline, whose
/// distances from an axis [`radial_range`] bounds.
fn cap_edges_bounded(topo: &Topology, cap: FaceId) -> Result<bool, crate::OperationsError> {
    use brepkit_topology::edge::EdgeCurve;
    let face = topo.face(cap)?;
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oe in topo.wire(wid)?.edges() {
            if !matches!(
                topo.edge(oe.edge())?.curve(),
                EdgeCurve::Line | EdgeCurve::Circle(_) | EdgeCurve::NurbsCurve(_)
            ) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The nearest and farthest distances of a cap edge from the axis through
/// `center` along `normal` (for an arc, those of its whole circle).
fn radial_range(
    topo: &Topology,
    edge: EdgeId,
    center: Point3,
    normal: Vec3,
) -> Result<Option<(f64, f64)>, crate::OperationsError> {
    use brepkit_topology::edge::EdgeCurve;
    let data = topo.edge(edge)?;
    let flat = |p: Point3| {
        let offset = p - center;
        offset - normal * offset.dot(normal)
    };
    Ok(match data.curve() {
        EdgeCurve::Line => {
            let a = flat(topo.vertex(data.start())?.point());
            let b = flat(topo.vertex(data.end())?.point());
            let along = b - a;
            let length_sq = along.dot(along);
            let t = if length_sq > 0.0 {
                (-a.dot(along) / length_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            Some(((a + along * t).length(), a.length().max(b.length())))
        }
        EdgeCurve::Circle(c) => {
            let off = flat(c.center()).length();
            Some(((off - c.radius()).abs(), off + c.radius()))
        }
        // A B-spline edge (a plate's drawn outline): its nearest point to
        // the axis by projection onto its whole curve, which a part beyond
        // the edge can only bring nearer, and its farthest no farther than
        // its farthest control point.
        EdgeCurve::NurbsCurve(n) => {
            let Ok(hit) = brepkit_math::nurbs::projection::project_point_to_curve(n, center, 1e-12)
            else {
                return Ok(None);
            };
            let far = n
                .control_points()
                .iter()
                .map(|&p| flat(p).length())
                .fold(0.0_f64, f64::max);
            Some((flat(hit.point).length(), far))
        }
        EdgeCurve::Ellipse(_) => None,
    })
}

/// Replace every use of `old` in `wire_id` by `new`, keeping the traversal
/// flags; returns the rebuilt wire.
fn replace_in_wire(
    topo: &mut Topology,
    wire_id: brepkit_topology::wire::WireId,
    swaps: &[(EdgeId, EdgeId)],
) -> Result<brepkit_topology::wire::WireId, crate::OperationsError> {
    use brepkit_topology::wire::{OrientedEdge, Wire};
    let wire = topo.wire(wire_id)?;
    let closed = wire.is_closed();
    let edges: Vec<OrientedEdge> = wire
        .edges()
        .iter()
        .map(|oe| {
            let edge = swaps
                .iter()
                .find(|(old, _)| *old == oe.edge())
                .map_or_else(|| oe.edge(), |&(_, new)| new);
            OrientedEdge::new(edge, oe.is_forward())
        })
        .collect();
    Ok(topo.add_wire(Wire::new(edges, closed)?))
}

/// Chamfer closed circular rims (a rod's end, a tube's mouth): the cap's
/// circle moves into the cap, the wall's rim moves along the wall's rulings,
/// and a cone band joins the two. `distances` gives each rim its cap and
/// wall distances from the rim's edge, cap face and wall face. The result is
/// a new solid; `None` unless every edge is such a rim. Two rims of one wall
/// whose chamfers would cross on it, or one of which would take the whole
/// wall, are refused; two that meet take the wall between them.
#[allow(clippy::too_many_lines)]
fn chamfer_circular_rims(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    distances: &dyn Fn(EdgeId, FaceId, FaceId) -> (f64, f64),
) -> Result<Option<SolidId>, crate::OperationsError> {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::ConicalSurface;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::Face;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let mut circles = Vec::with_capacity(edges.len());
    // Each rim's wall, its place along the wall's rulings, and its distance
    // along them.
    let mut on_walls: Vec<(FaceId, f64, f64)> = Vec::with_capacity(edges.len());
    let mut seen = HashSet::with_capacity(edges.len());
    for &edge in edges {
        if !seen.insert(edge) {
            continue;
        }
        let Some(rim) = find_rim(topo, solid, edge)? else {
            return Ok(None);
        };
        let (cap_d, wall_d) = distances(edge, rim.cap, rim.wall);
        let point = topo.vertex(topo.edge(rim.edge)?.start())?.point();
        let Some((_, v)) = topo.face(rim.wall)?.surface().project_point(point) else {
            return Ok(None);
        };
        // Two rims of one wall: a chamfer as long as the wall (to a file's
        // digits, as below) takes it whole and leaves the other rim's band
        // running to a rim that is gone, and two longer than the wall cross.
        // Two that meet share their wall circle.
        let slack = 1e-6 * rim.circle.radius().max(1.0);
        for &(wall, other_v, other_d) in &on_walls {
            let gap = (v - other_v).abs();
            if wall == rim.wall
                && (wall_d.max(other_d) >= gap - slack || wall_d + other_d > gap + slack)
            {
                return Err(crate::OperationsError::InvalidInput {
                    reason: format!(
                        "chamfer distances {other_d} and {wall_d} along one wall reach past \
                         each other or across the whole wall between two rims"
                    ),
                });
            }
        }
        on_walls.push((rim.wall, v, wall_d));
        circles.push((rim.circle, cap_d, wall_d));
    }
    let copy = crate::copy::copy_solid(topo, solid)?;
    // A copy leaves its pcurves behind, and a face this chamfer never touches
    // keeps its trims.
    crate::cavities::copy_solid_pcurves(topo, solid, copy)?;
    let tol = Tolerance::new().linear;
    let mut bands = Vec::with_capacity(circles.len());
    let mut dropped = Vec::new();
    for &(ref circle, cap_d, wall_d) in &circles {
        // The copy's image of the rim: the closed circle edge on the same
        // circle.
        let image = brepkit_topology::explorer::solid_edges(topo, copy)?
            .into_iter()
            .find(|&e| {
                topo.edge(e).is_ok_and(|edge| match edge.curve() {
                    EdgeCurve::Circle(c) => {
                        edge.start() == edge.end()
                            && (c.center() - circle.center()).length() < tol
                            && (c.radius() - circle.radius()).abs() < tol
                            && c.normal().dot(circle.normal()).abs() > 1.0 - 1e-9
                    }
                    _ => false,
                })
            });
        let Some(image) = image else {
            return Ok(None);
        };
        let Some(rim) = find_rim(topo, copy, image)? else {
            return Ok(None);
        };
        let rim_vertex = topo.edge(rim.edge)?.start();
        let rim_point = topo.vertex(rim_vertex)?.point();
        let center = rim.circle.center();
        let normal = rim.circle.normal();
        let radial = (rim_point - center).normalize()?;

        // The cap's circle moves toward the cap's material: inward on its
        // outer wire, outward around a hole.
        let cap = topo.face(rim.cap)?;
        let on_outer = topo
            .wire(cap.outer_wire())?
            .edges()
            .iter()
            .any(|oe| oe.edge() == rim.edge);
        let cap_radius = if on_outer {
            rim.circle.radius() - cap_d
        } else {
            rim.circle.radius() + cap_d
        };
        let (ring_lo, ring_hi) = (
            cap_radius.min(rim.circle.radius()),
            cap_radius.max(rim.circle.radius()),
        );
        // A disc cap exactly the distance in radius (to a file's digits)
        // closes to a point: the band is a pointed cone, the cap gone.
        let point = on_outer
            && cap.inner_wires().is_empty()
            && topo.wire(cap.outer_wire())?.edges().len() == 1
            && cap_radius.abs() <= 1e-6 * rim.circle.radius().max(1.0);
        let cap_radius = if point { 0.0 } else { cap_radius };
        let mut ring_clear = point || cap_radius > tol;
        for wid in std::iter::once(cap.outer_wire()).chain(cap.inner_wires().iter().copied()) {
            for oe in topo.wire(wid)?.edges() {
                if oe.edge() == rim.edge {
                    continue;
                }
                let Some((near, far)) = radial_range(topo, oe.edge(), center, normal)? else {
                    return Ok(None);
                };
                if near <= ring_hi + tol && far >= ring_lo - tol {
                    ring_clear = false;
                }
            }
        }
        if !ring_clear {
            return Err(crate::OperationsError::InvalidInput {
                reason: format!("chamfer distance {cap_d} consumes the cap"),
            });
        }

        // The wall's rim moves along its rulings toward its other rim.
        let wall = topo.face(rim.wall)?;
        let wall_surface = wall.surface().clone();
        let v_of = |p: Point3| wall_surface.project_point(p).map(|(_, v)| v);
        let v_rim = v_of(rim_point).ok_or_else(|| crate::OperationsError::InvalidInput {
            reason: "rim does not lie on its wall".into(),
        })?;
        let mut v_far = v_rim;
        for oe in topo.wire(wall.outer_wire())?.edges() {
            let edge = topo.edge(oe.edge())?;
            for vid in [edge.start(), edge.end()] {
                if let Some(v) = v_of(topo.vertex(vid)?.point())
                    && (v - v_rim).abs() > (v_far - v_rim).abs()
                {
                    v_far = v;
                }
            }
        }
        // A wall exactly the distance high (to a file's digits) goes whole:
        // the band runs from the cap to the wall's far rim.
        let reach = (v_far - v_rim).abs();
        let whole = (reach - wall_d).abs() <= 1e-6 * rim.circle.radius().max(1.0);
        if !whole && reach <= wall_d + tol {
            return Err(crate::OperationsError::InvalidInput {
                reason: format!("chamfer distance {wall_d} consumes the wall"),
            });
        }
        if point && whole {
            return Err(crate::OperationsError::InvalidInput {
                reason: format!("chamfer distance {cap_d} consumes the cap and the wall"),
            });
        }
        let v_new = if whole {
            v_far
        } else {
            v_rim + wall_d * (v_far - v_rim).signum()
        };
        let (wall_center, wall_radius) = match &wall_surface {
            FaceSurface::Cylinder(c) => (c.origin() + c.axis() * v_new, c.radius()),
            FaceSurface::Cone(c) => {
                let (sin_a, cos_a) = c.half_angle().sin_cos();
                (c.apex() + c.axis() * (v_new * sin_a), v_new * cos_a)
            }
            _ => return Ok(None),
        };

        // New vertices at the rim vertex's angle, new circles starting there,
        // and the band's seam between them.
        let cap_point = center + radial * cap_radius;
        let wall_point = wall_center + radial * wall_radius;
        let cap_vertex = topo.add_vertex(Vertex::new(cap_point, tol));
        // The wall's seam: a ruling from the rim vertex, its far end on the
        // far rim at the rim vertex's angle.
        let mut old_seam_ends = None;
        for oe in topo.wire(topo.face(rim.wall)?.outer_wire())?.edges() {
            let edge = topo.edge(oe.edge())?;
            if matches!(edge.curve(), EdgeCurve::Line)
                && (edge.start() == rim_vertex || edge.end() == rim_vertex)
            {
                old_seam_ends = Some((edge.start(), edge.end()));
                break;
            }
        }
        let Some(old_seam_ends) = old_seam_ends else {
            return Ok(None);
        };
        let wall_vertex = if whole {
            if old_seam_ends.0 == rim_vertex {
                old_seam_ends.1
            } else {
                old_seam_ends.0
            }
        } else {
            topo.add_vertex(Vertex::new(wall_point, tol))
        };
        let wall_circle = Circle3D::new_with_ref(wall_center, normal, wall_radius, radial)?;
        let cap_edge = if point {
            None
        } else {
            let cap_circle = Circle3D::new_with_ref(center, normal, cap_radius, radial)?;
            Some(topo.add_edge(Edge::new(
                cap_vertex,
                cap_vertex,
                EdgeCurve::Circle(cap_circle),
            )))
        };
        let wall_edge = (!whole).then(|| {
            topo.add_edge(Edge::new(
                wall_vertex,
                wall_vertex,
                EdgeCurve::Circle(wall_circle),
            ))
        });
        let band_seam = topo.add_edge(Edge::new(cap_vertex, wall_vertex, EdgeCurve::Line));

        // The cap takes its new circle.
        let cap = topo.face(rim.cap)?;
        let (cap_outer, cap_inners) = (cap.outer_wire(), cap.inner_wires().to_vec());
        let cap_flag = std::iter::once(cap_outer)
            .chain(cap_inners.iter().copied())
            .find_map(|w| {
                topo.wire(w)
                    .ok()?
                    .edges()
                    .iter()
                    .find(|oe| oe.edge() == rim.edge)
                    .map(brepkit_topology::wire::OrientedEdge::is_forward)
            })
            .unwrap_or(true);
        if let Some(cap_edge) = cap_edge {
            let swaps = [(rim.edge, cap_edge)];
            let new_outer = replace_in_wire(topo, cap_outer, &swaps)?;
            let mut new_inners = Vec::with_capacity(cap_inners.len());
            for w in cap_inners {
                new_inners.push(replace_in_wire(topo, w, &swaps)?);
            }
            let cap_face = topo.face_mut(rim.cap)?;
            cap_face.set_outer_wire(new_outer);
            *cap_face.inner_wires_mut() = new_inners;
            topo.pcurves_mut().remove(rim.edge, rim.cap);
        }

        // The wall takes its new rim, and its seam now ends there.
        let wall = topo.face(rim.wall)?;
        let wall_outer = wall.outer_wire();
        let mut wall_flag = true;
        let mut seam_swap = None;
        for oe in topo.wire(wall_outer)?.edges() {
            if oe.edge() == rim.edge {
                wall_flag = oe.is_forward();
            }
            let edge = topo.edge(oe.edge())?;
            if matches!(edge.curve(), EdgeCurve::Line) && seam_swap.is_none() {
                if edge.start() == rim_vertex {
                    seam_swap = Some((oe.edge(), wall_vertex, edge.end(), true));
                } else if edge.end() == rim_vertex {
                    seam_swap = Some((oe.edge(), edge.start(), wall_vertex, false));
                }
            }
        }
        let Some((old_seam, from, to, _)) = seam_swap else {
            return Ok(None);
        };
        if let Some(wall_edge) = wall_edge {
            let new_seam = topo.add_edge(Edge::new(from, to, EdgeCurve::Line));
            let new_wall_outer = replace_in_wire(
                topo,
                wall_outer,
                &[(rim.edge, wall_edge), (old_seam, new_seam)],
            )?;
            topo.face_mut(rim.wall)?.set_outer_wire(new_wall_outer);
            topo.pcurves_mut().remove(rim.edge, rim.wall);
            topo.pcurves_mut().remove(old_seam, rim.wall);
        }

        // The band: a cone through both new circles.
        let (r1, r2) = (cap_radius, wall_radius);
        if (r1 - r2).abs() <= tol {
            return Ok(None);
        }
        let t0 = -r1 / (r2 - r1);
        let apex = center + (wall_center - center) * t0;
        let toward = ((center + (wall_center - center) * 0.5) - apex).normalize()?;
        // A pointed band reads its angle at the wall's end.
        let cone = if point {
            let height = (wall_center - apex).dot(toward).abs();
            ConicalSurface::new(apex, toward, height.atan2(r2))?
        } else {
            let height = (center - apex).dot(toward).abs();
            ConicalSurface::new(apex, toward, height.atan2(r1))?
        };
        // Outward is away from both the cap's and the wall's material.
        let cap_face = topo.face(rim.cap)?;
        let cap_out = match cap_face.surface() {
            FaceSurface::Plane { normal, .. } => {
                if cap_face.is_reversed() {
                    -*normal
                } else {
                    *normal
                }
            }
            _ => return Ok(None),
        };
        let wall_face = topo.face(rim.wall)?;
        let wall_out = wall_face
            .surface()
            .project_point(rim_point)
            .map(|(u, v)| wall_face.surface().normal(u, v))
            .map(|n| if wall_face.is_reversed() { -n } else { n })
            .ok_or_else(|| crate::OperationsError::InvalidInput {
                reason: "rim does not lie on its wall".into(),
            })?;
        let mid = cap_point + (wall_point - cap_point) * 0.5;
        let (u, v) = cone.project_point(mid);
        let reversed = cone.normal(u, v).dot(cap_out + wall_out) < 0.0;
        // A use's direction is its wire flag flipped on a reversed face; the
        // band takes each circle against its neighbour's use.
        let (cap_use, wall_use) = (
            cap_flag != cap_face.is_reversed(),
            wall_flag != wall_face.is_reversed(),
        );
        let band_edges = if let (Some(cap_edge), Some(wall_edge)) = (cap_edge, wall_edge) {
            vec![
                OrientedEdge::new(cap_edge, cap_use == reversed),
                OrientedEdge::new(band_seam, true),
                OrientedEdge::new(wall_edge, wall_use == reversed),
                OrientedEdge::new(band_seam, false),
            ]
        } else if let Some(wall_edge) = wall_edge {
            // The cap closed to a point: the band runs from its apex.
            vec![
                OrientedEdge::new(band_seam, true),
                OrientedEdge::new(wall_edge, wall_use == reversed),
                OrientedEdge::new(band_seam, false),
            ]
        } else {
            // The wall goes whole: the band is its wire, the rim swapped for
            // the cap's circle and the seam for the band's, each edge run as
            // the wall ran it.
            let flip = wall_face.is_reversed() != reversed;
            let seam_flip = topo.edge(old_seam)?.end() == rim_vertex;
            topo.wire(wall_face.outer_wire())?
                .edges()
                .iter()
                .map(|oe| {
                    let (edge, forward) = if oe.edge() == rim.edge {
                        (cap_edge.unwrap_or(rim.edge), oe.is_forward())
                    } else if oe.edge() == old_seam {
                        (band_seam, oe.is_forward() != seam_flip)
                    } else {
                        (oe.edge(), oe.is_forward())
                    };
                    OrientedEdge::new(edge, forward != flip)
                })
                .collect()
        };
        let band_wire = topo.add_wire(Wire::new(band_edges, true)?);
        let mut band = Face::new(band_wire, vec![], FaceSurface::Cone(cone));
        band.set_reversed(reversed);
        bands.push((rim.cap, topo.add_face(band)));
        if wall_edge.is_none() {
            dropped.push(rim.wall);
        }
        if cap_edge.is_none() {
            dropped.push(rim.cap);
        }
    }

    let gone: HashSet<FaceId> = dropped.iter().copied().collect();
    topo.pcurves_mut().remove_faces(&gone);

    // Each band joins the shell holding its cap.
    let data = topo.solid(copy)?;
    let (outer, inners) = (data.outer_shell(), data.inner_shells().to_vec());
    let mut rebuilt = Vec::with_capacity(1 + inners.len());
    for shell_id in std::iter::once(outer).chain(inners) {
        let mut faces = topo.shell(shell_id)?.faces().to_vec();
        for &(cap, band) in &bands {
            if faces.contains(&cap) {
                faces.push(band);
            }
        }
        faces.retain(|f| !dropped.contains(f));
        rebuilt.push(topo.add_shell(Shell::new(faces)?));
    }
    let outer = rebuilt.remove(0);
    let result = topo.add_solid(Solid::new(outer, rebuilt));
    let made: Vec<FaceId> = bands.iter().map(|&(_, band)| band).collect();
    crate::cavities::clear_of_own_cavities(topo, result, &made, "chamfer")?;
    Ok(Some(result))
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, deprecated)]
mod tests {
    use brepkit_topology::test_utils::make_unit_cube_manifold;
    use brepkit_topology::validation::validate_shell_manifold;

    use super::*;

    /// Helper: get all unique edge IDs from a solid's outer shell.
    fn solid_edge_ids(topo: &Topology, solid_id: SolidId) -> Vec<EdgeId> {
        let solid = topo.solid(solid_id).expect("test solid");
        let shell = topo.shell(solid.outer_shell()).expect("test shell");
        let mut seen = HashSet::new();
        let mut edges = Vec::new();
        for &fid in shell.faces() {
            let face = topo.face(fid).expect("test face");
            let wire = topo.wire(face.outer_wire()).expect("test wire");
            for oe in wire.edges() {
                if seen.insert(oe.edge().index()) {
                    edges.push(oe.edge());
                }
            }
        }
        edges
    }

    #[test]
    fn chamfer_single_edge() {
        let mut topo = Topology::new();
        let cube = make_unit_cube_manifold(&mut topo);

        let edges = solid_edge_ids(&topo, cube);
        let target = edges[0];

        let result = chamfer(&mut topo, cube, &[target], 0.2).expect("chamfer should succeed");

        // Original cube has 6 faces. Chamfering one edge modifies 2 faces
        // (they keep same vertex count, just shifted) and adds 1 chamfer face → 7.
        let result_solid = topo.solid(result).expect("result solid");
        let result_shell = topo.shell(result_solid.outer_shell()).expect("shell");
        assert_eq!(
            result_shell.faces().len(),
            7,
            "expected 7 faces after single-edge chamfer"
        );
    }

    #[test]
    fn chamfer_zero_distance_error() {
        let mut topo = Topology::new();
        let cube = make_unit_cube_manifold(&mut topo);
        let edges = solid_edge_ids(&topo, cube);

        let result = chamfer(&mut topo, cube, &[edges[0]], 0.0);
        assert!(result.is_err(), "zero distance should fail");
    }

    #[test]
    fn chamfer_negative_distance_error() {
        let mut topo = Topology::new();
        let cube = make_unit_cube_manifold(&mut topo);
        let edges = solid_edge_ids(&topo, cube);

        let result = chamfer(&mut topo, cube, &[edges[0]], -0.5);
        assert!(result.is_err(), "negative distance should fail");
    }

    #[test]
    fn chamfer_invalid_edge_error() {
        let mut topo = Topology::new();
        let cube = make_unit_cube_manifold(&mut topo);

        // Create a stray edge not part of the cube.
        let v0 = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            Point3::new(99.0, 99.0, 99.0),
            1e-7,
        ));
        let v1 = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            Point3::new(100.0, 100.0, 100.0),
            1e-7,
        ));
        let stray = topo.add_edge(brepkit_topology::edge::Edge::new(
            v0,
            v1,
            brepkit_topology::edge::EdgeCurve::Line,
        ));

        let result = chamfer(&mut topo, cube, &[stray], 0.2);
        assert!(result.is_err(), "invalid edge should fail");
    }

    #[test]
    fn chamfer_result_is_manifold() {
        let mut topo = Topology::new();
        let cube = make_unit_cube_manifold(&mut topo);
        let edges = solid_edge_ids(&topo, cube);

        let result = chamfer(&mut topo, cube, &[edges[0]], 0.2).expect("chamfer should succeed");

        let result_solid = topo.solid(result).expect("result solid");
        let result_shell = topo.shell(result_solid.outer_shell()).expect("shell");
        validate_shell_manifold(result_shell, &topo).expect("result should be manifold");
    }

    #[test]
    fn chamfer_parallel_edges() {
        let mut topo = Topology::new();
        let cube = make_unit_cube_manifold(&mut topo);
        let edges = solid_edge_ids(&topo, cube);

        // Find two edges that don't share a vertex (parallel on a cube).
        let mut pair = None;
        'outer: for (i, &ea) in edges.iter().enumerate() {
            let data_a = topo.edge(ea).expect("edge");
            let va = [data_a.start().index(), data_a.end().index()];
            for &eb in &edges[i + 1..] {
                let data_b = topo.edge(eb).expect("edge");
                let vb = [data_b.start().index(), data_b.end().index()];
                if !va.iter().any(|v| vb.contains(v)) {
                    pair = Some([ea, eb]);
                    break 'outer;
                }
            }
        }
        let targets = pair.expect("should find non-adjacent edges on a cube");

        let result =
            chamfer(&mut topo, cube, &targets, 0.2).expect("parallel chamfer should succeed");

        // 2 chamfered edges → 2 new chamfer faces.
        // Non-adjacent edges on a cube: 6 original + 2 chamfer = 8 faces.
        let result_solid = topo.solid(result).expect("result solid");
        let result_shell = topo.shell(result_solid.outer_shell()).expect("shell");
        assert_eq!(
            result_shell.faces().len(),
            8,
            "expected 8 faces after 2 non-adjacent chamfers"
        );

        validate_shell_manifold(result_shell, &topo).expect("result should be manifold");
    }

    /// Chamfer all 12 edges of a 10³ box with d=1.0.
    ///
    /// Volume derivation for 10³ box chamfered at d=1:
    ///   Each edge removes a right-triangular prism with legs d, length L-2d=8:
    ///     12 × (d²/2) × (L-2d) = 12 × 0.5 × 8 = 48
    ///   Each corner removes a tetrahedron with volume d³/6:
    ///     8 × (1/6) ≈ 1.333
    ///   Total removed ≈ 49.333, expected ≈ 950.7
    ///
    /// Use 5% tolerance to account for implementation variations in corner
    /// treatment (the actual value depends on whether edge prisms use full
    /// edge length L=10 or trimmed L-2d=8).
    #[test]
    fn chamfer_all_edges_volume() {
        let mut topo = Topology::new();
        let cube = crate::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        let edges = solid_edge_ids(&topo, cube);

        assert_eq!(edges.len(), 12, "box should have 12 edges");
        let result = chamfer(&mut topo, cube, &edges, 1.0).unwrap();

        let s = topo.solid(result).unwrap();
        let sh = topo.shell(s.outer_shell()).unwrap();

        // 6 trimmed faces + 12 chamfer strips + 8 corner triangles = 26 faces.
        assert_eq!(sh.faces().len(), 26, "chamfered box should have 26 faces");

        let vol = crate::measure::solid_volume(&topo, result, 0.1).unwrap();
        // Expected ≈ 950.7 (see doc comment). 5% tolerance window
        // covers the range [903, 998], catching gross errors while
        // allowing for implementation variations in corner treatment.
        let expected = 950.0;
        let rel_err = (vol - expected).abs() / expected;
        assert!(
            rel_err < 0.05,
            "chamfered 10³ box with d=1 should have volume ~{expected}, got {vol} \
             (rel_err={rel_err:.2e}). Was previously 800-1000 tolerance."
        );
    }

    /// Single-edge chamfer on a unit cube: d=0.2.
    ///
    /// Removes a right-triangular prism: legs = 0.2, length = 1.0.
    /// V_removed = (0.2²/2) × 1.0 = 0.02.
    /// V_expected = 1.0 - 0.02 = 0.98.
    #[test]
    fn chamfer_single_edge_volume() {
        let mut topo = Topology::new();
        let cube = make_unit_cube_manifold(&mut topo);
        let edges = solid_edge_ids(&topo, cube);

        let result = chamfer(&mut topo, cube, &[edges[0]], 0.2).unwrap();

        let vol = crate::measure::solid_volume(&topo, result, 0.01).unwrap();
        // V = 1.0 - (0.2²/2 × 1.0) = 1.0 - 0.02 = 0.98
        let expected = 0.98;
        let rel_err = (vol - expected).abs() / expected;
        assert!(
            rel_err < 1e-4,
            "single-edge chamfer d=0.2 on unit cube: expected {expected}, got {vol} \
             (rel_err={rel_err:.2e})"
        );
    }

    #[test]
    fn chamfer_asymmetric_single_edge() {
        let mut topo = Topology::new();
        let cube = make_unit_cube_manifold(&mut topo);
        let edges = solid_edge_ids(&topo, cube);

        let result = chamfer_asymmetric(&mut topo, cube, &[edges[0]], 0.2, 0.3)
            .expect("asymmetric chamfer should succeed");

        let result_solid = topo.solid(result).expect("result solid");
        let result_shell = topo.shell(result_solid.outer_shell()).expect("shell");
        assert_eq!(
            result_shell.faces().len(),
            7,
            "expected 7 faces after single-edge chamfer"
        );

        validate_shell_manifold(result_shell, &topo).expect("result should be manifold");
    }

    /// Asymmetric single-edge chamfer volume on a unit cube.
    ///
    /// Removes a right-triangular prism with legs d1=0.2 and d2=0.3, length 1.0.
    /// The cross-section is a right triangle with legs d1 and d2.
    /// V_removed = (d1 * d2 / 2) × L = 0.03, so V = 0.97: each end face
    /// loses the same triangle, d1 along one side and d2 along the other.
    #[test]
    fn chamfer_asymmetric_single_edge_volume() {
        let mut topo = Topology::new();
        let cube = make_unit_cube_manifold(&mut topo);
        let edges = solid_edge_ids(&topo, cube);

        let result = chamfer_asymmetric(&mut topo, cube, &[edges[0]], 0.2, 0.3).unwrap();

        let vol = crate::measure::solid_volume(&topo, result, 0.01).unwrap();
        let expected = 0.97;
        let rel_err = (vol - expected).abs() / expected;
        assert!(
            rel_err < 1e-3,
            "asymmetric chamfer d1=0.2, d2=0.3 on unit cube: expected {expected}, got {vol} \
             (rel_err={rel_err:.2e})"
        );
    }

    /// Asymmetric chamfer with d1 == d2 should match symmetric chamfer.
    #[test]
    fn chamfer_asymmetric_equal_matches_symmetric() {
        let mut topo_sym = Topology::new();
        let cube_sym = make_unit_cube_manifold(&mut topo_sym);
        let edges_sym = solid_edge_ids(&topo_sym, cube_sym);
        let result_sym = chamfer(&mut topo_sym, cube_sym, &[edges_sym[0]], 0.2).unwrap();
        let vol_sym = crate::measure::solid_volume(&topo_sym, result_sym, 0.01).unwrap();

        let mut topo_asym = Topology::new();
        let cube_asym = make_unit_cube_manifold(&mut topo_asym);
        let edges_asym = solid_edge_ids(&topo_asym, cube_asym);
        let result_asym =
            chamfer_asymmetric(&mut topo_asym, cube_asym, &[edges_asym[0]], 0.2, 0.2).unwrap();
        let vol_asym = crate::measure::solid_volume(&topo_asym, result_asym, 0.01).unwrap();

        let rel_err = (vol_sym - vol_asym).abs() / vol_sym;
        assert!(
            rel_err < 1e-6,
            "asymmetric(d,d) should match symmetric(d): sym={vol_sym}, asym={vol_asym} \
             (rel_err={rel_err:.2e})"
        );
    }

    #[test]
    fn chamfer_asymmetric_zero_d1_error() {
        let mut topo = Topology::new();
        let cube = make_unit_cube_manifold(&mut topo);
        let edges = solid_edge_ids(&topo, cube);

        let result = chamfer_asymmetric(&mut topo, cube, &[edges[0]], 0.0, 0.3);
        assert!(result.is_err(), "zero d1 should fail");
    }

    #[test]
    fn chamfer_asymmetric_negative_d2_error() {
        let mut topo = Topology::new();
        let cube = make_unit_cube_manifold(&mut topo);
        let edges = solid_edge_ids(&topo, cube);

        let result = chamfer_asymmetric(&mut topo, cube, &[edges[0]], 0.2, -0.1);
        assert!(result.is_err(), "negative d2 should fail");
    }

    /// The rebuild of a fused L's top rim, with the top in three pieces,
    /// leaves a gap at the inside corner, where two pieces set the corner
    /// back along their seams. It returns an error, not the open solid.
    #[test]
    fn the_rebuild_refuses_a_shell_it_leaves_open() {
        use crate::boolean::{BooleanOp, boolean};
        let mut topo = Topology::new();
        let a = crate::primitives::make_box(&mut topo, 10.0, 4.0, 3.0).unwrap();
        let b = crate::primitives::make_box(&mut topo, 4.0, 10.0, 3.0).unwrap();
        let l = boolean(&mut topo, BooleanOp::Fuse, a, b).unwrap();
        let mut rim = Vec::new();
        for edge in brepkit_topology::explorer::solid_edges(&topo, l).unwrap() {
            let data = topo.edge(edge).unwrap();
            let (p, q) = (
                topo.vertex(data.start()).unwrap().point(),
                topo.vertex(data.end()).unwrap().point(),
            );
            let at = |a: f64, b: f64, c: f64| (a - c).abs() < 1e-9 && (b - c).abs() < 1e-9;
            let seam = (at(p.x(), q.x(), 4.0) && f64::midpoint(p.y(), q.y()) < 4.0)
                || (at(p.y(), q.y(), 4.0) && f64::midpoint(p.x(), q.x()) < 4.0);
            if at(p.z(), q.z(), 3.0) && !seam {
                rim.push(edge);
            }
        }
        assert_eq!(rim.len(), 8, "the rim's pieces");
        let result = chamfer_core(&mut topo, l, &rim, ChamferDistances::Symmetric(0.5));
        let error = result.expect_err("the rebuild across the seams is open");
        assert!(
            error.to_string().contains("invalid solid"),
            "unexpected error: {error}"
        );
    }
}
