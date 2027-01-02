// Walking engine infrastructure — used progressively as more blend paths are wired up.
#![allow(dead_code)]
//! Face trimming along contact curves.
//!
//! After computing a fillet or chamfer blend surface, the original adjacent
//! faces must be trimmed along the contact curves — the lines where the blend
//! surface meets the original geometry. This module splits planar faces along
//! straight contact lines, creating new edges, vertices, and wires for the
//! trimmed result.

use brepkit_math::madd::Madd;
use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

use crate::BlendError;

/// Which side of the contact curve to keep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrimSide {
    /// Keep the left side of the contact curve (relative to its direction).
    Left,
    /// Keep the right side of the contact curve (relative to its direction).
    Right,
}

/// How to choose the kept side of the contact curve.
///
/// `Side` is interpreted against the trimmer's internal hit order, which
/// follows the face's wire traversal; callers outside the trimmer cannot
/// predict that frame, so `AwayFrom` names a 3D point (typically a spine
/// point on the edge being blended) and the trimmer keeps the chain on the
/// opposite side, resolved in its own frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrimKeep {
    /// Keep an explicit side in the trimmer's own frame.
    Side(TrimSide),
    /// Keep the side of the contact curve away from this point.
    AwayFrom(Point3),
}

/// Result of trimming a face along a contact curve.
#[derive(Debug, Clone)]
pub struct TrimResult {
    /// The newly created trimmed face (or the original if untrimmed).
    pub trimmed_face: FaceId,
    /// New edges created during trimming (sub-edges from splits).
    pub new_edges: Vec<EdgeId>,
    /// New vertices created at contact curve / boundary intersections.
    pub new_vertices: Vec<VertexId>,
    /// The edge running along the contact curve between the two boundary
    /// intersection points. `None` when the face was returned untrimmed
    /// (e.g. non-planar surfaces).
    pub contact_edge: Option<EdgeId>,
}

/// Default vertex tolerance used when creating intersection vertices.
/// The faces and wires that can use an edge of the solid under a blend: those
/// of the solid, and each one made after the scope was taken. A split looks
/// for the users of its edge only here, so its cost does not depend on the
/// other shapes that the topology holds.
#[derive(Debug, Clone, Default)]
pub struct SplitScope {
    faces: Vec<FaceId>,
    wires: Vec<WireId>,
    first_new_face: usize,
    first_new_wire: usize,
    /// The first vertex the blend can have made; none where the scope is the
    /// whole topology.
    first_new_vertex: Option<usize>,
}

impl SplitScope {
    /// Every face and wire of the topology.
    #[cfg(test)]
    pub(crate) fn whole() -> Self {
        Self::default()
    }

    /// The faces and wires of `solid`, and each one made from now on.
    ///
    /// # Errors
    ///
    /// Returns [`BlendError`] if a topology lookup fails.
    pub fn of_solid(
        topo: &Topology,
        solid: brepkit_topology::solid::SolidId,
    ) -> Result<Self, BlendError> {
        let mut faces = brepkit_topology::explorer::solid_faces(topo, solid)?;
        faces.sort_unstable_by_key(|face| face.index());
        faces.dedup();
        let mut wires = Vec::new();
        for &face in &faces {
            let face = topo.face(face)?;
            wires.push(face.outer_wire());
            wires.extend_from_slice(face.inner_wires());
        }
        wires.sort_unstable_by_key(|wire| wire.index());
        wires.dedup();
        Ok(Self {
            faces,
            wires,
            first_new_face: topo.num_faces(),
            first_new_wire: topo.num_wires(),
            first_new_vertex: Some(topo.num_vertices()),
        })
    }

    /// Whether `vertex` was made after the scope was taken.
    fn made(&self, vertex: VertexId) -> bool {
        self.first_new_vertex
            .is_some_and(|first| vertex.index() >= first)
    }

    /// The wires in scope, in id order.
    fn wires(&self, topo: &Topology) -> Vec<WireId> {
        let made = (self.first_new_wire..topo.num_wires())
            .filter_map(|index| topo.wire_id_from_index(index));
        self.wires.iter().copied().chain(made).collect()
    }

    /// The faces in scope, in id order.
    pub(crate) fn faces(&self, topo: &Topology) -> Vec<FaceId> {
        let made = (self.first_new_face..topo.num_faces())
            .filter_map(|index| topo.face_id_from_index(index));
        self.faces.iter().copied().chain(made).collect()
    }
}

const VERTEX_TOL: f64 = 1e-7;

/// Distance within which two contact ends on one face are one vertex, the
/// allowance the edge-hit tests already use. Two stripes meeting at a
/// junction that is tangent only to the file's precision (a line running on
/// round an arc, kinked by 4e-8 rad) end their contacts `radius * kink`
/// apart: 2e-7 at r = 5. Read as two vertices, their cross-sections were not
/// shared and a zero-area runout patch closed the gap.
const CONTACT_END_TOL: f64 = 1e-6;

/// Tolerance for the 2D segment intersection parameter test.
const PARAM_TOL: f64 = 1e-10;
/// Number of carrier-curve samples used to locate UV boundary crossings.
const BATCH_CURVE_SAMPLES: usize = 64;
fn surface_u_period(surface: &FaceSurface) -> Option<f64> {
    match surface {
        FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_) => Some(std::f64::consts::TAU),
        FaceSurface::Nurbs(surface) if surface.is_periodic_u() => {
            let (u0, u1) = surface.domain_u();
            (u1 > u0).then_some(u1 - u0)
        }
        _ => None,
    }
}

/// The period of a surface's `v`, where it closes on itself in `v`: a
/// torus's tube angle, or a B-spline periodic in `v` (a wing's section
/// closed round its leading edge).
fn surface_v_period(surface: &FaceSurface) -> Option<f64> {
    match surface {
        FaceSurface::Torus(_) => Some(std::f64::consts::TAU),
        FaceSurface::Nurbs(surface) if surface.is_periodic_v() => {
            let (v0, v1) = surface.domain_v();
            (v1 > v0).then_some(v1 - v0)
        }
        _ => None,
    }
}

/// A point where the contact line crosses a face boundary edge.
struct BoundaryHit {
    /// Index into the wire's oriented-edge list.
    edge_idx: usize,
    /// Parameter along the oriented edge (0..1).
    t: f64,
    /// 3D intersection point.
    point_3d: Point3,
}

/// Trim a face along a contact curve, keeping the side away from the fillet.
///
/// For planar faces with straight contact lines (the plane-plane fillet case),
/// this finds where the contact line intersects the face boundary, splits
/// those boundary edges, and builds a new wire loop for the trimmed face.
///
/// Non-planar faces are returned untrimmed: the original face ID is placed in
/// `trimmed_face` and no new topology is created.
///
/// # Errors
///
/// Returns [`BlendError::TrimmingFailure`] if the contact curve does not
/// produce exactly two boundary intersections, or if topology lookups fail.
/// Returns [`BlendError::Topology`] on arena errors.
#[allow(clippy::too_many_lines)]
pub fn trim_face(
    topo: &mut Topology,
    scope: &SplitScope,
    face_id: FaceId,
    contact_3d: &[Point3],
    contact_uv: &[(f64, f64)],
    keep: TrimKeep,
) -> Result<TrimResult, BlendError> {
    let face = topo.face(face_id)?;
    if !face.surface().is_planar() {
        log::warn!(
            "trim_face: non-planar surface ({}) on face {face_id:?} — returning untrimmed",
            face.surface().type_tag(),
        );
        return Ok(TrimResult {
            trimmed_face: face_id,
            new_edges: Vec::new(),
            new_vertices: Vec::new(),
            contact_edge: None,
        });
    }

    let surface = face.surface().clone();
    let reversed = face.is_reversed();
    let outer_wire_id = face.outer_wire();

    let outer_wire = topo.wire(outer_wire_id)?;
    let oriented_edges: Vec<OrientedEdge> = outer_wire.edges().to_vec();

    if contact_uv.len() < 2 {
        {
            if std::env::var("BK_TRIM_TRACE").is_ok() {
                log::warn!("TRIM-FAIL site1 face={face_id:?}");
            }
            return Err(BlendError::TrimmingFailure { face: face_id });
        }
    }

    let uv_start = contact_uv[0];
    let uv_end = contact_uv[contact_uv.len() - 1];

    // For each oriented edge, record (oriented_edge, start_point, end_point)
    // where "start" / "end" follow the orientation.
    let mut edge_data: Vec<(OrientedEdge, Point3, Point3)> =
        Vec::with_capacity(oriented_edges.len());
    for &oe in &oriented_edges {
        let edge = topo.edge(oe.edge())?;
        let start_vid = oe.oriented_start(edge);
        let end_vid = oe.oriented_end(edge);
        let start_pt = topo.vertex(start_vid)?.point();
        let end_pt = topo.vertex(end_vid)?.point();
        edge_data.push((oe, start_pt, end_pt));
    }

    // For a planar face we use a local 2D coordinate system derived from
    // the first two edge directions.
    let (origin, u_axis, v_axis) = plane_local_frame(&surface, &edge_data, face_id)?;

    let project = |pt: Point3| -> (f64, f64) {
        let d = pt - origin;
        (u_axis.dot(d), v_axis.dot(d))
    };

    // Convert contact line endpoints from the caller-provided UV to our
    // local frame. If the caller's UV already matches the plane's local
    // frame we use them directly; otherwise we re-project the 3D points.
    let (line_a, line_b) = if contact_3d.len() >= 2 {
        (
            project(contact_3d[0]),
            project(contact_3d[contact_3d.len() - 1]),
        )
    } else {
        (uv_start, uv_end)
    };

    let mut hits: Vec<BoundaryHit> = Vec::new();

    for (idx, &(_, start_pt, end_pt)) in edge_data.iter().enumerate() {
        let a1 = project(start_pt);
        let a2 = project(end_pt);

        if let Some(t) = line_segment_intersect_2d(a1, a2, line_a, line_b) {
            let pt = Point3::new(
                start_pt.x() + (end_pt.x() - start_pt.x()) * t,
                start_pt.y() + (end_pt.y() - start_pt.y()) * t,
                start_pt.z() + (end_pt.z() - start_pt.z()) * t,
            );
            hits.push(BoundaryHit {
                edge_idx: idx,
                t,
                point_3d: pt,
            });
        }
    }

    // A contact endpoint landing exactly on an existing boundary VERTEX
    // (a previous stripe's propagated split) registers on both incident
    // chords — one geometric crossing counted twice. Merge
    // position-coincident hits before judging the count.
    hits.sort_by(|a, b| {
        (a.edge_idx, a.t)
            .partial_cmp(&(b.edge_idx, b.t))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    hits.dedup_by(|b, a| (b.point_3d - a.point_3d).length() < 1e-6);
    if hits.len() > 1 && (hits[0].point_3d - hits[hits.len() - 1].point_3d).length() < 1e-6 {
        hits.pop();
    }

    // We expect exactly 2 hits for a convex planar face.
    if hits.len() != 2 {
        if std::env::var("BK_TRIM_TRACE").is_ok() {
            log::warn!(
                "TRIM-FAIL site2 face={face_id:?} hits={} contact ({line_a:?})->({line_b:?})",
                hits.len()
            );
            for h in &hits {
                log::warn!(
                    "TRIM-FAIL   hit edge_idx={} t={:.4} p={:?}",
                    h.edge_idx,
                    h.t,
                    h.point_3d
                );
            }
        }
        return Err(BlendError::TrimmingFailure { face: face_id });
    }

    // Order hits so that hit_a comes first in wire traversal order.
    // They are already ordered by edge_idx from the iteration above,
    // but if both hits are on the same edge we order by parameter.
    if hits[0].edge_idx > hits[1].edge_idx
        || (hits[0].edge_idx == hits[1].edge_idx && hits[0].t > hits[1].t)
    {
        hits.swap(0, 1);
    }

    let hit_a = &hits[0];
    let hit_b = &hits[1];

    // Both hits on one edge would need an intermediate va→vb sub-edge along
    // the original curve; v1 only handles hits on different edges. The
    // EdgeId comparison also rejects two hits on distinct wire positions of
    // a repeated (seam-style) edge: the second split_edge_at would re-split
    // the original edge that the first propagate_split already rewrote out
    // of every wire, leaving the second sub-edge pair orphaned. Bail before
    // the splits so no wires are mutated on the failure path.
    if hit_a.edge_idx == hit_b.edge_idx
        || edge_data[hit_a.edge_idx].0.edge() == edge_data[hit_b.edge_idx].0.edge()
    {
        {
            if std::env::var("BK_TRIM_TRACE").is_ok() {
                log::warn!("TRIM-FAIL site3 face={face_id:?}");
            }
            return Err(BlendError::TrimmingFailure { face: face_id });
        }
    }

    // Use the face plane normal and contact direction to determine left/right.
    let face_normal = match &surface {
        FaceSurface::Plane { normal, .. } => {
            if reversed {
                -*normal
            } else {
                *normal
            }
        }
        FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_)
        | FaceSurface::Nurbs(_) => return Err(BlendError::TrimmingFailure { face: face_id }),
    };

    let contact_dir = hit_b.point_3d - hit_a.point_3d;

    // Take a sample point from chain 1 to determine which side it is on.
    let sample_pt = edge_data
        .get(if hit_a.edge_idx + 1 < hit_b.edge_idx {
            hit_a.edge_idx + 1
        } else {
            hit_a.edge_idx
        })
        .map(|(_, s, _)| *s)
        .ok_or(BlendError::TrimmingFailure { face: face_id })?;

    let to_sample = sample_pt - hit_a.point_3d;
    let cross = contact_dir.cross(to_sample);
    let chain1_is_left = face_normal.dot(cross) > 0.0;

    let keep_side = match keep {
        TrimKeep::Side(side) => side,
        TrimKeep::AwayFrom(p) => {
            let p_is_left = face_normal.dot(contact_dir.cross(p - hit_a.point_3d)) > 0.0;
            if p_is_left {
                TrimSide::Right
            } else {
                TrimSide::Left
            }
        }
    };

    // The trimmed face keeps the face's holes, so each must lie wholly on
    // the kept side: one across the contact line cannot be trimmed this way,
    // and one beyond it would leave with the cut-off strip while its wall
    // stays in the solid. Checked before the splits, so a refusal leaves
    // every wire as it was.
    let across = face_normal
        .cross(contact_dir)
        .normalize()
        .map_err(|_| BlendError::TrimmingFailure { face: face_id })?;
    let keep_left = keep_side == TrimSide::Left;
    let holes = topo.face(face_id)?.inner_wires().to_vec();
    for &hole in &holes {
        let (mut left, mut right) = (false, false);
        for oe in topo.wire(hole)?.edges() {
            let (lo, hi) = edge_side_range(topo, oe.edge(), hit_a.point_3d, across)?;
            left |= hi > VERTEX_TOL;
            right |= lo < -VERTEX_TOL;
        }
        if left == right || left != keep_left {
            return Err(BlendError::TrimmingFailure { face: face_id });
        }
    }

    // Each hit either splits its oriented edge into two sub-edges, or —
    // when it lands on an existing boundary vertex (a previous stripe's
    // propagated split) — reuses that vertex outright: splitting at t=0/1
    // would mint a duplicate vertex and a zero-length sub-edge.
    let ends_a = resolve_hit_ends(topo, scope, edge_data[hit_a.edge_idx].0, hit_a)?;
    let ends_b = resolve_hit_ends(topo, scope, edge_data[hit_b.edge_idx].0, hit_b)?;
    let (va_id, vb_id) = (ends_a.vertex, ends_b.vertex);
    let (sub_a1, sub_a2) = (ends_a.pre, ends_a.post);
    let (sub_b1, sub_b2) = (ends_b.pre, ends_b.post);

    // The contact edge connects the two intersection vertices.
    // Its direction determines which side is "left" vs "right".
    let contact_edge_id = topo.add_edge(Edge::new(va_id, vb_id, EdgeCurve::Line));

    // The contact line divides the boundary edges into two chains:
    //   Chain 1: edges from hit_a to hit_b (in wire order)
    //   Chain 2: edges from hit_b to hit_a (wrapping around)
    // "Left" = chain 1 side, "Right" = chain 2 side (relative to
    // the contact direction va→vb and the face normal).

    let n_edges = edge_data.len();

    let mut chain1: Vec<OrientedEdge> = Vec::new();
    let mut chain2: Vec<OrientedEdge> = Vec::new();

    if let Some(oe) = sub_a2 {
        chain1.push(oe);
    }
    for i in (hit_a.edge_idx + 1)..hit_b.edge_idx {
        chain1.push(oriented_edges[i]);
    }
    if let Some(oe) = sub_b1 {
        chain1.push(oe);
    }

    if let Some(oe) = sub_b2 {
        chain2.push(oe);
    }
    for i in (hit_b.edge_idx + 1)..n_edges {
        chain2.push(oriented_edges[i]);
    }
    for i in 0..hit_a.edge_idx {
        chain2.push(oriented_edges[i]);
    }
    if let Some(oe) = sub_a1 {
        chain2.push(oe);
    }

    // chain1 runs va→…→vb, so the contact edge (va→vb) closes it REVERSED;
    // chain2 runs vb→…→va and closes with the contact edge forward.
    let (kept_chain, contact_forward) = match keep_side {
        TrimSide::Left => {
            if chain1_is_left {
                (chain1, false)
            } else {
                (chain2, true)
            }
        }
        TrimSide::Right => {
            if chain1_is_left {
                (chain2, true)
            } else {
                (chain1, false)
            }
        }
    };

    let mut loop_edges = kept_chain;
    loop_edges.push(OrientedEdge::new(contact_edge_id, contact_forward));

    let trimmed_wire =
        Wire::new(loop_edges, true).map_err(|_| BlendError::TrimmingFailure { face: face_id })?;
    let trimmed_wire_id = topo.add_wire(trimmed_wire);

    let mut trimmed_face = Face::new(trimmed_wire_id, holes, surface);
    if reversed {
        trimmed_face.set_reversed(true);
    }
    let trimmed_face_id = topo.add_face(trimmed_face);

    let mut new_edges = ends_a.minted_edges;
    new_edges.extend(ends_b.minted_edges);
    let mut new_vertices = Vec::new();
    new_vertices.extend(ends_a.minted_vertex);
    new_vertices.extend(ends_b.minted_vertex);

    Ok(TrimResult {
        trimmed_face: trimmed_face_id,
        new_edges,
        new_vertices,
        contact_edge: Some(contact_edge_id),
    })
}

/// Trim a planar face along a straight contact line, as [`trim_face`]
/// does, where the blended edge's end vertices `corners` may be inside
/// corners of the face.
///
/// At an inside (reflex) corner the face runs on past the blended edge's
/// end: an L's floor, the edge along the L's arm ending where the arm
/// meets the wider leg. The contact then ends inside the face, and the
/// contact line, run on to the boundary, would cut the wider leg off too.
/// There the face is trimmed back to the corner instead: its outline runs
/// from the corner to the contact's end and along the contact. Each corner
/// is matched to the contact end nearer it; a corner that is not an inside
/// corner of the face, or whose contact end lies on the face's boundary,
/// is trimmed as [`trim_face`] trims it.
///
/// # Errors
///
/// As [`trim_face`], and [`BlendError::TrimmingFailure`] if the contact
/// leaves the face before its end, or a hole lies in the strip cut off.
pub fn trim_face_to_corners(
    topo: &mut Topology,
    scope: &SplitScope,
    face_id: FaceId,
    contact_3d: &[Point3],
    contact_uv: &[(f64, f64)],
    keep: TrimKeep,
    corners: &[VertexId],
) -> Result<TrimResult, BlendError> {
    if let Some(result) = trim_to_inside_corners(topo, scope, face_id, contact_3d, corners)? {
        return Ok(result);
    }
    trim_face(topo, scope, face_id, contact_3d, contact_uv, keep)
}

/// The inside-corner trim of [`trim_face_to_corners`], or `None` where no
/// corner is an inside corner with its contact end off the boundary.
#[allow(clippy::too_many_lines)]
fn trim_to_inside_corners(
    topo: &mut Topology,
    scope: &SplitScope,
    face_id: FaceId,
    contact_3d: &[Point3],
    corners: &[VertexId],
) -> Result<Option<TrimResult>, BlendError> {
    let fail = || BlendError::TrimmingFailure { face: face_id };
    let face = topo.face(face_id)?;
    if !face.surface().is_planar() || contact_3d.len() < 2 || corners.is_empty() {
        return Ok(None);
    }
    let surface = face.surface().clone();
    let reversed = face.is_reversed();
    let outline = face.outer_wire();
    let holes = face.inner_wires().to_vec();
    // The wire through the blended edge's corners: the outline, or a hole
    // whose own edge is blended (a pocket's rim on the face round it).
    let through_corner = |wid: WireId| -> Result<bool, BlendError> {
        for oe in topo.wire(wid)?.edges() {
            let e = topo.edge(oe.edge())?;
            if corners.contains(&e.start()) || corners.contains(&e.end()) {
                return Ok(true);
            }
        }
        Ok(false)
    };
    let mut wire_id = outline;
    if !through_corner(outline)? {
        for &hole in &holes {
            if through_corner(hole)? {
                wire_id = hole;
                break;
            }
        }
    }
    let in_hole = wire_id != outline;
    let others: Vec<WireId> = std::iter::once(outline)
        .chain(holes.iter().copied())
        .filter(|&w| w != wire_id)
        .collect();
    let oriented_edges: Vec<OrientedEdge> = topo.wire(wire_id)?.edges().to_vec();
    let n = oriented_edges.len();
    let mut edge_data: Vec<(OrientedEdge, Point3, Point3)> = Vec::with_capacity(n);
    let mut starts: Vec<VertexId> = Vec::with_capacity(n);
    for &oe in &oriented_edges {
        let edge = topo.edge(oe.edge())?;
        let (sv, ev) = (oe.oriented_start(edge), oe.oriented_end(edge));
        starts.push(sv);
        edge_data.push((oe, topo.vertex(sv)?.point(), topo.vertex(ev)?.point()));
    }
    if n < 3 {
        return Ok(None);
    }
    let (origin, u_axis, v_axis) = plane_local_frame(&surface, &edge_data, face_id)?;
    let project = |pt: Point3| -> (f64, f64) {
        let d = pt - origin;
        (u_axis.dot(d), v_axis.dot(d))
    };
    let cross2 = |a: (f64, f64), b: (f64, f64)| a.0 * b.1 - a.1 * b.0;
    let sub2 = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0, a.1 - b.1);
    let chords: Vec<((f64, f64), (f64, f64))> = edge_data
        .iter()
        .map(|&(_, a, b)| (project(a), project(b)))
        .collect();
    let winding: f64 = chords.iter().map(|&(a, b)| cross2(a, b)).sum();
    let ends = [contact_3d[0], contact_3d[contact_3d.len() - 1]];
    let along = ends[1] - ends[0];
    let span = along.length();
    if span < CONTACT_END_TOL {
        return Ok(None);
    }

    // Each contact end's inside corner: the wire position whose edge starts
    // at it.
    let mut inside: [Option<usize>; 2] = [None, None];
    for &cv in corners {
        let Some(k) = starts.iter().position(|&v| v == cv) else {
            continue;
        };
        let (prev, next) = (&edge_data[(k + n - 1) % n], &edge_data[k]);
        let is_line = |oe: &OrientedEdge| {
            topo.edge(oe.edge())
                .is_ok_and(|e| matches!(e.curve(), EdgeCurve::Line))
        };
        if !is_line(&prev.0) || !is_line(&next.0) {
            continue;
        }
        let corner = topo.vertex(cv)?.point();
        let d_in = sub2(project(corner), project(prev.1));
        let d_out = sub2(project(next.2), project(corner));
        let turn = cross2(d_in, d_out);
        let scale = d_in.0.hypot(d_in.1) * d_out.0.hypot(d_out.1);
        // The outline's inside corner turns against its winding. A hole's
        // corner that turns with the hole's winding points into the face.
        let toward = if in_hole { -1.0 } else { 1.0 };
        if turn * winding.signum() * toward >= -1e-9 * scale {
            continue;
        }
        let j = usize::from((ends[1] - corner).length() < (ends[0] - corner).length());
        // A contact end on the boundary is trimmed the usual way.
        let p = project(ends[j]);
        let on_boundary = chords.iter().any(|&(a, b)| {
            let ab = sub2(b, a);
            let len2 = ab.0.madd(ab.0, ab.1 * ab.1);
            let t = if len2 > 0.0 {
                (sub2(p, a).0.madd(ab.0, sub2(p, a).1 * ab.1) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = (a.0 + ab.0 * t, a.1 + ab.1 * t);
            sub2(p, q).0.hypot(sub2(p, q).1) <= CONTACT_END_TOL
        });
        if !on_boundary {
            inside[j] = Some(k);
        }
    }
    if inside.iter().all(Option::is_none) {
        return Ok(None);
    }

    // A contact end not at an inside corner ends where the contact, run on
    // from the other end, first meets the boundary at or past it.
    let (a2, b2) = (project(ends[0]), project(ends[1]));
    let mut hits: Vec<BoundaryHit> = Vec::with_capacity(2);
    let mut contact_ends: [Point3; 2] = ends;
    for j in 0..2 {
        if let Some(k) = inside[j] {
            hits.push(BoundaryHit {
                edge_idx: k,
                t: 0.0,
                point_3d: edge_data[k].1,
            });
            continue;
        }
        let from = ends[1 - j];
        let dir = ends[j] - from;
        let mut best: Option<(f64, BoundaryHit)> = None;
        for (idx, &(_, sp, ep)) in edge_data.iter().enumerate() {
            let Some(t) = line_segment_intersect_2d(project(sp), project(ep), a2, b2) else {
                continue;
            };
            let pt = sp + (ep - sp) * t;
            let s = dir.dot(pt - from) / dir.dot(dir);
            if s > CONTACT_END_TOL / span && best.as_ref().is_none_or(|(b, _)| s < *b) {
                best = Some((
                    s,
                    BoundaryHit {
                        edge_idx: idx,
                        t,
                        point_3d: pt,
                    },
                ));
            }
        }
        let Some((s, hit)) = best else {
            return Err(fail());
        };
        if s < 1.0 - CONTACT_END_TOL / span {
            return Err(fail());
        }
        contact_ends[j] = hit.point_3d;
        hits.push(hit);
    }
    // The stretch from each inside corner to its contact end meets no
    // boundary edge but the two at the corner. An edge in line with it but
    // apart from it (the other end's set-back on a hole) does not meet it.
    for j in 0..2 {
        let Some(k) = inside[j] else { continue };
        let (c, p) = (project(edge_data[k].1), project(contact_ends[j]));
        for (idx, &(a, b)) in chords.iter().enumerate() {
            if idx == k || idx == (k + n - 1) % n {
                continue;
            }
            if flat_segment_distance(c, p, a, b) <= CONTACT_END_TOL {
                return Err(fail());
            }
        }
    }

    // Order the ends in wire order, as the trim does.
    let [ja, jb] = if (hits[1].edge_idx, hits[1].t) < (hits[0].edge_idx, hits[0].t) {
        [1, 0]
    } else {
        [0, 1]
    };
    let (hit_a, hit_b) = (&hits[ja], &hits[jb]);
    if hit_a.edge_idx == hit_b.edge_idx && inside[ja].is_none() && inside[jb].is_none() {
        return Err(fail());
    }

    // The chain cut off holds the blended edge, the edge at an inside
    // corner that runs along the contact.
    let parallel = |idx: usize| {
        let (_, sp, ep) = edge_data[idx];
        let d = ep - sp;
        (d.dot(along) / (d.length() * span)).abs()
    };
    let keep_chain1 = if let Some(k) = inside[ja] {
        parallel(k) < parallel((k + n - 1) % n)
    } else if let Some(k) = inside[jb] {
        parallel(k) > parallel((k + n - 1) % n)
    } else {
        return Err(fail());
    };

    let ends_a = resolve_hit_ends(topo, scope, edge_data[hit_a.edge_idx].0, hit_a)?;
    let ends_b = resolve_hit_ends(topo, scope, edge_data[hit_b.edge_idx].0, hit_b)?;
    let mut chain1: Vec<OrientedEdge> = Vec::new();
    let mut chain2: Vec<OrientedEdge> = Vec::new();
    chain1.extend(ends_a.post);
    chain1.extend((hit_a.edge_idx + 1..hit_b.edge_idx).map(|i| oriented_edges[i]));
    chain1.extend(ends_b.pre);
    chain2.extend(ends_b.post);
    chain2.extend((hit_b.edge_idx + 1..n).map(|i| oriented_edges[i]));
    chain2.extend((0..hit_a.edge_idx).map(|i| oriented_edges[i]));
    chain2.extend(ends_a.pre);
    if hit_a.edge_idx == hit_b.edge_idx {
        // Both on one edge: only an inside corner at its start and a hit on
        // it further on, which leaves chain 1 the piece between them.
        chain1 = ends_b.pre.into_iter().collect();
        chain2 = ends_b.post.into_iter().collect();
        chain2.extend((hit_b.edge_idx + 1..n).map(|i| oriented_edges[i]));
        chain2.extend((0..hit_a.edge_idx).map(|i| oriented_edges[i]));
    }

    let mut new_vertices = Vec::new();
    let mut new_edges = ends_a.minted_edges.clone();
    new_edges.extend(ends_b.minted_edges.iter().copied());
    new_vertices.extend(ends_a.minted_vertex);
    new_vertices.extend(ends_b.minted_vertex);
    // Each end's vertex on the contact, and the edge from an inside corner
    // to it.
    let mut contact_vertex = |end: &HitEnds, j: usize| -> (VertexId, Option<EdgeId>) {
        if inside[j].is_some() {
            let v = topo.add_vertex(Vertex::new(contact_ends[j], VERTEX_TOL));
            let e = topo.add_edge(Edge::new(end.vertex, v, EdgeCurve::Line));
            new_vertices.push(v);
            new_edges.push(e);
            (v, Some(e))
        } else {
            (end.vertex, None)
        }
    };
    let (pa, close_a) = contact_vertex(&ends_a, ja);
    let (pb, close_b) = contact_vertex(&ends_b, jb);
    let contact_edge_id = topo.add_edge(Edge::new(pa, pb, EdgeCurve::Line));

    // The kept chain closes back through the contact: chain 1 runs a to b
    // and returns b, contact, a; chain 2 runs b to a and returns a,
    // contact, b.
    let (mut loop_edges, dropped) = if keep_chain1 {
        (chain1, chain2)
    } else {
        (chain2, chain1)
    };
    if keep_chain1 {
        loop_edges.extend(close_b.map(|e| OrientedEdge::new(e, true)));
        loop_edges.push(OrientedEdge::new(contact_edge_id, false));
        loop_edges.extend(close_a.map(|e| OrientedEdge::new(e, false)));
    } else {
        loop_edges.extend(close_a.map(|e| OrientedEdge::new(e, true)));
        loop_edges.push(OrientedEdge::new(contact_edge_id, true));
        loop_edges.extend(close_b.map(|e| OrientedEdge::new(e, false)));
    }

    // No other wire may reach into the strip cut off: its outline is the
    // dropped chain closed through the contact. A wire that does either
    // crosses the new edges or lies wholly inside.
    let mut cut: Vec<(f64, f64)> = Vec::new();
    for oe in &dropped {
        let e = topo.edge(oe.edge())?;
        cut.push(project(topo.vertex(oe.oriented_start(e))?.point()));
    }
    let (first, second) = if keep_chain1 { (ja, jb) } else { (jb, ja) };
    cut.push(project(contact_ends[first]));
    cut.push(project(contact_ends[second]));
    let FaceSurface::Plane { normal, .. } = surface else {
        return Err(fail());
    };
    let mut new_segments = vec![(contact_ends[0], contact_ends[1])];
    for j in 0..2 {
        if let Some(k) = inside[j] {
            new_segments.push((edge_data[k].1, contact_ends[j]));
        }
    }
    for &wid in &others {
        for oe in topo.wire(wid)?.edges() {
            for &(s, e) in &new_segments {
                if edge_meets_segment(topo, oe.edge(), s, e, normal, &project)? {
                    return Err(fail());
                }
            }
        }
    }
    for &hole in &others {
        for oe in topo.wire(hole)?.edges() {
            let e = topo.edge(oe.edge())?;
            let (sp, ep) = (
                topo.vertex(e.start())?.point(),
                topo.vertex(e.end())?.point(),
            );
            let (t0, t1) = e.curve().domain_with_endpoints(sp, ep);
            let mid = e
                .curve()
                .evaluate_with_endpoints(f64::midpoint(t0, t1), sp, ep);
            if [sp, mid]
                .iter()
                .any(|&p| inside_polygon_2d(project(p), &cut))
            {
                return Err(fail());
            }
        }
    }

    let trimmed_wire = Wire::new(loop_edges, true).map_err(|_| fail())?;
    let trimmed_wire_id = topo.add_wire(trimmed_wire);
    let (outline, holes) = if in_hole {
        let holes = holes
            .iter()
            .map(|&w| if w == wire_id { trimmed_wire_id } else { w })
            .collect();
        (outline, holes)
    } else {
        (trimmed_wire_id, holes)
    };
    let mut trimmed_face = Face::new(outline, holes, surface);
    if reversed {
        trimmed_face.set_reversed(true);
    }
    let trimmed_face_id = topo.add_face(trimmed_face);
    Ok(Some(TrimResult {
        trimmed_face: trimmed_face_id,
        new_edges,
        new_vertices,
        contact_edge: Some(contact_edge_id),
    }))
}

/// Whether `p` lies inside the polygon `poly` (even-odd rule).
fn inside_polygon_2d(p: (f64, f64), poly: &[(f64, f64)]) -> bool {
    let mut inside = false;
    for (i, &a) in poly.iter().enumerate() {
        let b = poly[(i + 1) % poly.len()];
        if (a.1 > p.1) != (b.1 > p.1) && p.0 < a.0 + (b.0 - a.0) * (p.1 - a.1) / (b.1 - a.1) {
            inside = !inside;
        }
    }
    inside
}

/// The least and greatest of `across · (p - origin)` over an edge's points
/// `p`: their signed distance from the contact line through `origin`, whose
/// unit normal in the face's plane is `across`. It is linear in `p`, so a
/// line takes its extremes at its ends, a circle or ellipse arc at its ends
/// or where its sinusoid peaks inside the arc, and a NURBS curve lies within
/// its control points' values (their convex hull holds it while every
/// weight is positive; otherwise it is taken to reach every value).
fn edge_side_range(
    topo: &Topology,
    edge_id: EdgeId,
    origin: Point3,
    across: brepkit_math::vec::Vec3,
) -> Result<(f64, f64), BlendError> {
    let edge = topo.edge(edge_id)?;
    let sp = topo.vertex(edge.start())?.point();
    let ep = topo.vertex(edge.end())?.point();
    let side = |p: Point3| across.dot(p - origin);
    let span = |values: &mut dyn Iterator<Item = f64>| {
        values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), s| {
            (lo.min(s), hi.max(s))
        })
    };
    let arc = || edge.curve().domain_with_endpoints(sp, ep);
    Ok(match edge.curve() {
        EdgeCurve::Line => span(&mut [side(sp), side(ep)].into_iter()),
        EdgeCurve::Circle(c) => sinusoid_range(
            side(c.center()),
            (
                c.radius() * across.dot(c.u_axis()),
                c.radius() * across.dot(c.v_axis()),
            ),
            arc(),
        ),
        EdgeCurve::Ellipse(e) => sinusoid_range(
            side(e.center()),
            (
                e.semi_major() * across.dot(e.u_axis()),
                e.semi_minor() * across.dot(e.v_axis()),
            ),
            arc(),
        ),
        EdgeCurve::NurbsCurve(n) => {
            if n.weights().iter().all(|&w| w > 0.0) {
                span(&mut n.control_points().iter().map(|&p| side(p)))
            } else {
                (f64::NEG_INFINITY, f64::INFINITY)
            }
        }
    })
}

/// The range of `s0 + a cos t + b sin t` for `t` from `t0` to `t1`: its
/// values at the ends and at the peak and trough angles inside the span.
/// Whether the part of `curve` over `span` comes within `CONTACT_END_TOL` of
/// a segment from `s`, read along the segment's `across` and `along`
/// directions with `overlaps`: the part is split at its middle until each
/// piece's control box (which holds it, its weights positive) clears the
/// segment, or is too small to tell. A closed outline, whose whole box holds
/// any segment on its face, is read so piece by piece.
fn nurbs_meets_segment(
    curve: &brepkit_math::nurbs::curve::NurbsCurve,
    (t0, t1): (f64, f64),
    s: Point3,
    (across, along): (brepkit_math::vec::Vec3, brepkit_math::vec::Vec3),
    overlaps: &dyn Fn((f64, f64), (f64, f64)) -> bool,
) -> bool {
    use brepkit_math::nurbs::knot_ops::curve_split;
    use brepkit_math::traits::ParametricCurve;
    if curve.weights().iter().any(|&w| !(w.is_finite() && w > 0.0)) {
        return true;
    }
    let range = |piece: &brepkit_math::nurbs::curve::NurbsCurve, dir: brepkit_math::vec::Vec3| {
        piece
            .control_points()
            .iter()
            .map(|&p| dir.dot(p - s))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            })
    };
    // The edge's own span of its curve.
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    let (d0, d1) = ParametricCurve::domain(curve);
    let slack = 1e-9 * (d1 - d0);
    let mut span = curve.clone();
    if lo > d0 + slack {
        match curve_split(&span, lo) {
            Ok((_, rest)) => span = rest,
            Err(_) => return true,
        }
    }
    if hi < d1 - slack {
        match curve_split(&span, hi) {
            Ok((kept, _)) => span = kept,
            Err(_) => return true,
        }
    }
    let mut pending = vec![span];
    while let Some(piece) = pending.pop() {
        let (a, b) = (range(&piece, across), range(&piece, along));
        if !overlaps(a, b) {
            continue;
        }
        if (a.1 - a.0).hypot(b.1 - b.0) <= CONTACT_END_TOL || pending.len() > 4096 {
            return true;
        }
        let (p0, p1) = ParametricCurve::domain(&piece);
        match curve_split(&piece, f64::midpoint(p0, p1)) {
            Ok((first, second)) => {
                pending.push(first);
                pending.push(second);
            }
            Err(_) => return true,
        }
    }
    false
}

/// Whether a boundary edge of a plane face comes within `CONTACT_END_TOL`
/// of the segment `s`..`e` in that plane. A line is measured exactly. A
/// circle or an ellipse is split along its span until each piece's box in
/// the segment's frame clears the segment, or is too small to tell, and a
/// B-spline likewise by its pieces' control boxes.
fn edge_meets_segment(
    topo: &Topology,
    edge_id: EdgeId,
    s: Point3,
    e: Point3,
    normal: brepkit_math::vec::Vec3,
    project: &dyn Fn(Point3) -> (f64, f64),
) -> Result<bool, BlendError> {
    let length = (e - s).length();
    let along = (e - s) * (1.0 / length.max(f64::MIN_POSITIVE));
    let across = normal.cross(along);
    let overlaps = |(lo, hi): (f64, f64), (start, end): (f64, f64)| {
        lo <= CONTACT_END_TOL
            && hi >= -CONTACT_END_TOL
            && start <= length + CONTACT_END_TOL
            && end >= -CONTACT_END_TOL
    };
    let edge = topo.edge(edge_id)?;
    let sp = topo.vertex(edge.start())?.point();
    let ep = topo.vertex(edge.end())?.point();
    let conic = match edge.curve() {
        EdgeCurve::Line => {
            let gap = flat_segment_distance(project(s), project(e), project(sp), project(ep));
            return Ok(gap <= CONTACT_END_TOL);
        }
        EdgeCurve::Circle(c) => {
            Some((c.center(), c.u_axis() * c.radius(), c.v_axis() * c.radius()))
        }
        EdgeCurve::Ellipse(el) => Some((
            el.center(),
            el.u_axis() * el.semi_major(),
            el.v_axis() * el.semi_minor(),
        )),
        EdgeCurve::NurbsCurve(_) => None,
    };
    let Some((center, a_axis, b_axis)) = conic else {
        let EdgeCurve::NurbsCurve(curve) = edge.curve() else {
            return Ok(overlaps(
                edge_side_range(topo, edge_id, s, across)?,
                edge_side_range(topo, edge_id, s, along)?,
            ));
        };
        return Ok(nurbs_meets_segment(
            curve,
            edge.curve().domain_with_endpoints(sp, ep),
            s,
            (across, along),
            &overlaps,
        ));
    };
    let range = |dir: brepkit_math::vec::Vec3, span: (f64, f64)| {
        sinusoid_range(
            dir.dot(center - s),
            (dir.dot(a_axis), dir.dot(b_axis)),
            span,
        )
    };
    let reach = a_axis.length().max(b_axis.length());
    let mut pending = vec![edge.curve().domain_with_endpoints(sp, ep)];
    while let Some((t0, t1)) = pending.pop() {
        if !overlaps(range(across, (t0, t1)), range(along, (t0, t1))) {
            continue;
        }
        if (t1 - t0).abs() * reach <= CONTACT_END_TOL || pending.len() > 4096 {
            return Ok(true);
        }
        let mid = f64::midpoint(t0, t1);
        pending.push((t0, mid));
        pending.push((mid, t1));
    }
    Ok(false)
}

fn sinusoid_range(s0: f64, (a, b): (f64, f64), (t0, t1): (f64, f64)) -> (f64, f64) {
    use std::f64::consts::{PI, TAU};
    let (lo, hi) = if t1 >= t0 { (t0, t1) } else { (t1, t0) };
    if hi - lo >= TAU {
        let reach = a.hypot(b);
        return (s0 - reach, s0 + reach);
    }
    let at = |t: f64| a.madd(t.cos(), b.madd(t.sin(), s0));
    let mut range = (at(lo).min(at(hi)), at(lo).max(at(hi)));
    let peak = b.atan2(a);
    for t in [peak, peak + PI] {
        let t = lo + (t - lo).rem_euclid(TAU);
        if t <= hi {
            range = (range.0.min(at(t)), range.1.max(at(t)));
        }
    }
    range
}

/// How one boundary hit resolves: the vertex at the crossing plus the
/// boundary pieces before/after it in wire order (`None` when the hit sits
/// on the edge's own endpoint and no split is needed).
struct HitEnds {
    vertex: VertexId,
    pre: Option<OrientedEdge>,
    post: Option<OrientedEdge>,
    minted_vertex: Option<VertexId>,
    minted_edges: Vec<EdgeId>,
}

fn resolve_hit_ends(
    topo: &mut Topology,
    scope: &SplitScope,
    oe: OrientedEdge,
    hit: &BoundaryHit,
) -> Result<HitEnds, BlendError> {
    let edge = topo.edge(oe.edge())?;
    let (sv, ev) = (oe.oriented_start(edge), oe.oriented_end(edge));
    let sp = topo.vertex(sv)?.point();
    let ep = topo.vertex(ev)?.point();
    if (hit.point_3d - sp).length() < 1e-6 {
        return Ok(HitEnds {
            vertex: sv,
            pre: None,
            post: Some(oe),
            minted_vertex: None,
            minted_edges: Vec::new(),
        });
    }
    if (hit.point_3d - ep).length() < 1e-6 {
        return Ok(HitEnds {
            vertex: ev,
            pre: Some(oe),
            post: None,
            minted_vertex: None,
            minted_edges: Vec::new(),
        });
    }
    let v = topo.add_vertex(Vertex::new(hit.point_3d, VERTEX_TOL));
    let (s1, s2) = split_edge_at(topo, scope, &oe, v)?;
    Ok(HitEnds {
        vertex: v,
        pre: Some(s1),
        post: Some(s2),
        minted_vertex: Some(v),
        minted_edges: vec![s1.edge(), s2.edge()],
    })
}

/// Split an oriented boundary edge at a new vertex, producing two sub-edges.
///
/// Returns `(before, after)` as [`OrientedEdge`] values following the same
/// traversal direction as the input.
#[allow(clippy::redundant_pub_crate)]
pub(crate) fn split_edge_at(
    topo: &mut Topology,
    scope: &SplitScope,
    oe: &OrientedEdge,
    split_vertex: VertexId,
) -> Result<(OrientedEdge, OrientedEdge), BlendError> {
    let edge = topo.edge(oe.edge())?;
    let (s_v, e_v) = (edge.start(), edge.end());
    let curve = edge.curve().clone();

    // The sub-edges run in the edge's stored direction, so they keep its
    // sense along the curve: a circle's arc built against it would run the
    // long way round from the split.
    let e1_id = topo.add_edge(Edge::new(s_v, split_vertex, curve.clone()));
    let e2_id = topo.add_edge(Edge::new(split_vertex, e_v, curve));

    propagate_split(topo, scope, oe.edge(), true, e1_id, e2_id)?;

    if oe.is_forward() {
        Ok((
            OrientedEdge::new(e1_id, true),
            OrientedEdge::new(e2_id, true),
        ))
    } else {
        Ok((
            OrientedEdge::new(e2_id, false),
            OrientedEdge::new(e1_id, false),
        ))
    }
}

/// Split an oriented boundary edge at a vertex, assigning each sub-edge its
/// properly TRIMMED sub-curve (for curved edges, where re-anchoring
/// endpoints alone would leave both halves spanning the full stored curve).
///
/// `left`/`right` are the stored-direction sub-curves from `curve_split`.
#[allow(clippy::redundant_pub_crate)]
pub(crate) fn split_edge_at_with_curves(
    topo: &mut Topology,
    scope: &SplitScope,
    oe: &OrientedEdge,
    split_vertex: VertexId,
    left: brepkit_math::nurbs::curve::NurbsCurve,
    right: brepkit_math::nurbs::curve::NurbsCurve,
) -> Result<(OrientedEdge, OrientedEdge), BlendError> {
    let edge = topo.edge(oe.edge())?;
    let (s_v, e_v) = (edge.start(), edge.end());
    let e1_id = topo.add_edge(Edge::new(s_v, split_vertex, EdgeCurve::NurbsCurve(left)));
    let e2_id = topo.add_edge(Edge::new(split_vertex, e_v, EdgeCurve::NurbsCurve(right)));
    propagate_split(topo, scope, oe.edge(), true, e1_id, e2_id)?;
    if oe.is_forward() {
        Ok((
            OrientedEdge::new(e1_id, true),
            OrientedEdge::new(e2_id, true),
        ))
    } else {
        Ok((
            OrientedEdge::new(e2_id, false),
            OrientedEdge::new(e1_id, false),
        ))
    }
}

/// Rewrite every wire referencing the split edge to use its two sub-edges.
///
/// A boundary edge crossed by a contact curve is usually shared with a
/// neighbor face that is not itself trimmed (a cap or rim face). Rebuilding
/// only the trimmed face's wire would leave that neighbor referencing the
/// old unsplit edge: the kept sub-edge and the stale edge each end up used
/// by a single face, opening the shell along the shared span.
///
/// `split_forward` is the traversal direction the sub-edges were built in:
/// `e1` runs oriented-start→vertex and `e2` vertex→oriented-end for an
/// occurrence with that orientation; an opposite occurrence traverses
/// `e2` then `e1`, both reversed.
fn propagate_split(
    topo: &mut Topology,
    scope: &SplitScope,
    old_edge: EdgeId,
    split_forward: bool,
    e1: EdgeId,
    e2: EdgeId,
) -> Result<(), BlendError> {
    let mut updates: Vec<(WireId, Vec<OrientedEdge>, bool)> = Vec::new();
    for wid in scope.wires(topo) {
        let wire = topo.wire(wid)?;
        if !wire.edges().iter().any(|oe| oe.edge() == old_edge) {
            continue;
        }
        let mut new_edges: Vec<OrientedEdge> = Vec::with_capacity(wire.edges().len() + 1);
        for oe in wire.edges() {
            if oe.edge() == old_edge {
                if oe.is_forward() == split_forward {
                    new_edges.push(OrientedEdge::new(e1, true));
                    new_edges.push(OrientedEdge::new(e2, true));
                } else {
                    new_edges.push(OrientedEdge::new(e2, false));
                    new_edges.push(OrientedEdge::new(e1, false));
                }
            } else {
                new_edges.push(*oe);
            }
        }
        updates.push((wid, new_edges, wire.is_closed()));
    }
    for (wid, edges, closed) in updates {
        *topo.wire_mut(wid)? = Wire::new(edges, closed)?;
    }
    // Drop registry pcurves keyed by the now-unreferenced edge so per-face
    // enumeration (pcurves_for_face) cannot pick up a stale full-span entry.
    // The sub-edges deliberately get none: downstream consumers regenerate
    // lazily (boolean assembly) or fall back to direct surface projection
    // (tessellation), matching every other edge the blend engine creates.
    // A face out of scope keeps the edge whole, and so keeps its pcurve.
    let on_edge: Vec<FaceId> = topo
        .pcurves()
        .pcurves_for_edge(old_edge)
        .into_iter()
        .map(|(fid, _)| fid)
        .collect();
    for fid in on_edge {
        let face = topo.face(fid)?;
        let mut still_used = false;
        for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            still_used |= topo
                .wire(wire)?
                .edges()
                .iter()
                .any(|oe| oe.edge() == old_edge);
        }
        if !still_used {
            topo.pcurves_mut().remove(old_edge, fid);
        }
    }
    Ok(())
}

/// Compute a local 2D coordinate frame for a planar face.
///
/// Returns `(origin, u_axis, v_axis)` where `origin` is the first vertex
/// position and `u_axis`, `v_axis` span the plane.
fn plane_local_frame(
    surface: &FaceSurface,
    edge_data: &[(OrientedEdge, Point3, Point3)],
    face_id: FaceId,
) -> Result<(Point3, brepkit_math::vec::Vec3, brepkit_math::vec::Vec3), BlendError> {
    use brepkit_math::vec::Vec3;

    let normal = match surface {
        FaceSurface::Plane { normal, .. } => *normal,
        FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_)
        | FaceSurface::Nurbs(_) => return Err(BlendError::TrimmingFailure { face: face_id }),
    };

    let origin = edge_data
        .first()
        .map(|(_, pt, _)| *pt)
        .ok_or(BlendError::TrimmingFailure { face: face_id })?;

    // U-axis: direction along first edge.
    let first_dir = edge_data[0].2 - edge_data[0].1;
    let u_axis = first_dir.normalize().unwrap_or(Vec3::new(1.0, 0.0, 0.0));

    // V-axis: normal × u to complete a right-handed frame.
    let v_axis = normal
        .cross(u_axis)
        .normalize()
        .unwrap_or(Vec3::new(0.0, 1.0, 0.0));

    Ok((origin, u_axis, v_axis))
}

/// Test if two 2D line segments intersect (both constrained to `[0,1]`).
///
/// Used only in tests; production code uses [`line_segment_intersect_2d`].
#[cfg(test)]
fn segment_intersect_2d(
    a1: (f64, f64),
    a2: (f64, f64),
    b1: (f64, f64),
    b2: (f64, f64),
) -> Option<f64> {
    let dx_a = a2.0 - a1.0;
    let dy_a = a2.1 - a1.1;
    let dx_b = b2.0 - b1.0;
    let dy_b = b2.1 - b1.1;

    let denom = dx_a * dy_b - dy_a * dx_b;

    // Parallel or degenerate segments.
    if denom.abs() < PARAM_TOL {
        return None;
    }

    let dx_ab = b1.0 - a1.0;
    let dy_ab = b1.1 - a1.1;

    let t = (dx_ab * dy_b - dy_ab * dx_b) / denom;
    let u = (dx_ab * dy_a - dy_ab * dx_a) / denom;

    // Both parameters must be in [0, 1] for a proper crossing.
    // Use a small tolerance to catch intersections at edge endpoints.
    let valid_range = -PARAM_TOL..=(1.0 + PARAM_TOL);
    if valid_range.contains(&t) && valid_range.contains(&u) {
        Some(t.clamp(0.0, 1.0))
    } else {
        None
    }
}

/// Intersect an infinite line through `(b1→b2)` with segment `(a1→a2)`.
///
/// The segment parameter `t` on `a` is constrained to `[0, 1]`, but the
/// line parameter `u` on `b` is unconstrained. This is needed for contact
/// line trimming where the contact line extends beyond the face boundary.
///
/// Returns `Some(t)` on segment `a` if the crossing exists.
fn line_segment_intersect_2d(
    a1: (f64, f64),
    a2: (f64, f64),
    b1: (f64, f64),
    b2: (f64, f64),
) -> Option<f64> {
    let dx_a = a2.0 - a1.0;
    let dy_a = a2.1 - a1.1;
    let dx_b = b2.0 - b1.0;
    let dy_b = b2.1 - b1.1;

    let denom = dx_a * dy_b - dy_a * dx_b;

    // Parallel or degenerate.
    if denom.abs() < PARAM_TOL {
        return None;
    }

    let dx_ab = b1.0 - a1.0;
    let dy_ab = b1.1 - a1.1;

    let t = (dx_ab * dy_b - dy_ab * dx_b) / denom;
    // u is unconstrained — the contact line extends infinitely.

    // Only constrain t (the segment parameter).
    let valid_range = -PARAM_TOL..=(1.0 + PARAM_TOL);
    if valid_range.contains(&t) {
        Some(t.clamp(0.0, 1.0))
    } else {
        None
    }
}

// ===========================================================================
// General trimmer (planar + non-planar)
// ===========================================================================

/// Trim a face along a 3D contact curve, handling planar and parametric
/// surfaces.
///
/// Planar faces use their local frame; every other supported face uses its
/// native UV parameterization. Projection and arrangement failures are
/// reported to the caller: a fillet must never publish an untrimmed
/// non-planar support face.
///
/// # Errors
/// Returns [`BlendError::TrimmingFailure`] on topology, projection, or
/// intersection errors.
///
#[allow(clippy::too_many_lines)]
pub fn trim_face_general(
    topo: &mut Topology,
    scope: &SplitScope,
    face_id: FaceId,
    contact_3d: &[Point3],
    keep: TrimKeep,
) -> Result<TrimResult, BlendError> {
    if contact_3d.len() < 2 {
        {
            if std::env::var("BK_TRIM_TRACE").is_ok() {
                log::warn!("TRIM-FAIL site4 face={face_id:?}");
            }
            return Err(BlendError::TrimmingFailure { face: face_id });
        }
    }

    let face = topo.face(face_id)?;
    let surface = face.surface().clone();

    // Planar path: construct UV from plane frame and delegate
    if let FaceSurface::Plane { normal, d } = &surface {
        let arbitrary = if normal.x().abs() < 0.9 {
            brepkit_math::vec::Vec3::new(1.0, 0.0, 0.0)
        } else {
            brepkit_math::vec::Vec3::new(0.0, 1.0, 0.0)
        };
        let u_axis = normal.cross(arbitrary);
        let u_len = u_axis.length();
        if u_len < 1e-12 {
            return Ok(untrimmed_result(face_id));
        }
        let u_axis = u_axis * (1.0 / u_len);
        let v_axis = normal.cross(u_axis);

        // Origin: any point on the plane
        let origin = *normal * *d;

        let contact_uv: Vec<(f64, f64)> = contact_3d
            .iter()
            .map(|p| {
                let rel = brepkit_math::vec::Vec3::new(
                    p.x() - origin.x(),
                    p.y() - origin.y(),
                    p.z() - origin.z(),
                );
                (rel.dot(u_axis), rel.dot(v_axis))
            })
            .collect();

        return trim_face(topo, scope, face_id, contact_3d, &contact_uv, keep);
    }

    // Non-planar path: project to UV space. NURBS projection has a total
    // API with a midpoint fallback, so validate every projection by its
    // surface round trip before accepting it.
    let project = |point: Point3| -> Result<(f64, f64), BlendError> {
        let uv = surface
            .project_point(point)
            .ok_or(BlendError::TrimmingFailure { face: face_id })?;
        let evaluated = surface
            .evaluate(uv.0, uv.1)
            .ok_or(BlendError::TrimmingFailure { face: face_id })?;
        if !uv.0.is_finite() || !uv.1.is_finite() || (evaluated - point).length() > 1e-5 {
            return Err(BlendError::TrimmingFailure { face: face_id });
        }
        Ok(uv)
    };
    let (mut uv_s, mut uv_e) = (
        project(contact_3d[0])?,
        project(contact_3d[contact_3d.len() - 1])?,
    );

    let face = topo.face(face_id)?;
    let reversed = face.is_reversed();
    let outer_wire_id = face.outer_wire();
    let outer_wire = topo.wire(outer_wire_id)?;
    let oriented_edges: Vec<OrientedEdge> = outer_wire.edges().to_vec();

    #[allow(clippy::type_complexity)]
    let mut edge_data_uv: Vec<(OrientedEdge, Point3, Point3, (f64, f64), (f64, f64))> =
        Vec::with_capacity(oriented_edges.len());
    for &oe in &oriented_edges {
        let edge = topo.edge(oe.edge())?;
        let (s3, e3) = if oe.is_forward() {
            (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            )
        } else {
            (
                topo.vertex(edge.end())?.point(),
                topo.vertex(edge.start())?.point(),
            )
        };
        let s_uv = project(s3)?;
        let e_uv = project(e3)?;
        edge_data_uv.push((oe, s3, e3, s_uv, e_uv));
    }

    // Analytic surfaces wrap their angular parameter at the seam. Unwrap U
    // along the source wire so a seam-crossing face remains one UV chart.
    if let Some(period) = surface_u_period(&surface) {
        let align = |u: f64, reference: f64| u - period * ((u - reference) / period).round();
        let mut prev_u = edge_data_uv[0].3.0;
        for (_, _, _, s_uv, e_uv) in &mut edge_data_uv {
            s_uv.0 = align(s_uv.0, prev_u);
            e_uv.0 = align(e_uv.0, s_uv.0);
            prev_u = e_uv.0;
        }
        let mid_u = edge_data_uv
            .iter()
            .map(|(_, _, _, s_uv, _)| s_uv.0)
            .sum::<f64>()
            / edge_data_uv.len() as f64;
        uv_s.0 = align(uv_s.0, mid_u);
        uv_e.0 = align(uv_e.0, uv_s.0);
    }

    let mut hits: Vec<BoundaryHit> = Vec::new();
    for (edge_idx, (_oe, s3, e3, s_uv, e_uv)) in edge_data_uv.iter().enumerate() {
        if let Some(t) = line_segment_intersect_2d(*s_uv, *e_uv, uv_s, uv_e) {
            let point_3d = *s3 + (*e3 - *s3) * t;
            hits.push(BoundaryHit {
                edge_idx,
                t,
                point_3d,
            });
        }
    }

    // A contact endpoint landing exactly on an existing boundary VERTEX
    // (a previous stripe's propagated split) registers on both incident
    // chords — one geometric crossing counted twice. Merge
    // position-coincident hits before judging the count.
    hits.sort_by(|a, b| {
        (a.edge_idx, a.t)
            .partial_cmp(&(b.edge_idx, b.t))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    hits.dedup_by(|b, a| (b.point_3d - a.point_3d).length() < 1e-6);
    if hits.len() > 1 && (hits[0].point_3d - hits[hits.len() - 1].point_3d).length() < 1e-6 {
        hits.pop();
    }

    if hits.len() != 2 {
        if std::env::var("BK_TRIM_TRACE").is_ok() {
            log::warn!("TRIM-TRACE face={face_id:?} contact ({uv_s:?})->({uv_e:?})");
            for (i, (_, _, _, s_uv, e_uv)) in edge_data_uv.iter().enumerate() {
                let hit = hits.iter().find(|h| h.edge_idx == i).map(|h| h.t);
                log::warn!("TRIM-TRACE   chord[{i}] ({s_uv:?})->({e_uv:?}) hit={hit:?}");
            }
        }
        log::warn!(
            "trim_face_general: expected 2 boundary hits, got {} for face {face_id:?}",
            hits.len()
        );
        return Err(BlendError::TrimmingFailure { face: face_id });
    }

    // Sort hits by edge index (to process in wire order)
    hits.sort_by_key(|h| (h.edge_idx, (h.t * 1e10) as i64));

    let hit_a = &hits[0];
    let hit_b = &hits[1];

    // Build the trimmed wire loop: walk the boundary, replacing split edges,
    // inserting the contact edge at the appropriate point.
    let idx_a = hit_a.edge_idx;
    let idx_b = hit_b.edge_idx;

    let oe_a = edge_data_uv[idx_a].0;
    let oe_b = edge_data_uv[idx_b].0;

    // Same wire position, or two positions of a repeated (seam-style) edge:
    // the second split would re-split the edge the first propagate_split
    // already rewrote out of every wire. Bail before any mutation.
    if idx_a == idx_b || oe_a.edge() == oe_b.edge() {
        {
            if std::env::var("BK_TRIM_TRACE").is_ok() {
                log::warn!("TRIM-FAIL site5 face={face_id:?}");
            }
            return Err(BlendError::TrimmingFailure { face: face_id });
        }
    }

    let ends_a = resolve_hit_ends(topo, scope, oe_a, hit_a)?;
    let ends_b = resolve_hit_ends(topo, scope, oe_b, hit_b)?;
    let (va, vb) = (ends_a.vertex, ends_b.vertex);

    let contact_eid = topo.add_edge(Edge::new(va, vb, EdgeCurve::Line));

    // Build "left" side wire: edges from idx_a..idx_b + contact edge.
    // Split sub-edges are created in traversal order, so they use
    // forward=true; endpoint hits contribute the whole original edge on
    // one side and nothing on the other. Existing boundary edges keep
    // their original orientation.
    let mut left_edges: Vec<OrientedEdge> = Vec::new();
    if let Some(oe) = ends_a.post {
        left_edges.push(oe);
    }
    for i in (idx_a + 1)..idx_b {
        left_edges.push(oriented_edges[i]);
    }
    if let Some(oe) = ends_b.pre {
        left_edges.push(oe);
    }
    left_edges.push(OrientedEdge::new(contact_eid, false));

    let mut right_edges: Vec<OrientedEdge> = Vec::new();
    if let Some(oe) = ends_b.post {
        right_edges.push(oe);
    }
    let n = oriented_edges.len();
    for i in 1..(n - (idx_b - idx_a)) {
        let idx = (idx_b + i) % n;
        right_edges.push(oriented_edges[idx]);
    }
    if let Some(oe) = ends_a.pre {
        right_edges.push(oe);
    }
    right_edges.push(OrientedEdge::new(contact_eid, true));

    let keep_side = match keep {
        TrimKeep::Side(side) => side,
        TrimKeep::AwayFrom(p) => {
            // The side test is local to hit_a, so a curved surface's normal
            // AT the hit serves the same role the plane normal does.
            let raw_normal = match &surface {
                FaceSurface::Plane { normal, .. } => *normal,
                _ => match surface.project_point(hit_a.point_3d) {
                    Some((u, v)) => surface.normal(u, v),
                    None => return Err(BlendError::TrimmingFailure { face: face_id }),
                },
            };
            let face_normal = if reversed { -raw_normal } else { raw_normal };
            let contact_dir = hit_b.point_3d - hit_a.point_3d;
            let left_sample = (idx_a..idx_b).rev().find_map(|i| {
                let oe = oriented_edges[i];
                let e = topo.edge(oe.edge()).ok()?;
                let vid = if oe.is_forward() { e.end() } else { e.start() };
                let q = topo.vertex(vid).ok()?.point();
                let side = face_normal.dot(contact_dir.cross(q - hit_a.point_3d));
                (side.abs() > 1e-12).then_some(side > 0.0)
            });
            let Some(left_chain_is_left) = left_sample else {
                {
                    if std::env::var("BK_TRIM_TRACE").is_ok() {
                        log::warn!("TRIM-FAIL site6 face={face_id:?}");
                    }
                    return Err(BlendError::TrimmingFailure { face: face_id });
                }
            };
            let p_is_left = face_normal.dot(contact_dir.cross(p - hit_a.point_3d)) > 0.0;
            if p_is_left == left_chain_is_left {
                TrimSide::Right
            } else {
                TrimSide::Left
            }
        }
    };
    let (keep_edges, _contact_forward) = match keep_side {
        TrimSide::Left => (left_edges, false),
        TrimSide::Right => (right_edges, true),
    };

    if keep_edges.is_empty() {
        return Ok(untrimmed_result(face_id));
    }

    let new_wire = Wire::new(keep_edges, true)?;
    let new_wire_id = topo.add_wire(new_wire);

    // Preserve inner wires from the original face
    let face = topo.face(face_id)?;
    let inner_wires = face.inner_wires().to_vec();
    let mut new_face = Face::new(new_wire_id, inner_wires, surface);
    new_face.set_reversed(reversed);
    let new_face_id = topo.add_face(new_face);

    Ok(TrimResult {
        trimmed_face: new_face_id,
        new_edges: {
            let mut v = ends_a.minted_edges;
            v.extend(ends_b.minted_edges);
            v
        },
        new_vertices: ends_a
            .minted_vertex
            .into_iter()
            .chain(ends_b.minted_vertex)
            .collect(),
        contact_edge: Some(contact_eid),
    })
}

/// Create an untrimmed result (face returned as-is).
fn untrimmed_result(face_id: FaceId) -> TrimResult {
    TrimResult {
        trimmed_face: face_id,
        new_edges: Vec::new(),
        new_vertices: Vec::new(),
        contact_edge: None,
    }
}

/// One restriction consumed atomically by the parametric UV batch builder.
#[derive(Debug, Clone)]
pub struct ParametricRestriction {
    /// Sampled points of the contact curve, in traversal order.
    pub contact_3d: Vec<Point3>,
    /// Side of the restriction retained in the result.
    pub keep: TrimKeep,
    /// Exact contact geometry, when available.
    pub curve: Option<EdgeCurve>,
    /// Exact contact pcurve on the support face, when available.
    pub pcurve: Option<brepkit_topology::pcurve::PCurve>,
    /// Ordered source boundary edges replaced by this contact.
    ///
    /// An empty list selects the general UV-arrangement path. Fillet contours
    /// populate this list so a support wire can be reconstructed from its
    /// immutable source boundary without inferring junction ownership from
    /// geometric intersections.
    pub source_edges: Vec<EdgeId>,
}

impl ParametricRestriction {
    /// Construct a line restriction from sampled contact points.
    #[must_use]
    pub fn new(contact_3d: Vec<Point3>, keep: TrimKeep) -> Self {
        Self {
            contact_3d,
            keep,
            curve: None,
            pcurve: None,
            source_edges: Vec::new(),
        }
    }
}

/// Legacy name retained for the BK4 planar API; it is the same data contract,
/// not a separate trimming algorithm.
pub type PlanarRestriction = ParametricRestriction;

/// Result of one atomic parametric support-face reconstruction.
#[derive(Debug, Clone)]
pub struct BatchTrimResult {
    /// Replacement for the requested source face.
    pub trimmed_face: FaceId,
    /// Contact edges in restriction order: each contact's first piece.
    pub contact_edges: Vec<EdgeId>,
    /// Each contact's edges in restriction order, along the contact: one
    /// edge, or two where an open contact crosses its periodic face's own
    /// seam and the face's wire runs on round the seam between them.
    pub contact_pieces: Vec<Vec<EdgeId>>,
    /// Edges copied from source boundaries and contact edges.
    pub new_edges: Vec<EdgeId>,
    /// Vertices minted at arrangement intersections.
    pub new_vertices: Vec<VertexId>,
    /// Copy-on-write replacements for other incident result faces.
    pub incident_replacements: Vec<(FaceId, FaceId)>,
}

#[derive(Clone)]
struct BatchSegment {
    a: usize,
    b: usize,
    edge: EdgeId,
}
/// Rebuild one parametric face from all restrictions in one UV arrangement.
///
/// The source wires are read-only. Boundary edges are split once, and any
/// source neighbour that needs one of those pieces receives a cloned result
/// face. A projection/arrangement failure is returned to the caller.
type BatchWireEdges = Vec<(OrientedEdge, Vec<(f64, usize)>)>;

fn batch_node_for_point(
    topo: &mut Topology,
    nodes: &mut Vec<((f64, f64), Point3, VertexId)>,
    node_for_vertex: &mut std::collections::HashMap<VertexId, usize>,
    q: (f64, f64),
    point: Point3,
    vertex: Option<VertexId>,
) -> usize {
    if let Some(vtx) = vertex
        && let Some(&n) = node_for_vertex.get(&vtx)
    {
        return n;
    }
    if let Some((n, _)) = nodes
        .iter()
        .enumerate()
        .find(|(_, (old, _, _))| (old.0 - q.0).hypot(old.1 - q.1) < 1e-7)
    {
        if let Some(vtx) = vertex {
            node_for_vertex.insert(vtx, n);
        }
        return n;
    }
    let vtx = vertex.unwrap_or_else(|| topo.add_vertex(Vertex::new(point, VERTEX_TOL)));
    let n = nodes.len();
    nodes.push((q, point, vtx));
    if let Some(old) = vertex {
        node_for_vertex.insert(old, n);
    }
    n
}
/// Preserve an edge carrier's native parameter span when creating an
/// arrangement piece. NURBS carriers are exactly knot-split; analytic
/// carriers retain their geometry and derive the trimmed domain from their
/// endpoint vertices.
pub fn edge_curve_for_span(
    curve: &EdgeCurve,
    curve_t0: f64,
    curve_t1: f64,
) -> Result<EdgeCurve, BlendError> {
    let EdgeCurve::NurbsCurve(source) = curve else {
        return Ok(curve.clone());
    };
    let (d0, d1) = source.domain();
    let eps = (d1 - d0).abs() * 1e-10;
    if (curve_t0 - d0).abs() <= eps && (curve_t1 - d1).abs() <= eps {
        return Ok(curve.clone());
    }
    let (lo, hi) = (curve_t0.min(curve_t1), curve_t0.max(curve_t1));
    if lo < d0 - eps || hi > d1 + eps || (hi - lo) <= eps {
        return Err(BlendError::Math(
            brepkit_math::MathError::ParameterOutOfRange {
                value: lo,
                min: d0,
                max: d1,
            },
        ));
    }
    let mut span = source.clone();
    if lo > d0 + eps {
        span = brepkit_math::nurbs::knot_ops::curve_split(&span, lo)?.1;
    }
    if hi < d1 - eps {
        span = brepkit_math::nurbs::knot_ops::curve_split(&span, hi)?.0;
    }
    if curve_t0 <= curve_t1 {
        return Ok(EdgeCurve::NurbsCurve(span));
    }
    let (a, b) = span.domain();
    let knots = span.knots().iter().rev().map(|&u| a + b - u).collect();
    let control_points = span.control_points().iter().rev().copied().collect();
    let weights = span.weights().iter().rev().copied().collect();
    Ok(EdgeCurve::NurbsCurve(
        brepkit_math::nurbs::curve::NurbsCurve::new(span.degree(), knots, control_points, weights)?,
    ))
}

/// The parameter within `step` of `around`, and within `span`, where
/// `reading` is least. It is refined until the bracket stops shrinking: a
/// parameter error on a line grows with the line's length, and a contact's
/// end must meet the edge within 1e-6 however long the edge is.
fn refined_minimum(
    reading: impl Fn(f64) -> f64,
    around: f64,
    step: f64,
    (low, high): (f64, f64),
) -> f64 {
    let mut lo = (around - step.abs()).clamp(low, high);
    let mut hi = (around + step.abs()).clamp(low, high);
    for _ in 0..200 {
        if hi - lo <= f64::EPSILON * lo.abs().max(hi.abs()).max(1.0) {
            break;
        }
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if reading(m1) < reading(m2) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    0.5 * (lo + hi)
}

/// A spline edge spanning `t0` to `t1` of `curve`, split at `t`: the piece
/// before the split and the piece after it, each running the edge's way,
/// moved to meet at `point` (a contact's end off the edge, within a file's
/// tolerance of it). `None` where a piece cannot be cut.
fn spline_pieces_meeting_at(
    curve: &EdgeCurve,
    (t0, t, t1): (f64, f64, f64),
    point: Point3,
) -> Option<(
    brepkit_math::nurbs::curve::NurbsCurve,
    brepkit_math::nurbs::curve::NurbsCurve,
)> {
    let (EdgeCurve::NurbsCurve(before), EdgeCurve::NurbsCurve(after)) = (
        edge_curve_for_span(curve, t0, t).ok()?,
        edge_curve_for_span(curve, t, t1).ok()?,
    ) else {
        return None;
    };
    // Each piece is clamped where it was cut, so it passes through its end
    // control point there.
    let moved = |piece: &brepkit_math::nurbs::curve::NurbsCurve, at_end: bool| {
        let mut control_points = piece.control_points().to_vec();
        let index = if at_end {
            control_points.len().checked_sub(1)?
        } else {
            0
        };
        *control_points.get_mut(index)? = point;
        brepkit_math::nurbs::curve::NurbsCurve::new(
            piece.degree(),
            piece.knots().to_vec(),
            control_points,
            piece.weights().to_vec(),
        )
        .ok()
    };
    Some((moved(&before, true)?, moved(&after, false)?))
}

/// The closed `spline` of an edge from and to `vertex`, split at `t`: the
/// piece from the vertex to the split, `point`, and the piece on from there
/// back to the vertex, wherever along the spline the vertex lies.
fn closed_spline_pieces(
    spline: &brepkit_math::nurbs::curve::NurbsCurve,
    vertex: Point3,
    t: f64,
    point: Point3,
) -> Result<
    (
        brepkit_math::nurbs::curve::NurbsCurve,
        brepkit_math::nurbs::curve::NurbsCurve,
    ),
    BlendError,
> {
    let (t0, t1) = spline.domain();
    let from = brepkit_math::nurbs::projection::project_point_to_curve(spline, vertex, 1e-9)?
        .parameter
        .clamp(t0, t1);
    let turned = crate::builder_utils::rotated(spline, from)?;
    let (a, b) = turned.domain();
    let t = if t < a { t + (t1 - t0) } else { t };
    spline_pieces_meeting_at(&EdgeCurve::NurbsCurve(turned), (a, t, b), point).ok_or_else(|| {
        BlendError::PlanningFailure {
            reason: "a closed edge a round's contact splits cannot be cut there".into(),
        }
    })
}

fn mapped_surface_uv(
    surface: &FaceSurface,
    point: Point3,
    face_id: FaceId,
    allowance: f64,
) -> Result<(f64, f64), BlendError> {
    if let FaceSurface::Plane { normal, d } = surface {
        let reference = if normal.x().abs() < 0.9 {
            brepkit_math::vec::Vec3::new(1.0, 0.0, 0.0)
        } else {
            brepkit_math::vec::Vec3::new(0.0, 1.0, 0.0)
        };
        let u = normal
            .cross(reference)
            .normalize()
            .map_err(|_| BlendError::TrimmingFailure { face: face_id })?;
        let v = normal.cross(u);
        let origin = Point3::new(normal.x() * d, normal.y() * d, normal.z() * d);
        let offset = point - origin;
        let residual = normal.dot(brepkit_math::vec::Vec3::new(
            point.x(),
            point.y(),
            point.z(),
        )) - d;
        // A plane holds a point within 1e-5, and within as much more as the
        // caller's allowance grants past its base (a long contact's sag).
        if residual.abs() > 1e-5 + (allowance - MAPPED_UV_TOL).max(0.0) {
            return Err(BlendError::TrimmingFailure { face: face_id });
        }
        return Ok((u.dot(offset), v.dot(offset)));
    }
    let projected = surface
        .project_point(point)
        .ok_or(BlendError::TrimmingFailure { face: face_id })?;
    let evaluated = surface
        .evaluate(projected.0, projected.1)
        .ok_or(BlendError::TrimmingFailure { face: face_id })?;
    if (evaluated - point).length() > allowance {
        return Err(BlendError::TrimmingFailure { face: face_id });
    }
    Ok(projected)
}

/// How far a point inside a contact, mapped onto a curved face, may stand
/// off its surface (more along a long contact: [`CONTACT_SAG_PER_LENGTH`]).
const MAPPED_UV_TOL: f64 = 1e-4;

/// Number of spans a contact's curve is read in, between its ends, for how
/// far it stands off the face it trims.
const CONTACT_SAMPLES: u32 = 16;

/// How much farther than [`MAPPED_UV_TOL`] a point inside a contact may
/// stand off its face, per unit of the contact's length.
const CONTACT_SAG_PER_LENGTH: f64 = 1e-4;

/// How far a contact's end or a vertex on the boundary, mapped onto a curved
/// face, may stand off its surface. A contact ends on the face's boundary,
/// and a face read from a file can have its edges stand off its surface by
/// more than [`MAPPED_UV_TOL`] (a B-spline skin's edges 3e-3 off it): the
/// allowance grows by the farthest the boundary stands off, read at its
/// vertices and at points along each edge.
fn mapped_uv_allowance(
    topo: &Topology,
    face_id: FaceId,
    surface: &FaceSurface,
) -> Result<f64, BlendError> {
    const SAMPLES: u32 = 8;
    if surface.is_planar() {
        return Ok(MAPPED_UV_TOL);
    }
    let face = topo.face(face_id)?;
    let mut farthest: f64 = 0.0;
    for wire_id in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oriented in topo.wire(wire_id)?.edges() {
            let edge = topo.edge(oriented.edge())?;
            let (sp, ep) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            for k in 0..=SAMPLES {
                let t = (t1 - t0).madd(f64::from(k) / f64::from(SAMPLES), t0);
                let p = edge.curve().evaluate_with_endpoints(t, sp, ep);
                if let Some(q) = surface
                    .project_point(p)
                    .and_then(|(u, v)| surface.evaluate(u, v))
                {
                    farthest = farthest.max((q - p).length());
                }
            }
        }
    }
    Ok(MAPPED_UV_TOL + farthest)
}

/// The contact ends minted on the face beyond an edge that `face_id` shares
/// with it smoothly, which the split there brought into this face's wire.
/// Two rounds running on from one such wall to the next end on that edge a
/// hair apart. Over a sharp edge they do not: two rounds of nearly one radius
/// end there at two depths.
fn contact_ends_on_smooth_edges(
    topo: &Topology,
    scope: &SplitScope,
    face_id: FaceId,
    face_edges: &std::collections::HashSet<EdgeId>,
) -> Result<std::collections::HashSet<VertexId>, BlendError> {
    /// The sine of the angle two walls may turn by at a smooth edge.
    const SMOOTH: f64 = 1e-4;
    let normal =
        |face: FaceId, point: Point3| -> Result<Option<brepkit_math::vec::Vec3>, BlendError> {
            let surface = topo.face(face)?.surface();
            if let FaceSurface::Plane { normal, .. } = surface {
                return Ok(Some(*normal));
            }
            Ok(surface
                .project_point(point)
                .map(|(u, v)| surface.normal(u, v)))
        };
    let mut ends = std::collections::HashSet::new();
    for &edge_id in face_edges {
        let edge = topo.edge(edge_id)?;
        let made = [edge.start(), edge.end()]
            .into_iter()
            .filter(|&vertex| scope.made(vertex));
        for vertex in made {
            let point = topo.vertex(vertex)?.point();
            let Some(here) = normal(face_id, point)? else {
                continue;
            };
            for beyond in topo.faces_of_edge(edge_id) {
                if beyond != face_id
                    && let Some(there) = normal(beyond, point)?
                    && here.cross(there).length() <= SMOOTH
                {
                    ends.insert(vertex);
                }
            }
        }
    }
    Ok(ends)
}

fn mapped_vertex_for_point(
    topo: &mut Topology,
    smooth_ends: &std::collections::HashSet<VertexId>,
    known: &mut Vec<(Point3, VertexId)>,
    new_vertices: &mut Vec<VertexId>,
    point: Point3,
) -> VertexId {
    // The face's own vertices match at `VERTEX_TOL` only: a round just short
    // of its limit ends its contacts that close to a corner it does not
    // reach. Contact ends minted on this face match each other more loosely,
    // and so do those of `smooth_ends`.
    if let Some((_, vertex)) = known.iter().find(|(candidate, vertex)| {
        let distance = (*candidate - point).length();
        distance <= VERTEX_TOL
            || distance <= CONTACT_END_TOL
                && (new_vertices.contains(vertex) || smooth_ends.contains(vertex))
    }) {
        return *vertex;
    }
    let vertex = topo.add_vertex(Vertex::new(point, VERTEX_TOL));
    known.push((point, vertex));
    new_vertices.push(vertex);
    vertex
}

fn mapped_connector_geometry(
    surface: &FaceSurface,
    start: Point3,
    end: Point3,
    face_id: FaceId,
    allowance: f64,
) -> Result<(EdgeCurve, brepkit_topology::pcurve::PCurve), BlendError> {
    let start_uv = mapped_surface_uv(surface, start, face_id, allowance)?;
    let mut end_uv = mapped_surface_uv(surface, end, face_id, allowance)?;
    // A connector is short: it takes the near way across a seam, in `v` as
    // in `u` (straight across the `v` range it ran the long way round).
    if let Some(period) = surface_u_period(surface) {
        end_uv.0 -= period * ((end_uv.0 - start_uv.0) / period).round();
    }
    if let Some(period) = surface_v_period(surface) {
        end_uv.1 -= period * ((end_uv.1 - start_uv.1) / period).round();
    }
    if surface.is_planar() {
        let pcurve = brepkit_math::curves2d::NurbsCurve2D::from_line(
            brepkit_math::vec::Point2::new(start_uv.0, start_uv.1),
            brepkit_math::vec::Point2::new(end_uv.0, end_uv.1),
        )?;
        return Ok((
            EdgeCurve::Line,
            brepkit_topology::pcurve::PCurve::new(
                brepkit_math::curves2d::Curve2D::Nurbs(pcurve),
                0.0,
                1.0,
            ),
        ));
    }

    // A connector is a short surface path between adjacent contact ends. Use
    // the same piecewise-linear parameterization in UV and 3D. The dense
    // sampling keeps each 3D chord within the support-surface tolerance while
    // avoiding a second projection/fitting algorithm for analytic and NURBS
    // supports.
    let connector_samples = BATCH_CURVE_SAMPLES * 4;
    let mut points = Vec::with_capacity(connector_samples + 1);
    let mut points_uv = Vec::with_capacity(connector_samples + 1);
    for index in 0..=connector_samples {
        let fraction = index as f64 / connector_samples as f64;
        let u = start_uv.0 + (end_uv.0 - start_uv.0) * fraction;
        let v = start_uv.1 + (end_uv.1 - start_uv.1) * fraction;
        let point = if index == 0 {
            start
        } else if index == connector_samples {
            end
        } else {
            surface
                .evaluate(u, v)
                .ok_or(BlendError::TrimmingFailure { face: face_id })?
        };
        points.push(point);
        points_uv.push(brepkit_math::vec::Point2::new(u, v));
    }
    let mut knots = Vec::with_capacity(connector_samples + 3);
    knots.extend([0.0, 0.0]);
    knots.extend((1..connector_samples).map(|index| index as f64 / connector_samples as f64));
    knots.extend([1.0, 1.0]);
    let weights = vec![1.0; points.len()];
    let curve =
        brepkit_math::nurbs::curve::NurbsCurve::new(1, knots.clone(), points, weights.clone())?;
    let pcurve = brepkit_math::curves2d::NurbsCurve2D::new(1, knots, points_uv, weights)?;
    Ok((
        EdgeCurve::NurbsCurve(curve),
        brepkit_topology::pcurve::PCurve::new(
            brepkit_math::curves2d::Curve2D::Nurbs(pcurve),
            0.0,
            1.0,
        ),
    ))
}

fn mapped_planar_corner_geometry(
    surface: &FaceSurface,
    source_vertices: &[(Point3, VertexId)],
    start: Point3,
    end: Point3,
    face_id: FaceId,
    allowance: f64,
) -> Result<Option<(EdgeCurve, brepkit_topology::pcurve::PCurve)>, BlendError> {
    let FaceSurface::Plane { normal, .. } = surface else {
        return Ok(None);
    };
    let mut best: Option<(Point3, f64, brepkit_math::vec::Vec3)> = None;
    for &(center, _) in source_vertices {
        let from_center = start - center;
        let to_center = end - center;
        let start_radius = from_center.length();
        let end_radius = to_center.length();
        if start_radius <= 1e-6
            || (start_radius - end_radius).abs() > 1e-5
            || from_center.cross(to_center).length() <= 1e-8
        {
            continue;
        }
        let Ok(circle_normal) = from_center.cross(to_center).normalize() else {
            continue;
        };
        if circle_normal.dot(*normal).abs() < 1.0 - 1e-6 {
            continue;
        }
        if best.is_none_or(|(_, radius, _)| start_radius < radius) {
            best = Some((center, start_radius, circle_normal));
        }
    }
    let Some((center, radius, circle_normal)) = best else {
        return Ok(None);
    };

    let circle = brepkit_math::curves::Circle3D::new(center, circle_normal, radius)
        .map_err(|_| BlendError::TrimmingFailure { face: face_id })?;
    let center_uv = mapped_surface_uv(surface, center, face_id, allowance)?;
    let start_uv = mapped_surface_uv(surface, start, face_id, allowance)?;
    let end_uv = mapped_surface_uv(surface, end, face_id, allowance)?;
    let circle_2d = brepkit_math::curves2d::Circle2D::new(
        brepkit_math::vec::Point2::new(center_uv.0, center_uv.1),
        radius,
    )?;
    let start_parameter = circle_2d.project(brepkit_math::vec::Point2::new(start_uv.0, start_uv.1));
    let end_parameter = circle_2d.project(brepkit_math::vec::Point2::new(end_uv.0, end_uv.1));
    let parameter_end = if circle_normal.dot(*normal) >= 0.0 {
        start_parameter + (end_parameter - start_parameter).rem_euclid(std::f64::consts::TAU)
    } else {
        start_parameter - (start_parameter - end_parameter).rem_euclid(std::f64::consts::TAU)
    };
    Ok(Some((
        EdgeCurve::Circle(circle),
        brepkit_topology::pcurve::PCurve::new(
            brepkit_math::curves2d::Curve2D::Circle(circle_2d),
            start_parameter,
            parameter_end,
        ),
    )))
}

/// How near a face's seam a contact's end counts as on it.
pub const BESIDE_SEAM: f64 = 1e3 * VERTEX_TOL;

/// The point nearest `q` on an edge's curve between `a` and `b`: a line's
/// foot, on past its ends, else a scan of the edge refined by thirds.
pub fn nearest_on_edge(curve: &EdgeCurve, (a, b): (Point3, Point3), q: Point3) -> Option<Point3> {
    if matches!(curve, EdgeCurve::Line) {
        let dir = (b - a).normalize().ok()?;
        return Some(a + dir * (q - a).dot(dir));
    }
    let (s0, s1) = curve.domain_with_endpoints(a, b);
    let at = |s: f64| curve.evaluate_with_endpoints(s, a, b);
    let samples = 64_u32;
    let step = (s1 - s0) / f64::from(samples);
    let mut best = (s0, (at(s0) - q).length());
    for i in 1..=samples {
        let s = step.madd(f64::from(i), s0);
        let d = (at(s) - q).length();
        if d < best.1 {
            best = (s, d);
        }
    }
    let (low, high) = (s0.min(s1), s0.max(s1));
    let mut lo = (best.0 - step.abs()).clamp(low, high);
    let mut hi = (best.0 + step.abs()).clamp(low, high);
    for _ in 0..80 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if (at(m1) - q).length() < (at(m2) - q).length() {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    Some(at(0.5 * (lo + hi)))
}

/// Where a contact crosses its face's own seam (an edge a wire of the face
/// runs twice), away from both the contact's ends and the seam's: the point
/// on the seam and the contact curve's parameter there. The seam may be
/// straight (a ruled or extruded wall's) or curved (a ball's meridian, a
/// revolved wall's profile).
///
/// A stored seam may stand off its own surface (a file's edges are good to
/// their tolerance, not to the solver's), and the contact, which lies on the
/// surface, then passes it by as much.
fn contact_crosses_own_seam(
    topo: &Topology,
    surface: &FaceSurface,
    wire_ids: &[WireId],
    contact_edge: EdgeId,
) -> Result<Option<(Point3, f64)>, BlendError> {
    /// How far a fitted contact may pass from the seam it crosses.
    const ON_SEAM: f64 = 1e-4;
    /// How far off its surface a stored seam may stand and still be crossed.
    const SEAM_OFF: f64 = 1e-2;
    let contact = topo.edge(contact_edge)?;
    let (cs, ce) = (
        topo.vertex(contact.start())?.point(),
        topo.vertex(contact.end())?.point(),
    );
    let curve = contact.curve();
    let (d0, d1) = curve.domain_with_endpoints(cs, ce);
    let closed = (cs - ce).length() <= VERTEX_TOL;
    for &wire_id in wire_ids {
        let wire = topo.wire(wire_id)?;
        for (position, oriented) in wire.edges().iter().enumerate() {
            let seam = oriented.edge();
            let repeated = wire
                .edges()
                .iter()
                .skip(position + 1)
                .any(|other| other.edge() == seam);
            if !repeated {
                continue;
            }
            let edge = topo.edge(seam)?;
            let a = topo.vertex(edge.start())?.point();
            let b = topo.vertex(edge.end())?.point();
            let seam_curve = edge.curve();
            let nearest = |q: Point3| nearest_on_edge(seam_curve, (a, b), q);
            let off = |t: f64| {
                let q = curve.evaluate_with_endpoints(t, cs, ce);
                nearest(q).map_or(f64::INFINITY, |p| (p - q).length())
            };
            let samples = 256_u32;
            let step = (d1 - d0) / f64::from(samples);
            let mut best = (d0, off(d0));
            for i in 1..=samples {
                let t = step.madd(f64::from(i), d0);
                let d = off(t);
                if d < best.1 {
                    best = (t, d);
                }
            }
            let (low, high) = (d0.min(d1), d0.max(d1));
            let refined = |about: f64| {
                let mut lo = (about - step.abs()).clamp(low, high);
                let mut hi = (about + step.abs()).clamp(low, high);
                for _ in 0..200 {
                    if hi - lo <= f64::EPSILON * lo.abs().max(hi.abs()).max(1.0) {
                        break;
                    }
                    let m1 = lo + (hi - lo) / 3.0;
                    let m2 = hi - (hi - lo) / 3.0;
                    if off(m1) < off(m2) {
                        hi = m2;
                    } else {
                        lo = m1;
                    }
                }
                0.5 * (lo + hi)
            };
            // A closed contact's two ends are one point: the crossing may
            // lie just before the curve's end as well as just past its start.
            let about: &[f64] = if closed && (best.0 - d0).abs().min((best.0 - d1).abs()) <= 0.0 {
                &[d0, d1]
            } else {
                &[best.0]
            };
            let Some(t) = about
                .iter()
                .map(|&t| refined(t))
                .min_by(|&a, &b| off(a).total_cmp(&off(b)))
            else {
                continue;
            };
            let passes = off(t);
            if passes > ON_SEAM {
                let q = curve.evaluate_with_endpoints(t, cs, ce);
                let stands_off = nearest(q)
                    .and_then(|on| {
                        let (u, v) = surface.project_point(on)?;
                        Some((surface.evaluate(u, v)? - on).length())
                    })
                    .unwrap_or(0.0);
                if passes > SEAM_OFF || passes > 2.0f64.madd(stands_off, ON_SEAM) {
                    continue;
                }
            }
            let q = curve.evaluate_with_endpoints(t, cs, ce);
            let Some(point) = nearest(q) else {
                continue;
            };
            let clear = BESIDE_SEAM;
            // A closed contact may run through the seam's foot (a round
            // swallowing a ledge, its band meeting the wall beyond along the
            // wall's rim): it is cut there all the same.
            if (!closed && ((point - a).length() <= clear || (point - b).length() <= clear))
                || (point - cs).length() <= clear
                || (point - ce).length() <= clear
            {
                continue;
            }
            if matches!(seam_curve, EdgeCurve::Line) {
                // Past a line's ends its foot is off the seam.
                let along = (point - a).dot(b - a);
                let at_end =
                    closed && ((point - a).length() <= clear || (point - b).length() <= clear);
                if !at_end && (along <= 0.0 || along >= (b - a).length_squared()) {
                    continue;
                }
            }
            return Ok(Some((point, t)));
        }
    }
    Ok(None)
}

/// The piece of a contact that replaces `source_run`: the one whose ends lie
/// nearest the run's, either way round.
fn contact_piece_for_run(
    topo: &Topology,
    face_id: FaceId,
    pieces: &[EdgeId],
    source_run: &[OrientedEdge],
) -> Result<EdgeId, BlendError> {
    if let [only] = pieces {
        return Ok(*only);
    }
    let (Some(first), Some(last)) = (source_run.first(), source_run.last()) else {
        return Err(BlendError::TrimmingFailure { face: face_id });
    };
    let run_start = topo
        .vertex(first.oriented_start(topo.edge(first.edge())?))?
        .point();
    let run_end = topo
        .vertex(last.oriented_end(topo.edge(last.edge())?))?
        .point();
    let mut best: Option<(EdgeId, f64)> = None;
    for &piece in pieces {
        let edge = topo.edge(piece)?;
        let a = topo.vertex(edge.start())?.point();
        let b = topo.vertex(edge.end())?.point();
        let distance = ((a - run_start).length() + (b - run_end).length())
            .min((b - run_start).length() + (a - run_end).length());
        if best.is_none_or(|(_, d)| distance < d) {
            best = Some((piece, distance));
        }
    }
    best.map(|(piece, _)| piece)
        .ok_or(BlendError::TrimmingFailure { face: face_id })
}

/// One piece of a closed contact's pcurve, cut where it reaches `point` on
/// the surface: the piece from its start (`first`) or the one on to its end.
fn closed_pcurve_piece(
    surface: &FaceSurface,
    pcurve: &brepkit_topology::pcurve::PCurve,
    point: Point3,
    first: bool,
) -> Option<brepkit_topology::pcurve::PCurve> {
    let (t0, t1) = (pcurve.t_start(), pcurve.t_end());
    let gap = |t: f64| {
        let uv = pcurve.evaluate(t);
        surface
            .evaluate(uv.x(), uv.y())
            .map_or(f64::INFINITY, |q| (q - point).length())
    };
    let samples = 512_u32;
    let step = (t1 - t0) / f64::from(samples);
    let mut best = (t0, gap(t0));
    for i in 1..=samples {
        let t = step.madd(f64::from(i), t0);
        let d = gap(t);
        if d < best.1 {
            best = (t, d);
        }
    }
    let (low, high) = (t0.min(t1), t0.max(t1));
    let mut lo = (best.0 - step.abs()).clamp(low, high);
    let mut hi = (best.0 + step.abs()).clamp(low, high);
    for _ in 0..100 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if gap(m1) < gap(m2) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    let t = 0.5 * (lo + hi);
    if gap(t) > 1e-4 {
        return None;
    }
    let curve = pcurve.curve().clone();
    Some(if first {
        brepkit_topology::pcurve::PCurve::new(curve, t0, t)
    } else {
        brepkit_topology::pcurve::PCurve::new(curve, t, t1)
    })
}

/// Whether a closed contact cut on its face's seam runs the way of the run
/// it replaces: the run leaves the seam's cut down its foot and rounds the
/// rim from the foot, and the contact's piece leaving the cut (`second`) is
/// read against the rim's first edge there, the two a round's width apart.
fn closed_split_forward(
    topo: &Topology,
    face_id: FaceId,
    source_wire: &Wire,
    source_run: &[OrientedEdge],
    second: EdgeId,
    seam_vertex: VertexId,
) -> Result<bool, BlendError> {
    let uses = |edge: EdgeId| {
        source_wire
            .edges()
            .iter()
            .filter(|other| other.edge() == edge)
            .count()
    };
    let rim_first = source_run
        .iter()
        .find(|oriented| uses(oriented.edge()) < 2)
        .ok_or(BlendError::TrimmingFailure { face: face_id })?;
    let rim_edge = topo.edge(rim_first.edge())?;
    let (rs, re) = (
        topo.vertex(rim_edge.start())?.point(),
        topo.vertex(rim_edge.end())?.point(),
    );
    let (r0, r1) = rim_edge.curve().domain_with_endpoints(rs, re);
    // A closed circle runs from its frame's own zero, which need not be its
    // vertex: the tangent is the one at the vertex.
    let at = match rim_edge.curve() {
        EdgeCurve::Circle(circle) if rim_edge.start() == rim_edge.end() => circle.project(rs),
        _ if rim_first.is_forward() => r0,
        _ => r1,
    };
    let mut rim_tangent = rim_edge.curve().tangent_with_endpoints(at, rs, re);
    if !rim_first.is_forward() {
        rim_tangent = -rim_tangent;
    }
    let piece = topo.edge(second)?;
    if piece.start() != seam_vertex {
        return Err(BlendError::TrimmingFailure { face: face_id });
    }
    let (ps, pe) = (
        topo.vertex(piece.start())?.point(),
        topo.vertex(piece.end())?.point(),
    );
    let (p0, _) = piece.curve().domain_with_endpoints(ps, pe);
    let piece_tangent = piece.curve().tangent_with_endpoints(p0, ps, pe);
    Ok(piece_tangent.dot(rim_tangent) >= 0.0)
}

fn mapped_contact_forward(
    topo: &Topology,
    face_id: FaceId,
    contact_edge: EdgeId,
    source_run: &[OrientedEdge],
) -> Result<bool, BlendError> {
    let source_first = source_run
        .first()
        .ok_or(BlendError::TrimmingFailure { face: face_id })?;
    let source_last = source_run
        .last()
        .ok_or(BlendError::TrimmingFailure { face: face_id })?;
    let first_edge = topo.edge(source_first.edge())?;
    let last_edge = topo.edge(source_last.edge())?;
    let source_start = topo
        .vertex(source_first.oriented_start(first_edge))?
        .point();
    let source_end = topo.vertex(source_last.oriented_end(last_edge))?.point();
    let contact = topo.edge(contact_edge)?;
    let contact_start = topo.vertex(contact.start())?.point();
    let contact_end = topo.vertex(contact.end())?.point();
    if contact.start() != contact.end() {
        let forward_distance =
            (contact_start - source_start).length() + (contact_end - source_end).length();
        let reverse_distance =
            (contact_end - source_start).length() + (contact_start - source_end).length();
        return Ok(forward_distance <= reverse_distance);
    }

    // A closed loop's parameter need not start at its vertex (a closed
    // circle runs from its frame's origin), so both tangents are read at
    // one point: where each curve passes nearest the source's start.
    let tangent_near = |edge: &brepkit_topology::edge::Edge,
                        forward: bool|
     -> Result<brepkit_math::vec::Vec3, BlendError> {
        const SAMPLES: u32 = 256;
        let (a, b) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
        let at = |k: u32| t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES);
        let nearest = (0..SAMPLES)
            .min_by(|&i, &j| {
                let d = |k: u32| {
                    (edge.curve().evaluate_with_endpoints(at(k), a, b) - source_start).length()
                };
                d(i).total_cmp(&d(j))
            })
            .unwrap_or(0);
        // The tangent by a step either side, signed along the parameter as
        // the domain runs (a descending domain runs against the derivative).
        let (p, q) = (
            edge.curve().evaluate_with_endpoints(at(nearest), a, b),
            edge.curve().evaluate_with_endpoints(at(nearest + 1), a, b),
        );
        let step = q - p;
        Ok(if forward { step } else { -step })
    };
    let source_tangent = tangent_near(first_edge, source_first.is_forward())?;
    let contact_tangent = tangent_near(contact, true)?;
    Ok(contact_tangent.dot(source_tangent) >= 0.0)
}

/// Whether an edge from `start` to `end` on `curve` is straight: a line, or a
/// B-spline whose control points lie on the line through its ends (a round's
/// contact on a plane, or a piece of one that still carries the whole
/// contact's curve).
pub fn is_straight(curve: &EdgeCurve, start: Point3, end: Point3) -> bool {
    match curve {
        EdgeCurve::Line => true,
        EdgeCurve::NurbsCurve(spline) => {
            let chord = end - start;
            let Ok(along) = chord.normalize() else {
                return false;
            };
            let tol = 1e-9 * chord.length().max(1.0);
            spline.weights().iter().all(|w| w.is_finite() && *w > 0.0)
                && spline.control_points().iter().all(|&p| {
                    let off = p - start;
                    (off - along * off.dot(along)).length() <= tol
                })
        }
        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => false,
    }
}

#[allow(clippy::too_many_lines)]
/// Which boundary edges a trim may split where a contact ends on them.
#[derive(Clone, Copy)]
pub enum BoundarySplitPolicy<'a> {
    /// Every boundary edge. A one-edge fillet's untouched end caps take the
    /// split so the end-cap notch can replace their corner path.
    All,
    /// A multi-edge fillet. A face with one contact splits every edge except
    /// those touching an `unsplit` terminal vertex, whose cap cannot be
    /// notched and keeps the runout closure that expects the whole spoke.
    /// A face with several contacts splits only edges touching a
    /// `notchable` terminal vertex, whose planar cap takes the arc; its
    /// contacts elsewhere already close through shared junction edges.
    /// A face with several contacts also splits a straight piece of an edge
    /// in `spokes`, listed by its two ends, where a contact ends on it (unless
    /// the piece touches an `unsplit` vertex): a straight sharp edge left
    /// unselected where two contours meet, on which the contacts of the rounds
    /// on its two faces end (a convex corner's mitre shortens it to there,
    /// and at a reflex corner the rounds pivot on it), and a smooth edge two
    /// stripes run on round on one section, which their shared section then
    /// ends on. Both need the split on a side face that a second contact
    /// crosses too (a slab rounded round both its faces' outlines).
    Selective {
        unsplit: &'a std::collections::HashSet<VertexId>,
        notchable: &'a std::collections::HashSet<VertexId>,
        spokes: &'a [(Point3, Point3)],
        /// Curved edges split as `spokes` are: any piece of one.
        curved_spokes: &'a [crate::corner::CurvedSpoke],
    },
}

impl BoundarySplitPolicy<'_> {
    /// Whether the edge from `start` to `end` lies along one of the policy's
    /// spokes, a `straight` edge along a straight spoke or any edge with both
    /// ends on a curved one, and may be split at `at`: not on the half beside
    /// an `unsplit` terminal vertex, whose runout closure runs from there.
    fn on_spoke(
        self,
        at: Point3,
        (start_id, start): (VertexId, Point3),
        (end_id, end): (VertexId, Point3),
        straight: bool,
    ) -> bool {
        let Self::Selective {
            spokes,
            curved_spokes,
            unsplit,
            ..
        } = self
        else {
            return false;
        };
        let (from_start, from_end) = ((at - start).length(), (at - end).length());
        if unsplit.contains(&start_id) && from_start <= from_end
            || unsplit.contains(&end_id) && from_end <= from_start
        {
            return false;
        }
        let on = |p: Point3, (a, b): (Point3, Point3)| {
            let ab = b - a;
            let length = ab.length();
            if length <= 1e-9 {
                return false;
            }
            let t = (p - a).dot(ab) / (length * length);
            (-1e-9..=1.0 + 1e-9).contains(&t) && (a + ab * t - p).length() <= 1e-6
        };
        let on_curve = |p: Point3, spoke: &crate::corner::CurvedSpoke| {
            brepkit_math::nurbs::projection::project_point_to_curve(&spoke.curve, p, 1e-9)
                .is_ok_and(|found| found.distance <= 1e-6)
        };
        (straight
            && spokes
                .iter()
                .any(|&spoke| on(start, spoke) && on(end, spoke)))
            || curved_spokes
                .iter()
                .any(|spoke| on_curve(start, spoke) && on_curve(end, spoke))
    }

    fn allows(self, single_contact: bool, start: VertexId, end: VertexId) -> bool {
        match self {
            Self::All => true,
            Self::Selective {
                unsplit, notchable, ..
            } => {
                if single_contact {
                    !unsplit.contains(&start) && !unsplit.contains(&end)
                } else {
                    notchable.contains(&start) || notchable.contains(&end)
                }
            }
        }
    }
}

fn rebuild_mapped_parametric_face(
    topo: &mut Topology,
    scope: &SplitScope,
    face_id: FaceId,
    restrictions: &[ParametricRestriction],
    split_policy: BoundarySplitPolicy<'_>,
) -> Result<Option<BatchTrimResult>, BlendError> {
    if restrictions
        .iter()
        .any(|restriction| restriction.source_edges.is_empty())
    {
        return Ok(None);
    }

    let face = topo.face(face_id)?.clone();
    let surface = face.surface().clone();
    let allowance = mapped_uv_allowance(topo, face_id, &surface)?;
    let wire_ids: Vec<WireId> = std::iter::once(face.outer_wire())
        .chain(face.inner_wires().iter().copied())
        .collect();
    let mut restriction_for_edge = std::collections::HashMap::<EdgeId, usize>::new();
    for (restriction_index, restriction) in restrictions.iter().enumerate() {
        for &source_edge in &restriction.source_edges {
            if let Some(previous) = restriction_for_edge.insert(source_edge, restriction_index)
                && previous != restriction_index
            {
                return Err(BlendError::TrimmingFailure { face: face_id });
            }
        }
    }

    let mut face_edges = std::collections::HashSet::new();
    let mut known_vertices = Vec::<(Point3, VertexId)>::new();
    let mut known_vertex_ids = std::collections::HashSet::new();
    for &wire_id in &wire_ids {
        let wire = topo.wire(wire_id)?;
        if !wire.is_closed() {
            return Err(BlendError::TrimmingFailure { face: face_id });
        }
        for oriented in wire.edges() {
            face_edges.insert(oriented.edge());
            let edge = topo.edge(oriented.edge())?;
            for vertex in [edge.start(), edge.end()] {
                if known_vertex_ids.insert(vertex) {
                    known_vertices.push((topo.vertex(vertex)?.point(), vertex));
                }
            }
        }
    }
    let smooth_ends = contact_ends_on_smooth_edges(topo, scope, face_id, &face_edges)?;
    let source_vertices = known_vertices.clone();
    let original_vertices: std::collections::HashSet<VertexId> =
        known_vertices.iter().map(|&(_, vertex)| vertex).collect();
    // A restriction source edge may have been split into sub-edges by an
    // EARLIER face's fast path (the shared boundary with that face). Accept
    // the edge when its geometric span is covered by the face's current
    // edges: a sub-edge lies on the same carrier between the same bounds.
    let edge_on_face = |eid: EdgeId| -> bool {
        if face_edges.contains(&eid) {
            return true;
        }
        let Ok(edge) = topo.edge(eid) else {
            return false;
        };
        let es = topo.vertex(edge.start()).map(Vertex::point).ok();
        let et = topo.vertex(edge.end()).map(Vertex::point).ok();
        let (Some(es), Some(et)) = (es, et) else {
            return false;
        };
        let span = et - es;
        let span_len = span.length();
        if span_len <= 1e-12 {
            return false;
        }
        let dir = span
            .normalize()
            .unwrap_or(brepkit_math::vec::Vec3::new(1.0, 0.0, 0.0));
        face_edges.iter().any(|&candidate| {
            let Ok(candidate_edge) = topo.edge(candidate) else {
                return false;
            };
            let cs = topo.vertex(candidate_edge.start()).map(Vertex::point).ok();
            let ct = topo.vertex(candidate_edge.end()).map(Vertex::point).ok();
            let (Some(cs), Some(ct)) = (cs, ct) else {
                return false;
            };
            let c_span = ct - cs;
            if c_span.length() >= span_len + 1e-9 {
                return false;
            }
            let a = (cs - es).dot(dir);
            let b = (ct - es).dot(dir);
            a >= -1e-6 && b >= -1e-6 && a <= span_len + 1e-6 && b <= span_len + 1e-6
        })
    };
    if restriction_for_edge.keys().any(|edge| !edge_on_face(*edge)) {
        return Err(BlendError::TrimmingFailure { face: face_id });
    }

    // A single open contact landing mid-edge must split the crossed boundary
    // edges before the wire walk, and the split propagates into every face
    // sharing that edge. For a one-edge fillet that reaches the untouched
    // caps, allowing later notch surgery to replace the cap's corner path
    // without leaving stale full-span edges. For a multi-edge fillet the
    // neighbour is the other support face at a junction spoke, which then
    // ends its own contact at the shared split vertex instead of minting a
    // second vertex at the same point and bridging to it with a connector
    // that twins the first face's. Multi-contact loops already close through
    // shared junction edges; propagating every split there fragments adjacent
    // support wires before their own trims run and leaves those junction
    // boundaries singly used.
    let mut new_vertices = Vec::new();
    let mut closed_vertices = std::collections::HashSet::new();
    let mut contact_edges = Vec::with_capacity(restrictions.len());
    for restriction in restrictions {
        let last = restriction.contact_3d.len().saturating_sub(1);
        if last == 0 {
            return Err(BlendError::TrimmingFailure { face: face_id });
        }
        let start = restriction.contact_3d[0];
        let end = restriction.contact_3d[last];
        // A round's builder gives a contact by its two ends and its curve, so
        // the points between them are read along the curve too.
        let along_curve: Vec<Point3> = restriction
            .curve
            .iter()
            .flat_map(|curve| {
                let (t0, t1) = curve.domain_with_endpoints(start, end);
                (1..CONTACT_SAMPLES).map(move |k| {
                    let t = (t1 - t0).madd(f64::from(k) / f64::from(CONTACT_SAMPLES), t0);
                    curve.evaluate_with_endpoints(t, start, end)
                })
            })
            .collect();
        // A walked contact is fitted through its sections, and between them
        // it stands off the face by the fit's sag, which grows with the
        // contact's length (1e-3 off along a 260 mm rim, 8.7e-2 along a
        // 2276 mm one: 3.8e-5 of the length at most). A contact that has
        // left its face stands off it by about the round's radius.
        let length: f64 = std::iter::once(start)
            .chain(along_curve.iter().copied())
            .chain(std::iter::once(end))
            .collect::<Vec<_>>()
            .windows(2)
            .map(|pair| (pair[1] - pair[0]).length())
            .sum();
        let interior = CONTACT_SAG_PER_LENGTH.madd(length, MAPPED_UV_TOL);
        if [start, end]
            .into_iter()
            .any(|point| mapped_surface_uv(&surface, point, face_id, allowance).is_err())
            || restriction.contact_3d[1..last]
                .iter()
                .copied()
                .chain(along_curve)
                .any(|point| mapped_surface_uv(&surface, point, face_id, interior).is_err())
        {
            return Err(BlendError::TrimmingFailure { face: face_id });
        }
        let pcurve_closed = restriction.pcurve.as_ref().is_some_and(|pcurve| {
            let a = pcurve.evaluate(pcurve.t_start());
            let b = pcurve.evaluate(pcurve.t_end());
            (a.0[0] - b.0[0]).hypot(a.0[1] - b.0[1]) <= PARAM_TOL
        });
        let closed = (start - end).length() <= VERTEX_TOL || pcurve_closed;
        if closed && (start - end).length() > 1e-4 {
            return Err(BlendError::TrimmingFailure { face: face_id });
        }
        let start_vertex = mapped_vertex_for_point(
            topo,
            &smooth_ends,
            &mut known_vertices,
            &mut new_vertices,
            start,
        );
        let end_vertex = if closed {
            closed_vertices.insert(start_vertex);
            start_vertex
        } else {
            mapped_vertex_for_point(
                topo,
                &smooth_ends,
                &mut known_vertices,
                &mut new_vertices,
                end,
            )
        };
        let curve = restriction.curve.clone().unwrap_or(EdgeCurve::Line);
        contact_edges.push(topo.add_edge(Edge::new(start_vertex, end_vertex, curve)));
    }
    // An open contact on a periodic face may cross the face's own seam, the
    // round's edges running on round the seam's foot (a closed spline wall's
    // rim rounded across the seam's vertex). The face's wire then runs from
    // one side of the removed run round the seam to the other: the contact
    // is cut on the seam, each piece replacing one side, and the seam is cut
    // there too, its foot dropped with the run. A closed contact round a
    // ball or a revolved wall crosses the seam too, away from its vertex:
    // it is cut there, and the run it replaces, the rim with the seam's foot
    // either side, takes both pieces from the cut round to it.
    let mut contact_pieces: Vec<Vec<EdgeId>> = contact_edges.iter().map(|&e| vec![e]).collect();
    let mut seam_feet: Vec<(VertexId, usize)> = Vec::new();
    // A closed contact cut on the seam: its seam vertex and the curve's
    // parameter there.
    let mut closed_seam_splits: std::collections::HashMap<usize, (VertexId, f64)> =
        std::collections::HashMap::new();
    if surface_u_period(&surface).is_some() || surface_v_period(&surface).is_some() {
        for index in 0..contact_edges.len() {
            let contact_edge = contact_edges[index];
            if restrictions[index].source_edges.is_empty() {
                continue;
            }
            let Some((point, t)) =
                contact_crosses_own_seam(topo, &surface, &wire_ids, contact_edge)?
            else {
                continue;
            };
            let seam_vertex = mapped_vertex_for_point(
                topo,
                &smooth_ends,
                &mut known_vertices,
                &mut new_vertices,
                point,
            );
            let contact = topo.edge(contact_edge)?.clone();
            // The vertex lies on the seam, and a fitted contact passes beside
            // it: the vertex takes the gap to the contact as its tolerance.
            let gap = {
                let (cs, ce) = (
                    topo.vertex(contact.start())?.point(),
                    topo.vertex(contact.end())?.point(),
                );
                let on_contact = contact.curve().evaluate_with_endpoints(t, cs, ce);
                (topo.vertex(seam_vertex)?.point() - on_contact).length()
            };
            if gap > topo.vertex(seam_vertex)?.tolerance() {
                topo.vertex_mut(seam_vertex)?
                    .set_tolerance(gap + VERTEX_TOL);
            }
            let (start_vertex, end_vertex) = (contact.start(), contact.end());
            let closed = start_vertex == end_vertex;
            if seam_vertex == start_vertex
                || seam_vertex == end_vertex
                || (closed && !matches!(contact.curve(), EdgeCurve::NurbsCurve(_)))
            {
                continue;
            }
            let (first_curve, second_curve) = match contact.curve() {
                EdgeCurve::NurbsCurve(nurbs) if closed => {
                    // A closed contact runs its curve's whole domain from
                    // its vertex: the pieces run from it to the seam and on
                    // round back to it.
                    let (left, right) = brepkit_math::nurbs::knot_ops::curve_split(nurbs, t)?;
                    (EdgeCurve::NurbsCurve(left), EdgeCurve::NurbsCurve(right))
                }
                EdgeCurve::NurbsCurve(nurbs) => {
                    let sp = topo.vertex(start_vertex)?.point();
                    let ep = topo.vertex(end_vertex)?.point();
                    let (d0, d1) = contact.curve().domain_with_endpoints(sp, ep);
                    let (left, right) = brepkit_math::nurbs::knot_ops::curve_split(nurbs, t)?;
                    let (first, second) = if d0 <= d1 {
                        (left, right)
                    } else {
                        (right, left)
                    };
                    (EdgeCurve::NurbsCurve(first), EdgeCurve::NurbsCurve(second))
                }
                EdgeCurve::Line => (EdgeCurve::Line, EdgeCurve::Line),
                // An arc keeps its carrier: its ends bound each piece.
                other => (other.clone(), other.clone()),
            };
            let first = topo.add_edge(Edge::new(start_vertex, seam_vertex, first_curve));
            let second = topo.add_edge(Edge::new(seam_vertex, end_vertex, second_curve));
            closed_vertices.insert(seam_vertex);
            contact_edges[index] = first;
            contact_pieces[index] = vec![first, second];
            seam_feet.push((seam_vertex, index));
            if closed {
                closed_seam_splits.insert(index, (seam_vertex, t));
            }
        }
    }
    {
        let single_contact = restrictions.len() == 1;
        for &vertex_id in &new_vertices.clone() {
            let point = topo.vertex(vertex_id)?.point();
            // Whether an open contact's end lies beside an edge the policy
            // splits, within the allowance of a point inside it, and whether
            // it split an edge: beside one and unsplit, the edge stays whole
            // and the wire runs on along it past the end and back. A closed
            // contact does not end on the boundary: its vertex is only where
            // the loop starts.
            let open_end = !closed_vertices.contains(&vertex_id);
            let (mut beside, mut split) = (false, false);
            'edges: for &wire_id in &wire_ids {
                let wire = topo.wire(wire_id)?;
                for &oriented in wire.edges() {
                    if contact_pieces
                        .iter()
                        .flatten()
                        .any(|&e| e == oriented.edge())
                    {
                        continue;
                    }
                    let edge = topo.edge(oriented.edge())?;
                    let (s, t) = (edge.start(), edge.end());
                    // A closed contact round a periodic support crosses the
                    // face's own seam, which no other face shares: the seam
                    // is cut there whatever the policy, or with two such
                    // contacts (both rims of a wall) the seam stays whole
                    // and the walk bridges each contact loop to the rim.
                    let own_seam = closed_vertices.contains(&vertex_id)
                        && wire
                            .edges()
                            .iter()
                            .filter(|other| other.edge() == oriented.edge())
                            .count()
                            > 1;
                    if s == vertex_id || t == vertex_id {
                        continue;
                    }
                    let sp = topo.vertex(s)?.point();
                    let tp = topo.vertex(t)?.point();
                    let curve = edge.curve();
                    let spoke =
                        split_policy.on_spoke(point, (s, sp), (t, tp), is_straight(curve, sp, tp));
                    if !(own_seam || spoke || split_policy.allows(single_contact, s, t)) {
                        continue;
                    }
                    let (d0, d1) = curve.domain_with_endpoints(sp, tp);
                    if (d1 - d0).abs() <= 1e-12 {
                        continue;
                    }
                    // Locate the point on the carrier: a coarse scan finds the
                    // basin, then ternary refinement nails the parameter.
                    let dist_at = |tt: f64| {
                        let q = curve.evaluate_with_endpoints(tt, sp, tp);
                        (q - point).length()
                    };
                    let mut best_t = d0;
                    let mut best_d = dist_at(d0);
                    let mut prev = curve.evaluate_with_endpoints(d0, sp, tp);
                    let mut max_step_len: f64 = 0.0;
                    for i in 0..=64 {
                        let tt = d0 + (d1 - d0) * (i as f64 / 64.0);
                        let q = curve.evaluate_with_endpoints(tt, sp, tp);
                        max_step_len = max_step_len.max((q - prev).length());
                        prev = q;
                        let d = (q - point).length();
                        if d < best_d {
                            best_d = d;
                            best_t = tt;
                        }
                    }
                    // The coarse scan only finds the basin; the exact
                    // acceptance test is the post-refinement tolerance below.
                    // An on-carrier point sits within one sample step of its
                    // nearest sample, so that step's model-space length is the
                    // bound. The parametric span is not a length (1 for every
                    // line, an angle for arcs) and rejected on-carrier points
                    // once the samples were further apart than 1.0 model unit,
                    // which silently skipped terminal splits on large solids.
                    // A contact's end may stand off the edge as far as the
                    // allowance below, more than a short edge's step.
                    if best_d > max_step_len + allowance {
                        continue;
                    }
                    let step = (d1 - d0) / 64.0;
                    let span = (d0.min(d1), d0.max(d1));
                    let inside = |tt: f64| {
                        let f = (tt - d0) / (d1 - d0);
                        f > 1e-9 && f < 1.0 - 1e-9
                    };
                    let tt = refined_minimum(dist_at, best_t, step, span);
                    let tt = if dist_at(tt) <= 1e-6 {
                        tt
                    } else if dist_at(tt) > allowance {
                        continue;
                    } else {
                        // A file's edge may stand off its face by its digits
                        // (8e-5 off a plane on a 500 mm part, a fitted
                        // section 3e-5 off a cylinder): a contact on the face
                        // ends on it where it meets the edge's trace on the
                        // face, the edge itself within a file's tolerance.
                        // Where the standoff varies along the edge, the
                        // edge's point nearest the end lies off that place,
                        // so the trace is searched itself.
                        let on_face = |q: Point3| match &surface {
                            FaceSurface::Plane { normal, d } => {
                                q - *normal
                                    * ((normal.dot(brepkit_math::vec::Vec3::new(
                                        q.x(),
                                        q.y(),
                                        q.z(),
                                    )) - d)
                                        / normal.length_squared())
                            }
                            other => other
                                .project_point(q)
                                .and_then(|(u, v)| other.evaluate(u, v))
                                .unwrap_or(q),
                        };
                        // The end itself may stand off the face within the
                        // band a contact's points may: its foot is read.
                        let foot = on_face(point);
                        let miss_at = |tt: f64| {
                            (on_face(curve.evaluate_with_endpoints(tt, sp, tp)) - foot).length()
                        };
                        let (mut best_t, mut best_miss) = (d0, miss_at(d0));
                        for i in 1..=64 {
                            let tt = (d1 - d0).madd(f64::from(i) / 64.0, d0);
                            let miss = miss_at(tt);
                            if miss < best_miss {
                                (best_t, best_miss) = (tt, miss);
                            }
                        }
                        let tt = refined_minimum(miss_at, best_t, step, span);
                        // An edge being rounded goes with what is cut off.
                        beside |= open_end
                            && inside(tt)
                            && !restriction_for_edge.contains_key(&oriented.edge());
                        if miss_at(tt) > 1e-6 {
                            continue;
                        }
                        tt
                    };
                    if !inside(tt) {
                        continue;
                    }
                    // On the edge's trace and inside it, but farther off the
                    // edge than the face's allowance: an open contact's end
                    // can neither split it there nor leave it whole.
                    let gap = dist_at(tt);
                    if gap > allowance {
                        if open_end {
                            return Err(BlendError::TrimmingFailure { face: face_id });
                        }
                        continue;
                    }
                    // Off its curve, the vertex no longer picks out each
                    // piece's span of a shared spline, so each piece takes
                    // its own. A piece of a circle or an ellipse cannot end
                    // at a vertex off it, and the edge left whole would be
                    // walked out to its far end and back.
                    let pieces = match curve {
                        EdgeCurve::Line => None,
                        // A closed spline's vertex may lie anywhere along it,
                        // so its two pieces are not told apart by their ends.
                        EdgeCurve::NurbsCurve(spline) if gap <= 1e-6 && s == t => {
                            Some(closed_spline_pieces(spline, sp, tt, point)?)
                        }
                        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) if gap <= 1e-6 => None,
                        EdgeCurve::NurbsCurve(_) if gap <= VERTEX_TOL => None,
                        EdgeCurve::NurbsCurve(_) => Some(
                            spline_pieces_meeting_at(curve, (d0, tt, d1), point)
                                .ok_or(BlendError::TrimmingFailure { face: face_id })?,
                        ),
                        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
                            return Err(BlendError::TrimmingFailure { face: face_id });
                        }
                    };
                    let (e1, e2) = match pieces {
                        Some((before, after)) => split_edge_at_with_curves(
                            topo, scope, &oriented, vertex_id, before, after,
                        )?,
                        None => split_edge_at(topo, scope, &oriented, vertex_id)?,
                    };
                    if let Some(owner) = restriction_for_edge.get(&oriented.edge()).copied() {
                        restriction_for_edge.insert(e1.edge(), owner);
                        restriction_for_edge.insert(e2.edge(), owner);
                    }
                    split = true;
                    break 'edges;
                }
            }
            if beside && !split {
                return Err(BlendError::TrimmingFailure { face: face_id });
            }
        }
    }
    // The seam's foot, from where a contact crosses it down to the removed
    // run, goes with the run on either side.
    for &(seam_vertex, index) in &seam_feet {
        let run_vertices: std::collections::HashSet<VertexId> = restriction_for_edge
            .iter()
            .filter(|&(_, &owner)| owner == index)
            .filter_map(|(&edge, _)| topo.edge(edge).ok())
            .flat_map(|edge| [edge.start(), edge.end()])
            .collect();
        for &wire_id in &wire_ids {
            let wire = topo.wire(wire_id)?;
            for oriented in wire.edges() {
                let uses = wire
                    .edges()
                    .iter()
                    .filter(|other| other.edge() == oriented.edge())
                    .count();
                let edge = topo.edge(oriented.edge())?;
                let foot = if edge.start() == seam_vertex {
                    edge.end()
                } else if edge.end() == seam_vertex {
                    edge.start()
                } else {
                    continue;
                };
                if uses == 2 && run_vertices.contains(&foot) {
                    restriction_for_edge.insert(oriented.edge(), index);
                }
            }
        }
    }
    let mut emitted = vec![0_usize; restrictions.len()];
    let mut used_pieces = std::collections::HashSet::new();
    let mut retained_source_edges = std::collections::HashSet::new();
    // Periodic supports wrap onto themselves: the seam is one geometric
    // segment traversed twice (forward and reverse) in the face wire, exactly
    // as the source solid stores it. Distinct fresh edges for the two
    // traversals would leave each with a single face use and trip the
    // postassembly incidence audit. Reuse the first seam connector for its
    let mut seam_edges: std::collections::HashMap<(u64, u64, u64, u64, u64, u64), EdgeId> =
        std::collections::HashMap::new();
    let period = surface_u_period(&surface).or_else(|| surface_v_period(&surface));
    let mut result_wires = Vec::with_capacity(wire_ids.len());
    let mut new_edges: Vec<EdgeId> = contact_pieces.iter().flatten().copied().collect();
    let mut connector_pcurves = Vec::new();
    for &wire_id in &wire_ids {
        let source_wire = topo.wire(wire_id)?.clone();
        let source_edges = source_wire.edges();
        let owners: Vec<Option<usize>> = source_edges
            .iter()
            .map(|oriented| {
                let eid = oriented.edge();
                if let Some(&owner) = restriction_for_edge.get(&eid) {
                    return Some(owner);
                }
                // A cross-face split (an earlier face's fast path split this
                // face's boundary) leaves child sub-edges in the wire. Find
                // the parent restriction geometrically: the child lies on
                // the same carrier within the parent's span. Only a straight
                // parent's span is its carrier: an arc's chord is not (a D's
                // straight side runs along its arc's chord, end to end).
                let Ok(edge) = topo.edge(eid) else {
                    return None;
                };
                if !matches!(edge.curve(), EdgeCurve::Line) {
                    return None;
                }
                let cs = topo.vertex(edge.start()).map(Vertex::point).ok();
                let ct = topo.vertex(edge.end()).map(Vertex::point).ok();
                let (Some(cs), Some(ct)) = (cs, ct) else {
                    return None;
                };
                let c_span = ct - cs;
                let c_len = c_span.length();
                if c_len <= 1e-12 {
                    return None;
                }
                let mut best: Option<(usize, f64, usize)> = None;
                for (&source_edge, &owner) in &restriction_for_edge {
                    if source_edge == eid {
                        continue;
                    }
                    let Ok(source) = topo.edge(source_edge) else {
                        continue;
                    };
                    if !matches!(source.curve(), EdgeCurve::Line) {
                        continue;
                    }
                    let ss = topo.vertex(source.start()).map(Vertex::point).ok();
                    let st = topo.vertex(source.end()).map(Vertex::point).ok();
                    let (Some(ss), Some(st)) = (ss, st) else {
                        continue;
                    };
                    let s_span = st - ss;
                    let s_len = s_span.length();
                    if s_len <= 1e-12 {
                        continue;
                    }
                    if c_len >= s_len - 1e-9 {
                        continue;
                    }
                    let dir = s_span
                        .normalize()
                        .unwrap_or(brepkit_math::vec::Vec3::new(1.0, 0.0, 0.0));
                    let c_dir = c_span.normalize().unwrap_or(dir);
                    if c_dir.dot(dir).abs() < 1.0 - 1e-9 {
                        // Perpendicular edges (e.g. a vertical wall edge
                        // against a horizontal boundary) project inside the
                        // span but are not sub-edges.
                        continue;
                    }
                    // The child must lie ON the parent's carrier line, not
                    // merely run parallel to it (a parallel edge on a
                    // neighboring offset plane also projects inside the
                    // span).
                    if (cs - ss).cross(dir).length() > 1e-6 || (ct - ss).cross(dir).length() > 1e-6
                    {
                        continue;
                    }
                    let a = (cs - ss).dot(dir);
                    let b = (ct - ss).dot(dir);
                    if a >= -1e-6 && b >= -1e-6 && a <= s_len + 1e-6 && b <= s_len + 1e-6 {
                        // Smallest covering span wins: a child lies inside
                        // exactly one edge after a clean split. Spans of one
                        // length go to the least owner, then the least edge,
                        // whatever order the map gives them in.
                        let key = (s_len, owner, source_edge.index());
                        if best.is_none_or(|best| {
                            key.0
                                .total_cmp(&best.1)
                                .then(key.1.cmp(&best.0))
                                .then(key.2.cmp(&best.2))
                                .is_lt()
                        }) {
                            best = Some((owner, s_len, source_edge.index()));
                        }
                    }
                }
                best.map(|(owner, ..)| owner)
            })
            .collect();
        if owners.iter().all(Option::is_none) {
            retained_source_edges.extend(source_edges.iter().map(OrientedEdge::edge));
            result_wires.push(wire_id);
            continue;
        }

        let transition = (0..owners.len())
            .find(|&index| owners[index] != owners[(index + owners.len() - 1) % owners.len()]);
        let mut pieces = Vec::<(OrientedEdge, bool)>::new();
        if let Some(start_index) = transition {
            let mut consumed = 0;
            while consumed < source_edges.len() {
                let index = (start_index + consumed) % source_edges.len();
                if let Some(restriction_index) = owners[index] {
                    let mut source_run = Vec::new();
                    while consumed < source_edges.len() {
                        let run_index = (start_index + consumed) % source_edges.len();
                        if owners[run_index] != Some(restriction_index) {
                            break;
                        }
                        source_run.push(source_edges[run_index]);
                        consumed += 1;
                    }
                    if let Some(&(seam_vertex, _)) = closed_seam_splits.get(&restriction_index) {
                        let [first, second] = contact_pieces[restriction_index][..] else {
                            return Err(BlendError::TrimmingFailure { face: face_id });
                        };
                        let forward = closed_split_forward(
                            topo,
                            face_id,
                            &source_wire,
                            &source_run,
                            second,
                            seam_vertex,
                        )?;
                        emitted[restriction_index] += 2;
                        used_pieces.insert(first);
                        used_pieces.insert(second);
                        if forward {
                            pieces.push((OrientedEdge::new(second, true), true));
                            pieces.push((OrientedEdge::new(first, true), true));
                        } else {
                            pieces.push((OrientedEdge::new(first, false), true));
                            pieces.push((OrientedEdge::new(second, false), true));
                        }
                        continue;
                    }
                    emitted[restriction_index] += 1;
                    let contact = contact_piece_for_run(
                        topo,
                        face_id,
                        &contact_pieces[restriction_index],
                        &source_run,
                    )?;
                    used_pieces.insert(contact);
                    pieces.push((
                        OrientedEdge::new(
                            contact,
                            mapped_contact_forward(topo, face_id, contact, &source_run)?,
                        ),
                        true,
                    ));
                } else {
                    pieces.push((source_edges[index], false));
                    retained_source_edges.insert(source_edges[index].edge());
                    consumed += 1;
                }
            }
        } else {
            let restriction_index =
                owners[0].ok_or(BlendError::TrimmingFailure { face: face_id })?;
            emitted[restriction_index] += 1;
            pieces.push((
                OrientedEdge::new(
                    contact_edges[restriction_index],
                    mapped_contact_forward(
                        topo,
                        face_id,
                        contact_edges[restriction_index],
                        source_edges,
                    )?,
                ),
                true,
            ));
        }

        // The boundary edges crossed by a contact were split at the contact
        // vertices above, so the kept run adjacent to a contact now walks
        // from the contact's vertex out to the original edge endpoint and
        // back. Keeping that tail would retrace the far side of the edge and
        // self-intersect the wire: drop every piece between the contact and
        // the first piece that starts at its end vertex (and, walking the
        // other way, the last piece that ends at its start vertex). The
        // tail is a chain, not one piece, when a neighbouring face's earlier
        // trim split the same edge at another height. A run that never
        // reaches the contact's vertex belongs to a contact ending inside
        // the face and keeps its connector.
        {
            let piece_count = pieces.len();
            let mut drop = vec![false; piece_count];
            for index in 0..piece_count {
                if !pieces[index].1 {
                    continue;
                }
                let contact_edge = topo.edge(pieces[index].0.edge())?;
                let contact_start = pieces[index].0.oriented_start(contact_edge);
                let contact_end = pieces[index].0.oriented_end(contact_edge);
                // A contact ending on one of the face's own vertices (not
                // one a split minted) may pinch the face there: the run from
                // the edge's end round to that vertex is then the face's own
                // boundary (an ear beyond the round's end), kept with a
                // connector ([`tail_is_ear`]).
                let mut tail = Vec::new();
                let mut cursor = (index + 1) % piece_count;
                while cursor != index && !pieces[cursor].1 {
                    let edge = topo.edge(pieces[cursor].0.edge())?;
                    if pieces[cursor].0.oriented_start(edge) == contact_end {
                        if !original_vertices.contains(&contact_end)
                            || !tail_is_ear(topo, &pieces, &tail, contact_end, true)?
                        {
                            for &dropped in &tail {
                                drop[dropped] = true;
                            }
                        }
                        break;
                    }
                    tail.push(cursor);
                    cursor = (cursor + 1) % piece_count;
                }
                let mut tail = Vec::new();
                let mut cursor = (index + piece_count - 1) % piece_count;
                while cursor != index && !pieces[cursor].1 {
                    let edge = topo.edge(pieces[cursor].0.edge())?;
                    if pieces[cursor].0.oriented_end(edge) == contact_start {
                        if !original_vertices.contains(&contact_start)
                            || !tail_is_ear(topo, &pieces, &tail, contact_start, false)?
                        {
                            for &dropped in &tail {
                                drop[dropped] = true;
                            }
                        }
                        break;
                    }
                    tail.push(cursor);
                    cursor = (cursor + piece_count - 1) % piece_count;
                }
            }
            pieces = pieces
                .into_iter()
                .enumerate()
                .filter_map(|(index, piece)| (!drop[index]).then_some(piece))
                .collect();
        }

        let mut reconstructed = Vec::with_capacity(pieces.len() * 2);
        for index in 0..pieces.len() {
            let current = pieces[index];
            let next = pieces[(index + 1) % pieces.len()];
            reconstructed.push(current.0);
            let current_edge = topo.edge(current.0.edge())?;
            let next_edge = topo.edge(next.0.edge())?;
            let current_end = current.0.oriented_end(current_edge);
            let next_start = next.0.oriented_start(next_edge);
            if current_end == next_start {
                continue;
            }
            let start = topo.vertex(current_end)?.point();
            let end = topo.vertex(next_start)?.point();
            if (start - end).length() <= VERTEX_TOL {
                return Err(BlendError::TrimmingFailure { face: face_id });
            }
            let (curve, pcurve) = if current.1 && next.1 {
                if let Some(geometry) = mapped_planar_corner_geometry(
                    &surface,
                    &source_vertices,
                    start,
                    end,
                    face_id,
                    allowance,
                )? {
                    geometry
                } else {
                    mapped_connector_geometry(&surface, start, end, face_id, allowance)?
                }
            } else {
                mapped_connector_geometry(&surface, start, end, face_id, allowance)?
            };
            if let Some(_period_value) = period {
                // Periodic supports wrap onto themselves: the seam is one
                // geometric segment traversed twice (forward and reverse) in
                // the face wire, exactly as the source solid stores it.
                // Distinct fresh edges for the two traversals would each get
                // a single face use and trip the incidence audit.
                let key = {
                    let sw = (start.x(), start.y(), start.z()) > (end.x(), end.y(), end.z());
                    let (a, b) = if sw { (end, start) } else { (start, end) };
                    (
                        a.x().to_bits(),
                        a.y().to_bits(),
                        a.z().to_bits(),
                        b.x().to_bits(),
                        b.y().to_bits(),
                        b.z().to_bits(),
                    )
                };
                if let Some(&existing) = seam_edges.get(&key) {
                    // Reverse twin of an already-emitted seam segment: reuse
                    // the same edge entity so both wire traversals share one
                    // use pair, matching the source solid's representation.
                    let existing_edge = topo.edge(existing)?;
                    let forward = existing_edge.start() == current_end;
                    reconstructed.push(OrientedEdge::new(existing, forward));
                    continue;
                }
                let connector = topo.add_edge(Edge::new(current_end, next_start, curve));
                seam_edges.insert(key, connector);
                reconstructed.push(OrientedEdge::new(connector, true));
                connector_pcurves.push((connector, pcurve));
                new_edges.push(connector);
                continue;
            }
            let connector = topo.add_edge(Edge::new(current_end, next_start, curve));
            reconstructed.push(OrientedEdge::new(connector, true));
            connector_pcurves.push((connector, pcurve));
            new_edges.push(connector);
        }
        result_wires.push(topo.add_wire(Wire::new(reconstructed, true)?));
    }
    if emitted
        .iter()
        .zip(&contact_pieces)
        .any(|(&count, pieces)| count != pieces.len())
        || contact_pieces
            .iter()
            .filter(|pieces| pieces.len() > 1)
            .flatten()
            .any(|piece| !used_pieces.contains(piece))
    {
        return Err(BlendError::TrimmingFailure { face: face_id });
    }

    let mut result_face = Face::new(result_wires[0], result_wires[1..].to_vec(), surface.clone());
    result_face.set_reversed(face.is_reversed());
    let trimmed_face = topo.add_face(result_face);
    for source_edge in retained_source_edges {
        if let Some(pcurve) = topo.pcurves().get(source_edge, face_id).cloned() {
            topo.pcurves_mut().set(source_edge, trimmed_face, pcurve);
        }
    }
    for (restriction_index, &contact_edge) in contact_pieces
        .iter()
        .enumerate()
        .flat_map(|(index, pieces)| pieces.iter().map(move |piece| (index, piece)))
    {
        let whole = contact_pieces[restriction_index].len() == 1;
        // A piece of a contact cut at the seam runs its own part of the
        // contact's curve, on one side of the seam: its pcurve is fitted
        // along that part.
        let fitted_piece = if whole || surface.is_planar() {
            None
        } else {
            let piece = topo.edge(contact_edge)?;
            let ends = (
                topo.vertex(piece.start())?.point(),
                topo.vertex(piece.end())?.point(),
            );
            // A piece no cubic follows (a long fitted contact) takes the
            // polyline through its image, read along it at its own rate.
            crate::builder_utils::pcurve_along(&surface, piece.curve(), ends, false).or_else(|| {
                crate::builder_utils::pcurve_along_within(
                    &surface,
                    piece.curve(),
                    ends,
                    false,
                    1e4,
                    true,
                )
            })
        };
        let closed_piece = fitted_piece.or_else(|| {
            closed_seam_splits
                .get(&restriction_index)
                .and_then(|&(seam_vertex, _)| {
                    let pcurve = restrictions[restriction_index].pcurve.as_ref()?;
                    let point = topo.vertex(seam_vertex).ok()?.point();
                    let first = contact_pieces[restriction_index].first() == Some(&contact_edge);
                    closed_pcurve_piece(&surface, pcurve, point, first)
                })
        });
        let pcurve = if let Some(pcurve) = closed_piece {
            pcurve
        } else if let Some(pcurve) = restrictions[restriction_index]
            .pcurve
            .clone()
            .filter(|_| whole)
        {
            pcurve
        } else {
            let contact = topo.edge(contact_edge)?;
            if contact.start() == contact.end() {
                return Err(BlendError::TrimmingFailure { face: face_id });
            }
            let start = topo.vertex(contact.start())?.point();
            let end = topo.vertex(contact.end())?.point();
            mapped_connector_geometry(&surface, start, end, face_id, allowance)?.1
        };
        topo.pcurves_mut().set(contact_edge, trimmed_face, pcurve);
    }
    for (connector, pcurve) in connector_pcurves {
        topo.pcurves_mut().set(connector, trimmed_face, pcurve);
    }
    Ok(Some(BatchTrimResult {
        trimmed_face,
        contact_edges,
        contact_pieces,
        new_edges,
        new_vertices,
        incident_replacements: Vec::new(),
    }))
}

/// A point in a plane face's own 2D frame.
type Flat = (f64, f64);

/// Samples per edge of a plane face's hole when testing it against a
/// closed contact (the contact takes sixteen times as many).
const HOLE_SAMPLES: u32 = 64;

#[cfg(test)]
thread_local! {
    /// The curve points [`check_holes_clear_of_closed_contacts`] read on a
    /// plane face, so a test can see that it reads none where it needs none.
    static PLANE_HOLE_GUARD_SAMPLES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A curve sampled in a plane face's frame: its polyline, and how far the
/// curve can stray from it (the largest gap between the curve, read at a
/// span's quarter points and middle, and that span's chord, doubled for what
/// falls between them). The bound is sampled, not proven: it takes spans
/// short against the curve's bends, as a closed contact sampled at 1024
/// points and a hole's edge at 64 are.
struct FlatPolyline {
    points: Vec<Flat>,
    sag: f64,
}

/// A closed contact on a plane face, in the face's frame.
struct ClosedOutline {
    line: FlatPolyline,
    /// Whether the trim keeps the region the contact encloses.
    keep_inside: bool,
    /// The face's edges the contact rounds (a hole's rim it replaces).
    rounds: std::collections::HashSet<EdgeId>,
}

/// Whether a B-spline face other than `face` runs all round on a closed edge of
/// `hole`.
fn has_closed_spline_wall(topo: &Topology, face: FaceId, hole: WireId) -> Result<bool, BlendError> {
    for oe in topo.wire(hole)?.edges() {
        let edge = topo.edge(oe.edge())?;
        if edge.start() != edge.end() {
            continue;
        }
        for beside in topo.faces_of_edge(oe.edge()) {
            if beside != face && matches!(topo.face(beside)?.surface(), FaceSurface::Nurbs(_)) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Whether `p` lies farther than `margin` from the closed polyline.
fn clear_of_polyline(p: Flat, line: &FlatPolyline, margin: f64) -> bool {
    let next = line.points.iter().cycle().skip(1);
    line.points
        .iter()
        .zip(next)
        .all(|(&a, &b)| flat_length(p, flat_closest_on_segment(p, a, b)) > margin)
}

/// Whether `p` lies inside the closed polygon `outline` (even-odd).
fn inside_flat(p: Flat, outline: &[Flat]) -> bool {
    let mut odd = false;
    for (k, &a) in outline.iter().enumerate() {
        let b = outline[(k + 1) % outline.len()];
        if (a.1 > p.1) != (b.1 > p.1) && p.0 < (b.0 - a.0) * (p.1 - a.1) / (b.1 - a.1) + a.0 {
            odd = !odd;
        }
    }
    odd
}

/// The distance between the segments `a0 a1` and `b0 b1`, zero where they
/// cross.
fn flat_segment_distance(a0: Flat, a1: Flat, b0: Flat, b1: Flat) -> f64 {
    let cross = |o: Flat, p: Flat, q: Flat| (p.0 - o.0) * (q.1 - o.1) - (p.1 - o.1) * (q.0 - o.0);
    let (d1, d2) = (cross(a0, a1, b0), cross(a0, a1, b1));
    let (d3, d4) = (cross(b0, b1, a0), cross(b0, b1, a1));
    if d1 * d2 < 0.0 && d3 * d4 < 0.0 {
        return 0.0;
    }
    let to_segment = |p: Flat, s0: Flat, s1: Flat| {
        let (dx, dy) = (s1.0 - s0.0, s1.1 - s0.1);
        let length2 = dx.madd(dx, dy * dy);
        let t = if length2 > 0.0 {
            ((p.0 - s0.0).madd(dx, (p.1 - s0.1) * dy) / length2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (p.0 - t.madd(dx, s0.0)).hypot(p.1 - t.madd(dy, s0.1))
    };
    to_segment(a0, b0, b1)
        .min(to_segment(a1, b0, b1))
        .min(to_segment(b0, a0, a1))
        .min(to_segment(b1, a0, a1))
}

/// How near two closed contacts must lie to each other all round, as a
/// fraction of their length beyond their sags, to read as a full round:
/// walked contacts through the same sections differ by their fits.
const FULL_ROUND: f64 = 1e-5;

/// Whether two closed polylines lie on each other all round: each point of
/// either within `margin` and [`FULL_ROUND`] of their length of the other.
fn polylines_lie_on_each_other(a: &FlatPolyline, b: &FlatPolyline, margin: f64) -> bool {
    let length = |line: &FlatPolyline| {
        (0..line.points.len())
            .map(|k| {
                let (p, q) = (line.points[k], line.points[(k + 1) % line.points.len()]);
                (q.0 - p.0).hypot(q.1 - p.1)
            })
            .sum::<f64>()
    };
    let tol = FULL_ROUND.madd(length(a).min(length(b)), margin);
    let near = |p: Flat, line: &FlatPolyline| {
        (0..line.points.len()).any(|k| {
            let (s0, s1) = (line.points[k], line.points[(k + 1) % line.points.len()]);
            flat_segment_distance(p, p, s0, s1) <= tol
        })
    };
    !a.points.is_empty()
        && !b.points.is_empty()
        && a.points.iter().all(|&p| near(p, b))
        && b.points.iter().all(|&p| near(p, a))
}

/// Whether the run `tail` (the pieces between a contact's end and the
/// piece the walk resumes on, walked `forward` from the contact or back) is
/// an ear of the face beyond the round's end rather than the far side of a
/// split edge: it reaches out from the segment between its first vertex
/// (the replaced edge's end) and the contact's end `to` farther than that
/// segment is long. A split edge's far side runs along that segment.
fn tail_is_ear(
    topo: &Topology,
    pieces: &[(OrientedEdge, bool)],
    tail: &[usize],
    to: VertexId,
    forward: bool,
) -> Result<bool, BlendError> {
    if tail.len() < 2 {
        return Ok(false);
    }
    let vertex_of = |index: usize, start: bool| -> Result<Point3, BlendError> {
        let edge = topo.edge(pieces[index].0.edge())?;
        let vertex = if start == forward {
            pieces[index].0.oriented_start(edge)
        } else {
            pieces[index].0.oriented_end(edge)
        };
        Ok(topo.vertex(vertex)?.point())
    };
    let from = vertex_of(tail[0], true)?;
    let to = topo.vertex(to)?.point();
    let span = to - from;
    let length = span.length();
    if length <= VERTEX_TOL {
        return Ok(false);
    }
    for &index in &tail[..tail.len() - 1] {
        let p = vertex_of(index, false)?;
        let along = ((p - from).dot(span) / (length * length)).clamp(0.0, 1.0);
        if (from + span * along - p).length() > length {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether two closed polylines stay further than `margin` apart.
fn polylines_clear_by(a: &FlatPolyline, b: &FlatPolyline, margin: f64) -> bool {
    let span =
        |line: &FlatPolyline, k: usize| (line.points[k], line.points[(k + 1) % line.points.len()]);
    for i in 0..a.points.len() {
        let (a0, a1) = span(a, i);
        for j in 0..b.points.len() {
            let (b0, b1) = span(b, j);
            if a0.0.min(a1.0) - margin > b0.0.max(b1.0)
                || b0.0.min(b1.0) - margin > a0.0.max(a1.0)
                || a0.1.min(a1.1) - margin > b0.1.max(b1.1)
                || b0.1.min(b1.1) - margin > a0.1.max(a1.1)
            {
                continue;
            }
            if flat_segment_distance(a0, a1, b0, b1) <= margin {
                return false;
            }
        }
    }
    true
}

/// Refuses a closed contact on a plane face unless each of the face's holes
/// (other than the rim the contact itself rounds) lies wholly on the side
/// it keeps, clear of the contact, and unless the face's closed contacts
/// stay clear of each other. A hole the contact runs through puts the band
/// across the hole, whose wall would have to be cut by the band and the
/// hole opened into the trimmed outline; one beyond the contact lies under
/// the band, its wall standing through it. Neither trim path builds that,
/// and kept whole the hole would cross the trimmed outline or lie outside
/// it. Two closed contacts that meet (a rim's and a hole's, both rounded)
/// cross in the same way.
///
/// The curves are compared as polylines, each kept further apart than the
/// two can stray from their polylines, so a crossing between samples is
/// still seen.
fn check_holes_clear_of_closed_contacts(
    topo: &Topology,
    face_id: FaceId,
    restrictions: &[ParametricRestriction],
) -> Result<(), BlendError> {
    let refuse = || BlendError::TrimmingFailure { face: face_id };
    let face = topo.face(face_id)?;
    let FaceSurface::Plane { normal, .. } = face.surface() else {
        return check_holes_clear_in_space(topo, face_id, restrictions);
    };
    // With no hole, only two closed contacts can meet: an open contact, or
    // one closed contact alone, has nothing to be checked against.
    let has_holes = !face.inner_wires().is_empty();
    if !has_holes {
        let closed = restrictions
            .iter()
            .filter(
                |r| match (r.contact_3d.first(), r.contact_3d.last(), &r.curve) {
                    (Some(&first), Some(&last), Some(_)) => (first - last).length() <= VERTEX_TOL,
                    _ => false,
                },
            )
            .count();
        if closed < 2 {
            return Ok(());
        }
    }
    let u_axis = normal
        .cross(brepkit_math::vec::Vec3::new(1.0, 0.0, 0.0))
        .normalize()
        .or_else(|_| {
            normal
                .cross(brepkit_math::vec::Vec3::new(0.0, 1.0, 0.0))
                .normalize()
        })
        .map_err(|_| refuse())?;
    let v_axis = normal.cross(u_axis);
    let flat = |p: Point3| {
        let q = p - Point3::new(0.0, 0.0, 0.0);
        (u_axis.dot(q), v_axis.dot(q))
    };
    // Appends the curve from `a` to `b` (its edge's own ends), run forward
    // or backward, without its last point, which the next piece starts at.
    let sample = |curve: &EdgeCurve,
                  (a, b): (Point3, Point3),
                  forward: bool,
                  n: u32,
                  line: &mut FlatPolyline| {
        #[cfg(test)]
        PLANE_HOLE_GUARD_SAMPLES.with(|count| count.set(count.get() + n as usize));
        let (t0, t1) = curve.domain_with_endpoints(a, b);
        let at = |k: f64| {
            let k = if forward { k } else { f64::from(n) - k };
            flat(curve.evaluate_with_endpoints((t1 - t0).madd(k / f64::from(n), t0), a, b))
        };
        for k in 0..n {
            let (p, q) = (at(f64::from(k)), at(f64::from(k + 1)));
            // The span's deviation from its chord, read at its quarter
            // points and middle, doubled for what falls between them.
            for f in [0.25, 0.5, 0.75] {
                let inner = at(f64::from(k) + f);
                line.sag = line
                    .sag
                    .max(2.0 * flat_segment_distance(p, q, inner, inner));
            }
            line.points.push(p);
        }
    };
    let mut outlines = Vec::new();
    // Open contacts, each with the edges it rounds sampled, the ends of
    // their run, and the edges themselves.
    let mut opens: Vec<OpenContact> = Vec::new();
    for r in restrictions {
        let (Some(&first), Some(&last), Some(curve)) =
            (r.contact_3d.first(), r.contact_3d.last(), r.curve.as_ref())
        else {
            continue;
        };
        if (first - last).length() > VERTEX_TOL {
            if !has_holes {
                continue;
            }
            let mut contact = FlatPolyline {
                points: Vec::new(),
                sag: 0.0,
            };
            sample(curve, (first, last), true, 16 * HOLE_SAMPLES, &mut contact);
            contact.points.push(flat(last));
            let mut rounded = Vec::new();
            let mut ends: Vec<(Point3, usize)> = Vec::new();
            for &edge_id in &r.source_edges {
                let edge = topo.edge(edge_id)?;
                let (a, b) = (
                    topo.vertex(edge.start())?.point(),
                    topo.vertex(edge.end())?.point(),
                );
                let mut line = FlatPolyline {
                    points: Vec::new(),
                    sag: 0.0,
                };
                sample(edge.curve(), (a, b), true, HOLE_SAMPLES, &mut line);
                line.points.push(flat(b));
                rounded.extend(line.points.windows(2).map(|pair| (pair[0], pair[1])));
                for p in [a, b] {
                    match ends
                        .iter_mut()
                        .find(|(q, _)| (*q - p).length() <= VERTEX_TOL)
                    {
                        Some(end) => end.1 += 1,
                        None => ends.push((p, 1)),
                    }
                }
            }
            opens.push(OpenContact {
                contact,
                rounded,
                ends: ends
                    .into_iter()
                    .filter(|&(_, uses)| uses == 1)
                    .map(|(p, _)| flat(p))
                    .collect(),
                rounds: r.source_edges.iter().copied().collect(),
            });
            continue;
        }
        let mut line = FlatPolyline {
            points: Vec::new(),
            sag: 0.0,
        };
        sample(curve, (first, last), true, 16 * HOLE_SAMPLES, &mut line);
        let keep_inside = match r.keep {
            TrimKeep::AwayFrom(rim) => !inside_flat(flat(rim), &line.points),
            // As the arrangement path reads a closed path's side: its
            // interior is on its left where it runs counter-clockwise.
            TrimKeep::Side(side) => {
                let area: f64 = (0..line.points.len())
                    .map(|k| {
                        let (p, q) = (line.points[k], line.points[(k + 1) % line.points.len()]);
                        p.0.madd(q.1, -(p.1 * q.0))
                    })
                    .sum();
                (area > 0.0) == matches!(side, TrimSide::Left)
            }
        };
        outlines.push(ClosedOutline {
            line,
            keep_inside,
            rounds: r.source_edges.iter().copied().collect(),
        });
    }
    if outlines.is_empty() && opens.is_empty() {
        return Ok(());
    }
    for (i, a) in outlines.iter().enumerate() {
        for b in &outlines[i + 1..] {
            let margin = a.line.sag + b.line.sag + VERTEX_TOL;
            // Two contacts lying on each other all round are a full round
            // (two rounds meeting along the face, which the trim leaves a
            // strip with no area, dropped as a full round's wall is).
            if !polylines_clear_by(&a.line, &b.line, margin)
                && !polylines_lie_on_each_other(&a.line, &b.line, margin)
            {
                return Err(refuse());
            }
        }
    }
    for &hole in face.inner_wires() {
        let mut line = FlatPolyline {
            points: Vec::new(),
            sag: 0.0,
        };
        let mut edges = std::collections::HashSet::new();
        for oe in topo.wire(hole)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let (a, b) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            sample(
                edge.curve(),
                (a, b),
                oe.is_forward(),
                HOLE_SAMPLES,
                &mut line,
            );
            edges.insert(oe.edge());
        }
        let Some(&probe) = line.points.first() else {
            continue;
        };
        for outline in &outlines {
            if outline.rounds.iter().any(|edge| edges.contains(edge)) {
                continue;
            }
            // A boss's foot the contact crosses: the boss's walls run on down
            // to the band once the solid is whole. One that the contact only
            // touches has no wall to run down, and a B-spline wall closed round
            // the boss can mesh open where the band round a whole rim cuts it.
            let margin = line.sag + outline.line.sag + CONTACT_END_TOL;
            let crossed = [true, false].into_iter().all(|within| {
                line.points.iter().any(|&point| {
                    inside_flat(point, &outline.line.points) == within
                        && clear_of_polyline(point, &outline.line, margin)
                })
            });
            if crossed
                && !has_closed_spline_wall(topo, face_id, hole)?
                && crate::builder_utils::is_boss_foot(topo, face_id, hole)?
            {
                continue;
            }
            if inside_flat(probe, &outline.line.points) != outline.keep_inside
                || !polylines_clear_by(
                    &line,
                    &outline.line,
                    line.sag + outline.line.sag + VERTEX_TOL,
                )
            {
                return Err(refuse());
            }
        }
        // An open contact stands off the edges it rounds by the band's
        // width: a hole wholly nearer those edges than the contact is,
        // beside them (not past their run's ends), lies under the band. It
        // would leave with the cut-off strip while its wall stays, standing
        // through the band.
        for open in &opens {
            if open.rounds.iter().any(|edge| edges.contains(edge)) {
                continue;
            }
            let margin = line.sag + open.contact.sag + VERTEX_TOL;
            let under = |point: Flat| {
                let Some((foot, hole_off)) = open
                    .rounded
                    .iter()
                    .map(|&(a, b)| {
                        let foot = flat_closest_on_segment(point, a, b);
                        (foot, flat_length(point, foot))
                    })
                    .min_by(|x, y| x.1.total_cmp(&y.1))
                else {
                    return false;
                };
                if open
                    .ends
                    .iter()
                    .any(|&end| flat_length(foot, end) <= VERTEX_TOL)
                {
                    return false;
                }
                let contact_off = open
                    .contact
                    .points
                    .windows(2)
                    .map(|pair| flat_length(foot, flat_closest_on_segment(foot, pair[0], pair[1])))
                    .fold(f64::INFINITY, f64::min);
                hole_off < contact_off - margin
            };
            if line.points.iter().all(|&point| under(point)) {
                return Err(refuse());
            }
        }
    }
    Ok(())
}

/// An open contact on a plane face, read by
/// [`check_holes_clear_of_closed_contacts`].
struct OpenContact {
    /// The contact, in the plane's frame.
    contact: FlatPolyline,
    /// The segments of the edges it rounds.
    rounded: Vec<(Flat, Flat)>,
    /// The ends of the run of edges it rounds.
    ends: Vec<Flat>,
    /// The edges it rounds.
    rounds: std::collections::HashSet<EdgeId>,
}

/// The point of the segment `a b` nearest `p`.
fn flat_closest_on_segment(p: Flat, a: Flat, b: Flat) -> Flat {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx.madd(dx, dy * dy);
    if len2 <= f64::MIN_POSITIVE {
        return a;
    }
    let t = ((p.0 - a.0).madd(dx, (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0);
    (t.madd(dx, a.0), t.madd(dy, a.1))
}

/// The distance between two points of the plane.
fn flat_length(a: Flat, b: Flat) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// A curve sampled in space: its polyline, and how far the curve can stray
/// from it, read as [`FlatPolyline`]'s is. A closed polyline runs on from
/// its last point back to its first; an open one (a single edge) stops at
/// its last point.
struct SpacePolyline {
    points: Vec<Point3>,
    sag: f64,
    closed: bool,
}

impl SpacePolyline {
    /// The polyline's segments, the closing one included when it is closed.
    fn segments(&self) -> impl Iterator<Item = (Point3, Point3)> + '_ {
        let n = self.points.len();
        let count = if self.closed { n } else { n.saturating_sub(1) };
        (0..count).map(move |k| (self.points[k], self.points[(k + 1) % n]))
    }
}

/// The distance between the segments `a0 a1` and `b0 b1` in space.
fn space_segment_distance(a0: Point3, a1: Point3, b0: Point3, b1: Point3) -> f64 {
    let (d1, d2, r) = (a1 - a0, b1 - b0, a0 - b0);
    let (a, e, f) = (d1.dot(d1), d2.dot(d2), d2.dot(r));
    let (s, t) = if a <= f64::EPSILON && e <= f64::EPSILON {
        (0.0, 0.0)
    } else if a <= f64::EPSILON {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= f64::EPSILON {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a.madd(e, -(b * b));
            let mut s = if denom > f64::EPSILON * a * e {
                (b.madd(f, -(c * e)) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = b.madd(s, f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    let p = a0 + d1 * s;
    let q = b0 + d2 * t;
    (p - q).length()
}

/// Whether two polylines (a closed one and any other) stay further than
/// `margin` apart in space.
fn space_polylines_clear_by(a: &SpacePolyline, b: &SpacePolyline, margin: f64) -> bool {
    let apart = |p0: Point3, p1: Point3, q0: Point3, q1: Point3| {
        p0.x().min(p1.x()) - margin > q0.x().max(q1.x())
            || q0.x().min(q1.x()) - margin > p0.x().max(p1.x())
            || p0.y().min(p1.y()) - margin > q0.y().max(q1.y())
            || q0.y().min(q1.y()) - margin > p0.y().max(p1.y())
            || p0.z().min(p1.z()) - margin > q0.z().max(q1.z())
            || q0.z().min(q1.z()) - margin > p0.z().max(p1.z())
    };
    for (a0, a1) in a.segments() {
        for (b0, b1) in b.segments() {
            if !apart(a0, a1, b0, b1) && space_segment_distance(a0, a1, b0, b1) <= margin {
                return false;
            }
        }
    }
    true
}

/// Whether `p` and `q` lie on one side of the closed curve `outline` on a
/// cylinder or cone `surface`: the straight path between them in its
/// parameters crosses the curve, repeated a turn either way, an even
/// number of times. The turn is unwrapped, so a curve running round the
/// wall (a rim's contact) splits it as a curve closed in the parameters
/// does. `None` on any other surface.
fn same_side_on_wall(
    surface: &FaceSurface,
    outline: &[Point3],
    p: Point3,
    q: Point3,
) -> Option<bool> {
    if !matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) {
        return None;
    }
    let turn = std::f64::consts::TAU;
    let near = |u: f64, to: f64| u - turn * ((u - to) / turn).round();
    let mut ring: Vec<Flat> = Vec::with_capacity(outline.len() + 1);
    for &point in outline.iter().chain(outline.first()) {
        let (u, v) = surface.project_point(point)?;
        let u = ring.last().map_or(u, |&(previous, _)| near(u, previous));
        ring.push((u, v));
    }
    let (pu, pv) = surface.project_point(p)?;
    let (qu, qv) = surface.project_point(q)?;
    let qu = near(qu, pu);
    let (low, high) = ring
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(u, _)| {
            (lo.min(u), hi.max(u))
        });
    if !(low.is_finite() && high.is_finite()) || high - low > 4.0 * turn {
        return None;
    }
    let cross = |o: Flat, a: Flat, b: Flat| (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0);
    let (from, to) = ((pu, pv), (qu, qv));
    let run = (to.0 - from.0, to.1 - from.1);
    let length2 = run.0.madd(run.0, run.1 * run.1);
    // The path's ends and the ring's first point are read within a turn of
    // each other and the ring spans at most four turns, so six turns either
    // way reach every copy the path can cross.
    let mut crossings = 0_usize;
    for k in -6..=6 {
        let shift = turn * f64::from(k);
        for pair in ring.windows(2) {
            let (a, b) = (
                (pair[0].0 + shift, pair[0].1),
                (pair[1].0 + shift, pair[1].1),
            );
            // Half-open: a sample on the path's line counts on its
            // non-positive side, so the curve crossing the path at a sample
            // crosses once, touching it there crosses twice or not at all,
            // and a stretch along the path counts as one point.
            let (side_a, side_b) = (cross(from, to, a), cross(from, to, b));
            if (side_a > 0.0) == (side_b > 0.0) {
                continue;
            }
            let f = side_a / (side_a - side_b);
            let (x, y) = ((b.0 - a.0).madd(f, a.0), (b.1 - a.1).madd(f, a.1));
            let t = (x - from.0).madd(run.0, (y - from.1) * run.1) / length2;
            if (0.0..=1.0).contains(&t) {
                crossings += 1;
            }
        }
    }
    Some(crossings.is_multiple_of(2))
}

/// The curved-face part of [`check_holes_clear_of_closed_contacts`]:
/// refuses a closed contact that a hole of the face (other than a rim the
/// contact rounds) touches or crosses, or that leaves a hole on the side
/// the trim cuts off. On a cylinder wall a round's contact can run over a
/// hole where another feature joins the wall, or above one under the band;
/// the trim keeps the hole whole, so the face's outline and its hole would
/// cross, or the hole would lie outside the outline. The curves are
/// compared in space, each kept further apart than the two can stray from
/// their polylines. Which side a hole lies on is read in the face's own
/// parameters, on a cylinder or cone wall only. The face's own outline is
/// held clear of its closed contacts the same way, but for the rims they
/// round, a seam the wire runs both ways, and an edge lying along a contact.
fn check_holes_clear_in_space(
    topo: &Topology,
    face_id: FaceId,
    restrictions: &[ParametricRestriction],
) -> Result<(), BlendError> {
    let face = topo.face(face_id)?;
    // Appends the curve from `a` to `b`, run forward or backward, without
    // its last point, which the next piece starts at.
    let sample = |curve: &EdgeCurve,
                  (a, b): (Point3, Point3),
                  forward: bool,
                  n: u32,
                  line: &mut SpacePolyline| {
        let (t0, t1) = curve.domain_with_endpoints(a, b);
        let at = |k: f64| {
            let k = if forward { k } else { f64::from(n) - k };
            curve.evaluate_with_endpoints((t1 - t0).madd(k / f64::from(n), t0), a, b)
        };
        for k in 0..n {
            let (p, q) = (at(f64::from(k)), at(f64::from(k + 1)));
            for f in [0.25, 0.5, 0.75] {
                let inner = at(f64::from(k) + f);
                line.sag = line
                    .sag
                    .max(2.0 * space_segment_distance(p, q, inner, inner));
            }
            line.points.push(p);
        }
    };
    let mut contacts = Vec::new();
    for r in restrictions {
        let (Some(&first), Some(&last), Some(curve)) =
            (r.contact_3d.first(), r.contact_3d.last(), r.curve.as_ref())
        else {
            continue;
        };
        if (first - last).length() > VERTEX_TOL {
            continue;
        }
        let mut line = SpacePolyline {
            points: Vec::new(),
            sag: 0.0,
            closed: true,
        };
        sample(curve, (first, last), true, 16 * HOLE_SAMPLES, &mut line);
        let rounds: std::collections::HashSet<EdgeId> = r.source_edges.iter().copied().collect();
        contacts.push((line, rounds, r.keep));
    }
    if contacts.is_empty() {
        return Ok(());
    }
    for &hole in face.inner_wires() {
        let mut line = SpacePolyline {
            points: Vec::new(),
            sag: 0.0,
            closed: true,
        };
        let mut edges = std::collections::HashSet::new();
        for oe in topo.wire(hole)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let (a, b) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            sample(
                edge.curve(),
                (a, b),
                oe.is_forward(),
                HOLE_SAMPLES,
                &mut line,
            );
            edges.insert(oe.edge());
        }
        let Some(&probe) = line.points.first() else {
            continue;
        };
        for (contact, rounds, keep) in &contacts {
            if rounds.iter().any(|edge| edges.contains(edge)) {
                continue;
            }
            if !space_polylines_clear_by(&line, contact, line.sag + contact.sag + VERTEX_TOL) {
                return Err(BlendError::TrimmingFailure { face: face_id });
            }
            if let TrimKeep::AwayFrom(rim) = *keep
                && same_side_on_wall(face.surface(), &contact.points, probe, rim) == Some(true)
            {
                return Err(BlendError::TrimmingFailure { face: face_id });
            }
        }
    }
    // The face's own outline. A closed contact that touches or crosses it
    // runs off the face there (a round's contact on a wall dipping into an
    // opening where another feature joins the wall), and the trim would cut
    // the outline at the crossings and keep the stretch of contact beyond
    // it, through the neighbour's material. Edges a contact of the face
    // rounds are its own rims, and a seam the wire runs both ways is crossed
    // by every contact round the wall.
    let rounded: std::collections::HashSet<EdgeId> = restrictions
        .iter()
        .flat_map(|r| r.source_edges.iter().copied())
        .collect();
    let outline = topo.wire(face.outer_wire())?;
    let mut uses: std::collections::HashMap<EdgeId, usize> = std::collections::HashMap::new();
    for oe in outline.edges() {
        *uses.entry(oe.edge()).or_default() += 1;
    }
    for oe in outline.edges() {
        if rounded.contains(&oe.edge()) || uses.get(&oe.edge()).copied().unwrap_or(0) > 1 {
            continue;
        }
        let edge = topo.edge(oe.edge())?;
        let (a, b) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let mut line = SpacePolyline {
            points: Vec::new(),
            sag: 0.0,
            closed: false,
        };
        sample(edge.curve(), (a, b), true, 16 * HOLE_SAMPLES, &mut line);
        line.points.push(b);
        for (contact, _, _) in &contacts {
            let margin = line.sag + contact.sag + VERTEX_TOL;
            // An edge lying along the contact (a full round's two contacts
            // meeting on the line a wall is split along) is the contact's
            // own path, not a crossing.
            let along = line.points.iter().all(|&p| {
                contact
                    .segments()
                    .any(|(q0, q1)| space_segment_distance(p, p, q0, q1) <= margin)
            });
            if !along && !space_polylines_clear_by(&line, contact, margin) {
                return Err(BlendError::TrimmingFailure { face: face_id });
            }
        }
    }
    Ok(())
}

fn trim_parametric_face_batch_in_place(
    topo: &mut Topology,
    scope: &SplitScope,
    face_id: FaceId,
    restrictions: &[ParametricRestriction],
    split_policy: BoundarySplitPolicy<'_>,
) -> Result<BatchTrimResult, BlendError> {
    if restrictions.is_empty() {
        return Err(BlendError::TrimmingFailure { face: face_id });
    }
    check_holes_clear_of_closed_contacts(topo, face_id, restrictions)?;
    let fast = rebuild_mapped_parametric_face(topo, scope, face_id, restrictions, split_policy)?;
    if let Some(result) = fast {
        return Ok(result);
    }
    let source_face_ids = scope.faces(topo);
    let face = topo.face(face_id)?.clone();
    let surface = face.surface().clone();
    let reversed = face.is_reversed();
    let (plane_normal, plane_d) = match &surface {
        FaceSurface::Plane { normal, d } => (*normal, *d),
        _ => (brepkit_math::vec::Vec3::new(0.0, 0.0, 1.0), 0.0),
    };
    let arbitrary = if plane_normal.x().abs() < 0.9 {
        brepkit_math::vec::Vec3::new(1.0, 0.0, 0.0)
    } else {
        brepkit_math::vec::Vec3::new(0.0, 1.0, 0.0)
    };
    let (u, v, origin) = if surface.is_planar() {
        let u = plane_normal
            .cross(arbitrary)
            .normalize()
            .map_err(|_| BlendError::TrimmingFailure { face: face_id })?;
        (u, plane_normal.cross(u), plane_normal * plane_d)
    } else {
        (
            brepkit_math::vec::Vec3::new(1.0, 0.0, 0.0),
            brepkit_math::vec::Vec3::new(0.0, 1.0, 0.0),
            brepkit_math::vec::Vec3::new(0.0, 0.0, 0.0),
        )
    };
    let uv = |p: Point3| {
        if surface.is_planar() {
            let q = brepkit_math::vec::Vec3::new(
                p.x() - origin.x(),
                p.y() - origin.y(),
                p.z() - origin.z(),
            );
            (u.dot(q), v.dot(q))
        } else {
            surface
                .project_point(p)
                .map(|q| (q.0, q.1))
                .unwrap_or((f64::NAN, f64::NAN))
        }
    };
    let projection_valid = |p: Point3| {
        if surface.is_planar() {
            let q = brepkit_math::vec::Vec3::new(p.x(), p.y(), p.z());
            (plane_normal.dot(q) - plane_d).abs() <= 1e-5
        } else {
            let q = uv(p);
            q.0.is_finite()
                && q.1.is_finite()
                && surface
                    .evaluate(q.0, q.1)
                    .is_some_and(|evaluated| (evaluated - p).length() <= 1e-5)
        }
    };

    let wire_ids: Vec<WireId> = std::iter::once(face.outer_wire())
        .chain(face.inner_wires().iter().copied())
        .collect();
    let mut nodes: Vec<((f64, f64), Point3, VertexId)> = Vec::new();
    let mut node_for_vertex = std::collections::HashMap::<VertexId, usize>::new();
    let mut original: Vec<BatchWireEdges> = Vec::new();
    for &wid in &wire_ids {
        let oriented_edges = topo.wire(wid)?.edges().to_vec();
        let mut edges = Vec::new();
        for oe in oriented_edges {
            let edge = topo.edge(oe.edge())?;
            let sv = oe.oriented_start(edge);
            let ev = oe.oriented_end(edge);
            let sp = topo.vertex(sv)?.point();
            let ep = topo.vertex(ev)?.point();
            if !projection_valid(sp) || !projection_valid(ep) {
                return Err(BlendError::TrimmingFailure { face: face_id });
            }
            let a = match node_for_vertex.get(&sv).copied() {
                Some(n) => n,
                None => batch_node_for_point(
                    &mut *topo,
                    &mut nodes,
                    &mut node_for_vertex,
                    uv(sp),
                    sp,
                    Some(sv),
                ),
            };
            let b = match node_for_vertex.get(&ev).copied() {
                Some(n) => n,
                None => batch_node_for_point(
                    &mut *topo,
                    &mut nodes,
                    &mut node_for_vertex,
                    uv(ep),
                    ep,
                    Some(ev),
                ),
            };
            edges.push((oe, vec![(0.0, a), (1.0, b)]));
        }
        original.push(edges);
    }
    let source_closed_wires = original
        .iter()
        .enumerate()
        .map(
            |(index, edges)| -> Result<Option<(WireId, bool, Point3)>, BlendError> {
                if edges.len() != 1 {
                    return Ok(None);
                }
                let oriented = edges[0].0;
                let edge = topo.edge(oriented.edge())?;
                if edge.start() != edge.end() {
                    return Ok(None);
                }
                Ok(Some((
                    wire_ids[index],
                    oriented.is_forward(),
                    topo.vertex(edge.start())?.point(),
                )))
            },
        )
        .collect::<Result<Vec<_>, _>>()?;

    let mut restriction_lines = Vec::with_capacity(restrictions.len());
    let mut restriction_paths: Vec<Vec<((f64, f64), Point3)>> =
        Vec::with_capacity(restrictions.len());
    let mut closed_restrictions = Vec::with_capacity(restrictions.len());
    for restriction in restrictions {
        if restriction.contact_3d.len() < 2
            || restriction
                .contact_3d
                .iter()
                .copied()
                .any(|p| !projection_valid(p))
        {
            return Err(BlendError::TrimmingFailure { face: face_id });
        }
        let mut path = Vec::with_capacity(BATCH_CURVE_SAMPLES + 1);
        if let Some(pcurve) = restriction.pcurve.as_ref() {
            let count = BATCH_CURVE_SAMPLES;
            let t0 = pcurve.t_start();
            let dt = pcurve.t_end() - t0;
            let supplied_count = restriction.contact_3d.len() - 1;
            if !surface.is_planar() {
                for (index, point) in restriction.contact_3d.iter().enumerate() {
                    let fraction = index as f64 / supplied_count as f64;
                    let projected = pcurve.evaluate(t0 + dt * fraction);
                    let evaluated = surface
                        .evaluate(projected.0[0], projected.0[1])
                        .ok_or(BlendError::TrimmingFailure { face: face_id })?;
                    if (evaluated - *point).length() > 1e-4 {
                        return Err(BlendError::TrimmingFailure { face: face_id });
                    }
                }
            }
            for index in 0..=count {
                let fraction = index as f64 / count as f64;
                let mut point = if let Some(curve) = restriction.curve.as_ref() {
                    let (curve_start, curve_end) = curve.domain_with_endpoints(
                        restriction.contact_3d[0],
                        restriction.contact_3d[restriction.contact_3d.len() - 1],
                    );
                    let parameter = curve_start + (curve_end - curve_start) * fraction;
                    curve.evaluate_with_endpoints(
                        parameter,
                        restriction.contact_3d[0],
                        restriction.contact_3d[restriction.contact_3d.len() - 1],
                    )
                } else if index == 0 {
                    restriction.contact_3d[0]
                } else if index == count {
                    restriction.contact_3d[restriction.contact_3d.len() - 1]
                } else {
                    let a = restriction.contact_3d.len() - 1;
                    let position = fraction * a as f64;
                    let lower = position.floor() as usize;
                    let alpha = position - lower as f64;
                    restriction.contact_3d[lower]
                        + (restriction.contact_3d[lower + 1] - restriction.contact_3d[lower])
                            * alpha
                };
                let projected = pcurve.evaluate(t0 + dt * fraction);
                let q = (projected.0[0], projected.0[1]);
                if !surface.is_planar() {
                    let evaluated = surface
                        .evaluate(q.0, q.1)
                        .ok_or(BlendError::TrimmingFailure { face: face_id })?;
                    point = evaluated;
                }
                path.push((q, point));
            }
        } else {
            path.extend(
                restriction
                    .contact_3d
                    .iter()
                    .copied()
                    .map(|point| (uv(point), point)),
            );
        }
        let (a, b) = (path[0].0, path[path.len() - 1].0);
        let closed = (a.0 - b.0).hypot(a.1 - b.1) < PARAM_TOL;
        let na = batch_node_for_point(
            &mut *topo,
            &mut nodes,
            &mut node_for_vertex,
            a,
            path[0].1,
            None,
        );
        let nb = if closed {
            na
        } else {
            batch_node_for_point(
                &mut *topo,
                &mut nodes,
                &mut node_for_vertex,
                b,
                path[path.len() - 1].1,
                None,
            )
        };
        closed_restrictions.push(closed);
        restriction_lines.push((a, b, na, nb));
        restriction_paths.push(path);
    }
    // Unwrap the angular U coordinate across periodic seams. This preserves
    // one logical seam identity while keeping the arrangement in a continuous
    // UV chart.
    if let Some(period) = surface_u_period(&surface) {
        let align = |u: f64, reference: f64| u - period * ((u - reference) / period).round();
        let mut previous = None;
        for edges in &mut original {
            for (_, splits) in edges {
                for (index, node) in [splits[0].1, splits[1].1].into_iter().enumerate() {
                    let reference = previous.unwrap_or(nodes[node].0.0);
                    let aligned = align(nodes[node].0.0, reference);
                    nodes[node].0.0 = aligned;
                    if index == 1 {
                        previous = Some(aligned);
                    }
                }
            }
        }
        let reference = previous.unwrap_or(0.0);
        for path in &mut restriction_paths {
            let mut path_reference = reference;
            for (q, _) in path {
                q.0 = align(q.0, path_reference);
                path_reference = q.0;
            }
        }
        for (index, (a, b, na, nb)) in restriction_lines.iter_mut().enumerate() {
            let path = &restriction_paths[index];
            *a = path[0].0;
            *b = path[path.len() - 1].0;
            nodes[*na].0 = *a;
            nodes[*nb].0 = *b;
            for (node_id, target) in [(*na, path[0]), (*nb, path[path.len() - 1])] {
                if let Some(existing) = nodes.iter().position(|(q, point, _)| {
                    (q.0 - target.0.0).hypot(q.1 - target.0.1) < 1e-7
                        && (*point - target.1).length() < 1e-7
                }) {
                    if node_id == *na {
                        *na = existing;
                    } else {
                        *nb = existing;
                    }
                }
            }
        }
    }
    let arrangement_anchor = if surface_u_period(&surface).is_some() {
        original
            .first()
            .and_then(|edges| edges.first())
            .map(|(_, splits)| nodes[splits[0].1].0.0)
    } else {
        None
    };

    // Collect every boundary split before allocating any result wire. Curved
    // boundary edges are sampled in their native parameter domain instead of
    // intersecting their endpoint chord. The minted split point is evaluated
    // on the carrier curve, so the resulting Circle/NURBS sub-edge retains
    // the exact span inferred by `domain_with_endpoints`.
    for edges in &mut original {
        for (oe, splits) in edges {
            let edge = topo.edge(oe.edge())?.clone();
            let stored_start = topo.vertex(edge.start())?.point();
            let stored_end = topo.vertex(edge.end())?.point();
            let (d0, d1) = edge.curve().domain_with_endpoints(stored_start, stored_end);
            let mut previous: Option<((f64, f64), f64)> = None;
            let period = surface_u_period(&surface);
            for sample_index in 0..BATCH_CURVE_SAMPLES {
                let f0 = sample_index as f64 / BATCH_CURVE_SAMPLES as f64;
                let f1 = (sample_index + 1) as f64 / BATCH_CURVE_SAMPLES as f64;
                let native_f0 = if oe.is_forward() { f0 } else { 1.0 - f0 };
                let native_f1 = if oe.is_forward() { f1 } else { 1.0 - f1 };
                let t0 = d0 + (d1 - d0) * native_f0;
                let t1 = d0 + (d1 - d0) * native_f1;
                let p0 = edge
                    .curve()
                    .evaluate_with_endpoints(t0, stored_start, stored_end);
                let p1 = edge
                    .curve()
                    .evaluate_with_endpoints(t1, stored_start, stored_end);
                if !projection_valid(p0) || !projection_valid(p1) {
                    return Err(BlendError::TrimmingFailure { face: face_id });
                }
                let mut q0 = uv(p0);
                let mut q1 = uv(p1);
                if let Some(period) = period {
                    let align = |value: f64, reference: f64| {
                        value - period * ((value - reference) / period).round()
                    };
                    q0.0 = align(q0.0, nodes[splits[0].1].0.0);
                    q1.0 = align(q1.0, q0.0);
                }
                for path in &restriction_paths {
                    for pair in path.windows(2) {
                        let (line_a, line_b) = (pair[0].0, pair[1].0);
                        let Some(alpha) = line_segment_intersect_2d(q0, q1, line_a, line_b) else {
                            continue;
                        };
                        let sample_f = f0 + (f1 - f0) * alpha;
                        let native_f = if oe.is_forward() {
                            sample_f
                        } else {
                            1.0 - sample_f
                        };
                        let curve_t = d0 + (d1 - d0) * native_f;
                        let point =
                            edge.curve()
                                .evaluate_with_endpoints(curve_t, stored_start, stored_end);
                        let oriented_t = sample_f;
                        let mut point_uv = uv(point);
                        if let Some(period) = period {
                            point_uv.0 -= period * ((point_uv.0 - q0.0) / period).round();
                        }
                        if previous.is_some_and(|(old_uv, old_t)| {
                            (old_uv.0 - point_uv.0).hypot(old_uv.1 - point_uv.1) < 1e-8
                                || (old_t - oriented_t).abs() < 1e-8
                        }) {
                            continue;
                        }
                        let n = batch_node_for_point(
                            &mut *topo,
                            &mut nodes,
                            &mut node_for_vertex,
                            point_uv,
                            point,
                            None,
                        );
                        if !splits
                            .iter()
                            .any(|(old_t, _)| (*old_t - oriented_t).abs() < 1e-8)
                        {
                            splits.push((oriented_t, n));
                            previous = Some((point_uv, oriented_t));
                        }
                    }
                }
            }
            splits.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
        }
    }

    let mut segments = Vec::<BatchSegment>::new();
    let mut split_edges = Vec::<(EdgeId, Vec<EdgeId>)>::new();
    let mut split_spans = Vec::<(EdgeId, Vec<(EdgeId, f64, f64)>)>::new();
    let mut new_edges = Vec::new();
    for (wire_index, edges) in original.iter().enumerate() {
        for (oe, splits) in edges {
            let old = topo.edge(oe.edge())?.clone();
            let stored_start = topo.vertex(old.start())?.point();
            let stored_end = topo.vertex(old.end())?.point();
            let (d0, d1) = old.curve().domain_with_endpoints(stored_start, stored_end);
            let mut pieces = Vec::new();
            let mut piece_spans = Vec::new();
            for pair in splits.windows(2) {
                let (t0, n0) = pair[0];
                let (t1, n1) = pair[1];
                if source_closed_wires[wire_index].is_some() && n0 == n1 {
                    continue;
                }
                if (t1 - t0).abs() < PARAM_TOL {
                    continue;
                }
                let (start, end, forward) = if oe.is_forward() {
                    (n0, n1, true)
                } else {
                    (n1, n0, false)
                };
                let (curve_t0, curve_t1) = if oe.is_forward() {
                    (d0 + (d1 - d0) * t0, d0 + (d1 - d0) * t1)
                } else {
                    (d0 + (d1 - d0) * (1.0 - t0), d0 + (d1 - d0) * (1.0 - t1))
                };
                let piece_curve = edge_curve_for_span(old.curve(), curve_t0, curve_t1)?;
                let edge_id = topo.add_edge(Edge::new(nodes[start].2, nodes[end].2, piece_curve));
                pieces.push(edge_id);
                let (stored_t0, stored_t1) = if oe.is_forward() { (t0, t1) } else { (t1, t0) };
                piece_spans.push((edge_id, stored_t0, stored_t1));
                new_edges.push(edge_id);
                segments.push(BatchSegment {
                    a: start,
                    b: end,
                    edge: edge_id,
                });
                // Preserve traversal orientation in the segment graph.
                if !forward {
                    if let Some(last) = segments.last_mut() {
                        std::mem::swap(&mut last.a, &mut last.b);
                    } else {
                        return Err(BlendError::TrimmingFailure { face: face_id });
                    }
                }
            }
            if pieces.len() > 1 || splits.len() > 2 {
                split_edges.push((oe.edge(), pieces));
                split_spans.push((oe.edge(), piece_spans));
            }
        }
    }

    let mut contact_edges = Vec::with_capacity(restrictions.len());
    for (index, restriction) in restrictions.iter().enumerate() {
        let (_, _, start, end) = restriction_lines[index];
        let curve = restriction.curve.clone().unwrap_or(EdgeCurve::Line);
        let edge = topo.add_edge(Edge::new(nodes[start].2, nodes[end].2, curve));
        contact_edges.push(edge);
        new_edges.push(edge);
        if !closed_restrictions[index] {
            segments.push(BatchSegment {
                a: start,
                b: end,
                edge,
            });
        }
    }

    // Half-edge walk: predecessor of the reverse edge keeps the cell on left.
    let mut outgoing = vec![Vec::<usize>::new(); nodes.len()];
    let mut half = Vec::<(usize, usize, usize)>::new();
    for (segment_index, segment) in segments.iter().enumerate() {
        let i = half.len();
        half.push((segment.a, segment.b, segment_index));
        half.push((segment.b, segment.a, segment_index));
        outgoing[segment.a].push(i);
        outgoing[segment.b].push(i + 1);
    }
    for (node, list) in outgoing.iter_mut().enumerate() {
        list.sort_by(|a, b| {
            let aa = (nodes[half[*a].1].0.1 - nodes[node].0.1)
                .atan2(nodes[half[*a].1].0.0 - nodes[node].0.0);
            let bb = (nodes[half[*b].1].0.1 - nodes[node].0.1)
                .atan2(nodes[half[*b].1].0.0 - nodes[node].0.0);
            aa.partial_cmp(&bb).unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    let mut next = vec![usize::MAX; half.len()];
    for (i, &(_, to, _)) in half.iter().enumerate() {
        let reverse = i ^ 1;
        let list = &outgoing[to];
        let pos = list
            .iter()
            .position(|&j| j == reverse)
            .ok_or(BlendError::TrimmingFailure { face: face_id })?;
        next[i] = list[(pos + list.len() - 1) % list.len()];
    }
    let mut seen = vec![false; half.len()];
    let mut cycles = Vec::<Vec<usize>>::new();
    for start in 0..half.len() {
        if seen[start] {
            continue;
        }
        let mut cycle = Vec::new();
        let mut current = start;
        while !seen[current] {
            seen[current] = true;
            cycle.push(current);
            current = next[current];
            if cycle.len() > half.len() {
                return Err(BlendError::TrimmingFailure { face: face_id });
            }
        }
        if current == start && cycle.len() >= 3 {
            cycles.push(cycle);
        }
    }

    let loop_uv = original
        .iter()
        .map(|edges| -> Result<Vec<(f64, f64)>, BlendError> {
            let mut polygon = Vec::new();
            let period = surface_u_period(&surface);
            let mut previous_u: Option<f64> = arrangement_anchor;
            for (oriented, _) in edges {
                let edge = topo.edge(oriented.edge())?;
                let stored_start = topo.vertex(edge.start())?.point();
                let stored_end = topo.vertex(edge.end())?.point();
                let (domain_start, domain_end) =
                    edge.curve().domain_with_endpoints(stored_start, stored_end);
                for sample_index in 0..BATCH_CURVE_SAMPLES {
                    let fraction = sample_index as f64 / BATCH_CURVE_SAMPLES as f64;
                    let native_fraction = if oriented.is_forward() {
                        fraction
                    } else {
                        1.0 - fraction
                    };
                    let parameter = domain_start + (domain_end - domain_start) * native_fraction;
                    let point =
                        edge.curve()
                            .evaluate_with_endpoints(parameter, stored_start, stored_end);
                    let mut projected = uv(point);
                    if !projected.0.is_finite() || !projected.1.is_finite() {
                        return Err(BlendError::TrimmingFailure { face: face_id });
                    }
                    if let (Some(period), Some(reference)) = (period, previous_u) {
                        projected.0 -= period * ((projected.0 - reference) / period).round();
                    }
                    previous_u = Some(projected.0);
                    polygon.push(projected);
                }
            }
            Ok(polygon)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let point_in = |p: (f64, f64), polygon: &[(f64, f64)]| {
        let mut inside = false;
        for i in 0..polygon.len() {
            let a = polygon[i];
            let b = polygon[(i + 1) % polygon.len()];
            if (a.1 > p.1) != (b.1 > p.1) && p.0 < (b.0 - a.0) * (p.1 - a.1) / (b.1 - a.1) + a.0 {
                inside = !inside;
            }
        }
        inside
    };
    let point_in_restriction = |p: (f64, f64), path: &[((f64, f64), Point3)]| {
        let mut inside = false;
        for i in 0..path.len() {
            let a = path[i].0;
            let b = path[(i + 1) % path.len()].0;
            if (a.1 > p.1) != (b.1 > p.1) && p.0 < (b.0 - a.0) * (p.1 - a.1) / (b.1 - a.1) + a.0 {
                inside = !inside;
            }
        }
        inside
    };
    let mut kept = Vec::<(Vec<usize>, f64)>::new();
    for cycle in cycles {
        let a = nodes[half[cycle[0]].0].0;
        let b = nodes[half[cycle[0]].1].0;
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let scale = 1e-7_f64.max(dx.hypot(dy) * 1e-7);
        let sample = (
            (a.0 + b.0) * 0.5 - dy / dx.hypot(dy) * scale,
            (a.1 + b.1) * 0.5 + dx / dx.hypot(dy) * scale,
        );
        let material = point_in(sample, &loop_uv[0])
            && loop_uv[1..].iter().all(|hole| !point_in(sample, hole));
        if !material {
            continue;
        }
        let valid = restrictions.iter().enumerate().all(|(i, restriction)| {
            if closed_restrictions[i] {
                let path = &restriction_paths[i];
                let sample_inside = point_in_restriction(sample, path);
                return match restriction.keep {
                    TrimKeep::AwayFrom(point) => {
                        let point_inside = point_in_restriction(uv(point), path);
                        sample_inside != point_inside
                    }
                    TrimKeep::Side(side) => {
                        let signed_area = path
                            .windows(2)
                            .map(|pair| pair[0].0.0 * pair[1].0.1 - pair[0].0.1 * pair[1].0.0)
                            .sum::<f64>()
                            * 0.5;
                        let interior_is_left = signed_area > 0.0;
                        let keep_left = matches!(side, TrimSide::Left);
                        sample_inside == (interior_is_left == keep_left)
                    }
                };
            }
            let contains_contact = cycle.iter().any(|&half_edge| {
                segments.iter().any(|segment| {
                    segment.edge == contact_edges[i]
                        && ((segment.a == half[half_edge].0 && segment.b == half[half_edge].1)
                            || (segment.a == half[half_edge].1 && segment.b == half[half_edge].0))
                })
            });
            if !contains_contact {
                return true;
            }
            let (line_start, line_end, _, _) = restriction_lines[i];
            let side = (line_end.0 - line_start.0) * (sample.1 - line_start.1)
                - (line_end.1 - line_start.1) * (sample.0 - line_start.0);
            if side.abs() < 1e-8 {
                return true;
            }
            match restriction.keep {
                TrimKeep::AwayFrom(point) => {
                    let projected = uv(point);
                    let point_side = (line_end.0 - line_start.0) * (projected.1 - line_start.1)
                        - (line_end.1 - line_start.1) * (projected.0 - line_start.0);
                    side * point_side <= 0.0
                }
                TrimKeep::Side(TrimSide::Left) => {
                    if reversed {
                        side < 0.0
                    } else {
                        side > 0.0
                    }
                }
                TrimKeep::Side(TrimSide::Right) => {
                    if reversed {
                        side > 0.0
                    } else {
                        side < 0.0
                    }
                }
            }
        });
        if valid {
            let area = cycle
                .iter()
                .map(|&h| {
                    let p = nodes[half[h].0].0;
                    let q = nodes[half[h].1].0;
                    p.0 * q.1 - p.1 * q.0
                })
                .sum::<f64>()
                * 0.5;
            if area.abs() > 1e-12 {
                kept.push((cycle, area));
            }
        }
    }
    let outer_index = kept
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            a.1.abs()
                .partial_cmp(&b.1.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(index, _)| index);
    let make_wire = |topo: &mut Topology, cycle: &[usize]| -> Result<WireId, BlendError> {
        let edges = cycle
            .iter()
            .map(|&half_edge| {
                let segment = &segments[half[half_edge].2];
                Ok(OrientedEdge::new(segment.edge, half_edge % 2 == 0))
            })
            .collect::<Result<Vec<_>, BlendError>>()?;
        Ok(topo.add_wire(Wire::new(edges, true)?))
    };
    let mut outer_wire = outer_index
        .map(|index| make_wire(topo, &kept[index].0))
        .transpose()?;
    let mut inner_wires = Vec::new();
    for (index, (cycle, _)) in kept.iter().enumerate() {
        if Some(index) != outer_index {
            inner_wires.push(make_wire(topo, cycle)?);
        }
    }

    let mut source_closed_replacements = vec![None; source_closed_wires.len()];
    let mut unmatched_closed_wires = Vec::new();
    for (restriction_index, &closed) in closed_restrictions.iter().enumerate() {
        if !closed {
            continue;
        }
        let mut matched_source = None;
        let mut best_distance = f64::INFINITY;
        if let TrimKeep::AwayFrom(point) = restrictions[restriction_index].keep {
            for (source_index, source) in source_closed_wires.iter().enumerate() {
                let Some((_, _, seam)) = source else {
                    continue;
                };
                if source_closed_replacements[source_index].is_some() {
                    continue;
                }
                let distance = (*seam - point).length();
                if distance < best_distance {
                    best_distance = distance;
                    matched_source = Some(source_index);
                }
            }
            if best_distance > 1e-5 {
                matched_source = None;
            }
        }
        let forward = matched_source
            .and_then(|index| source_closed_wires[index].as_ref().map(|source| source.1))
            .unwrap_or(true);
        let wire = topo.add_wire(Wire::new(
            vec![OrientedEdge::new(contact_edges[restriction_index], forward)],
            true,
        )?);
        if let Some(source_index) = matched_source {
            source_closed_replacements[source_index] = Some(wire);
        } else {
            unmatched_closed_wires.push((restriction_index, wire));
        }
    }

    for (source_index, source) in source_closed_wires.iter().enumerate() {
        let Some((source_wire, _, _)) = source else {
            continue;
        };
        let replacement = source_closed_replacements[source_index];
        let was_split = original[source_index]
            .iter()
            .any(|(_, splits)| splits.len() > 2);
        if source_index == 0 {
            if let Some(wire) = replacement {
                outer_wire = Some(wire);
            } else if !was_split {
                outer_wire = Some(*source_wire);
            }
        } else if let Some(wire) = replacement {
            inner_wires.push(wire);
        } else if !was_split {
            inner_wires.push(*source_wire);
        }
    }

    let mut unmatched_outer = false;
    for (restriction_index, wire) in unmatched_closed_wires {
        let path = &restriction_paths[restriction_index];
        let keeps_inside = match restrictions[restriction_index].keep {
            TrimKeep::AwayFrom(point) => !point_in_restriction(uv(point), path),
            TrimKeep::Side(side) => {
                let signed_area = path
                    .windows(2)
                    .map(|pair| pair[0].0.0 * pair[1].0.1 - pair[0].0.1 * pair[1].0.0)
                    .sum::<f64>()
                    * 0.5;
                (signed_area > 0.0) == matches!(side, TrimSide::Left)
            }
        };
        if keeps_inside {
            if unmatched_outer {
                return Err(BlendError::TrimmingFailure { face: face_id });
            }
            outer_wire = Some(wire);
            unmatched_outer = true;
        } else {
            inner_wires.push(wire);
        }
    }
    let outer_wire = outer_wire.ok_or(BlendError::TrimmingFailure { face: face_id })?;
    let mut result_face = Face::new(outer_wire, inner_wires, surface.clone());
    result_face.set_reversed(reversed);
    let trimmed_face = topo.add_face(result_face);
    for (index, &edge) in contact_edges.iter().enumerate() {
        if surface.is_planar() && restrictions[index].pcurve.is_none() {
            continue;
        }
        let pcurve = if let Some(pcurve) = restrictions[index].pcurve.clone() {
            pcurve
        } else {
            let (a, b, _, _) = restriction_lines[index];
            let uv_curve = brepkit_math::curves2d::NurbsCurve2D::from_line(
                brepkit_math::vec::Point2::new(a.0, a.1),
                brepkit_math::vec::Point2::new(b.0, b.1),
            )
            .map_err(|_| BlendError::TrimmingFailure { face: face_id })?;
            brepkit_topology::pcurve::PCurve::new(
                brepkit_math::curves2d::Curve2D::Nurbs(uv_curve),
                0.0,
                1.0,
            )
        };
        topo.pcurves_mut().set(edge, trimmed_face, pcurve);
    }
    let copy_pcurves =
        |topo: &mut Topology, source_face: FaceId, target_face: FaceId| -> Result<(), BlendError> {
            let source = topo.face(source_face)?.clone();
            let source_wires: Vec<WireId> = std::iter::once(source.outer_wire())
                .chain(source.inner_wires().iter().copied())
                .collect();
            let mut curves = Vec::new();
            for wire_id in source_wires {
                for oriented in topo.wire(wire_id)?.edges() {
                    if let Some(pcurve) = topo.pcurves().get(oriented.edge(), source_face) {
                        curves.push((oriented.edge(), pcurve.clone()));
                    }
                }
            }
            for (old_edge, pcurve) in curves {
                if let Some((_, spans)) = split_spans.iter().find(|(edge, _)| *edge == old_edge) {
                    let start = pcurve.t_start();
                    let delta = pcurve.t_end() - start;
                    for &(new_edge, t0, t1) in spans {
                        topo.pcurves_mut().set(
                            new_edge,
                            target_face,
                            brepkit_topology::pcurve::PCurve::new(
                                pcurve.curve().clone(),
                                start + delta * t0,
                                start + delta * t1,
                            ),
                        );
                    }
                } else {
                    topo.pcurves_mut().set(old_edge, target_face, pcurve);
                }
            }
            Ok(())
        };
    copy_pcurves(topo, face_id, trimmed_face)?;

    // Clone only source neighbours that reference a copied boundary edge.
    // Every face in the arena is a candidate (no edge-to-face index here),
    // so each is read first and its wires copied only when one of them uses
    // a split edge: copying every face's wires grew the arena by a wire per
    // face on every trim, and a kernel holding many bodies made each fillet
    // take seconds.
    let split_ids: std::collections::HashSet<EdgeId> =
        split_edges.iter().map(|(old, _)| *old).collect();
    let mut incident_replacements = Vec::new();
    for source_face in source_face_ids {
        if source_face == face_id {
            continue;
        }
        let touches = {
            let source = topo.face(source_face)?;
            std::iter::once(source.outer_wire())
                .chain(source.inner_wires().iter().copied())
                .filter_map(|w| topo.wire(w).ok())
                .any(|w| w.edges().iter().any(|oe| split_ids.contains(&oe.edge())))
        };
        if !touches {
            continue;
        }
        let source = topo.face(source_face)?.clone();
        let mut changed = false;
        let mut clone_wire = |topo: &mut Topology, wire_id: WireId| -> Result<WireId, BlendError> {
            let wire = topo.wire(wire_id)?;
            let mut out = Vec::new();
            for oe in wire.edges() {
                if let Some((_, pieces)) = split_edges.iter().find(|(old, _)| *old == oe.edge()) {
                    changed = true;
                    if oe.is_forward() {
                        out.extend(pieces.iter().map(|&e| OrientedEdge::new(e, true)));
                    } else {
                        out.extend(pieces.iter().rev().map(|&e| OrientedEdge::new(e, false)));
                    }
                } else {
                    out.push(*oe);
                }
            }
            Ok(topo.add_wire(Wire::new(out, wire.is_closed())?))
        };
        let outer = clone_wire(topo, source.outer_wire())?;
        let inners = source
            .inner_wires()
            .iter()
            .copied()
            .map(|w| clone_wire(topo, w))
            .collect::<Result<Vec<_>, _>>()?;
        if changed {
            let mut replacement = Face::new(outer, inners, source.surface().clone());
            replacement.set_reversed(source.is_reversed());
            let replacement_id = topo.add_face(replacement);
            copy_pcurves(topo, source_face, replacement_id)?;
            incident_replacements.push((source_face, replacement_id));
        }
    }
    let source_vertex_nodes: std::collections::HashSet<usize> =
        node_for_vertex.values().copied().collect();
    let new_vertices = nodes
        .iter()
        .enumerate()
        .filter_map(|(index, (_, _, vertex))| {
            (!source_vertex_nodes.contains(&index)).then_some(*vertex)
        })
        .collect();
    let contact_pieces = contact_edges.iter().map(|&edge| vec![edge]).collect();
    Ok(BatchTrimResult {
        trimmed_face,
        contact_edges,
        contact_pieces,
        new_edges,
        new_vertices,
        incident_replacements,
    })
}
/// Rebuild a planar or curved support face from all restrictions at once.
///
/// The work runs in a transaction that is kept only after the complete
/// arrangement succeeds. This keeps explicit projection/intersection
/// failures non-destructive to the source topology.
pub fn trim_parametric_face_batch(
    topo: &mut Topology,
    scope: &SplitScope,
    face_id: FaceId,
    restrictions: &[ParametricRestriction],
    split_policy: BoundarySplitPolicy<'_>,
) -> Result<BatchTrimResult, BlendError> {
    topo.transaction(|topo| {
        trim_parametric_face_batch_in_place(topo, scope, face_id, restrictions, split_policy)
    })
}

/// Backwards-compatible planar entry point. The implementation is the same
/// transactional parametric arrangement, but this API rejects non-planar
/// surfaces so existing BK4 callers retain their contract.
pub fn trim_planar_face_batch(
    topo: &mut Topology,
    scope: &SplitScope,
    face_id: FaceId,
    restrictions: &[PlanarRestriction],
) -> Result<BatchTrimResult, BlendError> {
    if !topo.face(face_id)?.surface().is_planar() {
        return Err(BlendError::TrimmingFailure { face: face_id });
    }
    trim_parametric_face_batch(topo, scope, face_id, restrictions, BoundarySplitPolicy::All)
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_topology::Topology;

    /// A connector between two contact ends either side of a surface's `v`
    /// seam (a torus's tube, or a B-spline closed round in `v`) takes the
    /// near way across it: straight across the `v` range it ran the long way
    /// round the tube.
    #[test]
    fn connector_takes_the_near_way_across_a_v_seam() {
        let torus =
            brepkit_math::surfaces::ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 5.0, 1.0)
                .unwrap();
        let surface = FaceSurface::Torus(torus.clone());
        // The face only names the trim in an error.
        let (face, _, _) = make_square_face(&mut Topology::new());
        // One pair straddles v = 0, the other v = pi: whichever window the
        // projection reads, one of them crosses its seam.
        for v in [0.0, std::f64::consts::PI] {
            let (start, end) = (torus.evaluate(0.5, v - 0.1), torus.evaluate(0.5, v + 0.1));
            let (curve, _) = mapped_connector_geometry(&surface, start, end, face, 1e-4).unwrap();
            let EdgeCurve::NurbsCurve(curve) = curve else {
                panic!("a connector on a torus is a polyline");
            };
            let length: f64 = curve
                .control_points()
                .windows(2)
                .map(|pair| (pair[1] - pair[0]).length())
                .sum();
            assert!(
                (length - 0.2).abs() < 1e-3,
                "across v = {v}: connector {length} long, the tube's arc 0.2"
            );
        }
    }

    /// Helper: create a unit square face on the XY plane (z=0).
    ///
    /// Vertices:
    ///   v0 = (0,0,0), v1 = (1,0,0), v2 = (1,1,0), v3 = (0,1,0)
    ///
    /// Edges: v0→v1, v1→v2, v2→v3, v3→v0 (all Line, forward).
    fn make_square_face(topo: &mut Topology) -> (FaceId, [VertexId; 4], [EdgeId; 4]) {
        let v0 = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), VERTEX_TOL));
        let v1 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), VERTEX_TOL));
        let v2 = topo.add_vertex(Vertex::new(Point3::new(1.0, 1.0, 0.0), VERTEX_TOL));
        let v3 = topo.add_vertex(Vertex::new(Point3::new(0.0, 1.0, 0.0), VERTEX_TOL));

        let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line)); // bottom
        let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line)); // right
        let e2 = topo.add_edge(Edge::new(v2, v3, EdgeCurve::Line)); // top
        let e3 = topo.add_edge(Edge::new(v3, v0, EdgeCurve::Line)); // left

        let wire = Wire::new(
            vec![
                OrientedEdge::new(e0, true),
                OrientedEdge::new(e1, true),
                OrientedEdge::new(e2, true),
                OrientedEdge::new(e3, true),
            ],
            true,
        )
        .unwrap();
        let wire_id = topo.add_wire(wire);

        let surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let face = Face::new(wire_id, Vec::new(), surface);
        let face_id = topo.add_face(face);

        (face_id, [v0, v1, v2, v3], [e0, e1, e2, e3])
    }

    #[test]
    fn trim_through_a_presplit_boundary_vertex_succeeds() {
        // A previous stripe's propagated split leaves the boundary already
        // split exactly where this stripe's contact line meets it. The hit
        // registers on BOTH incident chords (t=1 on one, t=0 on the next)
        // — one geometric crossing counted twice — and the 2-hit gate used
        // to bail the whole trim.
        let mut topo = Topology::new();
        let v0 = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), VERTEX_TOL));
        let vm = topo.add_vertex(Vertex::new(Point3::new(0.5, 0.0, 0.0), VERTEX_TOL));
        let v1 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), VERTEX_TOL));
        let v2 = topo.add_vertex(Vertex::new(Point3::new(1.0, 1.0, 0.0), VERTEX_TOL));
        let v3 = topo.add_vertex(Vertex::new(Point3::new(0.0, 1.0, 0.0), VERTEX_TOL));
        let e0a = topo.add_edge(Edge::new(v0, vm, EdgeCurve::Line));
        let e0b = topo.add_edge(Edge::new(vm, v1, EdgeCurve::Line));
        let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
        let e2 = topo.add_edge(Edge::new(v2, v3, EdgeCurve::Line));
        let e3 = topo.add_edge(Edge::new(v3, v0, EdgeCurve::Line));
        let wire = Wire::new(
            vec![
                OrientedEdge::new(e0a, true),
                OrientedEdge::new(e0b, true),
                OrientedEdge::new(e1, true),
                OrientedEdge::new(e2, true),
                OrientedEdge::new(e3, true),
            ],
            true,
        )
        .unwrap();
        let wire_id = topo.add_wire(wire);
        let face_id = topo.add_face(Face::new(
            wire_id,
            Vec::new(),
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));

        let contact_3d = vec![Point3::new(0.5, 0.0, 0.0), Point3::new(0.5, 1.0, 0.0)];
        let contact_uv = vec![(0.5, 0.0), (0.5, 1.0)];
        let result = trim_face(
            &mut topo,
            &SplitScope::whole(),
            face_id,
            &contact_3d,
            &contact_uv,
            TrimKeep::Side(TrimSide::Left),
        )
        .expect("trim through a pre-split vertex should succeed");
        assert_ne!(result.trimmed_face, face_id, "face must actually trim");
        assert!(result.contact_edge.is_some());
    }

    #[test]
    fn trim_square_face_with_diagonal() {
        let mut topo = Topology::new();
        let (face_id, _verts, _edges) = make_square_face(&mut topo);

        // Contact line: from bottom edge midpoint (0.5, 0) to top edge midpoint (0.5, 1).
        // This is a vertical line splitting the square in half.
        let contact_3d = vec![Point3::new(0.5, 0.0, 0.0), Point3::new(0.5, 1.0, 0.0)];
        let contact_uv = vec![(0.5, 0.0), (0.5, 1.0)];

        let result = trim_face(
            &mut topo,
            &SplitScope::whole(),
            face_id,
            &contact_3d,
            &contact_uv,
            TrimKeep::Side(TrimSide::Left),
        )
        .expect("trim should succeed");

        // The trimmed face should have a new wire.
        let trimmed_face = topo.face(result.trimmed_face).unwrap();
        let trimmed_wire = topo.wire(trimmed_face.outer_wire()).unwrap();

        // Expect 4 edges: bottom-half, right-full, top-half, contact-edge
        // (for the right side) or bottom-half, contact-edge, top-half, left-full
        // (for the left side).
        assert_eq!(
            trimmed_wire.edges().len(),
            4,
            "trimmed wire should have 4 edges"
        );

        // 2 new vertices at the intersection points.
        assert_eq!(result.new_vertices.len(), 2);

        // 4 new sub-edges from splitting 2 boundary edges.
        assert_eq!(result.new_edges.len(), 4);

        // Verify intersection vertex positions.
        let va = topo.vertex(result.new_vertices[0]).unwrap().point();
        let vb = topo.vertex(result.new_vertices[1]).unwrap().point();
        // One should be at (0.5, 0, 0) and the other at (0.5, 1, 0).
        let pts: Vec<(f64, f64, f64)> = vec![(va.x(), va.y(), va.z()), (vb.x(), vb.y(), vb.z())];
        assert!(
            pts.iter()
                .any(|p| (p.0 - 0.5).abs() < 1e-10 && p.1.abs() < 1e-10),
            "expected intersection at (0.5, 0, 0)"
        );
        assert!(
            pts.iter()
                .any(|p| (p.0 - 0.5).abs() < 1e-10 && (p.1 - 1.0).abs() < 1e-10),
            "expected intersection at (0.5, 1, 0)"
        );
    }

    /// A 6 x 6 square with a unit-circle hole at its centre whose seam sits
    /// at pi/8, cut by the line x = 0.95: the hole crosses the line, but an
    /// even sampling of its circle from the seam (eighths of a turn) peaks
    /// at x = cos(pi/8) ~ 0.924 and would read it as wholly on one side.
    #[test]
    fn a_hole_crossing_the_contact_line_between_samples_refuses_the_trim() {
        use brepkit_math::curves::Circle3D;

        for side in [TrimSide::Left, TrimSide::Right] {
            let mut topo = Topology::new();
            let corners = [(-3.0, -3.0), (3.0, -3.0), (3.0, 3.0), (-3.0, 3.0)]
                .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), VERTEX_TOL)));
            let outer: Vec<OrientedEdge> = (0..4)
                .map(|i| {
                    let e = Edge::new(corners[i], corners[(i + 1) % 4], EdgeCurve::Line);
                    OrientedEdge::new(topo.add_edge(e), true)
                })
                .collect();
            let outer = topo.add_wire(Wire::new(outer, true).unwrap());
            let (sin, cos) = std::f64::consts::FRAC_PI_8.sin_cos();
            let circle = Circle3D::new_with_ref(
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                1.0,
                Vec3::new(cos, sin, 0.0),
            )
            .unwrap();
            let seam = topo.add_vertex(Vertex::new(circle.evaluate(0.0), VERTEX_TOL));
            let rim = topo.add_edge(Edge::new(seam, seam, EdgeCurve::Circle(circle)));
            let hole = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, false)], true).unwrap());
            let face_id = topo.add_face(Face::new(
                outer,
                vec![hole],
                FaceSurface::Plane {
                    normal: Vec3::new(0.0, 0.0, 1.0),
                    d: 0.0,
                },
            ));

            let contact_3d = vec![Point3::new(0.95, -3.0, 0.0), Point3::new(0.95, 3.0, 0.0)];
            let contact_uv = vec![(0.95, -3.0), (0.95, 3.0)];
            let result = trim_face(
                &mut topo,
                &SplitScope::whole(),
                face_id,
                &contact_3d,
                &contact_uv,
                TrimKeep::Side(side),
            );
            assert!(
                matches!(result, Err(BlendError::TrimmingFailure { face }) if face == face_id),
                "{side:?}: {result:?}"
            );
        }
    }

    /// Attach a neighbor square below the shared bottom edge `e0` of
    /// [`make_square_face`], in the y=0 plane. The neighbor traverses `e0`
    /// reversed (manifold convention).
    fn attach_neighbor_below(
        topo: &mut Topology,
        v0: VertexId,
        v1: VertexId,
        e0: EdgeId,
    ) -> FaceId {
        let v4 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, -1.0), VERTEX_TOL));
        let v5 = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, -1.0), VERTEX_TOL));
        let e5 = topo.add_edge(Edge::new(v0, v5, EdgeCurve::Line));
        let e6 = topo.add_edge(Edge::new(v5, v4, EdgeCurve::Line));
        let e7 = topo.add_edge(Edge::new(v4, v1, EdgeCurve::Line));
        let wire = Wire::new(
            vec![
                OrientedEdge::new(e0, false),
                OrientedEdge::new(e5, true),
                OrientedEdge::new(e6, true),
                OrientedEdge::new(e7, true),
            ],
            true,
        )
        .unwrap();
        let wire_id = topo.add_wire(wire);
        let surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, -1.0, 0.0),
            d: 0.0,
        };
        topo.add_face(Face::new(wire_id, Vec::new(), surface))
    }

    /// Verify each oriented edge's end vertex matches the next one's start.
    fn assert_wire_connected(topo: &Topology, face_id: FaceId) {
        let wire = topo.wire(topo.face(face_id).unwrap().outer_wire()).unwrap();
        let oes = wire.edges();
        for i in 0..oes.len() {
            let cur = topo.edge(oes[i].edge()).unwrap();
            let next_oe = oes[(i + 1) % oes.len()];
            let next = topo.edge(next_oe.edge()).unwrap();
            assert_eq!(
                oes[i].oriented_end(cur),
                next_oe.oriented_start(next),
                "wire of face {face_id:?} is disconnected at position {i}"
            );
        }
    }

    #[test]
    fn split_propagates_into_neighbor_wire() {
        let mut topo = Topology::new();
        let (face_id, verts, edges) = make_square_face(&mut topo);
        let neighbor = attach_neighbor_below(&mut topo, verts[0], verts[1], edges[0]);

        // Vertical contact line at x = 0.5 splits e0 (shared with the
        // neighbor) and e2 (unshared).
        let contact_3d = vec![Point3::new(0.5, 0.0, 0.0), Point3::new(0.5, 1.0, 0.0)];
        let contact_uv = vec![(0.5, 0.0), (0.5, 1.0)];
        let result = trim_face(
            &mut topo,
            &SplitScope::whole(),
            face_id,
            &contact_3d,
            &contact_uv,
            TrimKeep::Side(TrimSide::Left),
        )
        .expect("trim should succeed");

        // The neighbor must no longer reference the stale unsplit edge.
        let neighbor_wire = topo
            .wire(topo.face(neighbor).unwrap().outer_wire())
            .unwrap();
        assert!(
            neighbor_wire.edges().iter().all(|oe| oe.edge() != edges[0]),
            "neighbor still references the split edge {:?}",
            edges[0]
        );
        assert_eq!(
            neighbor_wire.edges().len(),
            5,
            "neighbor wire should gain one edge from the split"
        );
        assert_wire_connected(&topo, neighbor);
        assert_wire_connected(&topo, result.trimmed_face);

        // The neighbor's replacement must traverse v1 -> split vertex -> v0
        // (it referenced e0 reversed), passing through the split point.
        let split_v = result
            .new_vertices
            .iter()
            .copied()
            .find(|&vid| {
                let p = topo.vertex(vid).unwrap().point();
                p.y().abs() < 1e-9
            })
            .expect("split vertex on the shared edge");
        assert!(
            neighbor_wire.edges().iter().any(|oe| {
                let e = topo.edge(oe.edge()).unwrap();
                oe.oriented_start(e) == split_v
            }),
            "neighbor wire should pass through the split vertex"
        );

        // Exactly one sub-edge of the shared split is used by both the
        // trimmed face and the neighbor (the kept side); the other is used
        // by the neighbor alone.
        let trimmed_wire = topo
            .wire(topo.face(result.trimmed_face).unwrap().outer_wire())
            .unwrap();
        let shared_subs: Vec<EdgeId> = neighbor_wire
            .edges()
            .iter()
            .map(OrientedEdge::edge)
            .filter(|eid| trimmed_wire.edges().iter().any(|toe| toe.edge() == *eid))
            .collect();
        assert_eq!(
            shared_subs.len(),
            1,
            "exactly one sub-edge should be shared between the trimmed face \
             and the neighbor, got {shared_subs:?}"
        );
    }

    #[test]
    fn seam_style_repeated_edge_bails_without_mutation() {
        let mut topo = Topology::new();

        // Slit face: one edge traversed forward then reversed, so the same
        // EdgeId occupies two wire positions — the seam configuration. A
        // crossing contact line hits both positions.
        let v0 = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), VERTEX_TOL));
        let v1 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), VERTEX_TOL));
        let e_seam = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
        let wire = Wire::new(
            vec![
                OrientedEdge::new(e_seam, true),
                OrientedEdge::new(e_seam, false),
            ],
            true,
        )
        .unwrap();
        let wire_id = topo.add_wire(wire);
        let surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let face_id = topo.add_face(Face::new(wire_id, Vec::new(), surface));

        let n_vertices = topo.num_vertices();
        let n_edges = topo.num_edges();

        let contact_3d = vec![Point3::new(0.5, -1.0, 0.0), Point3::new(0.5, 1.0, 0.0)];
        let contact_uv = vec![(0.5, -1.0), (0.5, 1.0)];
        let result = trim_face(
            &mut topo,
            &SplitScope::whole(),
            face_id,
            &contact_3d,
            &contact_uv,
            TrimKeep::Side(TrimSide::Left),
        );
        assert!(
            matches!(result, Err(BlendError::TrimmingFailure { .. })),
            "two hits on one repeated edge must be rejected"
        );

        // The failure path must not have mutated anything: no minted
        // vertices/edges and the wire still references the seam edge twice.
        assert_eq!(topo.num_vertices(), n_vertices);
        assert_eq!(topo.num_edges(), n_edges);
        let wire = topo.wire(wire_id).unwrap();
        assert_eq!(wire.edges().len(), 2);
        assert!(wire.edges().iter().all(|oe| oe.edge() == e_seam));
    }

    #[test]
    fn propagate_split_drops_stale_pcurve_entries() {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::vec::{Point2, Vec2};
        use brepkit_topology::pcurve::PCurve;

        let mut topo = Topology::new();
        let (face_id, verts, edges) = make_square_face(&mut topo);
        let neighbor = attach_neighbor_below(&mut topo, verts[0], verts[1], edges[0]);

        let line = Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap();
        topo.pcurves_mut().set(
            edges[0],
            neighbor,
            PCurve::new(Curve2D::Line(line), 0.0, 1.0),
        );

        let contact_3d = vec![Point3::new(0.5, 0.0, 0.0), Point3::new(0.5, 1.0, 0.0)];
        let contact_uv = vec![(0.5, 0.0), (0.5, 1.0)];
        trim_face(
            &mut topo,
            &SplitScope::whole(),
            face_id,
            &contact_3d,
            &contact_uv,
            TrimKeep::Side(TrimSide::Left),
        )
        .expect("trim should succeed");

        assert!(
            !topo.pcurves().contains(edges[0], neighbor),
            "stale pcurve entry for the replaced edge must be removed"
        );
    }

    #[test]
    fn a_face_out_of_scope_keeps_its_edge_and_its_pcurve() {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::vec::{Point2, Vec2};
        use brepkit_topology::pcurve::PCurve;

        let mut topo = Topology::new();
        let (face_id, verts, edges) = make_square_face(&mut topo);
        let neighbor = attach_neighbor_below(&mut topo, verts[0], verts[1], edges[0]);
        let line = Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap();
        topo.pcurves_mut().set(
            edges[0],
            neighbor,
            PCurve::new(Curve2D::Line(line), 0.0, 1.0),
        );
        let scope = SplitScope {
            faces: vec![face_id],
            wires: vec![topo.face(face_id).unwrap().outer_wire()],
            first_new_face: topo.num_faces(),
            first_new_wire: topo.num_wires(),
            first_new_vertex: None,
        };

        let contact_3d = vec![Point3::new(0.5, 0.0, 0.0), Point3::new(0.5, 1.0, 0.0)];
        let contact_uv = vec![(0.5, 0.0), (0.5, 1.0)];
        trim_face(
            &mut topo,
            &scope,
            face_id,
            &contact_3d,
            &contact_uv,
            TrimKeep::Side(TrimSide::Left),
        )
        .expect("trim should succeed");

        let wire = topo.face(neighbor).unwrap().outer_wire();
        assert!(
            topo.wire(wire)
                .unwrap()
                .edges()
                .iter()
                .any(|oe| oe.edge() == edges[0]),
            "a face out of scope keeps the whole edge"
        );
        assert!(
            topo.pcurves().contains(edges[0], neighbor),
            "and the pcurve of that edge"
        );
    }

    #[test]
    fn trim_preserves_surface() {
        let mut topo = Topology::new();
        let (face_id, _verts, _edges) = make_square_face(&mut topo);

        let contact_3d = vec![Point3::new(0.5, 0.0, 0.0), Point3::new(0.5, 1.0, 0.0)];
        let contact_uv = vec![(0.5, 0.0), (0.5, 1.0)];

        let result = trim_face(
            &mut topo,
            &SplitScope::whole(),
            face_id,
            &contact_3d,
            &contact_uv,
            TrimKeep::Side(TrimSide::Right),
        )
        .expect("trim should succeed");

        let original = topo.face(face_id).unwrap();
        let trimmed = topo.face(result.trimmed_face).unwrap();

        // Both should be Plane with the same normal.
        match (original.surface(), trimmed.surface()) {
            (
                FaceSurface::Plane {
                    normal: n1, d: d1, ..
                },
                FaceSurface::Plane {
                    normal: n2, d: d2, ..
                },
            ) => {
                assert!((n1.x() - n2.x()).abs() < 1e-14);
                assert!((n1.y() - n2.y()).abs() < 1e-14);
                assert!((n1.z() - n2.z()).abs() < 1e-14);
                assert!((d1 - d2).abs() < 1e-14);
            }
            _ => panic!("expected both faces to be Plane"),
        }
    }

    #[test]
    fn non_planar_face_returns_untrimmed() {
        use brepkit_math::surfaces::CylindricalSurface;

        let mut topo = Topology::new();

        // Create a minimal face with a cylindrical surface.
        let v0 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), VERTEX_TOL));
        let v1 = topo.add_vertex(Vertex::new(Point3::new(0.0, 1.0, 0.0), VERTEX_TOL));
        let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
        let e1 = topo.add_edge(Edge::new(v1, v0, EdgeCurve::Line));

        let wire = Wire::new(
            vec![OrientedEdge::new(e0, true), OrientedEdge::new(e1, true)],
            true,
        )
        .unwrap();
        let wire_id = topo.add_wire(wire);

        let cyl_surface =
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap();
        let surface = FaceSurface::Cylinder(cyl_surface);
        let face = Face::new(wire_id, Vec::new(), surface);
        let face_id = topo.add_face(face);

        let contact_3d = vec![Point3::new(0.5, 0.0, 0.0), Point3::new(0.5, 1.0, 0.0)];
        let contact_uv = vec![(0.5, 0.0), (0.5, 1.0)];

        let result = trim_face(
            &mut topo,
            &SplitScope::whole(),
            face_id,
            &contact_3d,
            &contact_uv,
            TrimKeep::Side(TrimSide::Left),
        )
        .expect("should return untrimmed result");

        // Untrimmed: same face, no new topology.
        assert_eq!(result.trimmed_face, face_id);
        assert!(result.new_edges.is_empty());
        assert!(result.new_vertices.is_empty());
    }

    #[test]
    fn segment_intersect_2d_crossing() {
        // Two crossing segments.
        let t = segment_intersect_2d((0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0));
        assert!(t.is_some());
        let t = t.unwrap();
        assert!((t - 0.5).abs() < 1e-10, "t={t}");
    }

    #[test]
    fn batch_rebuilds_one_and_two_restrictions_atomically() {
        let mut topo = Topology::new();
        let (face_id, _, _) = make_square_face(&mut topo);
        let source_wire = topo.face(face_id).unwrap().outer_wire();
        let before = topo.wire(source_wire).unwrap().clone();
        let mut left = PlanarRestriction::new(
            vec![Point3::new(0.25, 0.0, 0.0), Point3::new(0.25, 1.0, 0.0)],
            TrimKeep::Side(TrimSide::Right),
        );
        left.curve = Some(EdgeCurve::Line);
        let mut right = PlanarRestriction::new(
            vec![Point3::new(0.75, 0.0, 0.0), Point3::new(0.75, 1.0, 0.0)],
            TrimKeep::Side(TrimSide::Left),
        );
        right.curve = Some(EdgeCurve::Line);
        let result =
            trim_planar_face_batch(&mut topo, &SplitScope::whole(), face_id, &[left, right])
                .unwrap();
        assert_ne!(result.trimmed_face, face_id);
        let wire_edges = |wire: &Wire| {
            wire.edges()
                .iter()
                .map(|oe| (oe.edge(), oe.is_forward()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            wire_edges(topo.wire(source_wire).unwrap()),
            wire_edges(&before),
            "source wire was rewritten"
        );
        assert_eq!(
            topo.wire(topo.face(result.trimmed_face).unwrap().outer_wire())
                .unwrap()
                .edges()
                .len(),
            4
        );
    }
    #[test]
    fn curved_projection_failure_is_explicit_and_source_stable() {
        use brepkit_math::surfaces::CylindricalSurface;

        let mut topo = Topology::new();
        let v0 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), VERTEX_TOL));
        let v1 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 1.0), VERTEX_TOL));
        let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
        let e1 = topo.add_edge(Edge::new(v1, v0, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![OrientedEdge::new(e0, true), OrientedEdge::new(e1, true)],
                true,
            )
            .unwrap(),
        );
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap(),
        );
        let face = topo.add_face(Face::new(wire, Vec::new(), surface));
        let counts = (topo.num_vertices(), topo.num_edges(), topo.num_faces());
        let restriction = ParametricRestriction::new(
            vec![Point3::new(2.0, 0.0, 0.0), Point3::new(2.0, 0.0, 1.0)],
            TrimKeep::Side(TrimSide::Left),
        );
        assert!(
            matches!(
                trim_parametric_face_batch(&mut topo, &SplitScope::whole(), face, &[restriction], BoundarySplitPolicy::All),
                Err(BlendError::TrimmingFailure { face: failed }) if failed == face
            ),
            "off-surface projection must be an explicit failure"
        );
        assert_eq!(
            counts,
            (topo.num_vertices(), topo.num_edges(), topo.num_faces()),
            "forced curved projection failure must not mutate source topology"
        );
    }

    #[test]
    fn cylinder_uv_batch_rebuilds_shared_restriction() {
        use brepkit_math::surfaces::CylindricalSurface;

        let mut topo = Topology::new();
        let surface =
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap();
        let point = |u: f64, v: f64| surface.evaluate(u, v);
        let p00 = point(0.0, 0.0);
        let p10 = point(std::f64::consts::FRAC_PI_2, 0.0);
        let p11 = point(std::f64::consts::FRAC_PI_2, 1.0);
        let p01 = point(0.0, 1.0);
        let v00 = topo.add_vertex(Vertex::new(p00, VERTEX_TOL));
        let v10 = topo.add_vertex(Vertex::new(p10, VERTEX_TOL));
        let v11 = topo.add_vertex(Vertex::new(p11, VERTEX_TOL));
        let v01 = topo.add_vertex(Vertex::new(p01, VERTEX_TOL));
        let e0 = topo.add_edge(Edge::new(
            v00,
            v10,
            EdgeCurve::Circle(
                brepkit_math::curves::Circle3D::new(
                    Point3::new(0.0, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, 1.0),
                    1.0,
                )
                .unwrap(),
            ),
        ));
        let e1 = topo.add_edge(Edge::new(v10, v11, EdgeCurve::Line));
        let e2 = topo.add_edge(Edge::new(
            v01,
            v11,
            EdgeCurve::Circle(
                brepkit_math::curves::Circle3D::new(
                    Point3::new(0.0, 0.0, 1.0),
                    Vec3::new(0.0, 0.0, 1.0),
                    1.0,
                )
                .unwrap(),
            ),
        ));
        let e3 = topo.add_edge(Edge::new(v00, v01, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(e0, true),
                    OrientedEdge::new(e1, true),
                    OrientedEdge::new(e2, false),
                    OrientedEdge::new(e3, false),
                ],
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(
            wire,
            Vec::new(),
            FaceSurface::Cylinder(surface.clone()),
        ));
        let mut restriction = ParametricRestriction::new(
            vec![
                point(std::f64::consts::FRAC_PI_4, 0.0),
                point(std::f64::consts::FRAC_PI_4, 1.0),
            ],
            TrimKeep::Side(TrimSide::Right),
        );
        restriction.curve = Some(EdgeCurve::Line);
        let result = trim_parametric_face_batch(
            &mut topo,
            &SplitScope::whole(),
            face,
            &[restriction],
            BoundarySplitPolicy::All,
        )
        .unwrap();
        assert_ne!(result.trimmed_face, face);
        assert_eq!(result.contact_edges.len(), 1);
        assert!(
            topo.pcurves()
                .get(result.contact_edges[0], result.trimmed_face)
                .is_some()
        );
    }
    fn add_parametric_quad(
        topo: &mut Topology,
        surface: FaceSurface,
        points: [Point3; 4],
        curves: [EdgeCurve; 4],
    ) -> FaceId {
        let vertices = points.map(|point| topo.add_vertex(Vertex::new(point, VERTEX_TOL)));
        let edges = [
            topo.add_edge(Edge::new(vertices[0], vertices[1], curves[0].clone())),
            topo.add_edge(Edge::new(vertices[1], vertices[2], curves[1].clone())),
            topo.add_edge(Edge::new(vertices[3], vertices[2], curves[2].clone())),
            topo.add_edge(Edge::new(vertices[0], vertices[3], curves[3].clone())),
        ];
        let wire = topo.add_wire(
            Wire::new(
                [
                    OrientedEdge::new(edges[0], true),
                    OrientedEdge::new(edges[1], true),
                    OrientedEdge::new(edges[2], false),
                    OrientedEdge::new(edges[3], false),
                ]
                .to_vec(),
                true,
            )
            .unwrap(),
        );
        topo.add_face(Face::new(wire, Vec::new(), surface))
    }

    #[test]
    fn cone_support_face_uses_native_uv_batch() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ConicalSurface;

        let mut topo = Topology::new();
        let cone = ConicalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 0.35)
            .unwrap();
        let point = |u: f64, v: f64| cone.evaluate(u, v);
        let circle = |v: f64| {
            EdgeCurve::Circle(
                Circle3D::new(
                    cone.apex() + cone.axis() * (cone.half_angle().sin() * v),
                    cone.axis(),
                    cone.radius_at(v),
                )
                .unwrap(),
            )
        };
        let face = add_parametric_quad(
            &mut topo,
            FaceSurface::Cone(cone.clone()),
            [
                point(0.2, 1.0),
                point(1.4, 1.0),
                point(1.4, 2.0),
                point(0.2, 2.0),
            ],
            [circle(1.0), EdgeCurve::Line, circle(2.0), EdgeCurve::Line],
        );
        let result = trim_parametric_face_batch(
            &mut topo,
            &SplitScope::whole(),
            face,
            &[ParametricRestriction::new(
                vec![point(0.8, 1.0), point(0.8, 2.0)],
                TrimKeep::Side(TrimSide::Right),
            )],
            BoundarySplitPolicy::All,
        );
        assert!(result.is_ok(), "native cone UV support must rebuild");
    }

    #[test]
    fn nurbs_support_face_rebuilds_and_preserves_surface() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        let mut topo = Topology::new();
        let surface = NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 1.0, 0.0)],
                vec![Point3::new(1.0, 0.0, 0.0), Point3::new(1.0, 1.0, 0.0)],
            ],
            vec![vec![1.0, 1.0], vec![1.0, 1.0]],
        )
        .unwrap();
        let face = add_parametric_quad(
            &mut topo,
            FaceSurface::Nurbs(surface),
            [
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(1.0, 1.0, 0.0),
                Point3::new(0.0, 1.0, 0.0),
            ],
            [
                EdgeCurve::Line,
                EdgeCurve::Line,
                EdgeCurve::Line,
                EdgeCurve::Line,
            ],
        );
        let result = trim_parametric_face_batch(
            &mut topo,
            &SplitScope::whole(),
            face,
            &[ParametricRestriction::new(
                vec![Point3::new(0.5, 0.0, 0.0), Point3::new(0.5, 1.0, 0.0)],
                TrimKeep::Side(TrimSide::Right),
            )],
            BoundarySplitPolicy::All,
        );
        assert!(
            result.is_ok(),
            "NURBS support must use its parameterization"
        );
        let trimmed = result.unwrap().trimmed_face;
        assert!(matches!(
            topo.face(trimmed).unwrap().surface(),
            FaceSurface::Nurbs(_)
        ));
    }

    #[test]
    fn torus_periodic_seam_batch_rebuilds_curved_patch() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        let mut topo = Topology::new();
        let torus = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 3.0, 1.0).unwrap();
        let point = |u: f64, v: f64| torus.evaluate(u, v);
        let circle_u = |v: f64| {
            EdgeCurve::Circle(
                Circle3D::new_with_ref(
                    Point3::new(0.0, 0.0, v.sin()),
                    Vec3::new(0.0, 0.0, 1.0),
                    3.0 + v.cos(),
                    Vec3::new(1.0, 0.0, 0.0),
                )
                .unwrap(),
            )
        };
        let circle_v = |u: f64| {
            let radial = Vec3::new(u.cos(), u.sin(), 0.0);
            let tangent = Vec3::new(-u.sin(), u.cos(), 0.0);
            EdgeCurve::Circle(
                Circle3D::new_with_ref(
                    Point3::new(3.0 * u.cos(), 3.0 * u.sin(), 0.0),
                    -tangent,
                    1.0,
                    radial,
                )
                .unwrap(),
            )
        };
        let u0 = std::f64::consts::TAU - 0.5;
        let u1 = std::f64::consts::TAU + 0.5;
        let v0 = 0.4;
        let v1 = 1.4;
        let face = add_parametric_quad(
            &mut topo,
            FaceSurface::Torus(torus.clone()),
            [point(u0, v0), point(u1, v0), point(u1, v1), point(u0, v1)],
            [circle_u(v0), circle_v(u1), circle_u(v1), circle_v(u0)],
        );
        let mut restriction = ParametricRestriction::new(
            vec![point(6.1, v0), point(6.1, v1)],
            TrimKeep::Side(TrimSide::Right),
        );
        let pcurve = brepkit_math::curves2d::Curve2D::Nurbs(
            brepkit_math::curves2d::NurbsCurve2D::new(
                2,
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                vec![
                    brepkit_math::vec::Point2::new(6.1, v0),
                    brepkit_math::vec::Point2::new(6.25, 0.9),
                    brepkit_math::vec::Point2::new(6.1, v1),
                ],
                vec![1.0, 1.0, 1.0],
            )
            .unwrap(),
        );
        restriction.pcurve = Some(brepkit_topology::pcurve::PCurve::new(pcurve, 0.0, 1.0));
        let result = trim_parametric_face_batch(
            &mut topo,
            &SplitScope::whole(),
            face,
            &[restriction],
            BoundarySplitPolicy::All,
        );
        assert!(
            result.is_ok(),
            "periodic torus patch must rebuild: {result:?}"
        );
        let result = result.unwrap();
        assert_ne!(result.trimmed_face, face);
        assert_eq!(result.contact_edges.len(), 1);
    }

    /// A 20 x 20 plane face about the origin in `z = 0` with a round hole of
    /// radius `hole` about each of `holes`, and its hole wires' edges.
    fn face_with_round_holes(
        topo: &mut Topology,
        holes: &[((f64, f64), f64)],
    ) -> (FaceId, Vec<EdgeId>) {
        let corners = [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)];
        let ids: Vec<_> = corners
            .iter()
            .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), VERTEX_TOL)))
            .collect();
        let outer: Vec<_> = (0..4)
            .map(|k| {
                let edge = topo.add_edge(Edge::new(ids[k], ids[(k + 1) % 4], EdgeCurve::Line));
                OrientedEdge::new(edge, true)
            })
            .collect();
        let outer = topo.add_wire(Wire::new(outer, true).unwrap());
        let mut inner = Vec::new();
        let mut hole_edges = Vec::new();
        for &((x, y), radius) in holes {
            let circle = brepkit_math::curves::Circle3D::new(
                Point3::new(x, y, 0.0),
                Vec3::new(0.0, 0.0, -1.0),
                radius,
            )
            .unwrap();
            let v = topo.add_vertex(Vertex::new(circle.evaluate(0.0), VERTEX_TOL));
            let edge = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle)));
            hole_edges.push(edge);
            inner
                .push(topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap()));
        }
        let face = topo.add_face(Face::new(
            outer,
            inner,
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        (face, hole_edges)
    }

    /// A closed contact round the origin of radius `radius` in `z = 0`.
    fn closed_contact(
        radius: f64,
        keep: TrimKeep,
        source_edges: Vec<EdgeId>,
    ) -> ParametricRestriction {
        let circle = brepkit_math::curves::Circle3D::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            radius,
        )
        .unwrap();
        let start = circle.evaluate(0.0);
        ParametricRestriction {
            contact_3d: vec![start, start],
            keep,
            curve: Some(EdgeCurve::Circle(circle)),
            pcurve: None,
            source_edges,
        }
    }

    /// Whether the hole guard accepts a radius-3 contact keeping its inside
    /// on a face with one hole of radius `hole` about `center`.
    fn hole_guard_accepts(center: (f64, f64), hole: f64, keep: TrimKeep) -> bool {
        let mut topo = Topology::new();
        let (face, _) = face_with_round_holes(&mut topo, &[(center, hole)]);
        check_holes_clear_of_closed_contacts(&topo, face, &[closed_contact(3.0, keep, vec![])])
            .is_ok()
    }

    #[test]
    fn hole_guard_takes_a_hole_wholly_on_the_kept_side() {
        let away = TrimKeep::AwayFrom(Point3::new(9.0, 0.0, 0.0));
        assert!(hole_guard_accepts((1.0, 0.0), 0.8, away));
        // 0.01 clear of the contact.
        assert!(hole_guard_accepts((2.19, 0.0), 0.8, away));
        // The contact runs counter-clockwise about +z: its inside is on its
        // left.
        assert!(hole_guard_accepts(
            (1.0, 0.0),
            0.8,
            TrimKeep::Side(TrimSide::Left)
        ));
    }

    #[test]
    fn hole_guard_refuses_a_hole_across_or_beyond_the_contact() {
        let away = TrimKeep::AwayFrom(Point3::new(9.0, 0.0, 0.0));
        assert!(!hole_guard_accepts((2.5, 0.0), 0.8, away));
        assert!(!hole_guard_accepts((5.0, 0.0), 0.8, away));
        assert!(!hole_guard_accepts(
            (1.0, 0.0),
            0.8,
            TrimKeep::Side(TrimSide::Right)
        ));
    }

    /// A hole reaching 2e-4 past the contact halfway between two of the
    /// contact's samples, where every sample of both lies on the kept side.
    #[test]
    fn hole_guard_sees_a_crossing_between_samples() {
        let half_step = std::f64::consts::PI / f64::from(16 * HOLE_SAMPLES);
        let (sin, cos) = (half_step * 7.0).sin_cos();
        let center = (2.2002 * cos, 2.2002 * sin);
        assert!(!hole_guard_accepts(
            center,
            0.8,
            TrimKeep::AwayFrom(Point3::new(9.0, 0.0, 0.0))
        ));
    }

    /// A hole whose own rim a second contact rounds is exempt from that
    /// contact alone: the rim's contact still sees it, and the two contacts
    /// must stay clear of each other.
    #[test]
    fn hole_guard_exempts_a_hole_only_from_its_own_round() {
        let mut topo = Topology::new();
        let (face, edges) = face_with_round_holes(&mut topo, &[((2.5, 0.0), 0.8)]);
        let rim = closed_contact(3.0, TrimKeep::AwayFrom(Point3::new(9.0, 0.0, 0.0)), vec![]);
        // The hole's own round, a contact of radius 1.2 about the hole's
        // centre, keeping its outside.
        let circle = brepkit_math::curves::Circle3D::new(
            Point3::new(2.5, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.2,
        )
        .unwrap();
        let start = circle.evaluate(0.0);
        let own = ParametricRestriction {
            contact_3d: vec![start, start],
            keep: TrimKeep::AwayFrom(Point3::new(2.5, 0.0, 0.0)),
            curve: Some(EdgeCurve::Circle(circle)),
            pcurve: None,
            source_edges: edges,
        };
        assert!(
            check_holes_clear_of_closed_contacts(&topo, face, std::slice::from_ref(&own)).is_ok()
        );
        assert!(check_holes_clear_of_closed_contacts(&topo, face, &[rim, own]).is_err());
    }

    /// An open contact along the first outer edge of `face` (from
    /// (-10, -10) to (10, -10)), standing `width` off it.
    fn open_contact_along_first_edge(
        topo: &Topology,
        face: FaceId,
        width: f64,
    ) -> ParametricRestriction {
        let outer = topo.face(face).unwrap().outer_wire();
        let edge = topo.wire(outer).unwrap().edges()[0].edge();
        ParametricRestriction {
            contact_3d: vec![
                Point3::new(-10.0, -10.0 + width, 0.0),
                Point3::new(10.0, -10.0 + width, 0.0),
            ],
            keep: TrimKeep::AwayFrom(Point3::new(0.0, -10.0, 0.0)),
            curve: Some(EdgeCurve::Line),
            pcurve: None,
            source_edges: vec![edge],
        }
    }

    fn hole_guard_samples(
        topo: &Topology,
        face: FaceId,
        restrictions: &[ParametricRestriction],
    ) -> (bool, usize) {
        PLANE_HOLE_GUARD_SAMPLES.with(|count| count.set(0));
        let ok = check_holes_clear_of_closed_contacts(topo, face, restrictions).is_ok();
        (ok, PLANE_HOLE_GUARD_SAMPLES.with(std::cell::Cell::get))
    }

    /// On a face with no hole, an open contact and a lone closed contact
    /// have nothing to be checked against, so the guard reads no curve. With
    /// a hole, it reads them, and still refuses a hole under the band.
    #[test]
    fn hole_guard_reads_no_curve_on_a_face_with_no_hole() {
        let away = TrimKeep::AwayFrom(Point3::new(9.0, 0.0, 0.0));
        let mut topo = Topology::new();
        let (face, _) = face_with_round_holes(&mut topo, &[]);
        let open = open_contact_along_first_edge(&topo, face, 1.0);
        assert_eq!(
            hole_guard_samples(&topo, face, &[open, closed_contact(3.0, away, vec![])]),
            (true, 0)
        );

        let (clear, _) = face_with_round_holes(&mut topo, &[((0.0, 5.0), 1.0)]);
        let open = open_contact_along_first_edge(&topo, clear, 1.0);
        let (ok, samples) = hole_guard_samples(&topo, clear, &[open]);
        assert!(ok);
        assert!(samples > 0);

        let (under, _) = face_with_round_holes(&mut topo, &[((0.0, -9.5), 0.2)]);
        let open = open_contact_along_first_edge(&topo, under, 1.0);
        assert!(!hole_guard_samples(&topo, under, &[open]).0);

        // Two closed contacts that cross are still refused on a face with
        // no hole.
        let (plain, _) = face_with_round_holes(&mut topo, &[]);
        let crossing = closed_contact(3.0, away, vec![]);
        let circle = brepkit_math::curves::Circle3D::new(
            Point3::new(4.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2.0,
        )
        .unwrap();
        let start = circle.evaluate(0.0);
        let other = ParametricRestriction {
            contact_3d: vec![start, start],
            keep: away,
            curve: Some(EdgeCurve::Circle(circle)),
            pcurve: None,
            source_edges: vec![],
        };
        let (ok, samples) = hole_guard_samples(&topo, plain, &[crossing, other]);
        assert!(!ok);
        assert!(samples > 0);
    }

    #[test]
    fn batch_rebuilds_outer_and_inner_wires() {
        let mut topo = Topology::new();
        let (face_id, _, _) = make_square_face(&mut topo);
        let hole_points = [
            Point3::new(0.25, 0.25, 0.0),
            Point3::new(0.75, 0.25, 0.0),
            Point3::new(0.75, 0.75, 0.0),
            Point3::new(0.25, 0.75, 0.0),
        ];
        let hole_vertices =
            hole_points.map(|point| topo.add_vertex(Vertex::new(point, VERTEX_TOL)));
        let hole_edges = [
            topo.add_edge(Edge::new(
                hole_vertices[0],
                hole_vertices[1],
                EdgeCurve::Line,
            )),
            topo.add_edge(Edge::new(
                hole_vertices[1],
                hole_vertices[2],
                EdgeCurve::Line,
            )),
            topo.add_edge(Edge::new(
                hole_vertices[2],
                hole_vertices[3],
                EdgeCurve::Line,
            )),
            topo.add_edge(Edge::new(
                hole_vertices[3],
                hole_vertices[0],
                EdgeCurve::Line,
            )),
        ];
        let hole_wire = topo.add_wire(
            Wire::new(
                hole_edges
                    .map(|edge| OrientedEdge::new(edge, true))
                    .to_vec(),
                true,
            )
            .unwrap(),
        );
        let outer_wire = topo.face(face_id).unwrap().outer_wire();
        let surface = topo.face(face_id).unwrap().surface().clone();
        let replacement = topo.add_face(Face::new(outer_wire, vec![hole_wire], surface));
        let restriction = ParametricRestriction::new(
            vec![Point3::new(0.5, 0.0, 0.0), Point3::new(0.5, 1.0, 0.0)],
            TrimKeep::Side(TrimSide::Right),
        );
        let result = trim_parametric_face_batch(
            &mut topo,
            &SplitScope::whole(),
            replacement,
            &[restriction],
            BoundarySplitPolicy::All,
        )
        .unwrap();
        let trimmed = topo.face(result.trimmed_face).unwrap();
        assert_eq!(trimmed.inner_wires().len(), 1);
        assert!(topo.wire(trimmed.inner_wires()[0]).unwrap().is_closed());
    }

    #[test]
    fn batch_rebuilds_incident_faces_copy_on_write() {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::vec::{Point2, Vec2};
        use brepkit_topology::pcurve::PCurve;

        let mut topo = Topology::new();
        let (face_id, verts, edges) = make_square_face(&mut topo);
        let neighbor = attach_neighbor_below(&mut topo, verts[0], verts[1], edges[0]);
        let pcurve = PCurve::new(
            Curve2D::Line(Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap()),
            0.0,
            1.0,
        );
        topo.pcurves_mut().set(edges[0], face_id, pcurve.clone());
        topo.pcurves_mut().set(edges[0], neighbor, pcurve);
        let source_wire = topo.face(face_id).unwrap().outer_wire();
        let neighbor_wire = topo.face(neighbor).unwrap().outer_wire();
        let edge_signature = |wire: &Wire| {
            wire.edges()
                .iter()
                .map(|oe| (oe.edge(), oe.is_forward()))
                .collect::<Vec<_>>()
        };
        let source_before = edge_signature(topo.wire(source_wire).unwrap());
        let neighbor_before = edge_signature(topo.wire(neighbor_wire).unwrap());
        let restriction = PlanarRestriction::new(
            vec![Point3::new(0.5, 0.0, 0.0), Point3::new(0.5, 1.0, 0.0)],
            TrimKeep::Side(TrimSide::Right),
        );

        let result =
            trim_planar_face_batch(&mut topo, &SplitScope::whole(), face_id, &[restriction])
                .unwrap();

        assert_eq!(
            edge_signature(topo.wire(source_wire).unwrap()),
            source_before,
            "source wire must remain unchanged",
        );
        assert_eq!(
            edge_signature(topo.wire(neighbor_wire).unwrap()),
            neighbor_before,
            "incident source wire must remain unchanged",
        );
        let replacement = result
            .incident_replacements
            .iter()
            .find(|&&(source, _)| source == neighbor)
            .map(|&(_, replacement)| replacement)
            .expect("split incident face must receive a COW replacement");
        let replacement_wire = topo
            .wire(topo.face(replacement).unwrap().outer_wire())
            .unwrap();
        assert!(
            replacement_wire
                .edges()
                .iter()
                .any(|oe| topo.pcurves().get(oe.edge(), replacement).is_some()),
            "COW replacement must preserve source pcurves on split pieces",
        );
        let trimmed = result.trimmed_face;
        let trimmed_wire = topo.wire(topo.face(trimmed).unwrap().outer_wire()).unwrap();
        assert!(
            trimmed_wire
                .edges()
                .iter()
                .any(|oe| topo.pcurves().get(oe.edge(), trimmed).is_some()),
            "trimmed face must preserve source pcurves on split pieces",
        );
        assert!(
            replacement_wire
                .edges()
                .iter()
                .all(|oe| oe.edge() != edges[0])
        );
        assert_eq!(replacement_wire.edges().len(), 5);
    }
    #[test]
    fn batch_split_preserves_nurbs_parameter_range() {
        let mut topo = Topology::new();
        let (face_id, _verts, edges) = make_square_face(&mut topo);
        let curve = brepkit_math::nurbs::curve::NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
            vec![1.0, 1.0],
        )
        .unwrap();
        topo.edge_mut(edges[0])
            .unwrap()
            .set_curve(EdgeCurve::NurbsCurve(curve));
        let restriction = PlanarRestriction::new(
            vec![Point3::new(0.5, 0.0, 0.0), Point3::new(0.5, 1.0, 0.0)],
            TrimKeep::Side(TrimSide::Right),
        );
        let result =
            trim_planar_face_batch(&mut topo, &SplitScope::whole(), face_id, &[restriction])
                .unwrap();
        let wire = topo
            .wire(topo.face(result.trimmed_face).unwrap().outer_wire())
            .unwrap();
        let mut found = false;
        for oriented in wire.edges() {
            let edge = topo.edge(oriented.edge()).unwrap();
            if !matches!(edge.curve(), EdgeCurve::NurbsCurve(_)) {
                continue;
            }
            let start = topo.vertex(edge.start()).unwrap().point();
            let end = topo.vertex(edge.end()).unwrap().point();
            if (start.x() - 0.5).abs() < 1e-7 || (end.x() - 0.5).abs() < 1e-7 {
                let (a, b) = edge.curve().domain_with_endpoints(start, end);
                assert!(
                    (a - 0.5).abs() < 1e-7 || (b - 0.5).abs() < 1e-7,
                    "split NURBS span must end at 0.5, got ({a}, {b})"
                );
                found = true;
            }
        }
        assert!(found, "batch result must retain a split NURBS sub-edge");
    }
    #[test]
    fn batch_split_preserves_circle_parameter_range() {
        let mut topo = Topology::new();
        let (face_id, _verts, edges) = make_square_face(&mut topo);
        let circle = brepkit_math::curves::Circle3D::new(
            Point3::new(1.0, 0.5, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            0.5,
        )
        .unwrap();
        topo.edge_mut(edges[1])
            .unwrap()
            .set_curve(EdgeCurve::Circle(circle));
        let restriction = PlanarRestriction::new(
            vec![Point3::new(0.0, 0.5, 0.0), Point3::new(1.5, 0.5, 0.0)],
            TrimKeep::Side(TrimSide::Right),
        );
        let result =
            trim_planar_face_batch(&mut topo, &SplitScope::whole(), face_id, &[restriction])
                .unwrap();
        let split_vertex = result
            .new_vertices
            .iter()
            .copied()
            .find(|&vid| {
                let p = topo.vertex(vid).unwrap().point();
                (p.x() - 1.5).abs() < 1e-7 && (p.y() - 0.5).abs() < 1e-7
            })
            .expect("boundary crossing must be evaluated on the circle, not its chord");
        let wire = topo
            .wire(topo.face(result.trimmed_face).unwrap().outer_wire())
            .unwrap();
        let mut found = false;
        for oriented in wire.edges() {
            let edge = topo.edge(oriented.edge()).unwrap();
            if !matches!(edge.curve(), EdgeCurve::Circle(_)) {
                continue;
            }
            let start = topo.vertex(edge.start()).unwrap().point();
            let end = topo.vertex(edge.end()).unwrap().point();
            if edge.start() != split_vertex && edge.end() != split_vertex {
                continue;
            }
            let (a, b) = edge.curve().domain_with_endpoints(start, end);
            assert!(
                (b - a).abs() < std::f64::consts::TAU - 1e-7,
                "split circle edge must retain a sub-range, got ({a}, {b})"
            );
            found = true;
        }
        assert!(found, "batch result must retain a split circle sub-edge");
    }

    /// A quarter of a cylinder's wall whose rims, at z = 0 and z = 1 and
    /// made by `rim` from their center, start and end, have radius `radius`
    /// and stand `off` inside its surface, cut on its surface from rim to
    /// rim halfway round: the contact replaces the wall's far side, and its
    /// ends stand `off` off the rims.
    fn trim_a_wall_off_its_rims(
        radius: f64,
        off: f64,
        rim: impl Fn(Point3, Point3, Point3) -> EdgeCurve,
    ) -> (Topology, FaceId, Result<BatchTrimResult, BlendError>) {
        use brepkit_math::surfaces::CylindricalSurface;
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

        let mut topo = Topology::new();
        let (origin, axis) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        let wall = CylindricalSurface::new(origin, axis, radius + off).unwrap();
        let rims = CylindricalSurface::new(origin, axis, radius).unwrap();
        let at = |u: f64, z: f64| rims.evaluate(u, z);
        let center = |z: f64| Point3::new(0.0, 0.0, z);
        let face = add_parametric_quad(
            &mut topo,
            FaceSurface::Cylinder(wall.clone()),
            [
                at(0.0, 0.0),
                at(FRAC_PI_2, 0.0),
                at(FRAC_PI_2, 1.0),
                at(0.0, 1.0),
            ],
            [
                rim(center(0.0), at(0.0, 0.0), at(FRAC_PI_2, 0.0)),
                EdgeCurve::Line,
                rim(center(1.0), at(0.0, 1.0), at(FRAC_PI_2, 1.0)),
                EdgeCurve::Line,
            ],
        );
        let far_side = topo
            .wire(topo.face(face).unwrap().outer_wire())
            .unwrap()
            .edges()[1]
            .edge();
        let restriction = ParametricRestriction {
            contact_3d: vec![wall.evaluate(FRAC_PI_4, 0.0), wall.evaluate(FRAC_PI_4, 1.0)],
            keep: TrimKeep::AwayFrom(at(FRAC_PI_2, 0.5)),
            curve: Some(EdgeCurve::Line),
            pcurve: None,
            source_edges: vec![far_side],
        };
        let result = trim_parametric_face_batch(
            &mut topo,
            &SplitScope::whole(),
            face,
            &[restriction],
            BoundarySplitPolicy::All,
        );
        (topo, face, result)
    }

    /// The unit square in z = 0 as a flat B-spline.
    fn flat_unit_skin() -> FaceSurface {
        FaceSurface::Nurbs(
            brepkit_math::nurbs::surface::NurbsSurface::new(
                1,
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![0.0, 0.0, 1.0, 1.0],
                vec![
                    vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 1.0, 0.0)],
                    vec![Point3::new(1.0, 0.0, 0.0), Point3::new(1.0, 1.0, 0.0)],
                ],
                vec![vec![1.0, 1.0], vec![1.0, 1.0]],
            )
            .unwrap(),
        )
    }

    /// A flat B-spline face over the unit square in z = 0 with a square hole
    /// whose edges stand `lift` above it, trimmed along x = 0.3, cut off its
    /// x = 0 side, by a contact whose middle stands `bulge` off the face.
    /// With `two_points`, the contact is given as a round's builder gives
    /// it, by its two ends and its curve; otherwise by three points, its
    /// middle among them.
    fn trim_beside_a_lifted_hole(
        lift: f64,
        bulge: f64,
        two_points: bool,
    ) -> Result<BatchTrimResult, BlendError> {
        let mut topo = Topology::new();
        let mut wire = |corners: [(f64, f64, f64); 4]| {
            let vertices = corners
                .map(|(x, y, z)| topo.add_vertex(Vertex::new(Point3::new(x, y, z), VERTEX_TOL)));
            let edges: Vec<OrientedEdge> = (0..4)
                .map(|k| {
                    let edge = Edge::new(vertices[k], vertices[(k + 1) % 4], EdgeCurve::Line);
                    OrientedEdge::new(topo.add_edge(edge), true)
                })
                .collect();
            (
                topo.add_wire(Wire::new(edges.clone(), true).unwrap()),
                edges,
            )
        };
        let (outer, outer_edges) = wire([
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
        ]);
        let (hole, _) = wire([
            (0.6, 0.4, lift),
            (0.6, 0.6, lift),
            (0.8, 0.6, lift),
            (0.8, 0.4, lift),
        ]);
        let face = topo.add_face(Face::new(outer, vec![hole], flat_unit_skin()));
        let (start, end) = (Point3::new(0.3, 0.0, 0.0), Point3::new(0.3, 1.0, 0.0));
        let (contact_3d, curve) = if two_points {
            let arch = brepkit_math::nurbs::curve::NurbsCurve::new(
                2,
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                vec![start, Point3::new(0.3, 0.5, 2.0 * bulge), end],
                vec![1.0; 3],
            )
            .unwrap();
            (vec![start, end], Some(EdgeCurve::NurbsCurve(arch)))
        } else {
            (vec![start, Point3::new(0.3, 0.5, bulge), end], None)
        };
        let restriction = ParametricRestriction {
            contact_3d,
            keep: TrimKeep::AwayFrom(Point3::new(0.0, 0.5, 0.0)),
            curve,
            pcurve: None,
            source_edges: vec![outer_edges[3].edge()],
        };
        trim_parametric_face_batch(
            &mut topo,
            &SplitScope::whole(),
            face,
            &[restriction],
            BoundarySplitPolicy::All,
        )
    }

    /// A flat B-spline face over the unit square in z = 0 with a round hole
    /// of radius 0.1 in its middle, trimmed round the hole by a closed
    /// contact of radius `radius` about the middle given as a round's
    /// builder gives it: both its points at its start, on the face at
    /// `angle` round the middle, and its circle, turned by `tilt` about its
    /// tangent there.
    fn trim_round_a_hole(
        radius: f64,
        angle: f64,
        tilt: f64,
    ) -> Result<BatchTrimResult, BlendError> {
        use brepkit_math::curves::Circle3D;

        let mut topo = Topology::new();
        let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), VERTEX_TOL)));
        let outer: Vec<OrientedEdge> = (0..4)
            .map(|k| {
                let edge = Edge::new(corners[k], corners[(k + 1) % 4], EdgeCurve::Line);
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let outer = topo.add_wire(Wire::new(outer, true).unwrap());
        let middle = Point3::new(0.5, 0.5, 0.0);
        let rim = Circle3D::new(middle, Vec3::new(0.0, 0.0, -1.0), 0.1).unwrap();
        let rim_vertex = topo.add_vertex(Vertex::new(rim.evaluate(0.0), VERTEX_TOL));
        let rim_edge = topo.add_edge(Edge::new(rim_vertex, rim_vertex, EdgeCurve::Circle(rim)));
        let hole = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim_edge, true)], true).unwrap());
        let face = topo.add_face(Face::new(outer, vec![hole], flat_unit_skin()));
        let out = {
            let (sin, cos) = angle.sin_cos();
            Vec3::new(cos, sin, 0.0)
        };
        let start = middle + out * radius;
        let (sin, cos) = tilt.sin_cos();
        let up = Vec3::new(0.0, 0.0, 1.0);
        let center = start + (up * sin - out * cos) * radius;
        let normal = up * cos + out * sin;
        let contact = Circle3D::new_with_ref(center, normal, radius, start - center).unwrap();
        let pcurve =
            brepkit_math::curves2d::Circle2D::new(brepkit_math::vec::Point2::new(0.5, 0.5), radius)
                .unwrap();
        let restriction = ParametricRestriction {
            contact_3d: vec![start, start],
            keep: TrimKeep::AwayFrom(middle),
            curve: Some(EdgeCurve::Circle(contact)),
            pcurve: Some(brepkit_topology::pcurve::PCurve::new(
                brepkit_math::curves2d::Curve2D::Circle(pcurve),
                angle,
                angle + std::f64::consts::TAU,
            )),
            source_edges: vec![rim_edge],
        };
        trim_parametric_face_batch(
            &mut topo,
            &SplitScope::whole(),
            face,
            &[restriction],
            BoundarySplitPolicy::All,
        )
    }

    /// A hole whose edges stand well off a curved face lets a contact end
    /// or a boundary vertex stand as far off it, but not the points along a
    /// contact elsewhere on the face: one 1e-3 off it refuses the trim, as
    /// it does on a face whose edges lie on it.
    #[test]
    fn an_edge_off_the_face_does_not_let_a_contact_off_it() {
        for lift in [0.0, 0.05] {
            for two_points in [false, true] {
                let label = format!("hole {lift} off, two points {two_points}");
                assert!(
                    trim_beside_a_lifted_hole(lift, 0.0, two_points).is_ok(),
                    "{label}: a contact on the face trims it"
                );
                assert!(
                    matches!(
                        trim_beside_a_lifted_hole(lift, 1e-3, two_points),
                        Err(BlendError::TrimmingFailure { .. })
                    ),
                    "{label}: a contact 1e-3 off the face must refuse the trim"
                );
            }
        }
    }

    /// A flat B-spline face over a `side` square in z = 0, trimmed along
    /// x = 0.3 `side` by a contact given as a round's builder gives it, its
    /// middle standing `bulge` off the face.
    fn trim_a_long_face(side: f64, bulge: f64) -> Result<BatchTrimResult, BlendError> {
        let mut topo = Topology::new();
        let skin = FaceSurface::Nurbs(
            brepkit_math::nurbs::surface::NurbsSurface::new(
                1,
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![0.0, 0.0, 1.0, 1.0],
                vec![
                    vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, side, 0.0)],
                    vec![Point3::new(side, 0.0, 0.0), Point3::new(side, side, 0.0)],
                ],
                vec![vec![1.0, 1.0], vec![1.0, 1.0]],
            )
            .unwrap(),
        );
        let corners = [(0.0, 0.0), (side, 0.0), (side, side), (0.0, side)]
            .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), VERTEX_TOL)));
        let edges: Vec<OrientedEdge> = (0..4)
            .map(|k| {
                let edge = Edge::new(corners[k], corners[(k + 1) % 4], EdgeCurve::Line);
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let outer = topo.add_wire(Wire::new(edges.clone(), true).unwrap());
        let face = topo.add_face(Face::new(outer, vec![], skin));
        let (start, end) = (
            Point3::new(0.3 * side, 0.0, 0.0),
            Point3::new(0.3 * side, side, 0.0),
        );
        let arch = brepkit_math::nurbs::curve::NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![start, Point3::new(0.3 * side, 0.5 * side, 2.0 * bulge), end],
            vec![1.0; 3],
        )
        .unwrap();
        let restriction = ParametricRestriction {
            contact_3d: vec![start, end],
            keep: TrimKeep::AwayFrom(Point3::new(0.0, 0.5 * side, 0.0)),
            curve: Some(EdgeCurve::NurbsCurve(arch)),
            pcurve: None,
            source_edges: vec![edges[3].edge()],
        };
        trim_parametric_face_batch(
            &mut topo,
            &SplitScope::whole(),
            face,
            &[restriction],
            BoundarySplitPolicy::All,
        )
    }

    /// A walked contact stands off its face between its sections by the
    /// fit's sag, which grows with its length: along a 1000 mm face, one
    /// 2e-2 off (2e-5 of its length) trims, as a 2e-5 sag does along a
    /// unit face, while one 0.5 off refuses the trim.
    #[test]
    fn a_long_contact_may_sag_off_its_face_by_its_length_s_share() {
        assert!(
            trim_a_long_face(1000.0, 2e-2).is_ok(),
            "the fit's sag trims"
        );
        assert!(trim_a_long_face(1.0, 2e-5).is_ok(), "the same share trims");
        assert!(
            matches!(
                trim_a_long_face(1000.0, 0.5),
                Err(BlendError::TrimmingFailure { .. })
            ),
            "a contact 0.5 off the face must refuse the trim"
        );
        assert!(
            matches!(
                trim_a_long_face(1.0, 1e-3),
                Err(BlendError::TrimmingFailure { .. })
            ),
            "a contact 1e-3 off a unit face must refuse the trim"
        );
    }

    /// A closed contact is read along its curve as an open one is: tilted
    /// so that its far side stands 4e-3 off the face, it refuses the trim.
    #[test]
    fn a_closed_contact_off_the_face_refuses_the_trim() {
        assert!(
            trim_round_a_hole(0.2, 0.0, 0.0).is_ok(),
            "a closed contact on the face trims it"
        );
        assert!(
            matches!(
                trim_round_a_hole(0.2, 0.0, 0.01),
                Err(BlendError::TrimmingFailure { .. })
            ),
            "a closed contact 4e-3 off the face must refuse the trim"
        );
    }

    /// A closed contact does not end on the face's boundary: one 5e-5 inside
    /// the face's sides trims it wherever it starts, by a side or not.
    #[test]
    fn a_closed_contact_near_the_boundary_trims_wherever_it_starts() {
        for angle in [0.0, std::f64::consts::FRAC_PI_4] {
            assert!(
                trim_round_a_hole(0.49995, angle, 0.0).is_ok(),
                "a closed contact starting at {angle} round the middle must trim"
            );
        }
    }

    /// Each edge of the trimmed face's outer wire: its curve, how far the
    /// ends of the span it reads fall from its vertices, and that span's
    /// length along 64 chords.
    fn outer_pieces(topo: &Topology, result: &BatchTrimResult) -> Vec<(EdgeCurve, f64, f64)> {
        let wire = topo
            .wire(topo.face(result.trimmed_face).unwrap().outer_wire())
            .unwrap();
        wire.edges()
            .iter()
            .map(|oriented| {
                let edge = topo.edge(oriented.edge()).unwrap();
                let a = topo.vertex(edge.start()).unwrap().point();
                let b = topo.vertex(edge.end()).unwrap().point();
                let curve = edge.curve();
                let (t0, t1) = curve.domain_with_endpoints(a, b);
                let at = |k: u32| {
                    curve.evaluate_with_endpoints((t1 - t0).madd(f64::from(k) / 64.0, t0), a, b)
                };
                let miss = (at(0) - a).length().max((at(64) - b).length());
                let length = (0..64).map(|k| (at(k + 1) - at(k)).length()).sum();
                (curve.clone(), miss, length)
            })
            .collect()
    }

    /// Rims of radius 1 and 0.1, on their wall and off it. Off it, the
    /// contact's end stands farther off the short rim than the rim's 64
    /// samples stand apart (0.003 against 0.0025).
    const WALL_RIMS: [(f64, f64); 4] = [(1.0, 0.0), (1.0, 1e-3), (0.1, 0.0), (0.1, 3e-3)];

    /// A spline rim split where a contact ends off it keeps, in each piece,
    /// its own share of the rim, from the rim's vertex to the contact's end.
    #[test]
    fn a_spline_rim_off_its_wall_splits_into_its_own_pieces() {
        let quarter = |center: Point3, from: Point3, to: Point3| {
            EdgeCurve::NurbsCurve(
                brepkit_math::nurbs::curve::NurbsCurve::new(
                    2,
                    vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                    vec![from, from + (to - center), to],
                    vec![1.0, std::f64::consts::FRAC_1_SQRT_2, 1.0],
                )
                .unwrap(),
            )
        };
        for (radius, off) in WALL_RIMS {
            let label = format!("radius {radius}, off {off}");
            let (topo, _, result) = trim_a_wall_off_its_rims(radius, off, quarter);
            let pieces = outer_pieces(&topo, &result.unwrap());
            assert_eq!(pieces.len(), 4, "{label}: the contact, a side and two rims");
            for (curve, miss, length) in pieces {
                assert!(
                    miss <= 1e-9,
                    "{label}: a piece's ends miss its vertices by {miss}"
                );
                // 64 chords of an eighth of a turn fall 5e-6 of the radius
                // short of it.
                if matches!(curve, EdgeCurve::NurbsCurve(_)) {
                    assert!(
                        (length - radius * std::f64::consts::FRAC_PI_4).abs() <= off + 1e-5,
                        "{label}: a rim's piece reads {length} long"
                    );
                }
            }
        }
    }

    /// A circle cannot be cut to end at a contact's end off it, so a wall
    /// whose circular rims stand off it refuses the trim, as it would walk
    /// each rim out to its far end and back.
    #[test]
    fn a_circular_rim_off_its_wall_refuses_the_trim() {
        let circle = |center: Point3, from: Point3, _: Point3| {
            EdgeCurve::Circle(
                brepkit_math::curves::Circle3D::new(
                    center,
                    Vec3::new(0.0, 0.0, 1.0),
                    (from - center).length(),
                )
                .unwrap(),
            )
        };
        for (radius, off) in WALL_RIMS {
            let label = format!("radius {radius}, off {off}");
            let (topo, face, result) = trim_a_wall_off_its_rims(radius, off, circle);
            if off > 0.0 {
                assert!(
                    matches!(result, Err(BlendError::TrimmingFailure { face: failed }) if failed == face),
                    "{label}: a circular rim off the wall must refuse the trim"
                );
            } else {
                let pieces = outer_pieces(&topo, &result.unwrap());
                assert_eq!(pieces.len(), 4, "{label}");
                assert!(
                    pieces.iter().all(|(_, miss, _)| *miss <= 1e-9),
                    "{label}: a piece's ends miss its vertices"
                );
            }
        }
    }

    /// How a sloped edge is stored.
    #[derive(Clone, Copy, Debug)]
    enum Slope {
        Line,
        Spline,
        Arc,
    }

    /// A square of side 0.01 on a flat B-spline in z = 0 whose edges along x
    /// rise from 0.001 above it at x = 0 to 0.003 at x = 0.01, stored as
    /// `slope` says (an arc bulges 2.6e-4 above the chord), cut on the face
    /// along x = 0.005, its x = 0 side cut off. Each contact end is the
    /// trace on the face of its edge's middle, 0.002 or more below it; the
    /// edge's point nearest the end lies at 0.46 of the edge, whose trace
    /// misses the end by 3.8e-4. The contact's first end is moved `inset`
    /// into the face, and the contact `lift` above it.
    fn trim_off_sloped_edges(
        slope: Slope,
        inset: f64,
        lift: f64,
    ) -> (Topology, FaceId, Result<BatchTrimResult, BlendError>) {
        let mut topo = Topology::new();
        let corners = [
            Point3::new(0.0, 0.0, 0.001),
            Point3::new(0.01, 0.0, 0.003),
            Point3::new(0.01, 0.01, 0.003),
            Point3::new(0.0, 0.01, 0.001),
        ];
        let vertices = corners.map(|p| topo.add_vertex(Vertex::new(p, VERTEX_TOL)));
        let sloped = |a: Point3, b: Point3| match slope {
            Slope::Line => EdgeCurve::Line,
            Slope::Spline => EdgeCurve::NurbsCurve(
                brepkit_math::nurbs::curve::NurbsCurve::new(
                    1,
                    vec![0.0, 0.0, 1.0, 1.0],
                    vec![a, b],
                    vec![1.0, 1.0],
                )
                .unwrap(),
            ),
            Slope::Arc => {
                let radius = 0.05;
                let middle = a + (b - a) * 0.5;
                let up = Vec3::new(a.z() - b.z(), 0.0, b.x() - a.x())
                    .normalize()
                    .unwrap();
                let up = if up.z() < 0.0 { -up } else { up };
                let half = (b - a).length() * 0.5;
                let center = middle - up * radius.madd(radius, -(half * half)).sqrt();
                [Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, -1.0, 0.0)]
                    .into_iter()
                    .map(|normal| {
                        EdgeCurve::Circle(
                            brepkit_math::curves::Circle3D::new(center, normal, radius).unwrap(),
                        )
                    })
                    .find(|arc| {
                        let (t0, t1) = arc.domain_with_endpoints(a, b);
                        (t1 - t0).abs() < std::f64::consts::PI
                    })
                    .unwrap()
            }
        };
        let curves = [
            sloped(corners[0], corners[1]),
            EdgeCurve::Line,
            sloped(corners[2], corners[3]),
            EdgeCurve::Line,
        ];
        let edges: Vec<OrientedEdge> = (0..4)
            .map(|k| {
                let edge = Edge::new(vertices[k], vertices[(k + 1) % 4], curves[k].clone());
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let side = edges[3].edge();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let face = topo.add_face(Face::new(wire, Vec::new(), flat_unit_skin()));
        let restriction = ParametricRestriction {
            contact_3d: vec![
                Point3::new(0.005, inset, lift),
                Point3::new(0.005, 0.01, lift),
            ],
            keep: TrimKeep::AwayFrom(Point3::new(0.0, 0.005, 0.0)),
            curve: Some(EdgeCurve::Line),
            pcurve: None,
            source_edges: vec![side],
        };
        let result = trim_parametric_face_batch(
            &mut topo,
            &SplitScope::whole(),
            face,
            &[restriction],
            BoundarySplitPolicy::All,
        );
        (topo, face, result)
    }

    /// A contact ends where its foot on the face meets the trace of an edge
    /// on the face, not at the edge's point nearest it: where the edge's
    /// standoff varies, the two differ. A line or a spline is split there
    /// into pieces that meet the contact's ends; an arc cannot end there and
    /// refuses the trim. A contact 5e-5 above the face, within the 1e-4 it
    /// may stand off it, ends alike.
    #[test]
    fn a_contact_ending_under_a_sloped_edge_splits_it_where_it_ends() {
        for lift in [0.0, 5e-5] {
            for slope in [Slope::Line, Slope::Spline] {
                let label = format!("{slope:?}, contact {lift} above the face");
                let (topo, _, result) = trim_off_sloped_edges(slope, 0.0, lift);
                let pieces = outer_pieces(&topo, &result.unwrap());
                assert_eq!(
                    pieces.len(),
                    4,
                    "{label}: the contact, a side and two pieces of the sloped edges"
                );
                for (_, miss, _) in pieces {
                    assert!(
                        miss <= 1e-9,
                        "{label}: a piece's ends miss its vertices by {miss}"
                    );
                }
            }
            let (_, face, result) = trim_off_sloped_edges(Slope::Arc, 0.0, lift);
            assert!(
                matches!(result, Err(BlendError::TrimmingFailure { face: failed }) if failed == face),
                "contact {lift} above the face: an arc a contact ends off must refuse the trim"
            );
        }
    }

    /// A contact's end within the allowance of a point inside an edge, but
    /// 2e-5 off its trace on the face, does not meet the edge: left whole,
    /// the edge would run on past the end and back, so the trim refuses.
    #[test]
    fn a_contact_ending_beside_an_edge_it_does_not_meet_refuses_the_trim() {
        for slope in [Slope::Line, Slope::Spline, Slope::Arc] {
            let (_, face, result) = trim_off_sloped_edges(slope, 2e-5, 0.0);
            assert!(
                matches!(result, Err(BlendError::TrimmingFailure { face: failed }) if failed == face),
                "{slope:?}: a contact ending beside an edge must refuse the trim"
            );
        }
    }

    #[test]
    fn segment_intersect_2d_parallel() {
        // Parallel segments — no intersection.
        let t = segment_intersect_2d((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0));
        assert!(t.is_none());
    }

    #[test]
    fn segment_intersect_2d_no_overlap() {
        // Non-parallel but non-overlapping segments.
        let t = segment_intersect_2d((0.0, 0.0), (1.0, 0.0), (2.0, -1.0), (2.0, 1.0));
        assert!(t.is_none());
    }

    /// A unit cylinder wall about `z`, and the points of it at each `(u, v)`
    /// of `samples`.
    fn wall_with(samples: &[(f64, f64)]) -> (FaceSurface, Vec<Point3>) {
        use brepkit_math::surfaces::CylindricalSurface;
        let wall =
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap();
        let points = samples.iter().map(|&(u, v)| wall.evaluate(u, v)).collect();
        (FaceSurface::Cylinder(wall), points)
    }

    /// The side of a contact round a wall at `v = 5`, sampled from `u = 0`,
    /// read along a path straight through a sample: on the wall's seam
    /// (its first and last sample) and inside the ring.
    #[test]
    fn wall_side_reads_a_path_through_a_sample() {
        let ring: Vec<(f64, f64)> = (0..64)
            .map(|k| (std::f64::consts::TAU * f64::from(k) / 64.0, 5.0))
            .collect();
        let (wall, contact) = wall_with(&ring);
        let at = |u: f64, v: f64| wall.evaluate(u, v).unwrap();
        let side = |p: Point3, q: Point3| same_side_on_wall(&wall, &contact, p, q);
        for u in [0.0, std::f64::consts::TAU * 5.0 / 64.0] {
            assert_eq!(side(at(u, 3.0), at(u, 7.0)), Some(false), "u = {u}");
            assert_eq!(side(at(u, 7.0), at(u, 3.0)), Some(false), "u = {u}");
            assert_eq!(side(at(u, 3.0), at(u, 4.0)), Some(true), "u = {u}");
            assert_eq!(side(at(u, 7.0), at(u, 6.0)), Some(true), "u = {u}");
        }
    }

    /// A contact touching a path at one sample leaves both its ends on one
    /// side, whichever way the path runs; a contact running a stretch along
    /// the path, from one side of it to the other, crosses it once.
    #[test]
    fn wall_side_reads_a_touch_and_a_run_along_the_path() {
        let tau = std::f64::consts::TAU;
        // `v = 5 + cos u / 2`, peaking at the sample `u = 0`.
        let wave: Vec<(f64, f64)> = (0..64)
            .map(|k| {
                let u = tau * f64::from(k) / 64.0;
                (u, 0.5f64.madd(u.cos(), 5.0))
            })
            .collect();
        let (wall, contact) = wall_with(&wave);
        let at = |u: f64, v: f64| wall.evaluate(u, v).unwrap();
        let side = |p: Point3, q: Point3| same_side_on_wall(&wall, &contact, p, q);
        assert_eq!(side(at(-0.3, 5.5), at(0.3, 5.5)), Some(true));
        assert_eq!(side(at(0.3, 5.5), at(-0.3, 5.5)), Some(true));
        assert_eq!(side(at(-0.3, 5.5), at(0.3, 4.0)), Some(false));

        // Round the wall at `v = 5.2`, then down the seam to `v = 5`.
        let mut step: Vec<(f64, f64)> = vec![(0.0, 5.0)];
        step.extend((0..64).map(|k| (tau * f64::from(k) / 64.0, 5.2)));
        let (wall, contact) = wall_with(&step);
        let at = |u: f64, v: f64| wall.evaluate(u, v).unwrap();
        let side = |p: Point3, q: Point3| same_side_on_wall(&wall, &contact, p, q);
        assert_eq!(side(at(0.0, 3.0), at(0.0, 7.0)), Some(false));
        assert_eq!(side(at(0.0, 7.0), at(0.0, 3.0)), Some(false));
        assert_eq!(side(at(0.0, 3.0), at(0.0, 4.0)), Some(true));
    }
}
