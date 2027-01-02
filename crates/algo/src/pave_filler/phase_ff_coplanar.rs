//! Phase FF-Coplanar: coplanar face splitting.
//!
//! Handles the case where two faces from different solids lie on the same
//! plane and partially overlap. Phase FF skips these because parallel planes
//! have no intersection line. This phase runs after FF and creates section
//! edges by clipping one face's boundary edges (segments and arcs, exactly)
//! to the other face's region.

use brepkit_math::aabb::Aabb3;
use brepkit_math::madd::Madd;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point2, Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use brepkit_topology::vertex::VertexId;

use crate::ds::{GfaArena, Interference, IntersectionCurveDS, Pave, PaveBlock, PaveBlockId};
use crate::error::AlgoError;

use super::helpers::find_nearby_pave_vertex;
use super::phase_ff::find_nearby_face_vertex;

/// Detect coplanar face pairs between two solids and create section edges
/// for boundary edges of one face that lie inside the other.
///
/// # Errors
///
/// Returns [`AlgoError`] if any topology lookup fails.
#[allow(clippy::too_many_lines)]
pub fn perform(
    topo: &mut Topology,
    solid_a: SolidId,
    solid_b: SolidId,
    tol: Tolerance,
    arena: &mut GfaArena,
) -> Result<(), AlgoError> {
    let faces_a = brepkit_topology::explorer::solid_faces(topo, solid_a)?;
    let faces_b = brepkit_topology::explorer::solid_faces(topo, solid_b)?;

    let planes_a = collect_plane_faces(topo, &faces_a)?;
    let planes_b = collect_plane_faces(topo, &faces_b)?;

    if planes_a.is_empty() || planes_b.is_empty() {
        return Ok(());
    }

    let bboxes_a = compute_face_bboxes(topo, &planes_a)?;
    let bboxes_b = compute_face_bboxes(topo, &planes_b)?;

    log::debug!(
        "FF-coplanar: checking {} × {} plane face pairs",
        planes_a.len(),
        planes_b.len()
    );

    // Boundaries are projected once per face into the plane's canonical
    // frame (the same frame for every pair on that plane, either normal
    // sign), so a face paired many times pays its arc sampling once.
    let mut regions: HashMap<FaceId, Region2> = HashMap::new();
    // Vertices this phase may weld to: the regular FF phase's section
    // endpoints (the pave vertex index predates phase FF and never sees
    // them) plus every vertex minted here, so a crossing computed once along
    // an arc and once along a line, or shared with a regular section, is one
    // vertex.
    let mut minted: Vec<(Point3, VertexId)> = Vec::new();
    for curve in &arena.curves {
        for &pb_id in &curve.pave_blocks {
            let Some(pb) = arena.pave_blocks.get(pb_id) else {
                continue;
            };
            for pave in [pb.start, pb.end] {
                let vid = arena.resolve_vertex(pave.vertex);
                if let Ok(v) = topo.vertex(vid) {
                    minted.push((v.point(), vid));
                }
            }
        }
    }

    for (idx_a, &(fa, na, da)) in planes_a.iter().enumerate() {
        let bbox_a = &bboxes_a[idx_a];

        for (idx_b, &(fb, nb, db)) in planes_b.iter().enumerate() {
            let bbox_b = &bboxes_b[idx_b];

            let dot = na.dot(nb);
            if dot.abs() < 1.0 - tol.angular {
                continue;
            }

            // Coplanar test accounts for normal direction: anti-parallel
            // normals describe the same plane when da == -db.
            let sign = if dot > 0.0 { 1.0 } else { -1.0 };
            if (da - db * sign).abs() > tol.linear {
                continue;
            }

            if !bbox_a
                .expanded(tol.linear)
                .intersects(bbox_b.expanded(tol.linear))
            {
                continue;
            }

            if has_existing_ff_interference(arena, fa, fb) {
                continue;
            }

            let frame = PlaneFrame2D::canonical(na, da);
            for fid in [fa, fb] {
                if let Entry::Vacant(slot) = regions.entry(fid) {
                    let mut region = face_region_2d(topo, fid, &frame, tol.linear)?;
                    attach_paves(&mut region, &frame, topo, arena, tol.linear);
                    slot.insert(region);
                }
            }
            process_coplanar_pair(
                topo,
                arena,
                &mut minted,
                (fa, &regions[&fa]),
                (fb, &regions[&fb]),
                &frame,
                tol,
            )?;
        }
    }

    Ok(())
}

/// Collect `(FaceId, normal, d)` for all plane faces in the list.
fn collect_plane_faces(
    topo: &Topology,
    faces: &[FaceId],
) -> Result<Vec<(FaceId, Vec3, f64)>, AlgoError> {
    let mut result = Vec::new();
    for &fid in faces {
        let face = topo.face(fid)?;
        if let FaceSurface::Plane { normal, d } = face.surface() {
            result.push((fid, *normal, *d));
        }
    }
    Ok(result)
}

/// Compute AABBs for plane faces by sampling boundary edges.
fn compute_face_bboxes(
    topo: &Topology,
    planes: &[(FaceId, Vec3, f64)],
) -> Result<Vec<Aabb3>, AlgoError> {
    let mut bboxes = Vec::with_capacity(planes.len());
    for &(fid, _, _) in planes {
        bboxes.push(compute_face_bbox(topo, fid)?);
    }
    Ok(bboxes)
}

/// Compute AABB for a face by sampling its boundary edges. A circle's or an
/// ellipse's samples are grown by how far the curve can stray from them.
fn compute_face_bbox(topo: &Topology, face_id: FaceId) -> Result<Aabb3, AlgoError> {
    let edges = brepkit_topology::explorer::face_edges(topo, face_id)?;
    let mut points = Vec::new();

    for eid in edges {
        let edge = topo.edge(eid)?;
        let start_pos = topo.vertex(edge.start())?.point();
        let end_pos = topo.vertex(edge.end())?.point();
        let (t0, t1) = edge.curve().domain_with_endpoints(start_pos, end_pos);

        let n: usize = 8;
        let grow = conic_sag(edge.curve(), (t1 - t0) / n as f64);
        let out = Vec3::new(grow, grow, grow);
        for i in 0..=n {
            let t = t0 + (t1 - t0) * (i as f64 / n as f64);
            let pt = edge.curve().evaluate_with_endpoints(t, start_pos, end_pos);
            points.push(pt + out);
            points.push(pt - out);
        }
    }

    Aabb3::try_from_points(points).ok_or_else(|| {
        AlgoError::IntersectionFailed(format!(
            "face {face_id:?} has no boundary point, or one that is not finite"
        ))
    })
}

/// How far a circle or an ellipse strays at most from the chord between its
/// points a parameter `step` apart: an eighth of the step squared times a
/// bound on its second derivative. Zero for any other curve.
fn conic_sag(curve: &EdgeCurve, step: f64) -> f64 {
    let bend = match curve {
        EdgeCurve::Circle(c) => c.radius() * (c.u_axis().length() + c.v_axis().length()),
        EdgeCurve::Ellipse(e) => e
            .semi_major()
            .madd(e.u_axis().length(), e.semi_minor() * e.v_axis().length()),
        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => 0.0,
    };
    0.125 * step * step * bend * (1.0 + 1e-9)
}

/// Whether a section on the face the piece must split already runs from
/// `p_start` to `p_end`, either way.
///
/// Searches `arena.curves` for an intersection curve attached to `target`
/// that runs along the piece from one of its ends to the other, so the
/// coplanar phase does not duplicate a section the regular FF phase already
/// gave that face. A longer section on the same line can have the middle of
/// the piece, and a curved one its two ends. A curve attached only to the
/// other face of the pair does not count: it never splits `target`.
fn has_existing_section_at(
    arena: &GfaArena,
    topo: &Topology,
    target: FaceId,
    p_start: Point3,
    p_end: Point3,
    tol: Tolerance,
) -> bool {
    let near = |p: Point3, q: Point3| (p - q).length() < tol.linear * 10.0;
    let mid = lerp3(p_start, p_end, 0.5);
    let piece = Aabb3::from_points([p_start, p_end]);
    arena.curves.iter().any(|curve| {
        if (curve.face_a != target && curve.face_b != target)
            || !curve.bbox.expanded(tol.linear).intersects(piece)
        {
            return false;
        }
        let Some(((s, t_s), (e, t_e))) = section_ends(topo, arena, curve) else {
            return false;
        };
        if !((near(s, p_start) && near(e, p_end)) || (near(s, p_end) && near(e, p_start))) {
            return false;
        }
        // A line section with the piece's two ends is the piece, whether its
        // parameters run over its length or over 0 to 1. An arc of a circle
        // or an ellipse stands off its chord the most at the middle of its
        // parameters, where its tangent runs along the chord. A B-spline
        // lies in the hull of its Bezier poles when their weights are
        // positive, whatever its speed along them.
        match &curve.curve {
            EdgeCurve::Line => true,
            EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => near(
                curve.curve.evaluate_with_endpoints(0.5 * (t_s + t_e), s, e),
                mid,
            ),
            EdgeCurve::NurbsCurve(nurbs) => {
                spline_along_segment(nurbs, (t_s, t_e), (p_start, p_end), tol.linear * 10.0)
            }
        }
    })
}

/// Whether the part of `curve` between the parameters `t_s` and `t_e` lies
/// within `reach` of the segment from `a` to `b`: each Bezier pole of each
/// piece between its knots does, with a positive weight.
fn spline_along_segment(
    curve: &brepkit_math::nurbs::curve::NurbsCurve,
    (t_s, t_e): (f64, f64),
    (a, b): (Point3, Point3),
    reach: f64,
) -> bool {
    let (lo, hi) = (t_s.min(t_e), t_s.max(t_e));
    let mut cuts = vec![lo];
    cuts.extend(curve.knots().iter().copied().filter(|&k| k > lo && k < hi));
    cuts.push(hi);
    let along = b - a;
    let length2 = along.dot(along);
    cuts.windows(2).all(|piece| {
        brepkit_math::nurbs::decompose::curve_bezier_between(curve, piece[0], piece[1]).is_ok_and(
            |poles| {
                poles.into_iter().all(|[x, y, z, w]| {
                    if w.is_nan() || w <= 0.0 {
                        return false;
                    }
                    let p = Point3::new(x / w, y / w, z / w);
                    let s = if length2 > 0.0 {
                        ((p - a).dot(along) / length2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    (p - (a + along * s)).length() <= reach
                })
            },
        )
    })
}

/// The two ends of a section, each with its parameter: the paves of its
/// pave blocks at the lowest and the highest parameter.
fn section_ends(
    topo: &Topology,
    arena: &GfaArena,
    curve: &IntersectionCurveDS,
) -> Option<((Point3, f64), (Point3, f64))> {
    let paves = curve
        .pave_blocks
        .iter()
        .filter_map(|&pb| arena.pave_blocks.get(pb))
        .flat_map(|pb| [pb.start, pb.end]);
    let first = paves
        .clone()
        .min_by(|a, b| a.parameter.total_cmp(&b.parameter))?;
    let last = paves.max_by(|a, b| a.parameter.total_cmp(&b.parameter))?;
    let at = |p: Pave| {
        topo.vertex(arena.resolve_vertex(p.vertex))
            .ok()
            .map(|v| (v.point(), p.parameter))
    };
    Some((at(first)?, at(last)?))
}

/// Check if an FF interference already exists for this face pair.
fn has_existing_ff_interference(arena: &GfaArena, fa: FaceId, fb: FaceId) -> bool {
    arena.interference.ff.iter().any(|interf| {
        matches!(interf,
            Interference::FF { f1, f2, .. } if (*f1 == fa && *f2 == fb) || (*f1 == fb && *f2 == fa)
        )
    })
}

/// Process a single coplanar face pair: clip each face's boundary edges to
/// the other face's region and create section edges for the pieces inside.
///
/// Boundary arcs are handled as arcs, never as their chords. A chord that
/// deviates from its arc by more than tolerance puts a crossing off the true
/// boundary (a knuckle end's radius truncated where the pin cap's chord
/// crosses it) or invents one (a bore arc's chord crossing a pin diameter the
/// arc never reaches), and the phantom pieces then split the partner face
/// into slivers nothing pairs with.
fn process_coplanar_pair(
    topo: &mut Topology,
    arena: &mut GfaArena,
    minted: &mut Vec<(Point3, VertexId)>,
    (face_a, region_a): (FaceId, &Region2),
    (face_b, region_b): (FaceId, &Region2),
    frame: &PlaneFrame2D,
    tol: Tolerance,
) -> Result<(), AlgoError> {
    // A boundary edge lying on the partner's boundary (its whole length on
    // one partner edge) is the faces' common boundary, not a dividing
    // section; it gets a common block below instead.
    let mut pieces: Vec<SectionPiece> = Vec::new();
    for e in &region_b.edges {
        if coincident_boundary_edge(e, &region_a.edges, tol.linear).is_none() {
            clip_to_region(e, (face_a, region_a), frame, tol.linear, &mut pieces)?;
        }
    }
    for e in &region_a.edges {
        if coincident_boundary_edge(e, &region_b.edges, tol.linear).is_none() {
            clip_to_region(e, (face_b, region_b), frame, tol.linear, &mut pieces)?;
        }
    }
    let faces = [face_a, face_b];
    for piece in pieces {
        match piece {
            SectionPiece::Line { target, start, end } => {
                if !has_existing_section_at(arena, topo, target, start, end, tol) {
                    create_section_edge(topo, arena, minted, faces, start, end, tol)?;
                }
            }
            SectionPiece::Arc {
                target,
                circle,
                start,
                end,
                mid,
            } => {
                // The wall sharing this arc meets the partner plane in the
                // same circle, so the regular FF phase usually emitted the
                // arc already, split at the same partner crossings; only
                // what it left uncovered ON THE FACE TO SPLIT is emitted
                // here (a section attached to the other face alone leaves
                // the target unsplit).
                let (t_s, t_e, p_s, p_e) = oriented_arc_span(&circle, start, end, mid);
                let ang_tol = tol.linear * 10.0 / circle.radius();
                for (a, b) in uncovered_arc_spans(arena, target, &circle, t_s, t_e, ang_tol) {
                    let p0 = if (a - t_s).abs() <= ang_tol {
                        p_s
                    } else {
                        circle.evaluate(a)
                    };
                    let p1 = if (b - t_e).abs() <= ang_tol {
                        p_e
                    } else {
                        circle.evaluate(b)
                    };
                    create_arc_section_edges(
                        topo,
                        arena,
                        minted,
                        faces,
                        &circle,
                        (p0, p1),
                        (a, b),
                        tol,
                    );
                }
            }
            SectionPiece::Curve {
                target,
                along,
                span,
                start,
                end,
                mid,
                edge,
            } => {
                let held = topo.edge(edge)?.tolerance();
                if !has_existing_section_along(
                    arena,
                    topo,
                    target,
                    (&along.curve, start, end),
                    (mid, held),
                    tol,
                )? {
                    create_curve_section_edge(
                        topo,
                        arena,
                        minted,
                        faces,
                        &along,
                        (start, end),
                        span,
                        tol,
                    );
                }
            }
        }
    }

    // For each boundary edge of face_b that coincides with a boundary edge
    // of face_a, create a CommonBlock linking their PaveBlocks. This enables
    // edge sharing for flush-face (touching) booleans where the faces share
    // a boundary segment.
    for e in &region_b.edges {
        if let Some(ai) = coincident_boundary_edge(e, &region_a.edges, tol.linear) {
            create_coplanar_common_block(arena, region_a.edges[ai].eid, e.eid, tol.linear);
        }
    }

    Ok(())
}

/// A circular arc in the pair's 2D frame, from angle `a0` sweeping `sweep`
/// radians (signed; positive is counter-clockwise in the frame).
#[derive(Clone)]
struct Arc2 {
    center: Point2,
    radius: f64,
    a0: f64,
    sweep: f64,
    circle: brepkit_math::curves::Circle3D,
}

/// The 2D shape of a boundary edge: a straight segment, an exact arc, or a
/// sampled polyline for the other curve kinds (their region test and
/// crossings use the samples; as a section source they keep their chord but
/// between known crossings, see [`BoundaryEdge::cut`]).
enum Shape2 {
    Seg,
    Arc(Arc2),
    Poly(Vec<Point2>),
}

/// A boundary edge of a coplanar face, in wire traversal order.
struct BoundaryEdge {
    eid: brepkit_topology::edge::EdgeId,
    p2_start: Point2,
    p2_end: Point2,
    p3_start: Point3,
    p3_end: Point3,
    shape: Shape2,
    /// The ellipse a sampled edge stands for, which its pieces follow.
    along: Option<CurveSpan>,
    /// The paves an ellipse edge has from the earlier phases, each a point
    /// and its parameter: where it crosses or touches another edge.
    paves: Vec<(Point3, f64)>,
    /// A sampled B-spline edge's samples with its paves inside it set among
    /// them, each point with its parameter and whether it is a pave or an
    /// end. A chord of the samples alone crosses another edge its sag away
    /// from the pave both edges have there. Empty for any other edge, and
    /// for one with no pave inside it.
    cut: Vec<(Point2, f64, bool)>,
    /// The edge's curve and its ends in the edge's own order.
    own: (EdgeCurve, Point3, Point3),
}

impl BoundaryEdge {
    /// The chords of a sampled edge, through its paves where it has any
    /// among its samples. Nothing for a line or an arc.
    fn chords(&self) -> Vec<(Point2, Point2)> {
        let Shape2::Poly(poly) = &self.shape else {
            return Vec::new();
        };
        if self.cut.is_empty() {
            poly.windows(2).map(|w| (w[0], w[1])).collect()
        } else {
            self.cut.windows(2).map(|w| (w[0].0, w[1].0)).collect()
        }
    }
}

/// An edge's curve over the edge, read in its wire's direction: the
/// sampled polyline's parameter `s` in `[0, n]` stands for the curve's at
/// the same fraction of `span`, from its start in the wire's direction.
#[derive(Clone)]
struct CurveSpan {
    curve: EdgeCurve,
    /// The edge's ends in its own order, which the curve reads its
    /// parameters from.
    ends: (Point3, Point3),
    span: (f64, f64),
    forward: bool,
}

impl CurveSpan {
    /// The curve's parameter at the polyline's `s` of `n`.
    fn at(&self, s: f64, n: f64) -> f64 {
        let (t0, t1) = self.span;
        let f = if self.forward { s / n } else { 1.0 - s / n };
        (t1 - t0).madd(f, t0)
    }

    fn point(&self, t: f64) -> Point3 {
        self.curve
            .evaluate_with_endpoints(t, self.ends.0, self.ends.1)
    }

    /// The parameter in the span of the ellipse's point nearest `p`, where
    /// `p` lies within `reach` of it. `None` for any other curve.
    fn through(&self, p: Point3, reach: f64) -> Option<f64> {
        let EdgeCurve::Ellipse(e) = &self.curve else {
            return None;
        };
        let t = e.project(p);
        ((e.evaluate(t) - p).length() <= reach)
            .then(|| self.param_of(p, t))
            .flatten()
    }

    /// The parameter in the span of a pave at `p` whose own parameter is
    /// `t`: an ellipse's read round a turn into the span from the point, a
    /// B-spline's as it is. `None` past the span.
    fn param_of(&self, p: Point3, t: f64) -> Option<f64> {
        let (lo, hi) = (self.span.0.min(self.span.1), self.span.0.max(self.span.1));
        let t = match &self.curve {
            EdgeCurve::Ellipse(e) => lo + (e.project(p) - lo).rem_euclid(std::f64::consts::TAU),
            _ => t,
        };
        let slack = 1e-9 * (hi - lo).abs().max(1.0);
        (t >= lo - slack && t <= hi + slack).then_some(t.clamp(lo, hi))
    }
}

/// A face's boundary in the plane's frame: every wire's edges, and the
/// bounds of their endpoints for the containment ray.
struct Region2 {
    edges: Vec<BoundaryEdge>,
    lo: Point2,
    hi: Point2,
    /// The face's region read on its own curves, holes included: lines,
    /// circles and ellipses as they are, a B-spline by its bounded Bezier
    /// pieces. `None` where it cannot be built.
    exact: Option<brepkit_topology::planar::PlanarRegion>,
}

impl Region2 {
    /// Whether `p` lies inside the region and farther than `tol` from its
    /// boundary: read on the region's own curves where they are known, an
    /// answer they cannot settle counting as not inside, and else on the
    /// sampled boundary.
    fn holds(&self, p: Point2, tol: f64) -> bool {
        match &self.exact {
            Some(region) => region.side(p, tol) == Some(true),
            None => !on_boundary(p, &self.edges, tol) && inside_region(p, self, tol),
        }
    }
}

/// A clipped piece of a boundary edge inside the partner face; `target` is
/// that partner, the face the piece must split.
enum SectionPiece {
    Line {
        target: FaceId,
        start: Point3,
        end: Point3,
    },
    Arc {
        target: FaceId,
        circle: brepkit_math::curves::Circle3D,
        start: Point3,
        end: Point3,
        mid: Point3,
    },
    /// A piece of an ellipse boundary edge, or a B-spline boundary edge's
    /// whole length or its run between two paves, along its curve from
    /// parameter `span.0` (at `start`) to `span.1` (at `end`),
    /// `span.0 < span.1`.
    Curve {
        target: FaceId,
        along: CurveSpan,
        span: (f64, f64),
        start: Point3,
        end: Point3,
        mid: Point3,
        /// The boundary edge the piece is of.
        edge: brepkit_topology::edge::EdgeId,
    },
}

/// Samples along a curved non-circle boundary edge.
const POLY_SAMPLES: usize = 16;

fn angle_of(center: Point2, p: Point2) -> f64 {
    (p.y() - center.y()).atan2(p.x() - center.x())
}

fn arc_point(arc: &Arc2, s: f64) -> Point2 {
    let phi = if arc.sweep >= 0.0 {
        arc.a0 + s
    } else {
        arc.a0 - s
    };
    Point2::new(
        arc.radius.madd(phi.cos(), arc.center.x()),
        arc.radius.madd(phi.sin(), arc.center.y()),
    )
}

/// Offset along the arc (in its sweep direction) of the point at angle
/// `phi`, when that point lies on the arc within `ang_tol`.
fn arc_offset_of(arc: &Arc2, phi: f64, ang_tol: f64) -> Option<f64> {
    use std::f64::consts::TAU;
    let s = if arc.sweep >= 0.0 {
        (phi - arc.a0).rem_euclid(TAU)
    } else {
        (arc.a0 - phi).rem_euclid(TAU)
    };
    let len = arc.sweep.abs();
    if s <= len + ang_tol {
        Some(s.min(len))
    } else if s >= TAU - ang_tol {
        Some(0.0)
    } else {
        None
    }
}

fn lerp3(a: Point3, b: Point3, t: f64) -> Point3 {
    Point3::new(
        (b.x() - a.x()).madd(t, a.x()),
        (b.y() - a.y()).madd(t, a.y()),
        (b.z() - a.z()).madd(t, a.z()),
    )
}

/// Collect a face's boundary (outer and inner wires) in the frame, its
/// exact region read to the linear tolerance `tol`.
fn face_region_2d(
    topo: &Topology,
    face_id: FaceId,
    frame: &PlaneFrame2D,
    tol: f64,
) -> Result<Region2, AlgoError> {
    use std::f64::consts::TAU;
    let face = topo.face(face_id)?;
    let mut edges = Vec::new();
    let mut lo = Point2::new(f64::INFINITY, f64::INFINITY);
    let mut hi = Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut grow = |p: Point2| {
        lo = Point2::new(lo.x().min(p.x()), lo.y().min(p.y()));
        hi = Point2::new(hi.x().max(p.x()), hi.y().max(p.y()));
    };
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        let wire = topo.wire(wid)?;
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge())?;
            let (v_start, v_end) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let (p3_start, p3_end) = if oe.is_forward() {
                (v_start, v_end)
            } else {
                (v_end, v_start)
            };
            let p2_start = frame.project(p3_start);
            let p2_end = frame.project(p3_end);
            grow(p2_start);
            grow(p2_end);
            let shape = match edge.curve() {
                EdgeCurve::Line => Shape2::Seg,
                EdgeCurve::Circle(circle) => {
                    let center = frame.project(circle.center());
                    let radius = circle.radius();
                    let a0 = angle_of(center, p2_start);
                    let a1 = angle_of(center, p2_end);
                    let closed = (v_start - v_end).length() < 1e-9;
                    let sweep = if closed {
                        // A closed rim runs in the circle's own direction,
                        // which the frame sees as CCW iff the normals agree.
                        let ccw = circle.normal().dot(frame.normal) > 0.0;
                        if ccw == oe.is_forward() { TAU } else { -TAU }
                    } else {
                        // The arc runs through its native midpoint; pick the
                        // sweep direction that reaches it from the start.
                        let (t0, t1) = edge.curve().domain_with_endpoints(v_start, v_end);
                        let mid2 = frame.project(circle.evaluate(0.5 * (t0 + t1)));
                        let ccw = (a1 - a0).rem_euclid(TAU);
                        let to_mid = (angle_of(center, mid2) - a0).rem_euclid(TAU);
                        if to_mid <= ccw { ccw } else { ccw - TAU }
                    };
                    grow(Point2::new(center.x() - radius, center.y() - radius));
                    grow(Point2::new(center.x() + radius, center.y() + radius));
                    Shape2::Arc(Arc2 {
                        center,
                        radius,
                        a0,
                        sweep,
                        circle: circle.clone(),
                    })
                }
                EdgeCurve::NurbsCurve(nurbs)
                    if let Some(arc) = nurbs_arc(
                        edge.curve(),
                        nurbs,
                        (v_start, v_end),
                        (p2_start, p2_end),
                        oe.is_forward(),
                        frame,
                        tol,
                    ) =>
                {
                    grow(Point2::new(
                        arc.center.x() - arc.radius,
                        arc.center.y() - arc.radius,
                    ));
                    grow(Point2::new(
                        arc.center.x() + arc.radius,
                        arc.center.y() + arc.radius,
                    ));
                    Shape2::Arc(arc)
                }
                EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => {
                    let (t0, t1) = edge.curve().domain_with_endpoints(v_start, v_end);
                    let mut samples: Vec<Point2> = (1..POLY_SAMPLES)
                        .map(|k| {
                            let t = (t1 - t0).madd(k as f64 / POLY_SAMPLES as f64, t0);
                            frame.project(edge.curve().evaluate_with_endpoints(t, v_start, v_end))
                        })
                        .collect();
                    if !oe.is_forward() {
                        samples.reverse();
                    }
                    for &p in &samples {
                        grow(p);
                    }
                    let mut poly = Vec::with_capacity(POLY_SAMPLES + 1);
                    poly.push(p2_start);
                    poly.extend(samples);
                    poly.push(p2_end);
                    Shape2::Poly(poly)
                }
            };
            let along = matches!(
                (&shape, edge.curve()),
                (Shape2::Poly(_), EdgeCurve::Ellipse(_))
            )
            .then(|| CurveSpan {
                curve: edge.curve().clone(),
                ends: (v_start, v_end),
                span: edge.curve().domain_with_endpoints(v_start, v_end),
                forward: oe.is_forward(),
            });
            // A spline read as an arc stands for the circle it traces, which
            // the finder reads: from the end its parameter runs from, as the
            // frame's counterclockwise way round is the circle's own.
            let own = match (&shape, edge.curve()) {
                (Shape2::Arc(arc), EdgeCurve::NurbsCurve(_)) => {
                    let (from, to) = if arc.sweep > 0.0 {
                        (p3_start, p3_end)
                    } else {
                        (p3_end, p3_start)
                    };
                    (EdgeCurve::Circle(arc.circle.clone()), from, to)
                }
                _ => (edge.curve().clone(), v_start, v_end),
            };
            edges.push(BoundaryEdge {
                eid: oe.edge(),
                p2_start,
                p2_end,
                p3_start,
                p3_end,
                shape,
                along,
                paves: Vec::new(),
                cut: Vec::new(),
                own,
            });
        }
    }
    let exact = brepkit_topology::planar::face_region_2d(
        topo,
        face_id,
        frame.origin,
        frame.u_axis,
        frame.v_axis,
        tol,
    )
    .ok()
    .flatten();
    // Without the exact region, the face would be read by its samples: an
    // ellipse among its edges then lies off them by their sag.
    if exact.is_none() && edges.iter().any(|e| e.along.is_some()) {
        return Err(AlgoError::IntersectionFailed(format!(
            "face {face_id:?} has an ellipse edge and no exact region in its plane"
        )));
    }
    Ok(Region2 {
        edges,
        lo,
        hi,
        exact,
    })
}

/// Give each ellipse edge of `region` its paves from the earlier phases:
/// every pave of its pave blocks and their children, ends and extra paves
/// alike, as a point and its parameter. A sampled B-spline edge takes those
/// inside it among its samples ([`BoundaryEdge::cut`]).
fn attach_paves(
    region: &mut Region2,
    frame: &PlaneFrame2D,
    topo: &Topology,
    arena: &GfaArena,
    tol: f64,
) {
    for e in &mut region.edges {
        let spline = matches!(
            (&e.shape, &e.own.0),
            (Shape2::Poly(_), EdgeCurve::NurbsCurve(_))
        );
        if e.along.is_none() && !spline {
            continue;
        }
        let mut pending: Vec<_> = arena
            .edge_pave_blocks
            .get(&e.eid)
            .cloned()
            .unwrap_or_default();
        while let Some(pb_id) = pending.pop() {
            let Some(pb) = arena.pave_blocks.get(pb_id) else {
                continue;
            };
            pending.extend(pb.children.iter().copied());
            for pave in [pb.start, pb.end]
                .into_iter()
                .chain(pb.extra_paves.iter().copied())
            {
                if let Ok(v) = topo.vertex(arena.resolve_vertex(pave.vertex)) {
                    e.paves.push((v.point(), pave.parameter));
                }
            }
        }
        if spline {
            let paves = std::mem::take(&mut e.paves);
            e.cut = samples_with_paves(e, &paves, frame, tol);
        }
    }
}

/// [`BoundaryEdge::cut`] of the sampled B-spline edge `e`: empty where none
/// of `paves` lies on its curve between its ends.
fn samples_with_paves(
    e: &BoundaryEdge,
    paves: &[(Point3, f64)],
    frame: &PlaneFrame2D,
    tol: f64,
) -> Vec<(Point2, f64, bool)> {
    let Shape2::Poly(poly) = &e.shape else {
        return Vec::new();
    };
    let (curve, a, b) = &e.own;
    let (t0, t1) = curve.domain_with_endpoints(*a, *b);
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    let inside: Vec<(Point2, f64, bool)> = paves
        .iter()
        .filter(|&&(p, t)| {
            t > lo
                && t < hi
                && [*a, *b].iter().all(|&end| (p - end).length() > tol)
                && (curve.evaluate_with_endpoints(t, *a, *b) - p).length() <= tol
        })
        .map(|&(p, t)| (frame.project(p), t, true))
        .collect();
    if inside.is_empty() {
        return Vec::new();
    }
    let n = poly.len() - 1;
    // The samples run in the wire's direction, the curve's own or against it.
    let at = |f: f64| {
        let t = (t1 - t0).madd(f, t0);
        frame.project(curve.evaluate_with_endpoints(t, *a, *b))
    };
    let first = 1.0 / n as f64;
    let with = (at(first) - poly[1]).length() <= (at(1.0 - first) - poly[1]).length();
    let (from, to) = if with { (0.0, 1.0) } else { (1.0, 0.0) };
    if (at(from) - poly[0]).length() > tol || (at(to) - poly[n]).length() > tol {
        return Vec::new();
    }
    let mut cut: Vec<(Point2, f64, bool)> = poly
        .iter()
        .enumerate()
        .map(|(k, &p)| {
            let f = k as f64 / n as f64;
            let f = if with { f } else { 1.0 - f };
            (p, (t1 - t0).madd(f, t0), k == 0 || k == n)
        })
        // A sample at a pave gives way to it.
        .filter(|&(p, _, end)| end || inside.iter().all(|q| (q.0 - p).length() > tol))
        .collect();
    cut.extend(inside);
    let rising = with == (t0 <= t1);
    cut.sort_by(|x, y| {
        if rising {
            x.1.total_cmp(&y.1)
        } else {
            y.1.total_cmp(&x.1)
        }
    });
    cut.dedup_by(|x, y| x.2 && y.2 && (x.0 - y.0).length() <= tol);
    cut
}

/// The arc a NURBS boundary edge traces in the pair's frame, when it is a
/// circular arc (a partial revolve's rim). Each knot span of a rational
/// quadratic with positive weights is a conic, and the span is a circular
/// arc exactly when its two control legs are equal and its middle weight,
/// over the root of the product of its end weights, is the sine of half the
/// angle at its middle control point (the cosine of half its sweep). Every
/// span must lie on one circle, and is proved within `tol` of it along its
/// whole length ([`span_off_circle`]). `p2_start` and `p2_end` are the
/// edge's ends in its wire's direction, `forward` that direction against
/// the edge's own.
#[allow(clippy::too_many_arguments)]
fn nurbs_arc(
    curve: &EdgeCurve,
    nurbs: &brepkit_math::nurbs::curve::NurbsCurve,
    (v_start, v_end): (Point3, Point3),
    (p2_start, p2_end): (Point2, Point2),
    forward: bool,
    frame: &PlaneFrame2D,
    tol: f64,
) -> Option<Arc2> {
    use std::f64::consts::{PI, TAU};
    if nurbs.degree() != 2 || !nurbs.weights().iter().all(|w| w.is_finite() && *w > 0.0) {
        return None;
    }
    let (t0, t1) = curve.domain_with_endpoints(v_start, v_end);
    if t1 <= t0 {
        return None;
    }
    let at = |t: f64| frame.project(curve.evaluate_with_endpoints(t, v_start, v_end));
    let span = t1 - t0;
    let closed = (v_start - v_end).length() < 1e-9;
    let mut breaks: Vec<f64> = std::iter::once(t0)
        .chain(nurbs.knots().iter().copied().filter(|&k| k > t0 && k < t1))
        .chain(std::iter::once(t1))
        .collect();
    breaks.dedup();
    let mut circle_2d: Option<(Point2, f64)> = None;
    let mut spans: Vec<([Point2; 3], [f64; 3], f64)> = Vec::new();
    for w in breaks.windows(2) {
        let poles = brepkit_math::nurbs::decompose::curve_bezier_between(nurbs, w[0], w[1]).ok()?;
        let [first, middle, last] = poles.as_slice() else {
            return None;
        };
        let mut points = [Point2::new(0.0, 0.0); 3];
        let mut weights = [0.0; 3];
        let mut lift = 0.0_f64;
        for (k, &[x, y, z, h]) in [first, middle, last].into_iter().enumerate() {
            if h.is_nan() || h <= 0.0 {
                return None;
            }
            let pole = Point3::new(x / h, y / h, z / h);
            let off = (pole - frame.origin).dot(frame.normal).abs();
            if off > 1e-9 * (1.0 + (pole - frame.origin).length()) {
                return None;
            }
            lift = lift.max(off);
            points[k] = frame.project(pole);
            weights[k] = h;
        }
        spans.push((points, weights, lift));
        let leg = |a: Point2, b: Point2| (b.x() - a.x()).hypot(b.y() - a.y());
        let (l0, l1) = (leg(points[1], points[0]), leg(points[1], points[2]));
        if l0 <= 0.0 || l1 <= 0.0 || (l0 - l1).abs() > 1e-9 * (l0 + l1) {
            return None;
        }
        let cos_apex = ((points[0].x() - points[1].x()) * (points[2].x() - points[1].x())
            + (points[0].y() - points[1].y()) * (points[2].y() - points[1].y()))
            / (l0 * l1);
        let sin_half_apex = (0.5 * (1.0 - cos_apex)).max(0.0).sqrt();
        let shape = weights[1] / (weights[0] * weights[2]).sqrt();
        if (shape - sin_half_apex).abs() > 1e-9 {
            return None;
        }
        let center = circumcenter(points[0], at(0.5 * (w[0] + w[1])), points[2])?;
        let radius = leg(center, points[0]);
        let eps = 1e-9 * (1.0 + radius);
        match circle_2d {
            None => circle_2d = Some((center, radius)),
            Some((c, r)) => {
                if leg(c, center) > eps || (r - radius).abs() > eps {
                    return None;
                }
            }
        }
    }
    let (center, radius) = circle_2d?;
    // The span lies in the hull of its poles, so no farther off the plane
    // than they are.
    if spans.iter().any(|&(points, weights, lift)| {
        span_off_circle(points, weights, (center, radius)) + lift > tol
    }) {
        return None;
    }
    let eps = 1e-9 * (1.0 + radius);
    let off = |p: Point2| ((p.x() - center.x()).hypot(p.y() - center.y()) - radius).abs();
    if off(p2_start) > eps || off(p2_end) > eps {
        return None;
    }
    let a0 = angle_of(center, p2_start);
    let sweep = if closed {
        // The edge runs with its parameters; a quarter of the way along
        // shows which way round that is in the frame.
        let quarter =
            (angle_of(center, at(span.madd(0.25, t0))) - angle_of(center, at(t0))).rem_euclid(TAU);
        if (quarter < PI) == forward { TAU } else { -TAU }
    } else {
        let ccw = (angle_of(center, p2_end) - a0).rem_euclid(TAU);
        let to_mid = (angle_of(center, at(span.madd(0.5, t0))) - a0).rem_euclid(TAU);
        if to_mid <= ccw { ccw } else { ccw - TAU }
    };
    let circle =
        brepkit_math::curves::Circle3D::new(frame.unproject(center), frame.normal, radius).ok()?;
    Some(Arc2 {
        center,
        radius,
        a0,
        sweep,
        circle,
    })
}

/// A bound on how far the rational quadratic with `points` and `weights`
/// strays from the circle about `center` of `radius`, in the plane. With
/// `V(t)` the weighted sum of the poles less the centre and `D(t)` that of
/// the weights, both in the Bernstein basis, `|V|^2 - r^2 D^2` is a quartic
/// whose Bernstein coefficients bound it; over `D^2`, no less than the least
/// weight squared, it is the squared distance from the centre less `r^2`,
/// which is at least `r` times the distance from the circle. Rounding is
/// added in full. Infinite for a circle of no radius or a weight of none.
fn span_off_circle(points: [Point2; 3], weights: [f64; 3], (center, radius): (Point2, f64)) -> f64 {
    let least = weights.iter().copied().fold(f64::INFINITY, f64::min);
    if !(radius > 0.0 && least > 0.0) {
        return f64::INFINITY;
    }
    let arm = points.map(|p| (p.x() - center.x(), p.y() - center.y()));
    let r2 = radius * radius;
    let (mut term, mut size) = ([[0.0; 3]; 3], 0.0_f64);
    for i in 0..3 {
        for j in 0..3 {
            let dot = arm[i].0.madd(arm[j].0, arm[i].1 * arm[j].1);
            let w = weights[i] * weights[j];
            term[i][j] = w * (dot - r2);
            size += w * (arm[i].0.hypot(arm[i].1) * arm[j].0.hypot(arm[j].1) + r2);
        }
    }
    let quartic = [
        term[0][0],
        term[0][1],
        (2.0 * term[0][2] + 4.0 * term[1][1]) / 6.0,
        term[1][2],
        term[2][2],
    ];
    let most = quartic.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
    (8.0 * f64::EPSILON).madd(size, most) / (least * least * radius)
}

/// The centre of the circle through three points, `None` when they are
/// collinear.
fn circumcenter(a: Point2, b: Point2, c: Point2) -> Option<Point2> {
    let (bx, by) = (b.x() - a.x(), b.y() - a.y());
    let (cx, cy) = (c.x() - a.x(), c.y() - a.y());
    let d = 2.0 * bx.madd(cy, -(by * cx));
    let scale = bx.hypot(by).max(cx.hypot(cy));
    if d.abs() <= 1e-12 * scale * scale {
        return None;
    }
    let (b2, c2) = (bx.madd(bx, by * by), cx.madd(cx, cy * cy));
    let ux = cy.madd(b2, -(by * c2)) / d;
    let uy = bx.madd(c2, -(cx * b2)) / d;
    Some(Point2::new(a.x() + ux, a.y() + uy))
}

/// Even-odd containment against the exact boundary (segments and arcs;
/// sampled curves by their samples): a ray from `pt` is cast along a
/// direction that passes no boundary vertex and grazes no arc, and its
/// crossings with every wire's edges are counted. No sampled polygon, so
/// no sagitta band along the arcs where a span's midpoint could read the
/// wrong side.
fn inside_region(pt: Point2, region: &Region2, tol: f64) -> bool {
    let reach = (region.hi.x() - region.lo.x()).hypot(region.hi.y() - region.lo.y())
        + (pt.x() - region.lo.x()).hypot(pt.y() - region.lo.y())
        + 1.0;
    // Directions with no rational relation to the frame axes, tried until
    // one is clear of every vertex and tangency.
    for k in 0..16 {
        let ang = 0.3_f64 + 0.71 * f64::from(k);
        let end = Point2::new(reach.madd(ang.cos(), pt.x()), reach.madd(ang.sin(), pt.y()));
        if let Some(n) = ray_crossings(pt, end, region, tol) {
            return n % 2 == 1;
        }
    }
    // Every direction hit a vertex or grazed an arc: fall back to the
    // winding number, whose arcs are walked in chords within `tol` of the
    // arc, so its only error band is the boundary band the callers already
    // exclude.
    winding_inside(pt, region, tol)
}

/// Even-odd containment by winding number; arcs are walked in chords whose
/// sagitta stays within `tol`.
fn winding_inside(pt: Point2, region: &Region2, tol: f64) -> bool {
    let angle = |p: Point2, q: Point2| -> f64 {
        let (ax, ay) = (p.x() - pt.x(), p.y() - pt.y());
        let (bx, by) = (q.x() - pt.x(), q.y() - pt.y());
        (ax * by - ay * bx).atan2(ax * bx + ay * by)
    };
    let mut total = 0.0;
    for e in &region.edges {
        match &e.shape {
            Shape2::Seg => total += angle(e.p2_start, e.p2_end),
            Shape2::Poly(poly) => {
                for w in poly.windows(2) {
                    total += angle(w[0], w[1]);
                }
            }
            Shape2::Arc(arc) => {
                let len = arc.sweep.abs();
                let sag = tol.min(arc.radius * 0.5).max(1e-12);
                let step = 2.0 * (1.0 - sag / arc.radius).acos();
                let n = ((len / step).ceil() as usize).clamp(8, 1 << 20);
                let mut prev = arc_point(arc, 0.0);
                for k in 1..=n {
                    let next = arc_point(arc, len * k as f64 / n as f64);
                    total += angle(prev, next);
                    prev = next;
                }
            }
        }
    }
    let turns = (total / std::f64::consts::TAU).round();
    turns.abs().rem_euclid(2.0) > 0.5
}

/// Crossings of the ray `a..b` with the region's boundary, or `None` when
/// the ray passes within `tol` of an edge end or grazes an arc (an
/// ambiguous count; the caller tries another direction).
fn ray_crossings(a: Point2, b: Point2, region: &Region2, tol: f64) -> Option<usize> {
    let mut n = 0usize;
    let ray_len = (b.x() - a.x()).hypot(b.y() - a.y());
    let (rx, ry) = ((b.x() - a.x()) / ray_len, (b.y() - a.y()) / ray_len);
    // Signed distance of a point from the ray's line.
    let off_line = |p: Point2| (p.x() - a.x()) * ry - (p.y() - a.y()) * rx;
    let clean_seg = |c: Point2, d: Point2| -> Option<usize> {
        let Some((t, u)) = seg_seg_params(a, b, c, d) else {
            // Parallel: a collinear edge along the ray is ambiguous, any
            // other parallel edge is simply not crossed.
            return (off_line(c).abs() > tol).then_some(0);
        };
        let seg_len = (d.x() - c.x()).hypot(d.y() - c.y());
        if !(0.0..=1.0).contains(&t) || !(0.0..=1.0).contains(&u) {
            return Some(0);
        }
        if u * seg_len <= tol || (1.0 - u) * seg_len <= tol || t * ray_len <= tol {
            return None;
        }
        Some(1)
    };
    for e in &region.edges {
        match &e.shape {
            Shape2::Seg => n += clean_seg(e.p2_start, e.p2_end)?,
            Shape2::Poly(poly) => {
                for w in poly.windows(2) {
                    n += clean_seg(w[0], w[1])?;
                }
            }
            Shape2::Arc(arc) => {
                // A ray tangent to the circle is ambiguous; one starting
                // inside it legitimately leaves through a single hit.
                if (off_line(arc.center).abs() - arc.radius).abs() <= tol {
                    return None;
                }
                let hits = seg_circle(a, b, arc.center, arc.radius, tol);
                let ang_tol = tol / arc.radius;
                let len = arc.sweep.abs();
                for (t, p) in hits {
                    if t * ray_len <= tol {
                        return None;
                    }
                    if let Some(s) = arc_offset_of(arc, angle_of(arc.center, p), ang_tol) {
                        if s <= ang_tol || s >= len - ang_tol {
                            return None;
                        }
                        n += 1;
                    }
                }
            }
        }
    }
    Some(n)
}

/// Whether `pt` lies on the boundary edge within `tol`.
fn point_on_edge_2d(pt: Point2, e: &BoundaryEdge, tol: f64) -> bool {
    match &e.shape {
        Shape2::Seg => point_on_segment_2d(pt, e.p2_start, e.p2_end, tol),
        Shape2::Arc(arc) => {
            let d = (pt.x() - arc.center.x()).hypot(pt.y() - arc.center.y());
            (d - arc.radius).abs() <= tol
                && arc_offset_of(arc, angle_of(arc.center, pt), tol / arc.radius).is_some()
        }
        Shape2::Poly(poly) => poly
            .windows(2)
            .any(|w| point_on_segment_2d(pt, w[0], w[1], tol)),
    }
}

fn on_boundary(pt: Point2, edges: &[BoundaryEdge], tol: f64) -> bool {
    edges.iter().any(|e| point_on_edge_2d(pt, e, tol))
}

/// Points along a boundary edge that must all lie on a partner edge for the
/// two to share a carrier: the endpoints plus interior samples, so a segment
/// whose endpoints sit on an arc (a chord) or on a sampled curve is never
/// mistaken for that arc, and a circle-like sampled curve on an arc is.
fn carrier_probes(e: &BoundaryEdge) -> Vec<Point2> {
    match &e.shape {
        Shape2::Seg => vec![
            e.p2_start,
            Point2::new(
                0.5 * (e.p2_start.x() + e.p2_end.x()),
                0.5 * (e.p2_start.y() + e.p2_end.y()),
            ),
            e.p2_end,
        ],
        Shape2::Arc(arc) => {
            let len = arc.sweep.abs();
            (0..=8)
                .map(|k| arc_point(arc, len * k as f64 / 8.0))
                .collect()
        }
        Shape2::Poly(poly) => poly.clone(),
    }
}

/// Index of the partner edge that coincides with `e` along both their whole
/// lengths. A sub-span of a longer partner edge is not coincident: it is
/// clipped like any other edge, so the shared interval splits the longer
/// carrier at its ends instead of one common block covering the two
/// unequal pave blocks.
fn coincident_boundary_edge(e: &BoundaryEdge, target: &[BoundaryEdge], tol: f64) -> Option<usize> {
    let probes = carrier_probes(e);
    target.iter().position(|t| {
        probes.iter().all(|&p| point_on_edge_2d(p, t, tol))
            && carrier_probes(t)
                .iter()
                .all(|&p| point_on_edge_2d(p, e, tol))
    })
}

/// Parameters `t` along the segment `a..b` where it crosses the target edge.
/// A collinear partner segment contributes its own endpoints, so a partial
/// overlap splits the source at the overlap's ends (the shared interval is
/// then skipped as boundary and the rest clipped on its own).
fn seg_crossings(a: Point2, b: Point2, t: &BoundaryEdge, tol: f64, out: &mut Vec<f64>) {
    let mut seg = |c: Point2, d: Point2| {
        if let Some(x) = seg_seg_param(a, b, c, d) {
            out.push(x);
        } else if point_on_segment_2d(c, a, b, tol) || point_on_segment_2d(d, a, b, tol) {
            let (dx, dy) = (b.x() - a.x(), b.y() - a.y());
            let len2 = dx * dx + dy * dy;
            for q in [c, d] {
                let x = ((q.x() - a.x()) * dx + (q.y() - a.y()) * dy) / len2;
                if x > 0.0 && x < 1.0 && point_on_segment_2d(q, a, b, tol) {
                    out.push(x);
                }
            }
        }
    };
    match &t.shape {
        Shape2::Seg => seg(t.p2_start, t.p2_end),
        Shape2::Poly(_) => {
            for (c, d) in t.chords() {
                seg(c, d);
            }
        }
        Shape2::Arc(arc) => {
            for (x, p) in seg_circle(a, b, arc.center, arc.radius, tol) {
                if arc_offset_of(arc, angle_of(arc.center, p), tol / arc.radius).is_some() {
                    out.push(x);
                }
            }
        }
    }
}

/// Whether a crossing at `p` of the chords of the B-spline edge `e` with the
/// edge `t` is one of the curves themselves: within a chord's reach of it, `e`
/// runs from one side of `t` to the other, and not at an end or a pave of
/// `e`, which is a cut already. `true` where `e` is no B-spline or `t` is an
/// ellipse, or a projection fails.
///
/// Chords stand off their curves by their sag, so those of two edges along
/// one path, or of one leaving the other tangent, cross where the edges do
/// not. So does the chord past a true crossing at a shallow angle: it cuts
/// back over a line or a circle that its curve stays clear of.
fn chords_cross_as_curves_do(
    e: &BoundaryEdge,
    t: &BoundaryEdge,
    p: Point2,
    frame: &PlaneFrame2D,
    tol: f64,
) -> bool {
    use brepkit_math::nurbs::projection::project_point_to_curve;
    const HALF: i32 = 12;
    let (EdgeCurve::NurbsCurve(own), a, b) = &e.own else {
        return true;
    };
    let (t0, t1) = e.own.0.domain_with_endpoints(*a, *b);
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    let reach = 1.5 * (hi - lo) / POLY_SAMPLES as f64;
    // How far to the left of `t` the point of `e` at `u` lies.
    let side = |u: f64| -> Option<f64> {
        let q = e.own.0.evaluate_with_endpoints(u, *a, *b);
        let (on, along) = match &t.own.0 {
            EdgeCurve::NurbsCurve(theirs) => {
                let near = project_point_to_curve(theirs, q, 1e-3 * tol).ok()?;
                (near.point, theirs.tangent(near.parameter).ok()?)
            }
            EdgeCurve::Line => (t.own.1, (t.own.2 - t.own.1).normalize().ok()?),
            EdgeCurve::Circle(c) => return Some((q - c.center()).length() - c.radius()),
            EdgeCurve::Ellipse(_) => return None,
        };
        Some(along.cross(q - on).dot(frame.normal))
    };
    let Ok(at) = project_point_to_curve(own, frame.unproject(p), 1e-3 * tol) else {
        return true;
    };
    let cuts: Vec<f64> = e
        .cut
        .iter()
        .filter(|c| c.2)
        .map(|c| c.1)
        .chain([lo, hi])
        .collect();
    let mut last: Option<(f64, f64)> = None;
    for k in -HALF..=HALF {
        let u = (reach * f64::from(k) / f64::from(HALF) + at.parameter).clamp(lo, hi);
        let Some(off) = side(u) else {
            return true;
        };
        if off.abs() <= tol {
            continue;
        }
        if let Some((from, was)) = last
            && was * off < 0.0
        {
            let known = cuts.iter().any(|&c| {
                c >= from.min(u) && c <= from.max(u) && side(c).is_some_and(|d| d.abs() <= tol)
            });
            if !known {
                return true;
            }
        }
        last = Some((u, off));
    }
    false
}

/// Along-arc offsets where the arc crosses the target edge.
fn arc_crossings(arc: &Arc2, t: &BoundaryEdge, tol: f64, out: &mut Vec<f64>) {
    let ang_tol = tol / arc.radius;
    let mut push_point = |p: Point2| {
        if let Some(s) = arc_offset_of(arc, angle_of(arc.center, p), ang_tol) {
            out.push(s);
        }
    };
    match &t.shape {
        Shape2::Seg => {
            for (_, p) in seg_circle(t.p2_start, t.p2_end, arc.center, arc.radius, tol) {
                push_point(p);
            }
        }
        Shape2::Poly(_) => {
            for (c, d) in t.chords() {
                for (_, p) in seg_circle(c, d, arc.center, arc.radius, tol) {
                    push_point(p);
                }
            }
        }
        Shape2::Arc(other) => {
            let concentric =
                (arc.center.x() - other.center.x()).hypot(arc.center.y() - other.center.y()) <= tol
                    && (arc.radius - other.radius).abs() <= tol;
            if concentric {
                // Coincident carriers: the overlap starts and ends at the
                // partner arc's endpoints.
                push_point(t.p2_start);
                push_point(t.p2_end);
            } else {
                for p in circle_circle(arc.center, arc.radius, other.center, other.radius, tol) {
                    if arc_offset_of(other, angle_of(other.center, p), tol / other.radius).is_some()
                    {
                        push_point(p);
                    }
                }
            }
        }
    }
}

/// Parameters `(t, u)` of the crossing of the lines through `a..b` and
/// `c..d` (`None` when parallel).
fn seg_seg_params(a: Point2, b: Point2, c: Point2, d: Point2) -> Option<(f64, f64)> {
    let dx = b.x() - a.x();
    let dy = b.y() - a.y();
    let ex = d.x() - c.x();
    let ey = d.y() - c.y();
    let denom = dx * ey - dy * ex;
    if denom.abs() < 1e-15 {
        return None;
    }
    let t = ((c.x() - a.x()) * ey - (c.y() - a.y()) * ex) / denom;
    let u = ((c.x() - a.x()) * dy - (c.y() - a.y()) * dx) / denom;
    Some((t, u))
}

/// Parameter along `a..b` of its crossing with `c..d`, if the segments cross.
fn seg_seg_param(a: Point2, b: Point2, c: Point2, d: Point2) -> Option<f64> {
    let (t, u) = seg_seg_params(a, b, c, d)?;
    ((-1e-9..=1.0 + 1e-9).contains(&t) && (-1e-9..=1.0 + 1e-9).contains(&u))
        .then(|| t.clamp(0.0, 1.0))
}

/// Crossings of the segment `a..b` with the full circle: `(t, point)`. A
/// segment within `tol` of grazing the circle counts once, at the foot of
/// the centre's perpendicular.
fn seg_circle(a: Point2, b: Point2, center: Point2, radius: f64, tol: f64) -> Vec<(f64, Point2)> {
    let dx = b.x() - a.x();
    let dy = b.y() - a.y();
    let qa = dx * dx + dy * dy;
    if qa < 1e-30 {
        return Vec::new();
    }
    let seg_len = qa.sqrt();
    let fx = a.x() - center.x();
    let fy = a.y() - center.y();
    let t_foot = -(fx * dx + fy * dy) / qa;
    let foot = Point2::new(dx.madd(t_foot, a.x()), dy.madd(t_foot, a.y()));
    let h = (foot.x() - center.x()).hypot(foot.y() - center.y());
    if h > radius + tol {
        return Vec::new();
    }
    let roots = if h >= radius - tol {
        vec![t_foot]
    } else {
        let half = (radius * radius - h * h).sqrt() / seg_len;
        vec![t_foot - half, t_foot + half]
    };
    let eps_t = tol / seg_len;
    roots
        .into_iter()
        .filter(|t| (-eps_t..=1.0 + eps_t).contains(t))
        .map(|t| {
            let t = t.clamp(0.0, 1.0);
            (t, Point2::new(dx.madd(t, a.x()), dy.madd(t, a.y())))
        })
        .collect()
}

/// Crossings of two distinct circles; circles within `tol` of tangency
/// touch at one point.
fn circle_circle(c1: Point2, r1: f64, c2: Point2, r2: f64, tol: f64) -> Vec<Point2> {
    let dx = c2.x() - c1.x();
    let dy = c2.y() - c1.y();
    let d = dx.hypot(dy);
    if d <= tol || d > r1 + r2 + tol || d < (r1 - r2).abs() - tol {
        return Vec::new();
    }
    let a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
    let (ex, ey) = (dx / d, dy / d);
    let mx = ex.madd(a, c1.x());
    let my = ey.madd(a, c1.y());
    if d >= r1 + r2 - tol || d <= (r1 - r2).abs() + tol {
        return vec![Point2::new(mx, my)];
    }
    let h = r1.madd(r1, -(a * a)).max(0.0).sqrt();
    vec![
        Point2::new(mx - h * ey, my + h * ex),
        Point2::new(mx + h * ey, my - h * ex),
    ]
}

/// Whether a run of `e`'s own B-spline, given by `points` along it, lies on
/// the B-spline edges of the partner's boundary: each point's nearest on the
/// curve lies on one of them, within that edge's span.
fn runs_along_partner_spline(
    e: &BoundaryEdge,
    points: &[Point3],
    target: &Region2,
    tol: f64,
) -> bool {
    use brepkit_math::nurbs::projection::project_point_to_curve;
    let EdgeCurve::NurbsCurve(own) = &e.own.0 else {
        return false;
    };
    points.iter().all(|&point| {
        let Ok(on_own) = project_point_to_curve(own, point, 1e-3 * tol) else {
            return false;
        };
        let p = on_own.point;
        target.edges.iter().any(|t| {
            let (EdgeCurve::NurbsCurve(theirs), a, b) = &t.own else {
                return false;
            };
            let (t0, t1) = t.own.0.domain_with_endpoints(*a, *b);
            project_point_to_curve(theirs, p, 1e-3 * tol).is_ok_and(|found| {
                (found.point - p).length() <= tol
                    && t0.min(t1) <= found.parameter
                    && found.parameter <= t0.max(t1)
            })
        })
    })
}

/// Clip a boundary edge of one face to the other face's region and collect
/// the pieces inside. Each maximal in-region span between consecutive
/// boundary crossings becomes one piece; a span running along the partner's
/// boundary is not a section.
fn clip_to_region(
    e: &BoundaryEdge,
    (target_face, target): (FaceId, &Region2),
    frame: &PlaneFrame2D,
    tol: f64,
    out: &mut Vec<SectionPiece>,
) -> Result<(), AlgoError> {
    match &e.shape {
        Shape2::Arc(arc) => {
            let len = arc.sweep.abs();
            let mut ss = vec![0.0, len];
            for t in &target.edges {
                if t.along.is_none() {
                    arc_crossings(arc, t, tol, &mut ss);
                    continue;
                }
                let mine = (&e.own.0, e.own.1, e.own.2);
                for p in ellipse_meetings(mine, t, tol)? {
                    let p2 = frame.project(p);
                    let off = (p2.x() - arc.center.x()).hypot(p2.y() - arc.center.y());
                    if (off - arc.radius).abs() <= tol
                        && let Some(s) =
                            arc_offset_of(arc, angle_of(arc.center, p2), tol / arc.radius)
                    {
                        ss.push(s.clamp(0.0, len));
                    }
                }
            }
            ss.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            ss.dedup_by(|x, y| (*x - *y).abs() * arc.radius < tol);
            let ang_tol = tol / arc.radius;
            for w in ss.windows(2) {
                let (sa, sb) = (w[0], w[1]);
                if (sb - sa) * arc.radius < tol {
                    continue;
                }
                let mid2 = arc_point(arc, 0.5 * (sa + sb));
                if !target.holds(mid2, tol) {
                    continue;
                }
                let on_circle = |p2: Point2| -> Point3 {
                    let t = arc.circle.project(frame.unproject(p2));
                    arc.circle.evaluate(t)
                };
                let start = if sa <= ang_tol {
                    e.p3_start
                } else {
                    on_circle(arc_point(arc, sa))
                };
                let end = if (len - sb).abs() <= ang_tol {
                    e.p3_end
                } else {
                    on_circle(arc_point(arc, sb))
                };
                out.push(SectionPiece::Arc {
                    target: target_face,
                    circle: arc.circle.clone(),
                    start,
                    end,
                    mid: on_circle(mid2),
                });
            }
        }
        Shape2::Seg => {
            let (a, b) = (e.p2_start, e.p2_end);
            let d = Point2::new(b.x() - a.x(), b.y() - a.y());
            let seg_len = d.x().hypot(d.y());
            if seg_len < tol {
                return Ok(());
            }
            let mut ts = vec![0.0, 1.0];
            let d3 = e.p3_end - e.p3_start;
            for t in &target.edges {
                if t.along.is_none() {
                    seg_crossings(a, b, t, tol, &mut ts);
                    continue;
                }
                for p in ellipse_meetings((&EdgeCurve::Line, e.p3_start, e.p3_end), t, tol)? {
                    let x = (p - e.p3_start).dot(d3) / d3.dot(d3);
                    if (0.0..=1.0).contains(&x) && (p - (e.p3_start + d3 * x)).length() <= tol {
                        ts.push(x);
                    }
                }
            }
            ts.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            ts.dedup_by(|x, y| (*x - *y).abs() * seg_len < tol);
            for w in ts.windows(2) {
                let (ta, tb) = (w[0], w[1]);
                if (tb - ta) * seg_len < tol {
                    continue;
                }
                let tm = 0.5 * (ta + tb);
                let mid = Point2::new(d.x().madd(tm, a.x()), d.y().madd(tm, a.y()));
                if !target.holds(mid, tol) {
                    continue;
                }
                out.push(SectionPiece::Line {
                    target: target_face,
                    start: lerp3(e.p3_start, e.p3_end, ta),
                    end: lerp3(e.p3_start, e.p3_end, tb),
                });
            }
        }
        Shape2::Poly(samples) => {
            let through_paves: Vec<Point2> = e.cut.iter().map(|c| c.0).collect();
            let poly = if e.cut.is_empty() {
                samples
            } else {
                &through_paves
            };
            let n = poly.len().saturating_sub(1);
            if n == 0 {
                return Ok(());
            }
            let nf = n as f64;
            // Where the samples cross `edges`, as the polyline's parameter:
            // sub-segment k spans [k, k + 1].
            let sampled = |edges: &[&BoundaryEdge]| -> Vec<f64> {
                let mut ss = Vec::new();
                for (k, w) in poly.windows(2).enumerate() {
                    let mut local = Vec::new();
                    let cut = |p: Point2| {
                        [e.p2_start, e.p2_end]
                            .into_iter()
                            .chain(e.cut.iter().filter(|c| c.2).map(|c| c.0))
                            .any(|q| (q - p).length() <= tol)
                    };
                    for t in edges {
                        let mut met = Vec::new();
                        seg_crossings(w[0], w[1], t, tol, &mut met);
                        met.retain(|&x| {
                            let p = Point2::new(
                                (w[1].x() - w[0].x()).madd(x, w[0].x()),
                                (w[1].y() - w[0].y()).madd(x, w[0].y()),
                            );
                            cut(p) || chords_cross_as_curves_do(e, t, p, frame, tol)
                        });
                        local.extend(met);
                    }
                    ss.extend(local.into_iter().map(|x| x + k as f64));
                }
                ss
            };
            let Some(along) = &e.along else {
                // A B-spline keeps its chords: the regular FF phase gives its
                // true pieces, and this only partitions the partner alike. A
                // run over its whole length is the edge's own curve between
                // its own vertices: an end-keyed weld would put the curve back
                // in place of the chord. A run between two of its paves, or a
                // pave and an end, is the curve's too, for the same reason.
                let mut ss: Vec<f64> = vec![0.0, nf];
                ss.extend(sampled(&target.edges.iter().collect::<Vec<_>>()));
                ss.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
                let at = |s: f64| -> Point2 {
                    let k = (s.floor() as usize).min(n - 1);
                    let f = s - k as f64;
                    let (c, d) = (poly[k], poly[k + 1]);
                    Point2::new(
                        (d.x() - c.x()).madd(f, c.x()),
                        (d.y() - c.y()).madd(f, c.y()),
                    )
                };
                let dist = |s0: f64, s1: f64| {
                    let (p, q) = (at(s0), at(s1));
                    (q.x() - p.x()).hypot(q.y() - p.y())
                };
                // A closed edge's two ends are one point, and its run from one to
                // the other, past no crossing, is the whole loop.
                let loops =
                    |s0: f64, s1: f64| s0 <= 0.0 && s1 >= nf && (e.own.1 - e.own.2).length() <= tol;
                ss.dedup_by(|x, y| dist(*x, *y) < tol && !loops(*y, *x));
                // Of two equal places the first stays: a crossing a rounding
                // short of the end would leave a whole run read as a part.
                if let Some(end) = ss.last_mut()
                    && dist(*end, nf) < tol
                {
                    *end = nf;
                }
                for w in ss.windows(2) {
                    let (sa, sb) = (w[0], w[1]);
                    if dist(sa, sb) < tol && !loops(sa, sb) {
                        continue;
                    }
                    let known = |s: f64| {
                        e.cut
                            .iter()
                            .find(|c| c.2 && (c.0 - at(s)).length() <= tol)
                            .map(|c| c.1)
                    };
                    let run = match (known(sa), known(sb)) {
                        (Some(ta), Some(tb)) if (ta - tb).abs() > 0.0 => Some((ta, tb)),
                        _ => None,
                    };
                    let (curve, a, b) = &e.own;
                    let mid = run.map_or_else(
                        || at(0.5 * (sa + sb)),
                        |(ta, tb)| {
                            let t = f64::midpoint(ta, tb);
                            frame.project(curve.evaluate_with_endpoints(t, *a, *b))
                        },
                    );
                    if !target.holds(mid, tol) {
                        continue;
                    }
                    // A run along a B-spline of the partner's boundary is
                    // no section: the two edges share it, and its chords,
                    // inside the partner where the curve bulges out, cut
                    // the faces into slivers along it.
                    let along = [0.25, 0.5, 0.75].map(|f| {
                        run.map_or_else(
                            || frame.unproject(at((sb - sa).madd(f, sa))),
                            |(ta, tb)| curve.evaluate_with_endpoints((tb - ta).madd(f, ta), *a, *b),
                        )
                    });
                    if runs_along_partner_spline(e, &along, target, tol) {
                        continue;
                    }
                    if let Some((ta, tb)) = run
                        && (sa > 0.0 || sb < nf)
                    {
                        let along = CurveSpan {
                            curve: curve.clone(),
                            ends: (*a, *b),
                            span: curve.domain_with_endpoints(*a, *b),
                            forward: true,
                        };
                        let (lo, hi) = (ta.min(tb), ta.max(tb));
                        out.push(SectionPiece::Curve {
                            target: target_face,
                            span: (lo, hi),
                            start: along.point(lo),
                            end: along.point(hi),
                            mid: along.point(f64::midpoint(lo, hi)),
                            along,
                            edge: e.eid,
                        });
                        continue;
                    }
                    if sa <= 0.0 && sb >= nf && matches!(curve, EdgeCurve::NurbsCurve(_)) {
                        let (ta, tb) = super::edge_pave_span(curve, *a, *b);
                        let (span, start, end) = if ta <= tb {
                            ((ta, tb), *a, *b)
                        } else {
                            ((tb, ta), *b, *a)
                        };
                        let along = CurveSpan {
                            curve: curve.clone(),
                            ends: (*a, *b),
                            span: curve.domain_with_endpoints(*a, *b),
                            forward: true,
                        };
                        let mid = along.point(f64::midpoint(span.0, span.1));
                        out.push(SectionPiece::Curve {
                            target: target_face,
                            along,
                            span,
                            start,
                            end,
                            mid,
                            edge: e.eid,
                        });
                        continue;
                    }
                    let start = if sa <= 0.0 {
                        e.p3_start
                    } else {
                        frame.unproject(at(sa))
                    };
                    let end = if sb >= nf {
                        e.p3_end
                    } else {
                        frame.unproject(at(sb))
                    };
                    out.push(SectionPiece::Line {
                        target: target_face,
                        start,
                        end,
                    });
                }
                return Ok(());
            };
            // An ellipse is cut where it meets the partner's boundary, each
            // place proved: against a line, a circle or an ellipse of the
            // boundary by `section_meetings`, read in pieces of at most a
            // half turn, whose ends are checked on the other curve, and at
            // its own paves, where it crosses or touches the other solid's
            // edges. A B-spline of the boundary is met where the samples
            // cross it. Each run between the cuts follows the ellipse: its
            // chord stands off the ellipse by its sag, and the partner's
            // split along it would meet no edge of the face the ellipse
            // bounds. A meeting no bound settles refuses the pair.
            let mut cuts: Vec<(f64, Point3, u8)> = vec![
                (along.at(0.0, nf), e.p3_start, 2),
                (along.at(nf, nf), e.p3_end, 2),
            ];
            let own = half_turns(&along.curve, along.ends);
            // A closed edge's two ends are one point, which the merge below
            // takes for one cut: its half turns' own ends cut it too, so a
            // loop wholly inside the partner still comes as pieces round its
            // turn.
            if (along.ends.0 - along.ends.1).length() <= tol {
                for &(_, p, _) in own.iter().skip(1) {
                    if let Some(at) = along.through(p, tol) {
                        cuts.push((at, p, 0));
                    }
                }
            }
            let unproved: Vec<&BoundaryEdge> = target
                .edges
                .iter()
                .filter(|t| matches!(t.own.0, EdgeCurve::NurbsCurve(_)))
                .collect();
            for s in sampled(&unproved) {
                let t = along.at(s, nf);
                cuts.push((t, along.point(t), 0));
            }
            for t in &target.edges {
                if matches!(t.own.0, EdgeCurve::NurbsCurve(_)) {
                    continue;
                }
                let theirs = half_turns(&t.own.0, (t.own.1, t.own.2));
                for &(_, p, _) in &theirs {
                    if let Some(at) = along.through(p, tol) {
                        cuts.push((at, p, 1));
                    }
                }
                for &(_, p, _) in &own {
                    if on_edge(p, t, frame, tol)
                        && let Some(at) = along.through(p, tol)
                    {
                        cuts.push((at, p, 1));
                    }
                }
                for mine in &own {
                    for other in &theirs {
                        let met = crate::builder::face_splitter::section_meetings(
                            (&mine.0, mine.1, mine.2),
                            (&other.0, other.1, other.2),
                            tol,
                        )
                        .ok_or_else(|| {
                            AlgoError::IntersectionFailed(
                                "an ellipse edge's meeting with a coplanar face's boundary \
                                 is not settled"
                                    .into(),
                            )
                        })?;
                        for p in met {
                            if let Some(at) = along.through(p, tol) {
                                cuts.push((at, p, 1));
                            }
                        }
                    }
                }
            }
            // The edge's own paves cut it too, at their points: where it
            // touches the partner's boundary no crossing shows, and a section
            // running on through the touch would leave the partner's face
            // pinched there, round no vertex.
            cuts.extend(
                e.paves
                    .iter()
                    .filter_map(|&(p, t)| along.param_of(p, t).map(|t| (t, p, 1))),
            );
            cuts.sort_by(|a, b| {
                if along.forward {
                    a.0.total_cmp(&b.0)
                } else {
                    b.0.total_cmp(&a.0)
                }
            });
            let mut merged: Vec<(f64, Point3, u8)> = Vec::with_capacity(cuts.len());
            for cut in cuts {
                match merged.last_mut() {
                    Some(last) if (last.1 - cut.1).length() <= tol => {
                        if cut.2 > last.2 {
                            *last = cut;
                        }
                    }
                    _ => merged.push(cut),
                }
            }
            for w in merged.windows(2) {
                let ((ta, start, _), (tb, end, _)) = (w[0], w[1]);
                if (end - start).length() < tol {
                    continue;
                }
                let mid3 = along.point(f64::midpoint(ta, tb));
                let mid = frame.project(mid3);
                if !target.holds(mid, tol) {
                    continue;
                }
                let (span, start, end) = if ta <= tb {
                    ((ta, tb), start, end)
                } else {
                    ((tb, ta), end, start)
                };
                out.push(SectionPiece::Curve {
                    target: target_face,
                    along: along.clone(),
                    span,
                    start,
                    end,
                    mid: mid3,
                    edge: e.eid,
                });
            }
        }
    }
    Ok(())
}

/// Where `mine`, a line or a circle of this face's boundary given as its
/// curve and its ends, meets the partner's ellipse edge `t`, each point
/// proved on the two curves, never on the ellipse's samples: the meetings
/// `section_meetings` finds between their half turns, the ends of `t`'s half
/// turns, which the caller keeps where they lie on `mine`, and the ends of
/// `mine`'s that lie on the ellipse. A pair no bound settles, or one the
/// finder leaves unread, refuses the face pair. Nothing for any other edge.
fn ellipse_meetings(
    mine: (&EdgeCurve, Point3, Point3),
    t: &BoundaryEdge,
    tol: f64,
) -> Result<Vec<Point3>, AlgoError> {
    let Some(along) = &t.along else {
        return Ok(Vec::new());
    };
    let own = half_turns(mine.0, (mine.1, mine.2));
    let theirs = half_turns(&t.own.0, (t.own.1, t.own.2));
    if own.is_empty() || theirs.is_empty() {
        return Err(AlgoError::IntersectionFailed(
            "a boundary edge meets a coplanar face's ellipse edge on a curve the finder \
             cannot read"
                .into(),
        ));
    }
    let mut met: Vec<Point3> = theirs.iter().map(|&(_, p, _)| p).collect();
    met.extend(
        own.iter()
            .map(|&(_, p, _)| p)
            .filter(|&p| along.through(p, tol).is_some()),
    );
    for m in &own {
        for o in &theirs {
            met.extend(
                crate::builder::face_splitter::section_meetings(
                    (&m.0, m.1, m.2),
                    (&o.0, o.1, o.2),
                    tol,
                )
                .ok_or_else(|| {
                    AlgoError::IntersectionFailed(
                        "a boundary edge's meeting with a coplanar face's ellipse edge is \
                             not settled"
                            .into(),
                    )
                })?,
            );
        }
    }
    Ok(met)
}

/// `curve` from `start` to `end` in pieces of at most a half turn, each as
/// the curve and its two ends: a line whole, a circle or an ellipse cut at
/// equal steps of its parameter. Nothing for a B-spline.
fn half_turns(
    curve: &EdgeCurve,
    (start, end): (Point3, Point3),
) -> Vec<(EdgeCurve, Point3, Point3)> {
    match curve {
        EdgeCurve::Line => vec![(EdgeCurve::Line, start, end)],
        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
            // A whole conic runs a turn from its own seam, wherever that
            // lies on its parameter: its domain starts at the seam's.
            let (t0, t1) = if (start - end).length() < 1e-9 {
                let from = match curve {
                    EdgeCurve::Circle(c) => c.project(start),
                    EdgeCurve::Ellipse(e) => e.project(start),
                    EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => 0.0,
                };
                (from, from + std::f64::consts::TAU)
            } else {
                curve.domain_with_endpoints(start, end)
            };
            let pieces = ((t1 - t0).abs() / (0.99 * std::f64::consts::PI))
                .ceil()
                .max(1.0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let count = pieces as usize;
            let at = |k: usize| {
                if k == 0 {
                    start
                } else if k == count {
                    end
                } else {
                    curve.evaluate_with_endpoints((t1 - t0).madd(k as f64 / pieces, t0), start, end)
                }
            };
            (0..count)
                .map(|k| (curve.clone(), at(k), at(k + 1)))
                .collect()
        }
        EdgeCurve::NurbsCurve(_) => Vec::new(),
    }
}

/// Whether `p` lies on the boundary edge `t`: on its ellipse, read by the
/// ellipse's nearest point, or on its 2D shape.
fn on_edge(p: Point3, t: &BoundaryEdge, frame: &PlaneFrame2D, tol: f64) -> bool {
    match &t.along {
        Some(along) => along.through(p, tol).is_some(),
        None => point_on_edge_2d(frame.project(p), t, tol),
    }
}

/// The piece's span in the circle's own parameter, oriented so its midpoint
/// lies inside `[t_s, t_e]` (`t_e > t_s`), with the endpoints in that order.
fn oriented_arc_span(
    circle: &brepkit_math::curves::Circle3D,
    start: Point3,
    end: Point3,
    mid: Point3,
) -> (f64, f64, Point3, Point3) {
    use std::f64::consts::TAU;
    let span = |from: Point3, to: Point3| -> (f64, f64) {
        let t_s = circle.project(from);
        let delta = (circle.project(to) - t_s).rem_euclid(TAU);
        let delta = if delta < 1e-12 { TAU } else { delta };
        (t_s, t_s + delta)
    };
    let (t_s, t_e) = span(start, end);
    if (circle.project(mid) - t_s).rem_euclid(TAU) <= t_e - t_s {
        (t_s, t_e, start, end)
    } else {
        let (t_s, t_e) = span(end, start);
        (t_s, t_e, end, start)
    }
}

/// The parts of `[t_s, t_e]` on `circle` that no existing Circle section
/// attached to `target` already spans. Sections are compared on the same
/// circle (centre, radius, carrier plane, either normal sign), their
/// endpoints and midpoint re-projected onto this circle's parameter so an
/// oppositely oriented carrier covers the same arc, and spans are taken
/// modulo the period.
fn uncovered_arc_spans(
    arena: &GfaArena,
    target: FaceId,
    circle: &brepkit_math::curves::Circle3D,
    t_s: f64,
    t_e: f64,
    ang_tol: f64,
) -> Vec<(f64, f64)> {
    use std::f64::consts::TAU;
    let lin_tol = ang_tol * circle.radius();
    let mut spans = vec![(t_s, t_e)];
    for c in &arena.curves {
        let EdgeCurve::Circle(existing) = &c.curve else {
            continue;
        };
        if (c.face_a != target && c.face_b != target)
            || (existing.center() - circle.center()).length() > lin_tol
            || (existing.radius() - circle.radius()).abs() > lin_tol
            || existing.normal().cross(circle.normal()).length() > 1e-9
        {
            continue;
        }
        let (x0, x1) = c.t_range;
        let e0 = circle.project(existing.evaluate(x0));
        let e1 = circle.project(existing.evaluate(x1));
        let em = circle.project(existing.evaluate(0.5 * (x0 + x1)));
        let (c0, width) = {
            let w = (e1 - e0).rem_euclid(TAU);
            let w = if w < 1e-12 { TAU } else { w };
            if (em - e0).rem_euclid(TAU) <= w {
                (e0, w)
            } else {
                let w = (e0 - e1).rem_euclid(TAU);
                (e1, if w < 1e-12 { TAU } else { w })
            }
        };
        for k in -1..=1 {
            let lo = (c0 - t_s).rem_euclid(TAU) + t_s + f64::from(k) * TAU - ang_tol;
            let hi = lo + width + 2.0 * ang_tol;
            let mut next = Vec::with_capacity(spans.len() + 1);
            for &(a, b) in &spans {
                if hi <= a || lo >= b {
                    next.push((a, b));
                    continue;
                }
                if lo > a {
                    next.push((a, lo));
                }
                if hi < b {
                    next.push((hi, b));
                }
            }
            spans = next;
        }
    }
    spans.retain(|&(a, b)| b - a > ang_tol);
    spans
}

/// Emit the arc `[t0, t1]` of `circle` as one or more section edges, each
/// spanning strictly less than a half turn: the assembler's endpoint-keyed
/// edge merge would collapse two arcs between the same two vertices (a rim
/// split once by a single crossing) into one.
#[allow(clippy::too_many_arguments)]
fn create_arc_section_edges(
    topo: &mut Topology,
    arena: &mut GfaArena,
    minted: &mut Vec<(Point3, VertexId)>,
    faces: [FaceId; 2],
    circle: &brepkit_math::curves::Circle3D,
    (p0, p1): (Point3, Point3),
    (t0, t1): (f64, f64),
    tol: Tolerance,
) {
    let span = t1 - t0;
    if span * circle.radius() < tol.linear {
        return;
    }
    let n_sub = (span / (std::f64::consts::PI * 0.999)).ceil().max(1.0) as usize;
    let mut prev = (p0, t0);
    for k in 1..=n_sub {
        let t = if k == n_sub {
            t1
        } else {
            span.madd(k as f64 / n_sub as f64, t0)
        };
        let p = if k == n_sub { p1 } else { circle.evaluate(t) };
        create_arc_section_edge(
            topo,
            arena,
            minted,
            faces,
            circle,
            (prev.0, p),
            (prev.1, t),
            tol,
        );
        prev = (p, t);
    }
}

/// Register one arc section (edge, pave block, curve, interference) the way
/// the regular FF phase registers its arcs.
#[allow(clippy::too_many_arguments)]
fn create_arc_section_edge(
    topo: &mut Topology,
    arena: &mut GfaArena,
    minted: &mut Vec<(Point3, VertexId)>,
    faces: [FaceId; 2],
    circle: &brepkit_math::curves::Circle3D,
    (p_s, p_e): (Point3, Point3),
    (t_s, t_e): (f64, f64),
    tol: Tolerance,
) {
    let [face_a, face_b] = faces;
    let start_vid = find_or_create_vertex(topo, arena, minted, faces, p_s, tol);
    let end_vid = find_or_create_vertex(topo, arena, minted, faces, p_e, tol);
    let edge = Edge::new(start_vid, end_vid, EdgeCurve::Circle(circle.clone()));
    let edge_id = topo.add_edge(edge);

    let pb = PaveBlock::new(edge_id, Pave::new(start_vid, t_s), Pave::new(end_vid, t_e));
    let pb_id = arena.pave_blocks.alloc(pb);
    arena
        .edge_pave_blocks
        .entry(edge_id)
        .or_default()
        .push(pb_id);

    let n: usize = 16;
    let bbox = Aabb3::from_points(
        (0..=n).map(|k| circle.evaluate((t_e - t_s).madd(k as f64 / n as f64, t_s))),
    );
    let curve_index = arena.curves.len();
    arena.curves.push(IntersectionCurveDS {
        curve: EdgeCurve::Circle(circle.clone()),
        face_a,
        face_b,
        bbox,
        pave_blocks: vec![pb_id],
        t_range: (t_s, t_e),
    });
    arena.interference.ff.push(Interference::FF {
        f1: face_a,
        f2: face_b,
        curve_index,
    });

    log::debug!(
        "FF-coplanar: faces {face_a:?} and {face_b:?} arc section t=[{t_s:.4},{t_e:.4}] \
         (curve_index={curve_index}, edge={edge_id:?}, pb={pb_id:?})",
    );
}

/// Whether `target` already has a section that is the piece of a boundary
/// edge along `piece` from `p_start` to `p_end`, through `mid`: with the
/// piece's ends, and proved one curve with it along its whole length (see
/// [`crate::builder::face_splitter::curves_one_curve`]). A circle or an
/// ellipse through the piece's ends and middle can still part from it
/// between them, and the thin regions there would be lost. A curve attached
/// only to the other face of the pair does not count.
///
/// An exact piece is one curve with a section within the linear tolerance.
/// A B-spline piece and a section along it are each off the true section:
/// they are one curve within the section's proved distance from its two
/// faces and the edge's own tolerance, `held`. A section whose distance is
/// not proved holds no such piece: a section twice over is refused later,
/// and a piece dropped would be lost.
///
/// # Errors
///
/// Returns [`AlgoError`] if a face lookup fails.
fn has_existing_section_along(
    arena: &GfaArena,
    topo: &Topology,
    target: FaceId,
    (piece_curve, p_start, p_end): (&EdgeCurve, Point3, Point3),
    (mid, held): (Point3, Option<f64>),
    tol: Tolerance,
) -> Result<bool, AlgoError> {
    let piece = Aabb3::from_points([p_start, p_end, mid]);
    let spline = matches!(piece_curve, EdgeCurve::NurbsCurve(_));
    for curve in &arena.curves {
        if curve.face_a != target && curve.face_b != target {
            continue;
        }
        let reach = if !spline {
            tol.linear
        } else if matches!(curve.curve, EdgeCurve::NurbsCurve(_)) {
            match super::section_tolerance::proved_off_faces(topo, curve, tol)? {
                Some(off) => off.max(tol.linear) + held.unwrap_or(0.0),
                None => continue,
            }
        } else {
            tol.linear + held.unwrap_or(0.0)
        };
        if !curve.bbox.expanded(reach).intersects(piece) {
            continue;
        }
        let Some(((s, _), (e, _))) = section_ends(topo, arena, curve) else {
            continue;
        };
        let near = |p: Point3, q: Point3| (p - q).length() <= reach;
        if !((near(s, p_start) && near(e, p_end)) || (near(s, p_end) && near(e, p_start))) {
            continue;
        }
        if crate::builder::face_splitter::curves_one_curve(
            (piece_curve, p_start, p_end),
            (&curve.curve, s, e),
            reach,
        ) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Register one section along a boundary edge's curve, from `span.0`
/// (at `p_s`) to `span.1` (at `p_e`), the way the regular FF phase registers
/// its sections.
#[allow(clippy::too_many_arguments)]
fn create_curve_section_edge(
    topo: &mut Topology,
    arena: &mut GfaArena,
    minted: &mut Vec<(Point3, VertexId)>,
    faces: [FaceId; 2],
    along: &CurveSpan,
    (p_s, p_e): (Point3, Point3),
    (t_s, t_e): (f64, f64),
    tol: Tolerance,
) {
    // Two ends at one point are a whole closed B-spline's, or a run of nothing.
    let whole = matches!(along.curve, EdgeCurve::NurbsCurve(_))
        && (along.point(f64::midpoint(t_s, t_e)) - p_s).length() > tol.linear;
    if (p_e - p_s).length() < tol.linear && !whole {
        return;
    }
    let [face_a, face_b] = faces;
    let start_vid = find_or_create_vertex(topo, arena, minted, faces, p_s, tol);
    let end_vid = find_or_create_vertex(topo, arena, minted, faces, p_e, tol);
    let edge_id = topo.add_edge(Edge::new(start_vid, end_vid, along.curve.clone()));
    let pb = PaveBlock::new(edge_id, Pave::new(start_vid, t_s), Pave::new(end_vid, t_e));
    let pb_id = arena.pave_blocks.alloc(pb);
    arena
        .edge_pave_blocks
        .entry(edge_id)
        .or_default()
        .push(pb_id);
    let n: usize = 16;
    let bbox = Aabb3::from_points(
        (0..=n).map(|k| along.point((t_e - t_s).madd(k as f64 / n as f64, t_s))),
    )
    .expanded(conic_sag(&along.curve, (t_e - t_s) / n as f64));
    let curve_index = arena.curves.len();
    arena.curves.push(IntersectionCurveDS {
        curve: along.curve.clone(),
        face_a,
        face_b,
        bbox,
        pave_blocks: vec![pb_id],
        t_range: (t_s, t_e),
    });
    arena.interference.ff.push(Interference::FF {
        f1: face_a,
        f2: face_b,
        curve_index,
    });
    log::debug!(
        "FF-coplanar: faces {face_a:?} and {face_b:?} curve section t=[{t_s:.4},{t_e:.4}] \
         (curve_index={curve_index}, edge={edge_id:?}, pb={pb_id:?})",
    );
}

/// Create a section edge and register it in the GFA arena.
/// Create a CommonBlock linking leaf PaveBlocks of two coincident boundary edges.
///
/// For flush-face (touching) booleans, A's boundary edge and B's boundary edge
/// overlap at the shared face boundary. Linking their PaveBlocks via a
/// CommonBlock ensures they share the same split edge, enabling
/// `merge_duplicate_edges` to recognize them as the same geometric edge.
fn create_coplanar_common_block(
    arena: &mut GfaArena,
    a_edge: brepkit_topology::edge::EdgeId,
    b_edge: brepkit_topology::edge::EdgeId,
    tol: f64,
) {
    let get_leaves = |edge: brepkit_topology::edge::EdgeId| -> Vec<PaveBlockId> {
        arena
            .edge_pave_blocks
            .get(&edge)
            .map(|pbs| {
                pbs.iter()
                    .copied()
                    .filter(|&pb_id| {
                        arena
                            .pave_blocks
                            .get(pb_id)
                            .is_some_and(|pb| pb.children.is_empty())
                    })
                    .collect()
            })
            .unwrap_or_default()
    };

    let a_leaves = get_leaves(a_edge);
    let b_leaves = get_leaves(b_edge);

    // For now, handle the simple case: both edges have exactly 1 leaf PB.
    // More complex cases (split edges with multiple children) need position
    // matching to pair the correct leaf PBs.
    if a_leaves.len() == 1 && b_leaves.len() == 1 {
        let a_pb = a_leaves[0];
        let b_pb = b_leaves[0];

        // Skip if both PBs are already in the same CB, or either
        // is in a different CB (merging CBs deferred to Phase 5).
        let a_cb = arena.pb_to_cb.get(&a_pb).copied();
        let b_cb = arena.pb_to_cb.get(&b_pb).copied();
        if (a_cb.is_some() && a_cb == b_cb) || a_cb.is_some() || b_cb.is_some() {
            return;
        }

        arena.create_common_block(vec![a_pb, b_pb], tol);

        log::debug!("coplanar CommonBlock: edge {a_edge:?} + {b_edge:?} (PBs {a_pb:?} + {b_pb:?})");
    }
}

#[allow(clippy::unnecessary_wraps)]
fn create_section_edge(
    topo: &mut Topology,
    arena: &mut GfaArena,
    minted: &mut Vec<(Point3, VertexId)>,
    faces: [FaceId; 2],
    p3d_start: Point3,
    p3d_end: Point3,
    tol: Tolerance,
) -> Result<(), AlgoError> {
    let [face_a, face_b] = faces;
    let edge_length = (p3d_end - p3d_start).length();
    if edge_length < tol.linear {
        // Degenerate edge, skip
        return Ok(());
    }

    let start_vid = find_or_create_vertex(topo, arena, minted, faces, p3d_start, tol);
    let end_vid = find_or_create_vertex(topo, arena, minted, faces, p3d_end, tol);

    let edge = Edge::new(start_vid, end_vid, EdgeCurve::Line);
    let edge_id = topo.add_edge(edge);

    // EdgeCurve::Line uses normalized parameter space [0, 1].
    let start_pave = Pave::new(start_vid, 0.0);
    let end_pave = Pave::new(end_vid, 1.0);
    let pb = PaveBlock::new(edge_id, start_pave, end_pave);
    let pb_id = arena.pave_blocks.alloc(pb);

    // Register in edge_pave_blocks so ForceInterfEE can detect overlaps
    // between this section PB and boundary-edge PBs with the same
    // endpoints. This creates CommonBlocks → shared split edges →
    // manifold shell connectivity between coplanar sub-faces.
    arena
        .edge_pave_blocks
        .entry(edge_id)
        .or_default()
        .push(pb_id);

    let bbox = Aabb3 {
        min: Point3::new(
            p3d_start.x().min(p3d_end.x()),
            p3d_start.y().min(p3d_end.y()),
            p3d_start.z().min(p3d_end.z()),
        ),
        max: Point3::new(
            p3d_start.x().max(p3d_end.x()),
            p3d_start.y().max(p3d_end.y()),
            p3d_start.z().max(p3d_end.z()),
        ),
    };

    let curve_index = arena.curves.len();
    arena.curves.push(IntersectionCurveDS {
        curve: EdgeCurve::Line,
        face_a,
        face_b,
        bbox,
        pave_blocks: vec![pb_id],
        t_range: (0.0, 1.0),
    });

    arena.interference.ff.push(Interference::FF {
        f1: face_a,
        f2: face_b,
        curve_index,
    });

    log::debug!(
        "FF-coplanar: faces {face_a:?} and {face_b:?} section edge \
         (curve_index={curve_index}, edge={edge_id:?}, pb={pb_id:?})",
    );

    Ok(())
}

/// Find an existing vertex near the point (a pave vertex, one this phase
/// minted, or a vertex of either face: the pave index is built once after
/// phase VV and never sees later vertices), or create a new one.
fn find_or_create_vertex(
    topo: &mut Topology,
    arena: &GfaArena,
    minted: &mut Vec<(Point3, VertexId)>,
    faces: [FaceId; 2],
    point: Point3,
    tol: Tolerance,
) -> VertexId {
    if let Some(vid) = find_nearby_pave_vertex(topo, arena, point, tol) {
        return vid;
    }
    if let Some(&(_, vid)) = minted
        .iter()
        .find(|(p, _)| (*p - point).length() < tol.linear)
    {
        return vid;
    }
    for face in faces {
        if let Some(vid) = find_nearby_face_vertex(topo, face, point, tol) {
            return vid;
        }
    }
    let vid = topo.add_vertex(Vertex::new(point, tol.linear));
    minted.push((point, vid));
    vid
}

// ---------------------------------------------------------------------------
// 2D geometry helpers
// ---------------------------------------------------------------------------

/// Minimal plane frame for 3D ↔ 2D projection (same logic as
/// `builder::plane_frame::PlaneFrame` but kept local to avoid coupling).
struct PlaneFrame2D {
    origin: Point3,
    u_axis: Vec3,
    v_axis: Vec3,
    normal: Vec3,
}

impl PlaneFrame2D {
    /// The frame of the plane `normal . p = d` that both faces of a coplanar
    /// pair share: the normal's sign is fixed by its first non-zero
    /// component and the origin is the plane's foot of the world origin, so
    /// faces with anti-parallel normals project into one chart.
    fn canonical(normal: Vec3, d: f64) -> Self {
        let flip = [normal.x(), normal.y(), normal.z()]
            .into_iter()
            .find(|c| c.abs() > 1e-9)
            .is_some_and(|c| c < 0.0);
        let (n, d) = if flip {
            (normal * -1.0, -d)
        } else {
            (normal, d)
        };
        Self::new(n, Point3::new(n.x() * d, n.y() * d, n.z() * d))
    }

    fn new(normal: Vec3, origin: Point3) -> Self {
        let seed = if normal.x().abs() < 0.9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let u_raw = normal.cross(seed);
        let u_axis = u_raw.normalize().unwrap_or(Vec3::new(1.0, 0.0, 0.0));
        let v_axis = normal.cross(u_axis);
        Self {
            origin,
            u_axis,
            v_axis,
            normal: u_axis.cross(v_axis),
        }
    }

    fn project(&self, p: Point3) -> Point2 {
        let d = p - self.origin;
        Point2::new(d.dot(self.u_axis), d.dot(self.v_axis))
    }

    fn unproject(&self, p: Point2) -> Point3 {
        self.origin + self.u_axis * p.x() + self.v_axis * p.y()
    }
}

/// Check if a 2D point lies on a line segment within tolerance.
fn point_on_segment_2d(pt: Point2, a: Point2, b: Point2, tol: f64) -> bool {
    let ab = Point2::new(b.x() - a.x(), b.y() - a.y());
    let ap = Point2::new(pt.x() - a.x(), pt.y() - a.y());

    let ab_len_sq = ab.x() * ab.x() + ab.y() * ab.y();
    if ab_len_sq < tol * tol {
        // Degenerate segment — just check distance to endpoint
        return ap.x() * ap.x() + ap.y() * ap.y() <= tol * tol;
    }

    let t = (ap.x() * ab.x() + ap.y() * ab.y()) / ab_len_sq;
    if t < -tol || t > 1.0 + tol {
        return false;
    }

    let closest_x = a.x() + t.clamp(0.0, 1.0) * ab.x();
    let closest_y = a.y() + t.clamp(0.0, 1.0) * ab.y();
    let dx = pt.x() - closest_x;
    let dy = pt.y() - closest_y;

    dx * dx + dy * dy <= tol * tol
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn point_on_segment() {
        let a = Point2::new(0.0, 0.0);
        let b = Point2::new(1.0, 0.0);
        assert!(point_on_segment_2d(Point2::new(0.5, 0.0), a, b, 1e-7));
        assert!(!point_on_segment_2d(Point2::new(0.5, 1.0), a, b, 1e-7));
        assert!(point_on_segment_2d(Point2::new(0.0, 0.0), a, b, 1e-7));
        assert!(point_on_segment_2d(Point2::new(1.0, 0.0), a, b, 1e-7));
    }

    use brepkit_math::curves::Circle3D;
    use brepkit_topology::face::Face;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    /// A straight cubic section of a plane and of a cylinder it rules, and a
    /// B-spline piece of a coplanar edge with the section's ends that bows
    /// `bow` off it at its middle. The face holds the piece already only where
    /// they are one curve within the section's proved distance from its faces
    /// and the edge's own tolerance: 5 linear tolerances off with no edge
    /// tolerance, the piece is kept; with an edge tolerance of 1e-6, or on
    /// the section itself, it is held. A rational section, whose distance
    /// from the cylinder is not proved, holds no piece. Upright, turned and
    /// mirrored.
    #[test]
    fn a_b_spline_piece_is_held_by_a_section_only_within_proved_tolerances() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::surfaces::CylindricalSurface;
        let axis = Vec3::new(1.0, 2.0, 3.0).normalize().unwrap();
        let (sin, cos) = 0.7f64.sin_cos();
        let turn = |e: Vec3| e * cos + axis.cross(e) * sin + axis * (axis.dot(e) * (1.0 - cos));
        let mirror = |e: Vec3| Vec3::new(-e.x(), e.y(), e.z());
        let o = Point3::new(3.0, -2.0, 5.0);
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let poses: [(&str, Point3, [Vec3; 3]); 3] = [
            ("upright", Point3::new(0.0, 0.0, 0.0), [x, y, z]),
            ("turned", o, [turn(x), turn(y), turn(z)]),
            (
                "mirrored",
                Point3::new(-o.x(), o.y(), o.z()),
                [mirror(turn(x)), mirror(turn(y)), mirror(turn(z))],
            ),
        ];
        let tol = Tolerance::default();
        for (name, origin, [u, v, w]) in poses {
            let at = |a: f64, b: f64| origin + u * a + v * b;
            let cubic = |bow: f64, weights: Vec<f64>| {
                NurbsCurve::new(
                    3,
                    vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                    vec![
                        at(0.0, 0.0),
                        at(3.0, bow / 0.75),
                        at(7.0, bow / 0.75),
                        at(10.0, 0.0),
                    ],
                    weights,
                )
                .unwrap()
            };
            for (what, bow, held, rational, holds) in [
                ("5 tolerances off", 5.0 * tol.linear, None, false, false),
                (
                    "5 tolerances off, edge held 1e-6",
                    5.0 * tol.linear,
                    Some(1e-6),
                    false,
                    true,
                ),
                ("on the section", 0.0, None, false, true),
                ("on a rational section", 0.0, None, true, false),
            ] {
                let weights = if rational {
                    vec![1.0, 2.0, 2.0, 1.0]
                } else {
                    vec![1.0; 4]
                };
                let section_curve = cubic(0.0, weights);
                let piece = cubic(bow, vec![1.0; 4]);
                let mut topo = Topology::default();
                let a = topo.add_vertex(Vertex::new(at(0.0, 0.0), 1e-7));
                let b = topo.add_vertex(Vertex::new(at(10.0, 0.0), 1e-7));
                let section = topo.add_edge(Edge::new(
                    a,
                    b,
                    EdgeCurve::NurbsCurve(section_curve.clone()),
                ));
                let wire = topo
                    .add_wire(Wire::new(vec![OrientedEdge::new(section, true)], false).unwrap());
                let target = topo.add_face(Face::new(
                    wire,
                    vec![],
                    FaceSurface::Plane {
                        normal: w,
                        d: w.dot(Vec3::new(origin.x(), origin.y(), origin.z())),
                    },
                ));
                let wall = topo.add_face(Face::new(
                    wire,
                    vec![],
                    FaceSurface::Cylinder(
                        CylindricalSurface::new(origin + v * 2.0, u, 2.0).unwrap(),
                    ),
                ));
                let mut arena = GfaArena::new();
                let pb = arena.pave_blocks.alloc(PaveBlock::new(
                    section,
                    Pave::new(a, 0.0),
                    Pave::new(b, 1.0),
                ));
                arena.curves.push(IntersectionCurveDS {
                    curve: EdgeCurve::NurbsCurve(section_curve.clone()),
                    face_a: target,
                    face_b: wall,
                    bbox: Aabb3::from_points(section_curve.control_points().iter().copied()),
                    pave_blocks: vec![pb],
                    t_range: (0.0, 1.0),
                });
                let held_by = has_existing_section_along(
                    &arena,
                    &topo,
                    target,
                    (
                        &EdgeCurve::NurbsCurve(piece.clone()),
                        at(0.0, 0.0),
                        at(10.0, 0.0),
                    ),
                    (piece.evaluate(0.5), held),
                    tol,
                )
                .unwrap();
                assert_eq!(held_by, holds, "{name}, {what}");
            }
        }
    }

    /// A face on the plane `z = 0`, facing down, bounded by `outer` and by
    /// the holes `inner`, each a loop of edges.
    fn face_down(
        topo: &mut Topology,
        outer: Vec<OrientedEdge>,
        inner: Vec<Vec<OrientedEdge>>,
    ) -> FaceId {
        let outer = topo.add_wire(Wire::new(outer, true).unwrap());
        let inner = inner
            .into_iter()
            .map(|edges| topo.add_wire(Wire::new(edges, true).unwrap()))
            .collect();
        topo.add_face(Face::new(
            outer,
            inner,
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, -1.0),
                d: 0.0,
            },
        ))
    }

    /// A circle on `z = 0` about the origin, as one closed edge from its
    /// point at 2.4 rad.
    fn rim(topo: &mut Topology, radius: f64) -> OrientedEdge {
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), radius).unwrap();
        let v = topo.add_vertex(Vertex::new(circle.evaluate(2.4), 1e-7));
        OrientedEdge::new(
            topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle))),
            false,
        )
    }

    /// The ends of each section the arena holds, by its pave blocks.
    fn all_section_ends(topo: &Topology, arena: &GfaArena) -> Vec<(Point3, Point3)> {
        arena
            .curves
            .iter()
            .flat_map(|c| &c.pave_blocks)
            .filter_map(|&pb| arena.pave_blocks.get(pb))
            .map(|pb| {
                let at = |p: Pave| topo.vertex(arena.resolve_vertex(p.vertex)).unwrap().point();
                (at(pb.start), at(pb.end))
            })
            .collect()
    }

    /// The end of a ring of radii 2 and 3 about the z axis, and the bottom
    /// of a block from the origin to (5, 5): the block's edge along x
    /// crosses the ring's end from (2, 0, 0) to (3, 0, 0). The section of
    /// the ring's end on the block's side `y = 0` runs from (5, 0, 0) to
    /// (0, 0, 0), with the same middle. That piece is not on the section.
    #[test]
    fn a_piece_with_the_middle_of_a_longer_section_is_kept() {
        let tol = Tolerance::default();
        let mut topo = Topology::new();
        let mut arena = GfaArena::new();
        let (outer, inner) = (rim(&mut topo, 3.0), rim(&mut topo, 2.0));
        let ring_end = face_down(&mut topo, vec![outer], vec![vec![inner]]);
        let corners = [(0.0, 0.0), (0.0, 5.0), (5.0, 5.0), (5.0, 0.0)]
            .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)));
        let sides = (0..4)
            .map(|k| {
                let edge = Edge::new(corners[k], corners[(k + 1) % 4], EdgeCurve::Line);
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let block_bottom = face_down(&mut topo, sides, vec![]);
        let block_side_rim = rim(&mut topo, 9.0);
        let block_side = face_down(&mut topo, vec![block_side_rim], vec![]);

        let (from, to) = (Point3::new(5.0, 0.0, 0.0), Point3::new(0.0, 0.0, 0.0));
        create_section_edge(
            &mut topo,
            &mut arena,
            &mut Vec::new(),
            [ring_end, block_side],
            from,
            to,
            tol,
        )
        .unwrap();

        let frame = PlaneFrame2D::canonical(Vec3::new(0.0, 0.0, -1.0), 0.0);
        let region_ring = face_region_2d(&topo, ring_end, &frame, 1e-7).unwrap();
        let region_block = face_region_2d(&topo, block_bottom, &frame, 1e-7).unwrap();
        process_coplanar_pair(
            &mut topo,
            &mut arena,
            &mut Vec::new(),
            (ring_end, &region_ring),
            (block_bottom, &region_block),
            &frame,
            tol,
        )
        .unwrap();

        let piece = (Point3::new(2.0, 0.0, 0.0), Point3::new(3.0, 0.0, 0.0));
        let ends = all_section_ends(&topo, &arena);
        let near = |p: Point3, q: Point3| (p - q).length() < 1e-9;
        assert!(
            ends.iter()
                .any(|&(s, e)| (near(s, piece.0) && near(e, piece.1))
                    || (near(s, piece.1) && near(e, piece.0))),
            "no section from (2, 0, 0) to (3, 0, 0): {ends:?}"
        );
    }

    /// A piece with the two ends of a line section on its face is that
    /// section, either way. A piece in the middle of it is not, nor is a
    /// piece on a face the section does not split, nor the chord of an arc
    /// section.
    #[test]
    fn a_piece_on_a_section_with_its_ends_is_present() {
        let tol = Tolerance::default();
        let mut topo = Topology::new();
        let mut arena = GfaArena::new();
        let target_rim = rim(&mut topo, 9.0);
        let target = face_down(&mut topo, vec![target_rim], vec![]);
        let other_rim = rim(&mut topo, 8.0);
        let other = face_down(&mut topo, vec![other_rim], vec![]);
        let (from, to) = (Point3::new(5.0, 0.0, 0.0), Point3::new(0.0, 0.0, 0.0));
        create_section_edge(
            &mut topo,
            &mut arena,
            &mut Vec::new(),
            [target, other],
            from,
            to,
            tol,
        )
        .unwrap();
        assert!(has_existing_section_at(
            &arena, &topo, target, to, from, tol
        ));
        assert!(has_existing_section_at(
            &arena, &topo, target, from, to, tol
        ));
        let middle = (Point3::new(2.0, 0.0, 0.0), Point3::new(3.0, 0.0, 0.0));
        assert!(!has_existing_section_at(
            &arena, &topo, target, middle.0, middle.1, tol
        ));
        let elsewhere_rim = rim(&mut topo, 7.0);
        let elsewhere = face_down(&mut topo, vec![elsewhere_rim], vec![]);
        assert!(!has_existing_section_at(
            &arena, &topo, elsewhere, to, from, tol
        ));

        let circle =
            Circle3D::new(Point3::new(0.0, 5.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();
        let (a, b) = (0.2, 0.2 + std::f64::consts::FRAC_PI_2);
        let (p0, p1) = (circle.evaluate(a), circle.evaluate(b));
        create_arc_section_edges(
            &mut topo,
            &mut arena,
            &mut Vec::new(),
            [target, other],
            &circle,
            (p0, p1),
            (a, b),
            tol,
        );
        assert!(!has_existing_section_at(&arena, &topo, target, p0, p1, tol));
    }

    /// Records a section on `face` alone along `curve`, from `from` at the
    /// parameter `t.0` to `to` at `t.1`, as the regular FF phase does.
    fn record_section(
        topo: &mut Topology,
        arena: &mut GfaArena,
        face: FaceId,
        curve: EdgeCurve,
        (from, to): (Point3, Point3),
        t: (f64, f64),
    ) {
        let (a, b) = (
            topo.add_vertex(Vertex::new(from, 1e-7)),
            topo.add_vertex(Vertex::new(to, 1e-7)),
        );
        let edge = topo.add_edge(Edge::new(a, b, curve.clone()));
        let pb =
            arena
                .pave_blocks
                .alloc(PaveBlock::new(edge, Pave::new(a, t.0), Pave::new(b, t.1)));
        arena.curves.push(IntersectionCurveDS {
            curve,
            face_a: face,
            face_b: face,
            bbox: Aabb3::from_points([from, to]),
            pave_blocks: vec![pb],
            t_range: t,
        });
    }

    /// A line section as the regular FF phase records one, its parameters
    /// running over its length (0 to 5), is present for a piece with its
    /// two ends.
    #[test]
    fn a_line_section_with_parameters_over_its_length_is_present() {
        let tol = Tolerance::default();
        let mut topo = Topology::new();
        let mut arena = GfaArena::new();
        let target_rim = rim(&mut topo, 9.0);
        let target = face_down(&mut topo, vec![target_rim], vec![]);
        let (from, to) = (Point3::new(0.0, 0.0, 0.0), Point3::new(5.0, 0.0, 0.0));
        let line = EdgeCurve::Line;
        record_section(&mut topo, &mut arena, target, line, (from, to), (0.0, 5.0));
        for (a, b) in [(from, to), (to, from)] {
            assert!(has_existing_section_at(&arena, &topo, target, a, b, tol));
        }
    }

    /// Cubic B-spline sections from (0, 0, 0) to (5, 0, 0). One runs along
    /// the line at an uneven speed: it is present for the piece with those
    /// ends. The other weaves across the line and passes through (2.5, 0,
    /// 0) at its middle parameter: it is not.
    #[test]
    fn a_spline_section_is_present_only_along_the_piece() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let tol = Tolerance::default();
        let p = Point3::new;
        let (from, to) = (p(0.0, 0.0, 0.0), p(5.0, 0.0, 0.0));
        let cubic = |inner: [Point3; 2]| {
            NurbsCurve::new(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                vec![from, inner[0], inner[1], to],
                vec![1.0; 4],
            )
            .unwrap()
        };
        let uneven = cubic([p(0.5, 0.0, 0.0), p(1.0, 0.0, 0.0)]);
        let weave = cubic([p(5.0 / 3.0, 1.0, 0.0), p(10.0 / 3.0, -1.0, 0.0)]);
        assert!((weave.evaluate(0.5) - p(2.5, 0.0, 0.0)).length() < 1e-12);
        for (curve, present) in [(uneven, true), (weave, false)] {
            let mut topo = Topology::new();
            let mut arena = GfaArena::new();
            let target_rim = rim(&mut topo, 9.0);
            let target = face_down(&mut topo, vec![target_rim], vec![]);
            let section = EdgeCurve::NurbsCurve(curve);
            record_section(
                &mut topo,
                &mut arena,
                target,
                section,
                (from, to),
                (0.0, 1.0),
            );
            for (a, b) in [(from, to), (to, from)] {
                let found = has_existing_section_at(&arena, &topo, target, a, b, tol);
                assert_eq!(found, present);
            }
        }
    }

    /// The rational quadratic that traces `circle` from its parameter 0
    /// through `quarters` quarter turns, each a span with its corner
    /// weighted by cos 45 degrees.
    fn rational_arc(circle: &Circle3D, quarters: usize) -> brepkit_math::nurbs::curve::NurbsCurve {
        use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, SQRT_2};
        let along = |k: usize, reach: f64| {
            #[allow(clippy::cast_precision_loss)]
            let t = FRAC_PI_4 * k as f64;
            circle.center() + (circle.u_axis() * t.cos() + circle.v_axis() * t.sin()) * reach
        };
        let r = circle.radius();
        let points: Vec<Point3> = (0..=2 * quarters)
            .map(|k| along(k, if k % 2 == 0 { r } else { r * SQRT_2 }))
            .collect();
        let weights = (0..=2 * quarters)
            .map(|k| if k % 2 == 0 { 1.0 } else { FRAC_1_SQRT_2 })
            .collect();
        let mut knots = vec![0.0; 3];
        for q in 1..quarters {
            #[allow(clippy::cast_precision_loss)]
            let at = q as f64 / quarters as f64;
            knots.extend([at, at]);
        }
        knots.extend([1.0; 3]);
        brepkit_math::nurbs::curve::NurbsCurve::new(2, knots, points, weights).unwrap()
    }

    /// A rational quadratic on the quarter circle's control points whose
    /// weights spread a millionfold is a parabola, not the arc: its ends and
    /// quarter points lie within 6e-12 of the unit circle, yet near
    /// `t = 1e-6` it strays 0.06 off it. It keeps its chords.
    #[test]
    fn a_rational_quadratic_off_its_circle_keeps_its_chords() {
        let frame = PlaneFrame2D::canonical(Vec3::new(0.0, 0.0, -1.0), 0.0);
        let p = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let curve = brepkit_math::nurbs::curve::NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![p(1.0, 0.0), p(1.0, 1.0), p(0.0, 1.0)],
            vec![1e-12, 1e-6, 1.0],
        )
        .unwrap();
        let stray = (curve.evaluate(1e-6) - p(0.0, 0.0)).length() - 1.0;
        assert!(stray.abs() > 0.05, "{stray}");
        let mut topo = Topology::new();
        let [east, north, origin] =
            [p(1.0, 0.0), p(0.0, 1.0), p(0.0, 0.0)].map(|q| topo.add_vertex(Vertex::new(q, 1e-7)));
        let arc = topo.add_edge(Edge::new(east, north, EdgeCurve::NurbsCurve(curve)));
        let down = topo.add_edge(Edge::new(north, origin, EdgeCurve::Line));
        let back = topo.add_edge(Edge::new(origin, east, EdgeCurve::Line));
        let face = face_down(
            &mut topo,
            vec![
                OrientedEdge::new(arc, true),
                OrientedEdge::new(down, true),
                OrientedEdge::new(back, true),
            ],
            vec![],
        );
        let region = face_region_2d(&topo, face, &frame, 1e-7).unwrap();
        let edge = region.edges.iter().find(|e| e.eid == arc).unwrap();
        assert!(matches!(edge.shape, Shape2::Poly(_)), "read as an arc");
    }

    /// A rim stored as a rational quadratic, whole or a quarter turn, reads
    /// as the arc the same rim stored as a circle reads, either way round.
    #[test]
    fn a_rational_quadratic_rim_reads_as_its_arc() {
        let frame = PlaneFrame2D::canonical(Vec3::new(0.0, 0.0, -1.0), 0.0);
        let circle =
            Circle3D::new(Point3::new(1.0, -2.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
        for quarters in [4, 1] {
            for forward in [true, false] {
                let mut topo = Topology::new();
                let start = topo.add_vertex(Vertex::new(circle.evaluate(0.0), 1e-7));
                let end = if quarters == 4 {
                    start
                } else {
                    topo.add_vertex(Vertex::new(
                        circle.evaluate(std::f64::consts::FRAC_PI_2),
                        1e-7,
                    ))
                };
                let mut shape_of = |curve: EdgeCurve| {
                    let rim = topo.add_edge(Edge::new(start, end, curve));
                    let mut loop_edges = vec![OrientedEdge::new(rim, forward)];
                    if quarters == 1 {
                        let chord = topo.add_edge(Edge::new(end, start, EdgeCurve::Line));
                        loop_edges.push(OrientedEdge::new(chord, forward));
                        if !forward {
                            loop_edges.reverse();
                        }
                    }
                    let face = face_down(&mut topo, loop_edges, vec![]);
                    let region = face_region_2d(&topo, face, &frame, 1e-7).unwrap();
                    let edge = region.edges.into_iter().find(|e| e.eid == rim).unwrap();
                    match edge.shape {
                        Shape2::Arc(arc) => Some(arc),
                        Shape2::Seg | Shape2::Poly(_) => None,
                    }
                };
                let label = format!("{quarters} quarters, forward {forward}");
                let exact = shape_of(EdgeCurve::Circle(circle.clone())).expect(&label);
                let spline =
                    shape_of(EdgeCurve::NurbsCurve(rational_arc(&circle, quarters))).expect(&label);
                assert!(
                    (exact.center.x() - spline.center.x()).abs() < 1e-12
                        && (exact.center.y() - spline.center.y()).abs() < 1e-12,
                    "{label}: centre"
                );
                assert!(
                    (exact.radius - spline.radius).abs() < 1e-12,
                    "{label}: radius"
                );
                let turn = (exact.a0 - spline.a0).rem_euclid(std::f64::consts::TAU);
                assert!(
                    turn.min(std::f64::consts::TAU - turn) < 1e-12,
                    "{label}: start"
                );
                assert!((exact.sweep - spline.sweep).abs() < 1e-12, "{label}: sweep");
            }
        }
    }

    fn test_poses() -> [brepkit_math::mat::Mat4; 3] {
        use brepkit_math::mat::Mat4;
        [
            Mat4::identity(),
            Mat4::translation(3.0, -2.0, 1.0) * Mat4::rotation_x(0.4) * Mat4::rotation_z(0.6),
            Mat4::translation(1.0, 0.5, -2.0) * Mat4::scale(-1.0, 1.0, 1.0),
        ]
    }

    /// A whole circle whose seam lies at its parameter pi comes in pieces of
    /// at most a half turn, from the seam round to the seam, in three poses.
    #[test]
    fn a_closed_circle_seamed_at_pi_comes_in_half_turns_from_its_seam() {
        use std::f64::consts::{PI, TAU};
        for pose in test_poses() {
            let centre = pose.mul_point(Point3::new(1.0, 2.0, 0.0));
            let normal = (pose.mul_point(Point3::new(0.0, 0.0, 1.0))
                - pose.mul_point(Point3::new(0.0, 0.0, 0.0)))
            .normalize()
            .unwrap();
            let circle = Circle3D::new(centre, normal, 2.0).unwrap();
            let seam = circle.evaluate(PI);
            let curve = EdgeCurve::Circle(circle);
            let pieces = half_turns(&curve, (seam, seam));
            assert!((pieces[0].1 - seam).length() < 1e-12, "{pose:?}");
            assert!((pieces[pieces.len() - 1].2 - seam).length() < 1e-12);
            let mut total = 0.0;
            for (k, (c, a, b)) in pieces.iter().enumerate() {
                let (t0, t1) = c.domain_with_endpoints(*a, *b);
                let sweep = t1 - t0;
                assert!(sweep > 0.0 && sweep <= PI, "piece {k}: {sweep}");
                total += sweep;
                if k + 1 < pieces.len() {
                    assert!((*b - pieces[k + 1].1).length() < 1e-12);
                }
            }
            assert!((total - TAU).abs() < 1e-9, "{total}");
        }
    }

    /// An arc of the ellipse of semi-axes 3 and 2 from (0.6, -/+ 1.96)
    /// through (3, 0), and an arc of the circle of radius 2 about (1, 0)
    /// through the same three points: the same ends and middle, two curves
    /// with thin regions between them. The circle as a section on a face
    /// does not stand for the ellipse's piece there, but the ellipse does,
    /// in three poses.
    #[test]
    fn an_ellipse_piece_through_a_circle_sections_ends_and_middle_is_kept() {
        use brepkit_math::curves::Ellipse3D;
        let tol = Tolerance::default();
        for pose in test_poses() {
            let mut topo = Topology::new();
            let mut arena = GfaArena::new();
            let target_rim = rim(&mut topo, 9.0);
            let target = face_down(&mut topo, vec![target_rim], vec![]);
            let at = |x: f64, y: f64| pose.mul_point(Point3::new(x, y, 0.0));
            let along = |v: Vec3| {
                pose.mul_point(Point3::new(v.x(), v.y(), v.z()))
                    - pose.mul_point(Point3::new(0.0, 0.0, 0.0))
            };
            let normal = along(Vec3::new(0.0, 0.0, 1.0)).normalize().unwrap();
            let ellipse = Ellipse3D::with_axes(
                at(0.0, 0.0),
                normal,
                3.0,
                2.0,
                along(Vec3::new(1.0, 0.0, 0.0)).normalize().unwrap(),
                along(Vec3::new(0.0, 1.0, 0.0)).normalize().unwrap(),
            )
            .unwrap();
            let y0 = 2.0 * (1.0_f64 - 0.04).sqrt();
            let (from, to, middle) = (at(0.6, -y0), at(0.6, y0), at(3.0, 0.0));
            let circle = Circle3D::new(at(1.0, 0.0), normal, 2.0).unwrap();
            let round = EdgeCurve::Circle(circle);
            // The arc through the middle, read from whichever end its
            // parameter runs from.
            let (ends, span) = [(from, to), (to, from)]
                .into_iter()
                .map(|(p, q)| ((p, q), round.domain_with_endpoints(p, q)))
                .find(|&((p, q), (c0, c1))| {
                    (round.evaluate_with_endpoints(0.5 * (c0 + c1), p, q) - middle).length() < 1e-9
                })
                .unwrap();
            record_section(&mut topo, &mut arena, target, round, ends, span);
            let piece = EdgeCurve::Ellipse(ellipse.clone());
            assert!(
                !has_existing_section_along(
                    &arena,
                    &topo,
                    target,
                    (&piece, from, to),
                    (middle, None),
                    tol
                )
                .unwrap()
            );
            let (e0, e1) = EdgeCurve::Ellipse(ellipse.clone()).domain_with_endpoints(from, to);
            record_section(
                &mut topo,
                &mut arena,
                target,
                EdgeCurve::Ellipse(ellipse),
                (from, to),
                (e0, e1),
            );
            assert!(
                has_existing_section_along(
                    &arena,
                    &topo,
                    target,
                    (&piece, from, to),
                    (middle, None),
                    tol
                )
                .unwrap()
            );
        }
    }

    /// Two segments crossing inside both meet once, at the crossing; two
    /// meeting only at an end, or lying apart, meet nowhere the finder must
    /// report: in three poses.
    #[test]
    fn two_segments_crossing_inside_both_meet_at_the_crossing() {
        let tol = 1e-7;
        let line = EdgeCurve::Line;
        for pose in test_poses() {
            let p = |x: f64, y: f64| pose.mul_point(Point3::new(x, y, 0.0));
            let met = crate::builder::face_splitter::section_meetings(
                (&line, p(-1.0, 0.0), p(1.0, 0.0)),
                (&line, p(0.0, -1.0), p(0.0, 1.0)),
                tol,
            )
            .unwrap();
            assert_eq!(met.len(), 1, "{pose:?}");
            assert!((met[0] - p(0.0, 0.0)).length() < 1e-9, "{met:?}");
            for (a, b) in [
                ((p(0.0, 0.0), p(1.0, 0.0)), (p(0.0, 0.0), p(0.0, 1.0))),
                ((p(0.0, 0.0), p(1.0, 0.0)), (p(0.0, 1.0), p(1.0, 1.0))),
            ] {
                let met = crate::builder::face_splitter::section_meetings(
                    (&line, a.0, a.1),
                    (&line, b.0, b.1),
                    tol,
                )
                .unwrap();
                assert!(met.is_empty(), "{met:?}");
            }
        }
    }

    /// A face bounded by one closed ellipse of semi-axes 3 and 2, and an
    /// arc of the concentric ellipse of semi-axes 2.997 and 1.998 over its
    /// parameters 0 to pi / 3: the arc lies inside the face, though its
    /// middle lies outside the 16 chords the face's rim was once read as.
    /// It is a piece to split the face along.
    #[test]
    fn an_ellipse_arc_just_inside_an_ellipse_face_is_a_piece() {
        use brepkit_math::curves::Ellipse3D;
        let tol = Tolerance::default();
        let frame = PlaneFrame2D::canonical(Vec3::new(0.0, 0.0, -1.0), 0.0);
        let up = Vec3::new(0.0, 0.0, 1.0);
        let (x, y) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let origin = Point3::new(0.0, 0.0, 0.0);
        let mut topo = Topology::new();
        let outer = Ellipse3D::with_axes(origin, up, 3.0, 2.0, x, y).unwrap();
        let seam = topo.add_vertex(Vertex::new(outer.evaluate(2.0), 1e-7));
        let rim = topo.add_edge(Edge::new(seam, seam, EdgeCurve::Ellipse(outer)));
        let target = face_down(&mut topo, vec![OrientedEdge::new(rim, false)], vec![]);
        let inner = Ellipse3D::with_axes(origin, up, 2.997, 1.998, x, y).unwrap();
        let third = std::f64::consts::FRAC_PI_3;
        let (a, b, c) = (
            topo.add_vertex(Vertex::new(inner.evaluate(0.0), 1e-7)),
            topo.add_vertex(Vertex::new(inner.evaluate(third), 1e-7)),
            topo.add_vertex(Vertex::new(Point3::new(1.0, 0.5, 0.0), 1e-7)),
        );
        let arc = topo.add_edge(Edge::new(a, b, EdgeCurve::Ellipse(inner)));
        let back = topo.add_edge(Edge::new(b, c, EdgeCurve::Line));
        let close = topo.add_edge(Edge::new(c, a, EdgeCurve::Line));
        let piece_face = face_down(
            &mut topo,
            vec![
                OrientedEdge::new(arc, true),
                OrientedEdge::new(back, true),
                OrientedEdge::new(close, true),
            ],
            vec![],
        );
        let arena = GfaArena::new();
        let mut target_region = face_region_2d(&topo, target, &frame, 1e-7).unwrap();
        attach_paves(&mut target_region, &frame, &topo, &arena, 1e-7);
        let mut piece_region = face_region_2d(&topo, piece_face, &frame, 1e-7).unwrap();
        attach_paves(&mut piece_region, &frame, &topo, &arena, 1e-7);
        let edge = piece_region.edges.iter().find(|e| e.eid == arc).unwrap();
        let mut out = Vec::new();
        clip_to_region(edge, (target, &target_region), &frame, tol.linear, &mut out).unwrap();
        assert_eq!(out.len(), 1, "{}", out.len());
        assert!(matches!(out[0], SectionPiece::Curve { .. }));
    }

    /// A closed ellipse edge, one edge with no paves, wholly inside a face
    /// of radius 9: it is cut into pieces round the whole turn from its seam,
    /// each a piece to split the face along.
    #[test]
    fn a_closed_ellipse_wholly_inside_a_face_is_cut_round_its_turn() {
        use brepkit_math::curves::Ellipse3D;
        let tol = Tolerance::default();
        let frame = PlaneFrame2D::canonical(Vec3::new(0.0, 0.0, -1.0), 0.0);
        let up = Vec3::new(0.0, 0.0, 1.0);
        let mut topo = Topology::new();
        let target_rim = rim(&mut topo, 9.0);
        let target = face_down(&mut topo, vec![target_rim], vec![]);
        let ellipse = Ellipse3D::with_axes(
            Point3::new(1.0, 2.0, 0.0),
            up,
            1.5,
            1.0,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap();
        let seam = topo.add_vertex(Vertex::new(ellipse.evaluate(0.7), 1e-7));
        let loop_edge = topo.add_edge(Edge::new(seam, seam, EdgeCurve::Ellipse(ellipse)));
        let inner = face_down(&mut topo, vec![OrientedEdge::new(loop_edge, false)], vec![]);
        let arena = GfaArena::new();
        let mut target_region = face_region_2d(&topo, target, &frame, 1e-7).unwrap();
        attach_paves(&mut target_region, &frame, &topo, &arena, 1e-7);
        let mut inner_region = face_region_2d(&topo, inner, &frame, 1e-7).unwrap();
        attach_paves(&mut inner_region, &frame, &topo, &arena, 1e-7);
        let edge = inner_region
            .edges
            .iter()
            .find(|e| e.eid == loop_edge)
            .unwrap();
        let mut out = Vec::new();
        clip_to_region(edge, (target, &target_region), &frame, tol.linear, &mut out).unwrap();
        let sweep: f64 = out
            .iter()
            .map(|piece| match piece {
                SectionPiece::Curve { span, .. } => span.1 - span.0,
                _ => 0.0,
            })
            .sum();
        assert!(out.len() >= 2, "{}", out.len());
        assert!((sweep - std::f64::consts::TAU).abs() < 1e-9, "{sweep}");
    }

    /// A segment along x at z = 0 and one along y at z = 1 lie in no one
    /// plane: no meeting set is given for them. Two parallel segments at
    /// those heights lie in one plane and meet nowhere. In three poses.
    #[test]
    fn two_skew_segments_are_refused() {
        let tol = 1e-7;
        let line = EdgeCurve::Line;
        for pose in test_poses() {
            let p = |x: f64, y: f64, z: f64| pose.mul_point(Point3::new(x, y, z));
            let skew = crate::builder::face_splitter::section_meetings(
                (&line, p(-1.0, 0.0, 0.0), p(1.0, 0.0, 0.0)),
                (&line, p(0.0, -1.0, 1.0), p(0.0, 1.0, 1.0)),
                tol,
            );
            assert!(skew.is_none(), "{skew:?}");
            let parallel = crate::builder::face_splitter::section_meetings(
                (&line, p(-1.0, 0.0, 0.0), p(1.0, 0.0, 0.0)),
                (&line, p(-1.0, 0.0, 1.0), p(1.0, 0.0, 1.0)),
                tol,
            );
            assert!(parallel.as_ref().is_some_and(Vec::is_empty), "{parallel:?}");
        }
    }

    /// A face bounded by an open arc of the ellipse of semi-axes 1.5 and 1
    /// over `sweep` of its parameter from `start`, and two lines back to its
    /// centre, wholly inside a face of radius 9. The arc's half turns, and
    /// the sections it gives the larger face, each lie on the arc's own
    /// range, read from its stored start the way its parameter runs, and
    /// together cover the whole arc: for arcs of 3 pi / 2, a hair over pi
    /// and a hair under a turn, starting at 0 and at pi, in three poses in
    /// the plane.
    #[test]
    fn an_open_ellipse_arc_partitions_its_partner_along_itself() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::mat::Mat4;
        use std::f64::consts::{PI, TAU};
        let tol = Tolerance::default();
        let frame = PlaneFrame2D::canonical(Vec3::new(0.0, 0.0, -1.0), 0.0);
        let poses = [
            Mat4::identity(),
            Mat4::translation(3.0, -2.0, 0.0) * Mat4::rotation_z(0.6),
            Mat4::translation(1.0, 0.5, 0.0) * Mat4::scale(-1.0, 1.0, 1.0),
        ];
        for pose in poses {
            for sweep in [1.5 * PI, PI + 0.05, TAU - 0.05] {
                for start in [0.0, PI] {
                    let what = format!("sweep {sweep}, start {start}, {pose:?}");
                    let mut topo = Topology::new();
                    let target_rim = rim(&mut topo, 9.0);
                    let target = face_down(&mut topo, vec![target_rim], vec![]);
                    let along = |v: Vec3| {
                        pose.mul_point(Point3::new(v.x(), v.y(), v.z()))
                            - pose.mul_point(Point3::new(0.0, 0.0, 0.0))
                    };
                    let centre = pose.mul_point(Point3::new(1.0, 2.0, 0.0));
                    let (u, v) = (
                        along(Vec3::new(1.0, 0.0, 0.0)),
                        along(Vec3::new(0.0, 1.0, 0.0)),
                    );
                    let ellipse = Ellipse3D::with_axes(centre, u.cross(v), 1.5, 1.0, u, v).unwrap();
                    let (a, b, c) = (
                        topo.add_vertex(Vertex::new(ellipse.evaluate(start), 1e-7)),
                        topo.add_vertex(Vertex::new(ellipse.evaluate(start + sweep), 1e-7)),
                        topo.add_vertex(Vertex::new(centre, 1e-7)),
                    );
                    let arc = topo.add_edge(Edge::new(a, b, EdgeCurve::Ellipse(ellipse.clone())));
                    let back = topo.add_edge(Edge::new(b, c, EdgeCurve::Line));
                    let close = topo.add_edge(Edge::new(c, a, EdgeCurve::Line));
                    // The face's normal is -z: its outline runs clockwise
                    // seen from +z, against the arc where the arc runs the
                    // other way.
                    let outline = if ellipse.normal().z() > 0.0 {
                        vec![
                            OrientedEdge::new(close, false),
                            OrientedEdge::new(back, false),
                            OrientedEdge::new(arc, false),
                        ]
                    } else {
                        vec![
                            OrientedEdge::new(arc, true),
                            OrientedEdge::new(back, true),
                            OrientedEdge::new(close, true),
                        ]
                    };
                    let pacman = face_down(&mut topo, outline, vec![]);
                    let mut arena = GfaArena::new();
                    let mut regions = Vec::new();
                    for face in [pacman, target] {
                        let mut region = face_region_2d(&topo, face, &frame, 1e-7).unwrap();
                        attach_paves(&mut region, &frame, &topo, &arena, 1e-7);
                        regions.push(region);
                    }
                    process_coplanar_pair(
                        &mut topo,
                        &mut arena,
                        &mut Vec::new(),
                        (pacman, &regions[0]),
                        (target, &regions[1]),
                        &frame,
                        tol,
                    )
                    .unwrap();
                    let on_arc = |p: Point3| (ellipse.project(p) - start).rem_euclid(TAU);
                    let covers = |pieces: Vec<(EdgeCurve, Point3, Point3)>, what: &str| {
                        let mut covered = 0.0;
                        for (curve, s, e) in pieces {
                            let (t0, t1) = curve.domain_with_endpoints(s, e);
                            covered += t1 - t0;
                            for k in 0..=8 {
                                let p = curve.evaluate_with_endpoints(
                                    (t1 - t0).madd(f64::from(k) / 8.0, t0),
                                    s,
                                    e,
                                );
                                let at = on_arc(p);
                                assert!(
                                    at <= sweep + 1e-9 || at >= TAU - 1e-9,
                                    "{what}: off the arc at {at}"
                                );
                            }
                        }
                        assert!((covered - sweep).abs() < 1e-9, "{what}: covered {covered}");
                    };
                    let edge = topo.edge(arc).unwrap();
                    let turns = half_turns(
                        edge.curve(),
                        (
                            topo.vertex(edge.start()).unwrap().point(),
                            topo.vertex(edge.end()).unwrap().point(),
                        ),
                    );
                    assert!(turns.len() >= 2, "{what}: {} half turns", turns.len());
                    for (curve, s, e) in &turns {
                        let (t0, t1) = curve.domain_with_endpoints(*s, *e);
                        assert!(
                            t1 - t0 <= 0.99 * PI + 1e-12,
                            "{what}: a turn of {}",
                            t1 - t0
                        );
                    }
                    covers(turns, &format!("{what}, half turns"));
                    let mut sections = Vec::new();
                    for curve in &arena.curves {
                        let EdgeCurve::Ellipse(_) = &curve.curve else {
                            continue;
                        };
                        let pb = arena.pave_blocks.get(curve.pave_blocks[0]).unwrap();
                        let edge = topo.edge(pb.original_edge).unwrap();
                        let (s, e) = (
                            topo.vertex(edge.start()).unwrap().point(),
                            topo.vertex(edge.end()).unwrap().point(),
                        );
                        sections.push((edge.curve().clone(), s, e));
                    }
                    covers(sections, &format!("{what}, sections"));
                }
            }
        }
    }

    /// Three poses that keep the plane z = 0: upright, turned in it and
    /// mirrored across x = 0.
    fn in_plane_poses() -> [brepkit_math::mat::Mat4; 3] {
        use brepkit_math::mat::Mat4;
        [
            Mat4::identity(),
            Mat4::translation(3.0, -2.0, 0.0) * Mat4::rotation_z(0.6),
            Mat4::translation(1.0, 0.5, 0.0) * Mat4::scale(-1.0, 1.0, 1.0),
        ]
    }

    /// A face of normal -z bounded by the whole ellipse of semi-axes `axes`
    /// about `centre` along x and y, placed by `pose`, from its point at
    /// `seam`. Its parameter runs counterclockwise about the normal of its
    /// own axes, which a mirror turns over.
    fn ellipse_face_down(
        topo: &mut Topology,
        pose: &brepkit_math::mat::Mat4,
        centre: (f64, f64),
        axes: (f64, f64),
        seam: f64,
    ) -> (FaceId, brepkit_math::curves::Ellipse3D) {
        let along = |v: Vec3| {
            pose.mul_point(Point3::new(v.x(), v.y(), v.z()))
                - pose.mul_point(Point3::new(0.0, 0.0, 0.0))
        };
        let (u, v) = (
            along(Vec3::new(1.0, 0.0, 0.0)),
            along(Vec3::new(0.0, 1.0, 0.0)),
        );
        let ellipse = brepkit_math::curves::Ellipse3D::with_axes(
            pose.mul_point(Point3::new(centre.0, centre.1, 0.0)),
            u.cross(v),
            axes.0,
            axes.1,
            u,
            v,
        )
        .unwrap();
        let vertex = topo.add_vertex(Vertex::new(ellipse.evaluate(seam), 1e-7));
        let edge = topo.add_edge(Edge::new(
            vertex,
            vertex,
            EdgeCurve::Ellipse(ellipse.clone()),
        ));
        let forward = ellipse.normal().z() < 0.0;
        (
            face_down(topo, vec![OrientedEdge::new(edge, forward)], vec![]),
            ellipse,
        )
    }

    /// A face of normal -z bounded by the polygon through `corners`, given
    /// counterclockwise about +z, placed by `pose`.
    fn polygon_face_down(
        topo: &mut Topology,
        pose: &brepkit_math::mat::Mat4,
        corners: &[(f64, f64)],
    ) -> FaceId {
        let vertices: Vec<_> = corners
            .iter()
            .map(|&(x, y)| {
                topo.add_vertex(Vertex::new(pose.mul_point(Point3::new(x, y, 0.0)), 1e-7))
            })
            .collect();
        let edges: Vec<_> = (0..vertices.len())
            .map(|k| {
                topo.add_edge(Edge::new(
                    vertices[k],
                    vertices[(k + 1) % vertices.len()],
                    EdgeCurve::Line,
                ))
            })
            .collect();
        let turned =
            pose.mul_point(Point3::new(1.0, 0.0, 0.0)) - pose.mul_point(Point3::new(0.0, 0.0, 0.0));
        let up = turned.cross(
            pose.mul_point(Point3::new(0.0, 1.0, 0.0)) - pose.mul_point(Point3::new(0.0, 0.0, 0.0)),
        );
        let outline = if up.z() > 0.0 {
            edges
                .iter()
                .rev()
                .map(|&e| OrientedEdge::new(e, false))
                .collect()
        } else {
            edges.iter().map(|&e| OrientedEdge::new(e, true)).collect()
        };
        face_down(topo, outline, vec![])
    }

    /// The coplanar phase's sections between `faces`, as each section's
    /// curve and its two ends.
    fn coplanar_sections(
        topo: &mut Topology,
        faces: [FaceId; 2],
        tol: Tolerance,
    ) -> Vec<(EdgeCurve, Point3, Point3)> {
        let frame = PlaneFrame2D::canonical(Vec3::new(0.0, 0.0, -1.0), 0.0);
        let mut arena = GfaArena::new();
        let mut regions = Vec::new();
        for face in faces {
            let mut region = face_region_2d(topo, face, &frame, tol.linear).unwrap();
            attach_paves(&mut region, &frame, topo, &arena, tol.linear);
            regions.push(region);
        }
        process_coplanar_pair(
            topo,
            &mut arena,
            &mut Vec::new(),
            (faces[0], &regions[0]),
            (faces[1], &regions[1]),
            &frame,
            tol,
        )
        .unwrap();
        arena
            .curves
            .iter()
            .map(|curve| {
                let pb = arena.pave_blocks.get(curve.pave_blocks[0]).unwrap();
                let edge = topo.edge(pb.original_edge).unwrap();
                (
                    edge.curve().clone(),
                    topo.vertex(edge.start()).unwrap().point(),
                    topo.vertex(edge.end()).unwrap().point(),
                )
            })
            .collect()
    }

    /// Whether an ellipse section runs over the parameter `t` of its curve,
    /// short of its ends.
    fn covers(sections: &[(EdgeCurve, Point3, Point3)], t: f64) -> bool {
        use std::f64::consts::TAU;
        sections.iter().any(|(curve, s, e)| {
            let EdgeCurve::Ellipse(_) = curve else {
                return false;
            };
            let (t0, t1) = curve.domain_with_endpoints(*s, *e);
            let at = (t - t0).rem_euclid(TAU);
            at > 0.0 && at < t1 - t0
        })
    }

    /// An existing section on the face 5 tolerances off an ellipse piece,
    /// its ends 5 tolerances off the piece's, is another curve: the finder
    /// proves the two apart, so the piece is not taken for it.
    #[test]
    fn a_section_five_tolerances_off_an_ellipse_piece_is_not_the_piece() {
        use brepkit_math::curves::Ellipse3D;
        let tol = Tolerance::default();
        let mut topo = Topology::new();
        let mut arena = GfaArena::new();
        let target_rim = rim(&mut topo, 9.0);
        let target = face_down(&mut topo, vec![target_rim], vec![]);
        let up = Vec3::new(0.0, 0.0, 1.0);
        let (x, y) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let ellipse = Ellipse3D::with_axes(Point3::new(0.0, 0.0, 0.0), up, 3.0, 2.0, x, y).unwrap();
        let off = 5.0 * tol.linear;
        let wider =
            Ellipse3D::with_axes(Point3::new(0.0, 0.0, 0.0), up, 3.0 + off, 2.0 + off, x, y)
                .unwrap();
        let (from, to, middle) = (
            ellipse.evaluate(-1.0),
            ellipse.evaluate(1.0),
            ellipse.evaluate(0.0),
        );
        let near = (wider.evaluate(-1.0), wider.evaluate(1.0));
        assert!((near.0 - from).length() < 10.0 * tol.linear);
        let wider = EdgeCurve::Ellipse(wider);
        let span = wider.domain_with_endpoints(near.0, near.1);
        record_section(&mut topo, &mut arena, target, wider, near, span);
        let piece = EdgeCurve::Ellipse(ellipse);
        assert!(
            !has_existing_section_along(
                &arena,
                &topo,
                target,
                (&piece, from, to),
                (middle, None),
                tol
            )
            .unwrap()
        );
    }

    /// The whole ellipse of semi-axes 3 and 2 about the origin, against a
    /// square of side 10 with a slot 5 tolerances wide cut down to y = 1
    /// along x = 0. The ellipse crosses the slot's two walls 5 tolerances
    /// apart: the stretch between them lies outside the square, and no
    /// section on the square runs over it, in three poses.
    #[test]
    fn an_ellipse_across_a_slot_five_tolerances_wide_gives_no_section_over_it() {
        use std::f64::consts::FRAC_PI_2;
        let tol = Tolerance::default();
        let w = 2.5 * tol.linear;
        for pose in in_plane_poses() {
            let mut topo = Topology::new();
            let (face, ellipse) = ellipse_face_down(&mut topo, &pose, (0.0, 0.0), (3.0, 2.0), 0.0);
            let square = polygon_face_down(
                &mut topo,
                &pose,
                &[
                    (-5.0, -5.0),
                    (5.0, -5.0),
                    (5.0, 5.0),
                    (w, 5.0),
                    (w, 1.0),
                    (-w, 1.0),
                    (-w, 5.0),
                    (-5.0, 5.0),
                ],
            );
            let sections = coplanar_sections(&mut topo, [face, square], tol);
            let top = ellipse.project(pose.mul_point(Point3::new(0.0, 2.0, 0.0)));
            assert!(
                (ellipse.evaluate(top) - pose.mul_point(Point3::new(0.0, 2.0, 0.0))).length()
                    < 1e-12
            );
            assert!(!covers(&sections, top), "{pose:?}: a section over the slot");
            assert!(covers(&sections, top + FRAC_PI_2), "{pose:?}");
        }
    }

    /// Two circles of radius 1000 touching at (1000, 0, 0), the second's
    /// plane turned 5e-10 about its own diameter along y: at the touch it
    /// stands 5 tolerances above the first's plane, though its ends lie in
    /// it. They lie in no one plane within the tolerance. Two circles of
    /// radius 1e-3 whose normals part by 2e-9 lie in one within 2e-12.
    #[test]
    fn two_circles_read_in_one_plane_by_their_points_not_their_normals() {
        use brepkit_math::curves::Circle3D;
        let tol = 1e-7;
        let up = Vec3::new(0.0, 0.0, 1.0);
        let (x, y) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let a = Circle3D::with_axes(Point3::new(0.0, 0.0, 0.0), up, 1000.0, x, y).unwrap();
        let tilt = 5e-10_f64;
        let tilted = Vec3::new(tilt.sin(), 0.0, tilt.cos());
        let b = Circle3D::with_axes(
            Point3::new(2000.0, 0.0, 0.0),
            tilted,
            1000.0,
            Vec3::new(-tilt.cos(), 0.0, tilt.sin()),
            Vec3::new(0.0, -1.0, 0.0),
        )
        .unwrap();
        let (b0, b1) = (b.evaluate(-1.5), b.evaluate(1.5));
        assert!(b0.z().abs() < 0.5 * tol && b1.z().abs() < 0.5 * tol);
        assert!((b.evaluate(0.0).z() - 5e-7).abs() < 1e-12);
        let a_arc = (a.evaluate(-0.5), a.evaluate(0.5));
        assert!((a.evaluate(0.0) - Point3::new(1000.0, 0.0, 0.0)).length() < 1e-12);
        let met = crate::builder::face_splitter::section_meetings(
            (&EdgeCurve::Circle(a), a_arc.0, a_arc.1),
            (&EdgeCurve::Circle(b), b0, b1),
            tol,
        );
        assert!(met.is_none(), "{met:?}");
        let small = Circle3D::with_axes(Point3::new(0.0, 0.0, 0.0), up, 1e-3, x, y).unwrap();
        let tilt = 2e-9_f64;
        let other = Circle3D::with_axes(
            Point3::new(1.5e-3, 0.0, 0.0),
            Vec3::new(tilt.sin(), 0.0, tilt.cos()),
            1e-3,
            Vec3::new(tilt.cos(), 0.0, -tilt.sin()),
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap();
        let met = crate::builder::face_splitter::section_meetings(
            (
                &EdgeCurve::Circle(small.clone()),
                small.evaluate(-1.5),
                small.evaluate(1.5),
            ),
            (
                &EdgeCurve::Circle(other.clone()),
                other.evaluate(1.5),
                other.evaluate(1.5 + 3.0),
            ),
            tol,
        );
        assert!(met.as_ref().is_some_and(|m| m.len() == 2), "{met:?}");
    }

    /// An ellipse of semi-axes 1.5 and 1 inside a disc of radius 3, its far
    /// end on x 0.5 tolerances short of the rim, or 2 tolerances past it,
    /// with its seam on that end or across from it, in three poses. Short
    /// of the rim, the sections on the disc run round the whole ellipse.
    /// Past it, none runs over the far end, which lies outside the disc,
    /// and no section strays more than a tolerance past the rim.
    #[test]
    fn an_ellipse_grazing_a_disc_rim_is_kept_inside_and_dropped_outside() {
        use std::f64::consts::{PI, TAU};
        let tol = Tolerance::default();
        for pose in in_plane_poses() {
            let origin = pose.mul_point(Point3::new(0.0, 0.0, 0.0));
            for (gap, inside) in [(0.5 * tol.linear, true), (-2.0 * tol.linear, false)] {
                for seam in [0.0, PI] {
                    let what = format!("gap {gap:e}, seam {seam}, {pose:?}");
                    let mut topo = Topology::new();
                    let circle = Circle3D::new(origin, Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
                    let v = topo.add_vertex(Vertex::new(circle.evaluate(2.4), 1e-7));
                    let edge = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle)));
                    let disc = face_down(&mut topo, vec![OrientedEdge::new(edge, false)], vec![]);
                    let (face, _) =
                        ellipse_face_down(&mut topo, &pose, (1.5 - gap, 0.0), (1.5, 1.0), seam);
                    let sections: Vec<_> = coplanar_sections(&mut topo, [face, disc], tol)
                        .into_iter()
                        .filter(|(c, _, _)| matches!(c, EdgeCurve::Ellipse(_)))
                        .collect();
                    let mut covered = 0.0;
                    for (curve, s, e) in &sections {
                        let (t0, t1) = curve.domain_with_endpoints(*s, *e);
                        covered += t1 - t0;
                        for k in 0..=64 {
                            let p = curve.evaluate_with_endpoints(
                                (t1 - t0).madd(f64::from(k) / 64.0, t0),
                                *s,
                                *e,
                            );
                            assert!(
                                (p - origin).length() <= 3.0 + tol.linear,
                                "{what}: a section past the rim at {p:?}"
                            );
                        }
                    }
                    if inside {
                        assert!((covered - TAU).abs() < 1e-9, "{what}: covered {covered}");
                    } else {
                        assert!(!covers(&sections, 0.0), "{what}: a section past the rim");
                        assert!(covered > TAU - 0.01, "{what}: covered {covered}");
                    }
                }
            }
        }
    }

    /// The arc of the ellipse of semi-axes 3 and 2 about the origin from its
    /// parameter -1 to 1, and the line x = 2.9 from y = -1 to 1 lifted `h`
    /// off its plane: in the plane's view the line crosses the arc twice.
    /// A quarter of the tolerance is all the finder reads off one plane:
    /// lifted half the tolerance, the pair is refused, not read as apart;
    /// lifted an eighth, the two meetings are found. In three poses.
    #[test]
    fn an_ellipse_arc_and_a_line_off_its_plane_are_read_within_a_quarter_tolerance() {
        use brepkit_math::curves::Ellipse3D;
        let tol = 1e-7;
        for pose in test_poses() {
            let at = |x: f64, y: f64, z: f64| pose.mul_point(Point3::new(x, y, z));
            let along = |v: Vec3| at(v.x(), v.y(), v.z()) - at(0.0, 0.0, 0.0);
            let (u, v) = (
                along(Vec3::new(1.0, 0.0, 0.0)),
                along(Vec3::new(0.0, 1.0, 0.0)),
            );
            let ellipse =
                Ellipse3D::with_axes(at(0.0, 0.0, 0.0), u.cross(v), 3.0, 2.0, u, v).unwrap();
            // The arc runs counterclockwise about its normal, which a mirror
            // turns over: read it from whichever end its parameter starts.
            let (from, to) = (ellipse.evaluate(-1.0), ellipse.evaluate(1.0));
            let curve = EdgeCurve::Ellipse(ellipse.clone());
            let (from, to) = if (curve.domain_with_endpoints(from, to).1
                - curve.domain_with_endpoints(from, to).0)
                < std::f64::consts::PI
            {
                (from, to)
            } else {
                (to, from)
            };
            for (h, read) in [(0.5 * tol, false), (0.125 * tol, true)] {
                let met = crate::builder::face_splitter::section_meetings(
                    (&curve, from, to),
                    (&EdgeCurve::Line, at(2.9, -1.0, h), at(2.9, 1.0, h)),
                    tol,
                );
                if read {
                    assert!(
                        met.as_ref().is_some_and(|m| m.len() == 2),
                        "{h:e}, {pose:?}: {met:?}"
                    );
                } else {
                    assert!(met.is_none(), "{h:e}, {pose:?}: {met:?}");
                }
            }
        }
    }

    /// Two arcs of one ellipse that overlap meet along the stretch between
    /// their inner ends, which those ends stand for: no other point is
    /// given, and the pair is not refused.
    #[test]
    fn two_overlapping_arcs_of_one_ellipse_meet_only_at_their_ends() {
        use brepkit_math::curves::Ellipse3D;
        let tol = 1e-7;
        for pose in test_poses() {
            let at = |x: f64, y: f64, z: f64| pose.mul_point(Point3::new(x, y, z));
            let along = |v: Vec3| at(v.x(), v.y(), v.z()) - at(0.0, 0.0, 0.0);
            let (u, v) = (
                along(Vec3::new(1.0, 0.0, 0.0)),
                along(Vec3::new(0.0, 1.0, 0.0)),
            );
            let ellipse =
                Ellipse3D::with_axes(at(0.0, 0.0, 0.0), u.cross(v), 3.0, 2.0, u, v).unwrap();
            let curve = EdgeCurve::Ellipse(ellipse.clone());
            let met = crate::builder::face_splitter::section_meetings(
                (&curve, ellipse.evaluate(0.0), ellipse.evaluate(2.0)),
                (&curve, ellipse.evaluate(1.0), ellipse.evaluate(3.0)),
                tol,
            );
            assert!(met.as_ref().is_some_and(Vec::is_empty), "{pose:?}: {met:?}");
        }
    }

    /// A square of side 10 about the origin with a hole bounded by the whole
    /// ellipse of semi-axes 3 and 2 about the origin, from its point at
    /// `seam`, placed by `pose`, and the ellipse.
    fn square_with_an_elliptic_hole(
        topo: &mut Topology,
        pose: &brepkit_math::mat::Mat4,
        seam: f64,
    ) -> (FaceId, brepkit_math::curves::Ellipse3D) {
        let square = polygon_face_down(
            topo,
            pose,
            &[(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)],
        );
        let (oval, ellipse) = ellipse_face_down(topo, pose, (0.0, 0.0), (3.0, 2.0), seam);
        let outer = topo.face(square).unwrap().outer_wire();
        // The hole runs the other way round from the ellipse face's outline.
        let rim = topo
            .wire(topo.face(oval).unwrap().outer_wire())
            .unwrap()
            .edges()[0];
        let hole = vec![OrientedEdge::new(rim.edge(), !rim.is_forward())];
        let outline = topo.wire(outer).unwrap().edges().to_vec();
        (face_down(topo, outline, vec![hole]), ellipse)
    }

    /// The square with the elliptic hole, against a rectangle from x = 1 to
    /// 6 and y = -1 to 1, or a disc of radius 1 about (3, 0), each across the
    /// hole's rim, seamed at 0 and at pi, in three poses. The rectangle's
    /// and the disc's edges cut the square only outside the hole: no section
    /// lies inside the hole farther than a tolerance from its rim, though
    /// the rim's sixteen chords run inside it.
    #[test]
    fn sections_across_an_elliptic_hole_stop_at_its_true_rim() {
        use std::f64::consts::PI;
        let tol = Tolerance::default();
        for pose in in_plane_poses() {
            for seam in [0.0, PI] {
                for disc in [false, true] {
                    let what = format!("disc {disc}, seam {seam}, {pose:?}");
                    let mut topo = Topology::new();
                    let (holed, ellipse) = square_with_an_elliptic_hole(&mut topo, &pose, seam);
                    let other = if disc {
                        let circle = Circle3D::new(
                            pose.mul_point(Point3::new(3.0, 0.0, 0.0)),
                            Vec3::new(0.0, 0.0, 1.0),
                            1.0,
                        )
                        .unwrap();
                        let v = topo.add_vertex(Vertex::new(circle.evaluate(2.4), 1e-7));
                        let edge = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle)));
                        face_down(&mut topo, vec![OrientedEdge::new(edge, false)], vec![])
                    } else {
                        polygon_face_down(
                            &mut topo,
                            &pose,
                            &[(1.0, -1.0), (6.0, -1.0), (6.0, 1.0), (1.0, 1.0)],
                        )
                    };
                    let sections = coplanar_sections(&mut topo, [other, holed], tol);
                    let (c, u, v) = (ellipse.center(), ellipse.u_axis(), ellipse.v_axis());
                    let in_hole = |p: Point3| {
                        let (x, y) = ((p - c).dot(u) / 3.0, (p - c).dot(v) / 2.0);
                        x.hypot(y) < 1.0
                            && (ellipse.evaluate(ellipse.project(p)) - p).length() > tol.linear
                    };
                    let mut lines = 0;
                    for (curve, s, e) in &sections {
                        if matches!(curve, EdgeCurve::Ellipse(_)) {
                            continue;
                        }
                        lines += 1;
                        let (t0, t1) = curve.domain_with_endpoints(*s, *e);
                        for k in 0..=64 {
                            let p = curve.evaluate_with_endpoints(
                                (t1 - t0).madd(f64::from(k) / 64.0, t0),
                                *s,
                                *e,
                            );
                            assert!(!in_hole(p), "{what}: a section inside the hole at {p:?}");
                        }
                    }
                    assert!(lines >= 2, "{what}: {sections:?}");
                }
            }
        }
    }

    /// A triangle inside the ellipse face of semi-axes 3 and 2, one of its
    /// sides the chord between the ellipse's points at 0 and pi / 8, where
    /// the face's sixteen samples start. The chord lies inside the ellipse,
    /// not on it: the side is a section of the face, not a shared boundary,
    /// in three poses.
    #[test]
    fn a_side_along_a_chord_of_an_ellipse_rim_is_a_section_not_the_rim() {
        use std::f64::consts::PI;
        let tol = Tolerance::default();
        for pose in in_plane_poses() {
            let mut topo = Topology::new();
            let (oval, ellipse) = ellipse_face_down(&mut topo, &pose, (0.0, 0.0), (3.0, 2.0), 0.0);
            let corner = |t: f64| {
                let p = ellipse.evaluate(t) - ellipse.center();
                (p.dot(ellipse.u_axis()), p.dot(ellipse.v_axis()))
            };
            let (a, b) = (corner(0.0), corner(PI / 8.0));
            // The corners in the frame before `pose`, whose x and y the
            // ellipse's axes are, taken counterclockwise.
            let corners = if a.0 * b.1 - a.1 * b.0 > 0.0 {
                [(0.0, 0.0), a, b]
            } else {
                [(0.0, 0.0), b, a]
            };
            let triangle = polygon_face_down(&mut topo, &pose, &corners);
            let sections = coplanar_sections(&mut topo, [triangle, oval], tol);
            let (p, q) = (ellipse.evaluate(0.0), ellipse.evaluate(PI / 8.0));
            let along_chord = sections.iter().any(|(curve, s, e)| {
                matches!(curve, EdgeCurve::Line)
                    && (((*s - p).length() < 1e-9 && (*e - q).length() < 1e-9)
                        || ((*s - q).length() < 1e-9 && (*e - p).length() < 1e-9))
            });
            assert!(along_chord, "{pose:?}: {sections:?}");
        }
    }

    /// The box the coplanar phase gives the face bounded by the ellipse of
    /// semi-axes 3 and 2 seamed at 0.3, whose samples miss its ends of
    /// either axis, holds the whole ellipse, in three poses.
    #[test]
    fn an_ellipse_faces_box_holds_its_whole_rim() {
        for pose in in_plane_poses() {
            let mut topo = Topology::new();
            let (oval, ellipse) = ellipse_face_down(&mut topo, &pose, (1.0, 2.0), (3.0, 2.0), 0.3);
            let bbox = compute_face_bbox(&topo, oval).unwrap();
            for k in 0..=720 {
                let p = ellipse.evaluate(f64::from(k) * std::f64::consts::TAU / 720.0);
                assert!(bbox.contains_point(p), "{pose:?}: {p:?} outside {bbox:?}");
            }
        }
    }

    /// The box of each section an ellipse face gives a disc it lies in holds
    /// the section's whole arc, not only its samples, in three poses.
    #[test]
    fn an_ellipse_sections_box_holds_its_whole_arc() {
        use std::f64::consts::TAU;
        let tol = Tolerance::default();
        let frame = PlaneFrame2D::canonical(Vec3::new(0.0, 0.0, -1.0), 0.0);
        for pose in in_plane_poses() {
            let mut topo = Topology::new();
            let disc_rim = Circle3D::new(
                pose.mul_point(Point3::new(0.0, 0.0, 0.0)),
                Vec3::new(0.0, 0.0, 1.0),
                9.0,
            )
            .unwrap();
            let v = topo.add_vertex(Vertex::new(disc_rim.evaluate(2.4), 1e-7));
            let edge = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(disc_rim)));
            let disc = face_down(&mut topo, vec![OrientedEdge::new(edge, false)], vec![]);
            let (oval, _) = ellipse_face_down(&mut topo, &pose, (1.0, 2.0), (3.0, 2.0), 0.3);
            let mut arena = GfaArena::new();
            let mut regions = Vec::new();
            for face in [oval, disc] {
                let mut region = face_region_2d(&topo, face, &frame, tol.linear).unwrap();
                attach_paves(&mut region, &frame, &topo, &arena, 1e-7);
                regions.push(region);
            }
            process_coplanar_pair(
                &mut topo,
                &mut arena,
                &mut Vec::new(),
                (oval, &regions[0]),
                (disc, &regions[1]),
                &frame,
                tol,
            )
            .unwrap();
            let mut seen = 0;
            for curve in &arena.curves {
                let EdgeCurve::Ellipse(ellipse) = &curve.curve else {
                    continue;
                };
                seen += 1;
                let (t0, t1) = curve.t_range;
                for k in 0..=512 {
                    let t = (t1 - t0).madd(f64::from(k) / 512.0, t0);
                    let p = ellipse.evaluate(t.rem_euclid(TAU));
                    assert!(
                        curve.bbox.contains_point(p),
                        "{pose:?}: {p:?} outside {:?}",
                        curve.bbox
                    );
                }
            }
            assert!(seen >= 2, "{pose:?}: {seen}");
        }
    }

    /// A face bounded by the half of the ellipse of semi-axes 3 and 2 from
    /// its parameter 0 to pi, closed by a B-spline along the diameter whose
    /// middle weight is zero, has no exact region: the face is refused, not
    /// read by the ellipse's chords.
    #[test]
    fn a_face_with_an_ellipse_and_no_exact_region_is_refused() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::nurbs::curve::NurbsCurve;
        use std::f64::consts::PI;
        let mut topo = Topology::new();
        let ellipse = Ellipse3D::with_axes(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            3.0,
            2.0,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap();
        let (p, q) = (ellipse.evaluate(0.0), ellipse.evaluate(PI));
        let (a, b) = (
            topo.add_vertex(Vertex::new(p, 1e-7)),
            topo.add_vertex(Vertex::new(q, 1e-7)),
        );
        let arc = topo.add_edge(Edge::new(a, b, EdgeCurve::Ellipse(ellipse)));
        let spline = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![q, Point3::new(0.0, 0.0, 0.0), p],
            vec![1.0, 0.0, 1.0],
        )
        .unwrap();
        let diameter = topo.add_edge(Edge::new(b, a, EdgeCurve::NurbsCurve(spline)));
        let face = face_down(
            &mut topo,
            vec![
                OrientedEdge::new(diameter, false),
                OrientedEdge::new(arc, false),
            ],
            vec![],
        );
        let frame = PlaneFrame2D::canonical(Vec3::new(0.0, 0.0, -1.0), 0.0);
        assert!(face_region_2d(&topo, face, &frame, 1e-7).is_err());
    }

    /// Whether some section of `kind` runs over `p`: its curve passes
    /// through `p` within 1e-9, at a parameter inside the section's range.
    fn runs_over(sections: &[(EdgeCurve, Point3, Point3)], p: Point3) -> bool {
        use std::f64::consts::TAU;
        sections.iter().any(|(curve, s, e)| {
            let t = match curve {
                EdgeCurve::Circle(c) => c.project(p),
                EdgeCurve::Ellipse(el) => el.project(p),
                EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => return false,
            };
            let (t0, t1) = curve.domain_with_endpoints(*s, *e);
            let at = t0 + (t - t0).rem_euclid(TAU);
            at <= t1 && (curve.evaluate_with_endpoints(at, *s, *e) - p).length() < 1e-9
        })
    }

    /// A disc of radius 1.5 about (2.5, 0) whose rim is a whole turn stored
    /// as a rational quadratic, against the face of the ellipse of
    /// semi-axes 3 and 2 about the origin, in three poses. The rim crosses
    /// the ellipse twice. Each way round, the sections follow each curve
    /// over its run inside the other face and no farther: the rim's run
    /// inside the ellipse, through (1, 0), is kept, and the ellipse's run
    /// inside the disc, through (3, 0), is kept.
    #[test]
    fn a_rational_quadratic_rim_across_an_ellipse_is_cut_where_they_cross() {
        use std::f64::consts::TAU;
        let tol = Tolerance::default();
        for pose in in_plane_poses() {
            let mut topo = Topology::new();
            let (oval, ellipse) = ellipse_face_down(&mut topo, &pose, (0.0, 0.0), (3.0, 2.0), 0.0);
            let centre = pose.mul_point(Point3::new(2.5, 0.0, 0.0));
            let circle = Circle3D::with_axes(
                centre,
                Vec3::new(0.0, 0.0, 1.0),
                1.5,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            )
            .unwrap();
            let seam = topo.add_vertex(Vertex::new(circle.evaluate(0.0), 1e-7));
            let rim = topo.add_edge(Edge::new(
                seam,
                seam,
                EdgeCurve::NurbsCurve(rational_arc(&circle, 4)),
            ));
            let disc = face_down(&mut topo, vec![OrientedEdge::new(rim, false)], vec![]);
            let sections = coplanar_sections(&mut topo, [disc, oval], tol);
            let (c, u, v) = (ellipse.center(), ellipse.u_axis(), ellipse.v_axis());
            let in_oval = |p: Point3| ((p - c).dot(u) / 3.0).hypot((p - c).dot(v) / 2.0);
            let in_disc = |p: Point3| (p - centre).length() / 1.5;
            let n = 20_000;
            for k in 0..n {
                let t = TAU * f64::from(k) / f64::from(n);
                for (p, inside, what) in [
                    (circle.evaluate(t), in_oval(circle.evaluate(t)), "rim"),
                    (ellipse.evaluate(t), in_disc(ellipse.evaluate(t)), "ellipse"),
                ] {
                    if (inside - 1.0).abs() < 1e-6 {
                        continue;
                    }
                    assert_eq!(
                        runs_over(&sections, p),
                        inside < 1.0,
                        "{pose:?}: the {what} at {p:?}, {inside} of the way out"
                    );
                }
            }
            assert!(runs_over(
                &sections,
                pose.mul_point(Point3::new(1.0, 0.0, 0.0))
            ));
            assert!(runs_over(
                &sections,
                pose.mul_point(Point3::new(3.0, 0.0, 0.0))
            ));
        }
    }

    /// A quarter of the circle of radius 1e5 about the origin as a rational
    /// quadratic, its corner weight cos 45 degrees, reads as its arc. With
    /// the weight 9e-10 heavier, within the shape test's slack, the curve
    /// strays from any circle through its ends and middle by far more than
    /// the tolerance: it is not read as one.
    #[test]
    fn a_rational_quadratic_is_read_as_an_arc_only_within_the_tolerance() {
        use std::f64::consts::FRAC_1_SQRT_2;
        let frame = PlaneFrame2D::canonical(Vec3::new(0.0, 0.0, -1.0), 0.0);
        let r = 1e5;
        let p = |x: f64, y: f64| Point3::new(x, y, 0.0);
        for (corner, arc) in [(FRAC_1_SQRT_2, true), (FRAC_1_SQRT_2 + 9e-10, false)] {
            let curve = brepkit_math::nurbs::curve::NurbsCurve::new(
                2,
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                vec![p(r, 0.0), p(r, r), p(0.0, r)],
                vec![1.0, corner, 1.0],
            )
            .unwrap();
            let mut topo = Topology::new();
            let [east, north, origin] =
                [p(r, 0.0), p(0.0, r), p(0.0, 0.0)].map(|q| topo.add_vertex(Vertex::new(q, 1e-7)));
            let rim = topo.add_edge(Edge::new(east, north, EdgeCurve::NurbsCurve(curve)));
            let down = topo.add_edge(Edge::new(north, origin, EdgeCurve::Line));
            let back = topo.add_edge(Edge::new(origin, east, EdgeCurve::Line));
            let face = face_down(
                &mut topo,
                vec![
                    OrientedEdge::new(back, false),
                    OrientedEdge::new(down, false),
                    OrientedEdge::new(rim, false),
                ],
                vec![],
            );
            let region = face_region_2d(&topo, face, &frame, 1e-7).unwrap();
            let edge = region.edges.iter().find(|e| e.eid == rim).unwrap();
            assert_eq!(matches!(edge.shape, Shape2::Arc(_)), arc, "corner {corner}");
            if arc {
                assert!(
                    matches!(edge.own.0, EdgeCurve::Circle(_)),
                    "corner {corner}"
                );
            }
        }
    }

    /// Two faces below one wavy cubic from (0, 0) to (10, 0), placed by
    /// `pose`, the first down to y = -5 and the second to y = -3. The
    /// second's curve has its inner poles `apart` up and down off the
    /// first's, so the two cross at their middle. Each edge states the
    /// tolerance `held`, and has a pave at its own parameter of `paves`.
    /// Returns how many sections the pair gets along the wave.
    fn sections_along_a_shared_wave(
        pose: &brepkit_math::mat::Mat4,
        apart: f64,
        held: Option<f64>,
        paves: [Option<f64>; 2],
    ) -> usize {
        use crate::ds::{Pave, PaveBlock};
        let tol = Tolerance::default();
        let frame = PlaneFrame2D::canonical(Vec3::new(0.0, 0.0, -1.0), 0.0);
        let mut topo = Topology::new();
        let mut arena = GfaArena::new();
        let at = |x: f64, y: f64| pose.mul_point(Point3::new(x, y, 0.0));
        let way = (at(1.0, 0.0) - at(0.0, 0.0))
            .cross(at(0.0, 1.0) - at(0.0, 0.0))
            .z();
        let mut faces = Vec::new();
        for (depth, off, pave) in [(-5.0, 0.0, paves[0]), (-3.0, apart, paves[1])] {
            let curve = brepkit_math::nurbs::curve::NurbsCurve::new(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                vec![
                    at(0.0, 0.0),
                    at(3.0, 2.0 + off),
                    at(7.0, -1.0 - off),
                    at(10.0, 0.0),
                ],
                vec![1.0; 4],
            )
            .unwrap();
            let curve = EdgeCurve::NurbsCurve(curve);
            let corners = [at(0.0, 0.0), at(10.0, 0.0), at(10.0, depth), at(0.0, depth)]
                .map(|q| topo.add_vertex(Vertex::new(q, 1e-7)));
            let edges = [
                curve.clone(),
                EdgeCurve::Line,
                EdgeCurve::Line,
                EdgeCurve::Line,
            ]
            .into_iter()
            .enumerate()
            .map(|(k, c)| topo.add_edge(Edge::new(corners[k], corners[(k + 1) % 4], c)))
            .collect::<Vec<_>>();
            topo.edge_mut(edges[0]).unwrap().set_tolerance(held);
            if let Some(t) = pave {
                let on = curve.evaluate_with_endpoints(t, at(0.0, 0.0), at(10.0, 0.0));
                let vertex = topo.add_vertex(Vertex::new(on, 1e-7));
                let mut block = PaveBlock::new(
                    edges[0],
                    Pave::new(corners[0], 0.0),
                    Pave::new(corners[1], 1.0),
                );
                block.extra_paves.push(Pave::new(vertex, t));
                let block = arena.pave_blocks.alloc(block);
                arena.edge_pave_blocks.insert(edges[0], vec![block]);
            }
            // Clockwise from +z about the face, whose normal is -z.
            let outline: Vec<_> = if way > 0.0 {
                edges.iter().map(|&e| OrientedEdge::new(e, true)).collect()
            } else {
                edges
                    .iter()
                    .rev()
                    .map(|&e| OrientedEdge::new(e, false))
                    .collect()
            };
            faces.push(face_down(&mut topo, outline, vec![]));
        }
        let regions: Vec<_> = faces
            .iter()
            .map(|&face| {
                let mut region = face_region_2d(&topo, face, &frame, tol.linear).unwrap();
                attach_paves(&mut region, &frame, &topo, &arena, tol.linear);
                region
            })
            .collect();
        process_coplanar_pair(
            &mut topo,
            &mut arena,
            &mut Vec::new(),
            (faces[0], &regions[0]),
            (faces[1], &regions[1]),
            &frame,
            tol,
        )
        .unwrap();
        // The second face's side at y = -3 is a section too, farther off.
        let by_the_wave = |v| (topo.vertex(v).unwrap().point() - at(5.0, 0.0)).length() < 5.5;
        arena
            .curves
            .iter()
            .filter(|curve| {
                let pb = arena.pave_blocks.get(curve.pave_blocks[0]).unwrap();
                by_the_wave(pb.start.vertex) && by_the_wave(pb.end.vertex)
            })
            .count()
    }

    /// Two edges on one B-spline, each with a pave the other lacks: the
    /// chords through the paves cross where the edges do not, and neither
    /// edge is a section of the other's face.
    #[test]
    fn one_wave_with_paves_of_its_own_on_each_edge_gives_no_section() {
        for pose in in_plane_poses() {
            for paves in [
                [Some(0.31), Some(0.64)],
                [Some(0.31), None],
                [Some(0.503), Some(0.497)],
            ] {
                assert_eq!(
                    sections_along_a_shared_wave(&pose, 0.0, None, paves),
                    0,
                    "{pose:?}, paves {paves:?}"
                );
            }
        }
    }

    /// One wave the length of the first face's top, and the second face
    /// along it only to the point at `leaves`, where its outline turns up and
    /// the wave runs on into it. Each edge has a pave the other lacks. The
    /// one section along the wave runs from that point to the wave's end, on
    /// the wave.
    #[test]
    fn a_wave_leaving_its_partner_s_edge_is_a_section_from_there_on() {
        use crate::ds::{Pave, PaveBlock};
        use brepkit_math::nurbs::curve::NurbsCurve;
        let tol = Tolerance::default();
        let frame = PlaneFrame2D::canonical(Vec3::new(0.0, 0.0, -1.0), 0.0);
        let p = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let clamped = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let poles = [p(0.0, 0.0), p(3.0, 2.0), p(7.0, -1.0), p(10.0, 0.0)];
        let wave = NurbsCurve::new(3, clamped.clone(), poles.to_vec(), vec![1.0; 4]).unwrap();
        for leaves in [0.45, 0.55, 0.7, 0.8] {
            for (one, two) in [(0.31, 0.6), (0.2, 0.33), (0.1, 0.9)] {
                let what = format!("leaving at {leaves}, paves at {one} and {two}");
                // The wave up to `leaves`, by de Casteljau.
                let mix = |a: Point3, b: Point3| a + (b - a) * leaves;
                let [a, b, c] = [0, 1, 2].map(|k| mix(poles[k], poles[k + 1]));
                let (d, e) = (mix(a, b), mix(b, c));
                let at = mix(d, e);
                let part =
                    NurbsCurve::new(3, clamped.clone(), vec![poles[0], a, d, at], vec![1.0; 4])
                        .unwrap();
                let mut topo = Topology::new();
                let mut arena = GfaArena::new();
                let mut face = |curve: &NurbsCurve, rest: &[Point3], paves: &[f64]| {
                    let end = curve.evaluate(1.0);
                    let corners: Vec<_> = [curve.evaluate(0.0), end]
                        .iter()
                        .chain(rest)
                        .map(|&q| topo.add_vertex(Vertex::new(q, 1e-7)))
                        .collect();
                    let n = corners.len();
                    let edges: Vec<_> = (0..n)
                        .map(|k| {
                            let shape = if k == 0 {
                                EdgeCurve::NurbsCurve(curve.clone())
                            } else {
                                EdgeCurve::Line
                            };
                            topo.add_edge(Edge::new(corners[k], corners[(k + 1) % n], shape))
                        })
                        .collect();
                    let mut block = PaveBlock::new(
                        edges[0],
                        Pave::new(corners[0], 0.0),
                        Pave::new(corners[1], 1.0),
                    );
                    for &t in paves {
                        let vertex = topo.add_vertex(Vertex::new(curve.evaluate(t), 1e-7));
                        block.extra_paves.push(Pave::new(vertex, t));
                    }
                    let block = arena.pave_blocks.alloc(block);
                    arena.edge_pave_blocks.insert(edges[0], vec![block]);
                    let outline = edges.iter().map(|&e| OrientedEdge::new(e, true)).collect();
                    face_down(&mut topo, outline, vec![])
                };
                let faces = [
                    face(
                        &wave,
                        &[p(10.0, -5.0), p(0.0, -5.0)],
                        &[one * leaves, leaves],
                    ),
                    face(
                        &part,
                        &[p(at.x(), 5.0), p(12.0, 5.0), p(12.0, -3.0), p(0.0, -3.0)],
                        &[two],
                    ),
                ];
                let regions = faces.map(|f| {
                    let mut region = face_region_2d(&topo, f, &frame, tol.linear).unwrap();
                    attach_paves(&mut region, &frame, &topo, &arena, tol.linear);
                    region
                });
                process_coplanar_pair(
                    &mut topo,
                    &mut arena,
                    &mut Vec::new(),
                    (faces[0], &regions[0]),
                    (faces[1], &regions[1]),
                    &frame,
                    tol,
                )
                .unwrap();
                let end = |v| topo.vertex(v).unwrap().point();
                // The other sections are the sides at y = -3 and x = 10.
                let along: Vec<_> = arena
                    .curves
                    .iter()
                    .map(|curve| arena.pave_blocks.get(curve.pave_blocks[0]).unwrap())
                    .filter(|pb| {
                        let (s, e) = (end(pb.start.vertex), end(pb.end.vertex));
                        s.y().min(e.y()) > -2.5
                    })
                    .collect();
                assert_eq!(along.len(), 1, "{what}");
                let pb = along[0];
                let curve = topo.edge(pb.original_edge).unwrap().curve();
                assert!(matches!(curve, EdgeCurve::NurbsCurve(_)), "{what}");
                let (s, e) = (end(pb.start.vertex), end(pb.end.vertex));
                let near = |q: Point3, r: Point3| (q - r).length() < 1e-7;
                assert!(
                    (near(s, at) && near(e, poles[3])) || (near(e, at) && near(s, poles[3])),
                    "{what}: {s:?} to {e:?}"
                );
            }
        }
    }

    /// Two edges up to 1.7e-4 apart that cross on the way enclose slivers on
    /// both sides, which their faces must split round: they are two edges
    /// even where each says it is held to 1e-4.
    #[test]
    fn two_waves_that_cross_on_the_way_are_sections_whatever_their_tolerances() {
        for pose in in_plane_poses() {
            for held in [None, Some(1e-4)] {
                let count = sections_along_a_shared_wave(&pose, 6e-4, held, [None, None]);
                assert!(count > 0, "{pose:?}, held {held:?}");
            }
        }
    }
}
