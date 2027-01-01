//! Coordinate/type conversions between 3D, UV, and topology types.

use brepkit_math::madd::Madd;
use brepkit_math::vec::{Point2, Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::FaceSurface;
use brepkit_topology::vertex::Vertex;

use super::super::pcurve_compute::{
    compute_boundary_pcurve_on_surface, compute_pcurve_on_surface, project_point_on_surface,
    sample_edge_to_uv,
};
use super::super::plane_frame::PlaneFrame;
use super::super::split_types::OrientedPCurveEdge;

/// Collect 3D vertex positions from a wire's edges.
pub fn collect_wire_points(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
) -> Vec<Point3> {
    let wire = match topo.wire(wire_id) {
        Ok(w) => w,
        Err(_) => return Vec::new(),
    };
    let mut pts = Vec::new();
    for oe in wire.edges() {
        if let Ok(edge) = topo.edge(oe.edge())
            && let Ok(v) = topo.vertex(edge.start())
        {
            pts.push(v.point());
        }
    }
    pts
}

/// Extract the plane normal from a `FaceSurface`, defaulting to +Z.
pub(super) fn extract_plane_normal(surface: &FaceSurface) -> Vec3 {
    if let FaceSurface::Plane { normal, .. } = surface {
        *normal
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    }
}

/// Convert a wire's edges to `OrientedPCurveEdge`s on a surface.
pub(super) fn boundary_edges_to_pcurve(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
    surface: &FaceSurface,
    wire_pts: &[Point3],
    frame: Option<&PlaneFrame>,
) -> Vec<OrientedPCurveEdge> {
    boundary_edges_to_pcurve_with_images(
        topo,
        wire_id,
        surface,
        wire_pts,
        frame,
        &std::collections::HashMap::new(),
        &std::collections::BTreeSet::new(),
        &[],
        false,
    )
}

/// [`boundary_edges_to_pcurve`] with pave-split edge images applied: a wire
/// edge the pave machinery split (an EF/EE crossing pave on the operand
/// boundary) is expanded into its image pieces, so the face splitter sees
/// the boundary VERTEX at each crossing and can end a partition there.
/// Without the expansion the outer boundary keeps the unsplit original, the
/// face cannot partition at its own exit pave, and its sub-faces mismatch
/// the neighbouring faces' image-split edges along the whole span (the
/// kumiko z~9.9 missing-face root). Line edges only, mirroring
/// `rebuild_face_with_edge_images`.
#[allow(clippy::too_many_arguments)]
pub(super) fn boundary_edges_to_pcurve_with_images<S: std::hash::BuildHasher>(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
    surface: &FaceSurface,
    wire_pts: &[Point3],
    frame: Option<&PlaneFrame>,
    edge_images: &std::collections::HashMap<
        brepkit_topology::edge::EdgeId,
        Vec<brepkit_topology::edge::EdgeId>,
        S,
    >,
    kept_splits: &std::collections::BTreeSet<brepkit_topology::vertex::VertexId>,
    anchors: &[Point3],
    expand_lines: bool,
) -> Vec<OrientedPCurveEdge> {
    // Demand-driven: expand an edge only when one of its interior image
    // junctions sits near a section endpoint (an exit pave a chain must
    // anchor to). Every other face keeps its unexpanded boundary and stays
    // byte-identical to the historical behaviour.
    const ANCHOR_BAND: f64 = 3e-3;
    // A junction COINCIDENT with a section endpoint (within the weld band)
    // is already served by the calibrated boundary-splitting machinery —
    // expanding there perturbs partitions that were correct (the
    // divider-lip fuse de-analytics). Only a junction the sections point AT
    // but do not REACH (the operands' own disagreement scale) demands the
    // expansion.
    const WELD_BAND: f64 = 1e-5;
    let wire = match topo.wire(wire_id) {
        Ok(w) => w,
        Err(_) => return Vec::new(),
    };

    let junction_near_anchor = |imgs: &[brepkit_topology::edge::EdgeId]| -> bool {
        for w in imgs.windows(2) {
            let (Ok(e0), Ok(e1)) = (topo.edge(w[0]), topo.edge(w[1])) else {
                continue;
            };
            for vid in [e0.start(), e0.end()] {
                if (vid == e1.start() || vid == e1.end())
                    && let Ok(v) = topo.vertex(vid)
                {
                    let p = v.point();
                    if anchors.iter().any(|a| {
                        let d = (*a - p).length();
                        d <= ANCHOR_BAND && d > WELD_BAND
                    }) && !anchors.iter().any(|a| (*a - p).length() <= WELD_BAND)
                    {
                        return true;
                    }
                }
            }
        }
        false
    };

    // A NURBS boundary arc does NOT split inside the planar arrangement (its
    // arrangement representation is chord-based), so a section endpoint that
    // COINCIDES with one of its pave junctions still cannot anchor — the
    // opposite of the Line case, where coincident junctions are served by the
    // calibrated boundary-splitting machinery and expansion would perturb it.
    // Expand a NURBS edge only when a junction is weld-COINCIDENT with a
    // section endpoint (the coaxial wedge: EF paves the arcs at the exact
    // crossings and the clip lands the section endpoints on those same
    // points, agreeing to ~1e-9). Marched sections whose endpoints sit in
    // the wider anchor band but off the junction (~1e-3, the snapClip
    // deepened-notch cut) go through their calibrated un-expanded machinery;
    // expanding there broke that fixture's edge pairing.
    // Circle-likeness gate: the expansion serves analytic revolve arcs
    // serialized as NURBS. A marched free-form NURBS boundary on a plane or
    // cone (the snapClip deepened-notch walls) has its own calibrated
    // machinery that expansion breaks, and it is never a circle: sample five
    // points, fit the circle through three, and require the rest to sit on it
    // within 1e-6. On a cylinder or NURBS face, an earlier cut's open
    // free-form trace (a helical strut's groove edge on a band's wall, or on
    // the strut wall beside it) expands like a circle: the slot box that cuts
    // the band ends its sections on that trace's EF junctions. A closed rim
    // stays whole, as the closed-rim machinery expects. On a torus, a round's
    // mitre with the next round expands the same way: a plane cutting the
    // rounds ends its section on the mitre's EF junction.
    let nurbs_is_circular = |eid: brepkit_topology::edge::EdgeId| -> bool {
        let Ok(edge) = topo.edge(eid) else {
            return false;
        };
        let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
            return false;
        };
        let (sp, ep) = (sv.point(), ev.point());
        let pts: Vec<Point3> = [0.0, 0.25, 0.5, 0.75, 1.0]
            .iter()
            .map(|&f| super::super::pcurve_compute::evaluate_edge_at_t(edge.curve(), sp, ep, f))
            .collect();
        let (a, b, c) = (pts[0], pts[2], pts[4]);
        let (u, v) = (b - a, c - a);
        let w = u.cross(v);
        let w2 = w.length_squared();
        if w2 < 1e-18 {
            return false;
        }
        let center = a
            + (v.cross(w) * u.length_squared() + w.cross(u) * v.length_squared())
                * (1.0 / (2.0 * w2));
        let r = (a - center).length();
        if r < 1e-9 {
            return false;
        }
        pts.iter()
            .all(|p| ((*p - center).length() - r).abs() <= 1e-6 * r.max(1.0))
    };

    let junction_in_band_nurbs = |imgs: &[brepkit_topology::edge::EdgeId]| -> bool {
        for w in imgs.windows(2) {
            let (Ok(e0), Ok(e1)) = (topo.edge(w[0]), topo.edge(w[1])) else {
                continue;
            };
            for vid in [e0.start(), e0.end()] {
                if (vid == e1.start() || vid == e1.end())
                    && let Ok(v) = topo.vertex(vid)
                {
                    let p = v.point();
                    if anchors.iter().any(|a| (*a - p).length() <= WELD_BAND) {
                        return true;
                    }
                }
            }
        }
        false
    };

    let mut pieces: Vec<(brepkit_topology::edge::EdgeId, bool)> = Vec::new();
    for oe in wire.edges() {
        let curve_kind = topo.edge(oe.edge()).map(|e| e.curve().clone()).ok();
        let is_line = matches!(curve_kind, Some(brepkit_topology::edge::EdgeCurve::Line));
        let is_nurbs = matches!(
            curve_kind,
            Some(brepkit_topology::edge::EdgeCurve::NurbsCurve(_))
        );
        // A torus patch's meridian arcs are its sides: a section ending on
        // one ends at the pave that split it, which the face's own splitting
        // misses when the end's azimuth reads a hair off the meridian's.
        let torus_meridian = matches!(surface, FaceSurface::Torus(_))
            && matches!(
                curve_kind,
                Some(brepkit_topology::edge::EdgeCurve::Circle(_))
            );
        // An edge paved apart from a partner sharing both its ends stays in
        // pieces whatever the sections do (`GfaArena::co_endpoint_middles`).
        let split_to_keep = |imgs: &[brepkit_topology::edge::EdgeId]| {
            imgs.iter().any(|&img| {
                topo.edge(img).is_ok_and(|e| {
                    kept_splits.contains(&e.start()) || kept_splits.contains(&e.end())
                })
            })
        };
        match edge_images.get(&oe.edge()) {
            Some(imgs)
                if imgs.len() > 1
                    && (split_to_keep(imgs)
                        || (is_line && expand_lines && junction_near_anchor(imgs))
                        || (torus_meridian && junction_in_band_nurbs(imgs))
                        || (is_nurbs
                            && ((matches!(
                                surface,
                                FaceSurface::Cylinder(_)
                                    | FaceSurface::Nurbs(_)
                                    | FaceSurface::Torus(_)
                            ) && topo
                                .edge(oe.edge())
                                .is_ok_and(|e| e.start() != e.end()))
                                || nurbs_is_circular(oe.edge())
                                || matches!(surface, FaceSurface::Plane { .. }))
                            && junction_in_band_nurbs(imgs))) =>
            {
                let entry = topo.edge(oe.edge()).ok().and_then(|e| {
                    let at = if oe.is_forward() { e.start() } else { e.end() };
                    (e.start() != e.end())
                        .then(|| topo.vertex(at).ok().map(Vertex::point))
                        .flatten()
                });
                if let Some(chained) = entry.and_then(|at| chain_images(topo, at, imgs)) {
                    pieces.extend(chained);
                } else if oe.is_forward() {
                    pieces.extend(imgs.iter().map(|&i| (i, true)));
                } else {
                    pieces.extend(imgs.iter().rev().map(|&i| (i, false)));
                }
            }
            _ => pieces.push((oe.edge(), oe.is_forward())),
        }
    }

    let mut result = Vec::new();
    for (eid, forward) in pieces {
        let edge = match topo.edge(eid) {
            Ok(e) => e,
            Err(_) => continue,
        };
        let start_v = match topo.vertex(if forward { edge.start() } else { edge.end() }) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let end_v = match topo.vertex(if forward { edge.end() } else { edge.start() }) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let start_3d = start_v.point();
        let end_3d = end_v.point();

        // A plane's boundary arc traces its own span: the shorter way round
        // between its ends is its complement when it is the major arc (a
        // wall's notch where a bore crosses its rim above the bore's centre),
        // and the walker read the notch as leaving the way the bore's lower
        // arc does. Two arcs of a great circle join antipodal points, and the
        // shorter arc cannot tell them apart either: a ball's arc too. So is
        // a slanted section of a rod or cone running just over half round it.
        let pcurve = if matches!(
            surface,
            FaceSurface::Plane { .. }
                | FaceSurface::Sphere(_)
                | FaceSurface::Cylinder(_)
                | FaceSurface::Cone(_)
        ) {
            let (stored_start, stored_end) = if forward {
                (start_3d, end_3d)
            } else {
                (end_3d, start_3d)
            };
            compute_boundary_pcurve_on_surface(
                edge.curve(),
                stored_start,
                stored_end,
                forward,
                surface,
                wire_pts,
                frame,
            )
        } else {
            compute_pcurve_on_surface(edge.curve(), start_3d, end_3d, surface, wire_pts, frame)
        };

        // For closed edges (start_3d approx end_3d, e.g. full circle), projecting
        // start and end to UV gives the same point. Use pcurve sampling to
        // get distinct UV endpoints spanning the full curve.
        let is_closed = (start_3d - end_3d).length() < 1e-10;
        let (start_uv, end_uv) = if is_closed && !matches!(surface, FaceSurface::Plane { .. }) {
            let uv_samples = sample_edge_to_uv(edge.curve(), start_3d, end_3d, surface);
            let su = uv_samples
                .first()
                .copied()
                .unwrap_or_else(|| project_point_on_surface(start_3d, surface, wire_pts, frame));
            let eu = uv_samples
                .last()
                .copied()
                .unwrap_or_else(|| project_point_on_surface(end_3d, surface, wire_pts, frame));
            (su, eu)
        } else {
            (
                project_point_on_surface(start_3d, surface, wire_pts, frame),
                project_point_on_surface(end_3d, surface, wire_pts, frame),
            )
        };

        result.push(OrientedPCurveEdge {
            curve_3d: edge.curve().clone(),
            pcurve,
            start_uv,
            end_uv,
            start_3d,
            end_3d,
            forward,
            source_edge_idx: None,
            pave_block_id: None,
        });
    }
    if frame.is_none() {
        resolve_seam_endpoint_uv(&mut result, surface);
        if matches!(surface, FaceSurface::Sphere(_)) {
            for e in &mut result {
                align_pcurve_to_ends(e);
            }
        }
    }
    result
}

/// Move a fitted pcurve onto its edge's ends: by whole turns of `u` where
/// the walk along the boundary moved the ends a turn from the samples, and
/// by the small gap between an edge's vertex and its curve. The trace reads
/// an edge's way out of a vertex from its pcurve only where the two meet,
/// and a chord across a long arc of a ball can point the wrong way.
fn align_pcurve_to_ends(e: &mut OrientedPCurveEdge) {
    use brepkit_math::curves2d::{Curve2D, NurbsCurve2D};
    use brepkit_math::madd::Madd;
    use std::f64::consts::TAU;
    const NEAR: f64 = 1e-6;
    let Curve2D::Nurbs(n) = &e.pcurve else {
        return;
    };
    let (knots, degree) = (n.knots(), n.degree());
    let count = n.control_points().len();
    // Only a clamped curve starts and ends at its end control points.
    let clamped = knots.len() == count + degree + 1
        && knots[..=degree]
            .iter()
            .all(|&k| (k - knots[0]).abs() <= 1e-12)
        && knots[knots.len() - 1 - degree..]
            .iter()
            .all(|&k| (k - knots[knots.len() - 1]).abs() <= 1e-12);
    if !clamped || count < 2 {
        return;
    }
    let (a, b) = (n.control_points()[0], n.control_points()[count - 1]);
    let turns = |from: Point2, to: Point2| -> Option<f64> {
        let k = ((to.x() - from.x()) / TAU).round();
        ((TAU.madd(k, from.x()) - to.x()).abs() < NEAR && (from.y() - to.y()).abs() < NEAR)
            .then_some(k)
    };
    let (k, first, last) = match (
        turns(a, e.start_uv).zip(turns(b, e.end_uv)),
        turns(b, e.start_uv).zip(turns(a, e.end_uv)),
    ) {
        (Some((k, l)), _) if (k - l).abs() < 0.5 => (k, e.start_uv, e.end_uv),
        (_, Some((k, l))) if (k - l).abs() < 0.5 => (k, e.end_uv, e.start_uv),
        _ => return,
    };
    let mut moved: Vec<Point2> = n
        .control_points()
        .iter()
        .map(|p| Point2::new(TAU.madd(k, p.x()), p.y()))
        .collect();
    moved[0] = first;
    moved[count - 1] = last;
    if let Ok(curve) = NurbsCurve2D::new(degree, knots.to_vec(), moved, n.weights().to_vec()) {
        e.pcurve = Curve2D::Nurbs(curve);
    }
}

/// An open edge's image pieces in walk order from `from`, where the walk
/// enters the edge, each oriented by its endpoints: a piece shared with a
/// coincident edge of the other operand keeps that edge's direction, which
/// need not be its parent's. `None` when a piece cannot be read.
pub(super) fn chain_images(
    topo: &Topology,
    from: Point3,
    imgs: &[brepkit_topology::edge::EdgeId],
) -> Option<Vec<(brepkit_topology::edge::EdgeId, bool)>> {
    let ends = |id: brepkit_topology::edge::EdgeId| -> Option<(Point3, Point3)> {
        let e = topo.edge(id).ok()?;
        Some((
            topo.vertex(e.start()).ok()?.point(),
            topo.vertex(e.end()).ok()?.point(),
        ))
    };
    let mut left = imgs.to_vec();
    let mut cursor = from;
    let mut out = Vec::with_capacity(left.len());
    while !left.is_empty() {
        let mut best: Option<(f64, usize, bool, Point3)> = None;
        for (k, &img) in left.iter().enumerate() {
            let (s, e) = ends(img)?;
            for (gap, forward, next) in [
                ((s - cursor).length(), true, e),
                ((e - cursor).length(), false, s),
            ] {
                if best.is_none_or(|b| gap < b.0) {
                    best = Some((gap, k, forward, next));
                }
            }
        }
        let (_, k, forward, next) = best?;
        out.push((left.remove(k), forward));
        cursor = next;
    }
    Some(out)
}

/// Unwrap the boundary's u along the wire on a periodic surface, so no
/// consecutive endpoints differ by more than half a period; this also
/// resolves the 0-vs-2π ambiguity of endpoints that sit exactly ON the
/// u-seam.
///
/// `project_point_on_surface` normalizes u into [0, TAU), so a sector face
/// whose window is [3π/2, 2π] (the fourth-quadrant corner cone of a socket
/// pocket) gets its seam-side endpoints projected to u=0 — the wrapped rim
/// arcs' UV chords then cover the COMPLEMENT span [0, 3π/2], the whole UV
/// window is inconsistent, and sections projected inside the true window
/// (u≈5.5) dangle unconnected and are dropped as pendants (the face returns
/// unsplit, leaving the cut's intersection curves unpaired). Each at-seam
/// endpoint takes the seam image (0 or TAU) closest to its reference — wire
/// continuity for a start, the edge's own other endpoint for an end (boundary
/// sector arcs are minor in u, so the closer image is the consistent one;
/// deriving the span from the circle's own parameterization is unreliable
/// because a stored normal opposite the surface axis flips the sign).
/// Every open piece then takes the period copy of each endpoint nearest the
/// running u (start, native-arc midpoint, end), so a rim that passes through
/// the seam at a plain vertex stays continuous; a face whose u is already
/// consistent is a no-op because every endpoint is already the nearest copy.
fn resolve_seam_endpoint_uv(edges: &mut [OrientedPCurveEdge], surface: &FaceSurface) {
    use std::f64::consts::TAU;

    if !matches!(
        surface,
        FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_)
    ) {
        return;
    }
    let at_seam = |u: f64| -> bool { u.abs() < 1e-9 || (u - TAU).abs() < 1e-9 };
    // A pointed cone's seam runs up to the apex and back, where u is
    // undefined: each apex end takes its ruling's u, and the walk starts on
    // the ruling leaving the apex, so the seam's two copies land a period
    // apart with the rim running between them.
    let apex = match surface {
        FaceSurface::Cone(cn) => Some(cn.apex()),
        _ => None,
    };
    let at_apex = |p: Point3| apex.is_some_and(|a| (p - a).length() < 1e-9);
    let leaves_apex = edges
        .iter()
        .position(|e| at_apex(e.start_3d) && !at_apex(e.end_3d));
    // Walk from an edge anchored off the seam so continuity has a reference.
    // A closed rim that starts on a seam line, as the STEP reader starts a
    // closed circle at its vertex: its samples run from the vertex, so a rim
    // walked against its curve is traversed from its stored end back to its
    // start. (One starting elsewhere keeps the walk's own reading.)
    let seam_line_at = |u: f64| {
        edges.iter().any(|l| {
            matches!(l.curve_3d, brepkit_topology::edge::EdgeCurve::Line)
                && (l.start_uv.x() - l.end_uv.x()).abs() <= 1e-9
                && (l.start_uv.x() - u)
                    .rem_euclid(TAU)
                    .min((u - l.start_uv.x()).rem_euclid(TAU))
                    <= 1e-9
        })
    };
    let anchored: Vec<bool> = edges
        .iter()
        .map(|e| (e.start_3d - e.end_3d).length() < 1e-10 && seam_line_at(e.start_uv.x()))
        .collect();
    // A wall whose seam is at u = 0 itself has every piece starting on it:
    // its seam lines are then the reference, or its rims stay as sampled and
    // the far one lies a turn off the wall.
    let Some(first) = leaves_apex
        .or_else(|| edges.iter().position(|e| !at_seam(e.start_uv.x())))
        .or_else(|| {
            edges.iter().position(|e| {
                matches!(e.curve_3d, brepkit_topology::edge::EdgeCurve::Line)
                    && (e.start_uv.x() - e.end_uv.x()).abs() <= 1e-9
            })
        })
    else {
        return;
    };
    let n = edges.len();
    // Every endpoint takes the period copy nearest the running u, not just
    // the ones exactly on the seam: a rim that passes THROUGH the seam at a
    // vertex (a bore wall whose face seam sits a quarter turn from the
    // surface's, after a slot pave splits its rims) has principal-value
    // pieces on the far side that jump back a period, the loop folds, and
    // the arrangement traces one loop with rim arcs repeated. An open piece
    // is walked start, midpoint, end so a span near a half period still
    // lands on the right copy. A closed rim is left alone: its pcurve spans
    // the conventional full period [0, TAU] whatever u its seam vertex
    // projects to, so shifting it "nearest" would move it a period away
    // from the seam lines it shares vertices with.
    let nearest = |u: f64, target: f64| -> f64 { u - ((u - target) / TAU).round() * TAU };
    let mut cur = if leaves_apex.is_some() || (anchored[first] && !edges[first].forward) {
        edges[first].end_uv.x()
    } else {
        edges[first].start_uv.x()
    };
    for k in 0..n {
        let e = &mut edges[(first + k) % n];
        let is_closed = (e.start_3d - e.end_3d).length() < 1e-10;
        if is_closed && anchored[(first + k) % n] && matches!(surface, FaceSurface::Cylinder(_)) {
            // It starts where the walk is, on the seam line it leaves from:
            // moved by whole periods onto the running u (reached by a seam
            // line a turn away from the copy it is stored at, it lay a turn
            // off the rest of the wall). Its start_uv is where its turn
            // starts, as the closed-rim split reads it, and its end_uv keeps
            // the curve's own sense; the walk goes on a turn in the
            // traversal's (walked against its curve, a bore's far rim had
            // been laid a turn below the wall).
            let native: f64 = if e.end_uv.x() < e.start_uv.x() {
                -1.0
            } else {
                1.0
            };
            let shift = nearest(e.start_uv.x(), cur) - e.start_uv.x();
            e.start_uv = Point2::new(e.start_uv.x() + shift, e.start_uv.y());
            e.end_uv = Point2::new(e.end_uv.x() + shift, e.end_uv.y());
            cur = if e.forward { native } else { -native }.madd(TAU, e.start_uv.x());
            continue;
        }
        if is_closed && !matches!(surface, FaceSurface::Cone(_)) {
            cur = e.end_uv.x();
            continue;
        }
        if is_closed {
            // Its samples start at its vertex and run the curve's own sense:
            // move them by whole periods onto the running u, and leave the
            // walk a turn on in the traversal's sense.
            let shift = nearest(e.start_uv.x(), cur) - e.start_uv.x();
            let native = e.end_uv.x() - e.start_uv.x();
            e.start_uv = Point2::new(e.start_uv.x() + shift, e.start_uv.y());
            e.end_uv = Point2::new(e.end_uv.x() + shift, e.end_uv.y());
            cur = if e.forward {
                e.end_uv.x()
            } else {
                e.start_uv.x() - native
            };
            continue;
        }
        let su = if at_apex(e.start_3d) {
            nearest(e.end_uv.x(), cur)
        } else {
            nearest(e.start_uv.x(), cur)
        };
        // Native orientation: `domain_with_endpoints` takes the positive
        // parametric span from its first point, so a major arc sampled from
        // swapped endpoints (or by the shorter-arc helper) would put the
        // midpoint on the complementary arc.
        let (s3, e3) = if e.forward {
            (e.start_3d, e.end_3d)
        } else {
            (e.end_3d, e.start_3d)
        };
        let (t0, t1) = e.curve_3d.domain_with_endpoints(s3, e3);
        let mid_3d = e.curve_3d.evaluate_with_endpoints(0.5 * (t0 + t1), s3, e3);
        // At a sphere pole or a cone apex u is undefined (atan2 of zero), so
        // a meridian piece through it hops straight to its end.
        let u_defined = match surface {
            FaceSurface::Sphere(sp) => {
                let d = mid_3d - sp.center();
                let axial = d.dot(sp.z_axis());
                (d - sp.z_axis() * axial).length() > 1e-9 * sp.radius().max(1.0)
            }
            FaceSurface::Cone(cn) => (mid_3d - cn.apex()).length() > 1e-9,
            _ => true,
        };
        let mu = if u_defined {
            surface
                .project_point(mid_3d)
                .map_or(su, |(u, _)| nearest(u, su))
        } else {
            su
        };
        let eu = if at_apex(e.end_3d) {
            su
        } else {
            nearest(e.end_uv.x(), mu)
        };
        if (su - e.start_uv.x()).abs() > 1e-12 {
            e.start_uv = Point2::new(su, e.start_uv.y());
        }
        if (eu - e.end_uv.x()).abs() > 1e-12 {
            e.end_uv = Point2::new(eu, e.end_uv.y());
        }
        cur = eu;
    }
}

/// Check if a 3D point lies on any boundary edge in UV space.
///
/// Projects the point to UV (trying periodic shifts for seam-adjacent
/// points), then checks if the projected UV is within tolerance of any
/// boundary edge's UV segment.
pub(super) fn is_point_on_boundary_uv(
    point: Point3,
    surface: &FaceSurface,
    boundary: &[OrientedPCurveEdge],
    tol: f64,
) -> bool {
    let Some((pu, pv)) = surface.project_point(point) else {
        return false;
    };

    // Circle and ellipse boundary edges are tested against their true 3D arc
    // first. A boundary arc whose u-span wraps the seam has UV endpoints
    // normalized into [0, TAU), so its UV chord below covers the COMPLEMENT of
    // the actual arc — a point on the wrapped span misses the chord by up to
    // the whole period and the ±TAU candidates cannot recover it; and an
    // oblique ellipse rim's chord runs level at its seam's height, missing the
    // rest of the rim by its rise. 3D is unambiguous.
    for edge in boundary {
        let (foot_t, foot, size) = match &edge.curve_3d {
            brepkit_topology::edge::EdgeCurve::Circle(c) => {
                let t = c.project(point);
                (t, c.evaluate(t), c.radius())
            }
            brepkit_topology::edge::EdgeCurve::Ellipse(e) => {
                let t = e.project(point);
                (t, e.evaluate(t), e.semi_major().max(e.semi_minor()))
            }
            brepkit_topology::edge::EdgeCurve::Line
            | brepkit_topology::edge::EdgeCurve::NurbsCurve(_) => continue,
        };
        // The step from the point to its foot crosses the arc, so the arc's
        // own radius does not scale it: off a rim of a large ring the tube's
        // radius does, and off a thin rod's rim nothing smaller than the
        // tolerance itself. On a cylinder, cone or torus the step is read in
        // the surface's parameters alone. (A sphere's `u` runs wild near its
        // poles, and its arcs keep the 3D test scaled by the arc's radius.)
        if matches!(
            surface,
            FaceSurface::Cylinder(_) | FaceSurface::Cone(_) | FaceSurface::Torus(_)
        ) {
            let Some((fu, fv)) = surface.project_point(foot) else {
                continue;
            };
            let du = (pu - fu + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI;
            let dv = match surface {
                FaceSurface::Torus(_) => {
                    (pv - fv + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                        - std::f64::consts::PI
                }
                _ => pv - fv,
            };
            if du.hypot(dv) > tol {
                continue;
            }
        } else if (foot - point).length() > size * tol {
            continue;
        }
        // `domain_with_endpoints` returns the CCW span between its arguments;
        // a reversed-traversal edge covers the CCW span END→START, so orient
        // by the flag or the complement arc is tested instead.
        let (a3, b3) = if edge.forward {
            (edge.start_3d, edge.end_3d)
        } else {
            (edge.end_3d, edge.start_3d)
        };
        let (d0, d1) = edge.curve_3d.domain_with_endpoints(a3, b3);
        let span = (d1 - d0).rem_euclid(std::f64::consts::TAU);
        let span = if span < 1e-12 {
            std::f64::consts::TAU
        } else {
            span
        };
        let off = (foot_t - d0).rem_euclid(std::f64::consts::TAU);
        if off <= span + tol || off >= std::f64::consts::TAU - tol {
            return true;
        }
    }

    // For periodic surfaces, try the original u and u +/- 2pi.
    let u_period = match surface {
        FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_) => Some(std::f64::consts::TAU),
        _ => None,
    };
    let u_candidates: Vec<f64> = if let Some(period) = u_period {
        vec![pu, pu - period, pu + period]
    } else {
        vec![pu]
    };

    for &u in &u_candidates {
        let pt_uv = Point2::new(u, pv);
        for edge in boundary {
            // A sphere's arcs were settled in 3D above: the UV chord of one
            // ending at a pole runs to an arbitrary pole `u` and sweeps across
            // the face (a meridian's chord to a pole at `u = 0`). So were the
            // circles and ellipses of a cylinder, cone or torus, in its own
            // parameters: the chord of an oblique rim runs level between its
            // ends, under the rim's rise.
            let conic = matches!(
                edge.curve_3d,
                brepkit_topology::edge::EdgeCurve::Circle(_)
                    | brepkit_topology::edge::EdgeCurve::Ellipse(_)
            );
            let settled = match surface {
                FaceSurface::Sphere(_) => {
                    matches!(edge.curve_3d, brepkit_topology::edge::EdgeCurve::Circle(_))
                }
                FaceSurface::Cylinder(_) | FaceSurface::Cone(_) | FaceSurface::Torus(_) => conic,
                FaceSurface::Plane { .. } | FaceSurface::Nurbs(_) => false,
            };
            if settled {
                continue;
            }
            let su = edge.start_uv;
            let eu = edge.end_uv;
            let dx = eu.x() - su.x();
            let dy = eu.y() - su.y();
            let seg_len_sq = dx * dx + dy * dy;

            if seg_len_sq < 1e-20 {
                // Closed edge (circle) -- check v-distance only.
                if (pv - su.y()).abs() < tol {
                    return true;
                }
            } else {
                let t = ((pt_uv.x() - su.x()) * dx + (pt_uv.y() - su.y()) * dy) / seg_len_sq;
                let t = t.clamp(0.0, 1.0);
                let cx = su.x() + t * dx;
                let cy = su.y() + t * dy;
                let dist = ((pt_uv.x() - cx).powi(2) + (pt_uv.y() - cy).powi(2)).sqrt();
                if dist < tol {
                    return true;
                }
            }
        }
    }
    false
}

/// The parameter along `line` of the first copy of `p`, shifted by whole
/// periods of `surface`, that the line runs through ahead of its start.
/// `None` on a surface with no period, or when no copy lies on the line.
fn first_periodic_copy_on_line(
    line: &brepkit_math::curves2d::Line2D,
    p: Point2,
    surface: &FaceSurface,
) -> Option<f64> {
    let (u_period, v_period) = super::super::pcurve_compute::surface_periods(surface);
    if u_period.is_none() && v_period.is_none() {
        return None;
    }
    let shifts = |period: Option<f64>| -> Vec<f64> {
        period.map_or_else(
            || vec![0.0],
            |p| (-2..=2).map(|k| f64::from(k) * p).collect(),
        )
    };
    let mut best: Option<f64> = None;
    for du in shifts(u_period) {
        for dv in shifts(v_period) {
            let copy = Point2::new(p.x() + du, p.y() + dv);
            let t = line.project(copy);
            if t > 1e-9 && line.distance_to_point(copy) <= 1e-6 && best.is_none_or(|b| t < b) {
                best = Some(t);
            }
        }
    }
    best
}

/// Extract UV endpoints from a pcurve's evaluation rather than independent
/// surface projection. This ensures consistency -- e.g. a pcurve that goes
/// from (pi, v) to (2pi, v) won't have its end snapped to (0, v) by the
/// surface's `project_point` which normalizes u into `[0, 2pi)`.
pub(super) fn uv_endpoints_from_pcurve(
    pcurve: &brepkit_math::curves2d::Curve2D,
    start_3d: Point3,
    end_3d: Point3,
    surface: &FaceSurface,
    wire_pts: &[Point3],
) -> (Point2, Point2) {
    use brepkit_math::curves2d::Curve2D;

    match pcurve {
        Curve2D::Line(line) => {
            // Line2D: start is at t=0. End is estimated by projecting the
            // 3D endpoint and computing the 2D distance along the line.
            let su = line.evaluate(0.0);
            let eu_proj = project_point_on_surface(end_3d, surface, wire_pts, None);
            // On a periodic surface the projection lands in the surface's
            // own window, which can be whole periods off the line's run (an
            // arc leaving u = 0 towards -u projects its end near 2pi): the
            // line ends at the first copy of that point it runs through.
            if let Some(t) = first_periodic_copy_on_line(line, eu_proj, surface) {
                return (su, line.evaluate(t));
            }
            let du = eu_proj.x() - su.x();
            let dv = eu_proj.y() - su.y();
            let len_2d = (du * du + dv * dv).sqrt();
            let eu = line.evaluate(len_2d);
            // Sanity: if the Line2D evaluation diverges from the projected
            // endpoint by more than pi (half a period), the line direction
            // is wrong -- fall back to direct projection.
            if (eu.x() - eu_proj.x()).abs() > std::f64::consts::PI
                || (eu.y() - eu_proj.y()).abs() > std::f64::consts::PI
            {
                (su, eu_proj)
            } else {
                (su, eu)
            }
        }
        Curve2D::Nurbs(nurbs) => {
            let knots = nurbs.knots();
            if knots.len() >= 2 {
                let t0 = knots[0];
                let tn = knots[knots.len() - 1];
                (nurbs.evaluate(t0), nurbs.evaluate(tn))
            } else {
                (
                    project_point_on_surface(start_3d, surface, wire_pts, None),
                    project_point_on_surface(end_3d, surface, wire_pts, None),
                )
            }
        }
        _ => (
            project_point_on_surface(start_3d, surface, wire_pts, None),
            project_point_on_surface(end_3d, surface, wire_pts, None),
        ),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use brepkit_math::curves::{Circle3D, Ellipse3D};
    use brepkit_math::curves2d::Curve2D;
    use brepkit_math::surfaces::CylindricalSurface;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::Face;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    /// A half disc whose arc was paved at its top, the two pieces stored
    /// against the arc (as a coincident arc of the other operand stores
    /// them): its boundary still walks end to end.
    #[test]
    fn kept_pieces_stored_against_their_arc_chain_along_it() {
        let mut topo = Topology::new();
        let right = topo.add_vertex(Vertex::new(Point3::new(2.0, 0.0, 0.0), 1e-7));
        let top = topo.add_vertex(Vertex::new(Point3::new(0.0, 2.0, 0.0), 1e-7));
        let left = topo.add_vertex(Vertex::new(Point3::new(-2.0, 0.0, 0.0), 1e-7));
        let centre = Point3::new(0.0, 0.0, 0.0);
        let up = Circle3D::new(centre, Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();
        let down = Circle3D::new(centre, Vec3::new(0.0, 0.0, -1.0), 2.0).unwrap();
        let arc = topo.add_edge(Edge::new(right, left, EdgeCurve::Circle(up)));
        let diameter = topo.add_edge(Edge::new(left, right, EdgeCurve::Line));
        let first = topo.add_edge(Edge::new(top, right, EdgeCurve::Circle(down.clone())));
        let second = topo.add_edge(Edge::new(left, top, EdgeCurve::Circle(down)));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(arc, true),
                    OrientedEdge::new(diameter, true),
                ],
                true,
            )
            .unwrap(),
        );
        let surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let face = topo.add_face(Face::new(wire, vec![], surface.clone()));
        let wire_id = topo.face(face).unwrap().outer_wire();
        let images = std::collections::HashMap::from([(arc, vec![first, second])]);
        let kept = std::collections::BTreeSet::from([top]);
        let wire_pts = collect_wire_points(&topo, wire_id);
        let edges = boundary_edges_to_pcurve_with_images(
            &topo,
            wire_id,
            &surface,
            &wire_pts,
            None,
            &images,
            &kept,
            &[],
            false,
        );
        assert_eq!(edges.len(), 3);
        for (k, edge) in edges.iter().enumerate() {
            let next = &edges[(k + 1) % edges.len()];
            assert!(
                (edge.end_3d - next.start_3d).length() < 1e-12,
                "piece {k} ends at {:?}, the next starts at {:?}",
                edge.end_3d,
                next.start_3d
            );
        }
    }

    /// A rod cut away a hair past its axis between two parallel slanted
    /// planes: its wall's two ellipse arcs run just over half round it, each
    /// over the side of the rod that is there.
    #[test]
    fn slanted_arcs_just_over_half_round_a_rod_keep_to_its_wall() {
        const PAST: f64 = 0.012;
        let slope = 0.5_f64;
        let x = (1.0 - PAST * PAST).sqrt();
        let up = Vec3::new(0.0, 0.0, 1.0);
        let steep = Vec3::new(1.0, 0.0, slope);
        for turned in [false, true] {
            let mut topo = Topology::new();
            let mut arcs = Vec::new();
            for z in [0.0, 3.0] {
                let ends = [x, -x].map(|x| {
                    let at = Point3::new(x, -PAST, slope.madd(x, z));
                    topo.add_vertex(Vertex::new(at, 1e-7))
                });
                let normal = Vec3::new(-slope, 0.0, 1.0).normalize().unwrap();
                let (across, y) = (steep.normalize().unwrap(), Vec3::new(0.0, 1.0, 0.0));
                let centre = Point3::new(0.0, 0.0, z);
                let ellipse =
                    Ellipse3D::with_axes(centre, normal, steep.length(), 1.0, across, y).unwrap();
                let arc = Edge::new(ends[0], ends[1], EdgeCurve::Ellipse(ellipse));
                arcs.push((topo.add_edge(arc), ends));
            }
            let [(low, low_ends), (high, high_ends)] = arcs[..] else {
                unreachable!()
            };
            let right = topo.add_edge(Edge::new(low_ends[0], high_ends[0], EdgeCurve::Line));
            let left = topo.add_edge(Edge::new(low_ends[1], high_ends[1], EdgeCurve::Line));
            let mut ring = [(low, true), (left, true), (high, false), (right, false)];
            if turned {
                ring.reverse();
                for (_, forward) in &mut ring {
                    *forward = !*forward;
                }
            }
            let ring = ring.iter().map(|&(e, way)| OrientedEdge::new(e, way));
            let wire = topo.add_wire(Wire::new(ring.collect(), true).unwrap());
            // The wall's angle is measured from its middle.
            let wall = CylindricalSurface::with_ref_dir(
                Point3::new(0.0, 0.0, 0.0),
                up,
                1.0,
                Vec3::new(0.0, 1.0, 0.0),
            )
            .unwrap();
            let surface = FaceSurface::Cylinder(wall);
            let wire_pts = collect_wire_points(&topo, wire);
            let edges = boundary_edges_to_pcurve(&topo, wire, &surface, &wire_pts, None);
            let mut seen = 0;
            for edge in &edges {
                let (EdgeCurve::Ellipse(_), Curve2D::Nurbs(curve)) = (&edge.curve_3d, &edge.pcurve)
                else {
                    continue;
                };
                seen += 1;
                let (t0, t1) = (curve.knots()[0], curve.knots()[curve.knots().len() - 1]);
                for k in 0..=16 {
                    let uv = curve.evaluate((t1 - t0).madd(f64::from(k) / 16.0, t0));
                    let p = surface.evaluate(uv.x(), uv.y()).unwrap();
                    assert!(p.y() > -PAST - 1e-4, "turned {turned}: {uv:?} is at {p:?}");
                }
            }
            assert_eq!(seen, 2, "turned {turned}");
        }
    }

    /// A unit cylinder about `z` whose rim is the oblique ellipse where the
    /// plane `z = x / 2` cuts it, run from `(0, -1, 0)` to `(0, 1, 0)` over
    /// the side `x > 0`. The point `(1, 0, 0)` lies on the chord between the
    /// rim's ends in `(u, v)`, but half a unit below the rim's top: it is not
    /// on the boundary. The rim's own top is.
    #[test]
    fn a_point_under_an_oblique_rim_on_its_chord_is_off_it() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::surfaces::CylindricalSurface;
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap(),
        );
        let rim = Ellipse3D::new_with_ref(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(-0.5, 0.0, 1.0),
            1.25f64.sqrt(),
            1.0,
            Vec3::new(1.0, 0.0, 0.5),
        )
        .unwrap();
        let (start, end) = (Point3::new(0.0, -1.0, 0.0), Point3::new(0.0, 1.0, 0.0));
        let uv = |p: Point3| {
            let (u, v) = surface.project_point(p).unwrap();
            Point2::new(u, v)
        };
        let (mut start_uv, end_uv) = (uv(start), uv(end));
        if start_uv.x() > end_uv.x() {
            start_uv = Point2::new(start_uv.x() - std::f64::consts::TAU, start_uv.y());
        }
        let edge = OrientedPCurveEdge {
            curve_3d: EdgeCurve::Ellipse(rim),
            pcurve: Curve2D::Line(
                Line2D::new(start_uv, brepkit_math::vec::Vec2::new(1.0, 0.0)).unwrap(),
            ),
            start_uv,
            end_uv,
            start_3d: start,
            end_3d: end,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        };
        let boundary = [edge];
        assert!(!is_point_on_boundary_uv(
            Point3::new(1.0, 0.0, 0.0),
            &surface,
            &boundary,
            0.01
        ));
        assert!(is_point_on_boundary_uv(
            Point3::new(1.0, 0.0, 0.5),
            &surface,
            &boundary,
            0.01
        ));
    }

    /// A unit-free rule: on a cylinder of radius 0.1 or of radius 100 about
    /// `z`, with a half circle rim at `z = 0` over `y > 0`, a point at the
    /// rim's middle angle reads on the boundary at `z = 0.005`, within the
    /// tolerance of 0.01 in the surface's parameters, and off it at
    /// `z = 0.02`, whatever the rim's radius.
    #[test]
    fn a_point_beside_a_small_or_large_rim_reads_by_the_surfaces_parameters() {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::surfaces::CylindricalSurface;
        let z = Vec3::new(0.0, 0.0, 1.0);
        for radius in [0.1, 100.0] {
            let origin = Point3::new(0.0, 0.0, 0.0);
            let surface =
                FaceSurface::Cylinder(CylindricalSurface::new(origin, z, radius).unwrap());
            let rim = Circle3D::new(origin, z, radius).unwrap();
            let (start, end) = (
                Point3::new(radius, 0.0, 0.0),
                Point3::new(-radius, 0.0, 0.0),
            );
            let edge = OrientedPCurveEdge {
                curve_3d: EdgeCurve::Circle(rim),
                pcurve: Curve2D::Line(
                    Line2D::new(
                        Point2::new(0.0, 0.0),
                        brepkit_math::vec::Vec2::new(1.0, 0.0),
                    )
                    .unwrap(),
                ),
                start_uv: Point2::new(0.0, 0.0),
                end_uv: Point2::new(std::f64::consts::PI, 0.0),
                start_3d: start,
                end_3d: end,
                forward: true,
                source_edge_idx: None,
                pave_block_id: None,
            };
            let boundary = [edge];
            let beside = |height: f64| {
                is_point_on_boundary_uv(Point3::new(0.0, radius, height), &surface, &boundary, 0.01)
            };
            assert!(beside(0.005), "radius {radius}: 0.005 from the rim");
            assert!(!beside(0.02), "radius {radius}: 0.02 from the rim");
        }
    }
}
