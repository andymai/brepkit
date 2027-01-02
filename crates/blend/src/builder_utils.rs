//! Shared utilities for fillet and chamfer builders.
//!
//! Functions used by both [`FilletBuilder`](crate::fillet_builder::FilletBuilder)
//! and [`ChamferBuilder`](crate::chamfer_builder::ChamferBuilder) for creating
//! blend faces, sampling contact curves, and leaving the input solid as it
//! was.

use std::collections::HashSet;

use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::traits::ParametricSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::{Shell, ShellId};
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

use crate::BlendError;
use crate::stripe::Stripe;

/// Sample the start and end points of a NURBS curve.
#[must_use]
pub fn sample_nurbs_endpoints(curve: &NurbsCurve) -> Vec<Point3> {
    let (t0, t1) = curve.domain();
    vec![curve.evaluate(t0), curve.evaluate(t1)]
}

/// Construct the exact circular cross-section arc between two contacts.
pub fn cross_section_curve(
    sec: &crate::section::CircSection,
    a: Point3,
    b: Point3,
) -> Option<EdgeCurve> {
    let normal = (a - sec.center).cross(b - sec.center).normalize().ok()?;
    let circle = brepkit_math::curves::Circle3D::new(sec.center, normal, sec.radius).ok()?;
    Some(EdgeCurve::Circle(circle))
}

/// The arc of a cylinder's section by a plane (outward `normal`, offset
/// `d`) from `a` to `b`, the shorter way round: an ellipse, or a circle where
/// the plane stands square to the axis. `None` where the plane runs along
/// the axis or the points do not lie on the section.
#[must_use]
pub fn cylinder_plane_arc(
    cylinder: &brepkit_math::surfaces::CylindricalSurface,
    normal: brepkit_math::vec::Vec3,
    d: f64,
    a: Point3,
    b: Point3,
) -> Option<EdgeCurve> {
    let axis = cylinder.axis();
    let cosine = normal.dot(axis);
    if cosine.abs() <= 1e-9 {
        return None;
    }
    let origin = cylinder.origin();
    let to = |p: Point3| brepkit_math::vec::Vec3::new(p.x(), p.y(), p.z());
    let centre = origin + axis * ((d - normal.dot(to(origin))) / cosine);
    let radius = cylinder.radius();
    // The arc runs counter-clockwise about its normal from `a` to `b`.
    let turn = (a - centre).cross(b - centre);
    let plane_normal = if turn.dot(normal) >= 0.0 {
        normal
    } else {
        -normal
    };
    let curve = if cosine.abs() >= 1.0 - 1e-12 {
        EdgeCurve::Circle(brepkit_math::curves::Circle3D::new(centre, plane_normal, radius).ok()?)
    } else {
        // The minor axis lies square to the axis, the major one along the
        // axis's slope in the plane.
        let minor = normal.cross(axis).normalize().ok()?;
        let major = minor.cross(normal).normalize().ok()?;
        EdgeCurve::Ellipse(
            brepkit_math::curves::Ellipse3D::new_with_ref(
                centre,
                plane_normal,
                radius / cosine.abs(),
                radius,
                major,
            )
            .ok()?,
        )
    };
    let tol = 1e-6 * radius.max(1.0);
    let on = |p: Point3| {
        let nearest = match &curve {
            EdgeCurve::Circle(circle) => circle.evaluate(circle.project(p)),
            EdgeCurve::Ellipse(ellipse) => ellipse.evaluate(ellipse.project(p)),
            EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => return false,
        };
        (nearest - p).length() <= tol
    };
    (on(a) && on(b)).then_some(curve)
}

/// The seam of a closed stripe's band between its contact points `a` and
/// `b`: the arc of the stripe's cross-section through both, which is the
/// band's own curve there. A line between them would cut across the round,
/// standing off the band by up to `r (1 - cos(θ/2))` for a section of angle
/// `θ`. A torus band's seam is its tube circle through both points; a
/// walked band's is the section through them, or the nearest one moved to
/// run through points that [`close_on_seam`] moved off it. Falls back to that
/// line only when none of these passes through both points. `surface` and
/// `sections` are the stripe's.
#[must_use]
pub fn seam_curve(
    surface: &FaceSurface,
    sections: &[crate::section::CircSection],
    a: Point3,
    b: Point3,
) -> EdgeCurve {
    let arc = |center: Point3, radius: f64| {
        let tol = 1e-6_f64.max(1e-4 * radius);
        let on = |p: Point3| ((p - center).length() - radius).abs() <= tol;
        let normal = (a - center).cross(b - center).normalize().ok()?;
        (on(a) && on(b))
            .then(|| brepkit_math::curves::Circle3D::new(center, normal, radius).ok())
            .flatten()
            .map(EdgeCurve::Circle)
    };
    if let FaceSurface::Torus(torus) = surface {
        let (u, _) = ParametricSurface::project_point(torus, a);
        let center = torus.center()
            + (torus.x_axis() * u.cos() + torus.y_axis() * u.sin()) * torus.major_radius();
        if let Some(curve) = arc(center, torus.minor_radius()) {
            return curve;
        }
    }
    let on_section = |sec: &crate::section::CircSection| {
        let tol = 1e-6_f64.max(1e-4 * sec.radius);
        ((a - sec.center).length() - sec.radius).abs() <= tol
            && ((b - sec.center).length() - sec.radius).abs() <= tol
    };
    let gap = |sec: &crate::section::CircSection| {
        ((sec.p1 - a).length() + (sec.p2 - b).length())
            .min((sec.p1 - b).length() + (sec.p2 - a).length())
    };
    // An end moved on to a seam that a file's decimals leave beside its wall
    // stands off the section, farther than an edge may miss its vertex: the
    // arc moves with it, to run through both ends.
    let through_ends = |sec: &crate::section::CircSection| {
        let half = (b - a) * 0.5;
        let rise = sec.radius.madd(sec.radius, -half.length_squared());
        // At a half turn, the ends and the center span no plane.
        if rise <= 1e-6 * sec.radius * sec.radius {
            return None;
        }
        let to_center = sec.center - (a + half);
        let square = to_center - half * (to_center.dot(half) / half.length_squared());
        let center = a + half + square.normalize().ok()? * rise.sqrt();
        let moved = (center - sec.center).length() <= 2.0 * crate::trimmer::BESIDE_SEAM;
        let sec = crate::section::CircSection {
            center,
            ..sec.clone()
        };
        moved.then(|| cross_section_curve(&sec, a, b)).flatten()
    };
    let meets_ends = |sec: &crate::section::CircSection| {
        ((a - sec.center).length() - sec.radius).abs() <= 1e-5
            && ((b - sec.center).length() - sec.radius).abs() <= 1e-5
    };
    let nearest = |on: &dyn Fn(&crate::section::CircSection) -> bool| {
        sections
            .iter()
            .filter(|sec| on(sec))
            .min_by(|x, y| gap(x).total_cmp(&gap(y)))
    };
    let section = nearest(&on_section);
    section
        .filter(|sec| meets_ends(sec))
        .and_then(|sec| cross_section_curve(sec, a, b))
        .or_else(|| through_ends(section.or_else(|| nearest(&|_| true))?))
        .or_else(|| cross_section_curve(section?, a, b))
        .unwrap_or(EdgeCurve::Line)
}

/// Create the blend face for a periodic (closed rim) stripe.
///
/// The stripe is one full-revolution roll: both contacts are closed edges
/// (start == end vertex), or closed chains of pieces, and the two cross-sections are the same seam segment
/// traversed in opposite directions. Canonical solids store that seam as a
/// single edge entity used twice in the band wire (the source cylinder's own
/// seam does exactly this). Minting a twin arc per direction would leave each
/// arc with a single face use and open the shell at the seam.
///
/// # Errors
///
/// Returns [`BlendError`] if the contact boundaries have no materialized
/// edge, the seam vertices are degenerate, or wire/face construction fails.
pub fn create_periodic_blend_face(
    topo: &mut Topology,
    stripe: &Stripe,
    registry: &mut crate::boundary_registry::BoundaryRegistry,
    chain1: &[crate::boundary_registry::BoundaryHandle],
    chain2: &[crate::boundary_registry::BoundaryHandle],
) -> Result<BlendFaceInfo, BlendError> {
    // Each contact is one closed edge, or a closed contact cut where it
    // crosses its support's seam: the band runs the chain whole, from the
    // vertex it closes on and back.
    fn band_run(
        topo: &mut Topology,
        registry: &mut crate::boundary_registry::BoundaryRegistry,
        chain: &[crate::boundary_registry::BoundaryHandle],
    ) -> Result<(VertexId, Vec<OrientedEdge>), BlendError> {
        let mut run = Vec::with_capacity(chain.len());
        for &handle in chain {
            let entry = registry
                .entry(handle)
                .ok_or_else(|| BlendError::PlanningFailure {
                    reason: format!("unknown periodic contact boundary {handle}"),
                })?;
            if entry.edge_id().is_none() {
                return Err(BlendError::PlanningFailure {
                    reason: format!("periodic contact boundary {handle:?} was not materialized"),
                });
            }
            run.push(registry.oriented_edge(topo, handle, 1)?);
        }
        if run.first().is_some_and(|oriented| !oriented.is_forward()) {
            run.reverse();
        }
        let first = run.first().ok_or_else(|| BlendError::PlanningFailure {
            reason: "empty periodic contact chain".to_owned(),
        })?;
        let start = first.oriented_start(topo.edge(first.edge())?);
        Ok((start, run))
    }
    let (v1, run1) = band_run(topo, registry, chain1)?;
    let (v2, run2) = band_run(topo, registry, chain2)?;
    if v1 == v2 {
        return Err(BlendError::PlanningFailure {
            reason: "periodic blend seam vertices coincide".to_owned(),
        });
    }
    let seam_curve = seam_curve(
        &stripe.surface,
        &stripe.sections,
        topo.vertex(v1)?.point(),
        topo.vertex(v2)?.point(),
    );
    let seam = topo.add_edge(Edge::new(v1, v2, seam_curve));
    let mut edges = run1;
    edges.push(OrientedEdge::new(seam, true));
    edges.extend(run2);
    edges.push(OrientedEdge::new(seam, false));
    let wire_id = topo.add_wire(Wire::new(edges, true)?);
    let face = topo.add_face(Face::new(wire_id, Vec::new(), stripe.surface.clone()));
    Ok(BlendFaceInfo {
        face,
        cross_end: None,
        cross_start: None,
    })
}

/// The edges ending at `vertex` that the wires of `face` run twice.
pub fn seams_at(
    topo: &Topology,
    face: FaceId,
    vertex: VertexId,
) -> Result<Vec<EdgeId>, BlendError> {
    let f = topo.face(face)?;
    let mut uses: Vec<(EdgeId, usize)> = Vec::new();
    for wid in std::iter::once(f.outer_wire()).chain(f.inner_wires().iter().copied()) {
        for oe in topo.wire(wid)?.edges() {
            match uses.iter_mut().find(|(edge, _)| *edge == oe.edge()) {
                Some((_, count)) => *count += 1,
                None => uses.push((oe.edge(), 1)),
            }
        }
    }
    let mut seams = Vec::new();
    for (edge_id, count) in uses {
        let edge = topo.edge(edge_id)?;
        if count > 1 && (edge.start() == vertex || edge.end() == vertex) {
            seams.push(edge_id);
        }
    }
    Ok(seams)
}

/// Moves the ends of a closed stripe's contact on to the seam of its B-spline
/// face, where they lie beside it, and closes the other contact on its own
/// start. The blended edge starts at `vertex`, on the seam, so the contact
/// starts there too, but for rounding and for a file's decimals. Left beside
/// the seam, its ends can lie on both sides of it, so that the contact
/// crosses it nowhere, or it is cut there a second time, right after its
/// start. Returns, for each contact, whether it starts on a seam.
pub fn close_on_seam(
    topo: &Topology,
    vertex: VertexId,
    stripe: &mut Stripe,
) -> Result<[bool; 2], BlendError> {
    use crate::trimmer::{BESIDE_SEAM, nearest_on_edge};
    let ends = |curve: &NurbsCurve| {
        let (t0, t1) = curve.domain();
        (curve.evaluate(t0), curve.evaluate(t1))
    };
    let mut meet = [None, None];
    for (slot, face, contact) in [
        (0, stripe.face1, &stripe.contact1),
        (1, stripe.face2, &stripe.contact2),
    ] {
        if !matches!(topo.face(face)?.surface(), FaceSurface::Nurbs(_)) {
            continue;
        }
        let (start, end) = ends(contact);
        for seam in seams_at(topo, face, vertex)? {
            let edge = topo.edge(seam)?;
            let (a, b) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let foot = nearest_on_edge(edge.curve(), (a, b), start).filter(|&q| {
                (start - q).length() <= BESIDE_SEAM && (end - q).length() <= BESIDE_SEAM
            });
            if foot.is_some() {
                meet[slot] = foot;
                break;
            }
        }
    }
    if meet == [None, None] {
        return Ok([false; 2]);
    }
    let close = |points: &mut [Point3], at: Option<Point3>| {
        if let [first, .., last] = points {
            let at = at.unwrap_or(*first);
            if (*first - at).length() <= BESIDE_SEAM && (*last - at).length() <= BESIDE_SEAM {
                (*first, *last) = (at, at);
            }
        }
    };
    if let FaceSurface::Nurbs(band) = &stripe.surface {
        let mut rows = band.control_points().to_vec();
        // The band's sides run along the contacts, its other rows between.
        if let [side1, between @ .., side2] = rows.as_mut_slice() {
            close(side1, meet[0]);
            for row in between {
                close(row, None);
            }
            close(side2, meet[1]);
        }
        stripe.surface = FaceSurface::Nurbs(brepkit_math::nurbs::surface::NurbsSurface::new(
            band.degree_u(),
            band.degree_v(),
            band.knots_u().to_vec(),
            band.knots_v().to_vec(),
            rows,
            band.weights().to_vec(),
        )?);
    }
    for (contact, at) in [&mut stripe.contact1, &mut stripe.contact2]
        .into_iter()
        .zip(meet)
    {
        let mut points = contact.control_points().to_vec();
        close(&mut points, at);
        let (knots, weights) = (contact.knots().to_vec(), contact.weights().to_vec());
        *contact = NurbsCurve::new(contact.degree(), knots, points, weights)?;
    }
    Ok(meet.map(|at| at.is_some()))
}

/// Create a blend face from a stripe's surface and contact curves.
///
/// Builds a minimal quadrilateral wire from the four contact-curve endpoints
/// and associates the blend surface with it.
///
/// # Errors
///
/// Returns [`BlendError`] if wire or face construction fails.
/// [`create_blend_face`] that REUSES the trimmers' contact edges when they
/// span the same contacts. Minting fresh edges for curves the trimmed
/// neighbours already carry leaves two edge entities per contact — each used
/// by one face — opening the shell along every blend flank. A trimmer edge
/// is adopted (with its vertices) when its endpoints match the stripe's
/// contact endpoints within the weld band, in either orientation; otherwise
/// that side falls back to a fresh edge.
pub fn create_blend_face_with_contacts(
    topo: &mut Topology,
    stripe: &Stripe,
    contact1_edge: Option<brepkit_topology::edge::EdgeId>,
    contact2_edge: Option<brepkit_topology::edge::EdgeId>,
) -> Result<BlendFaceInfo, BlendError> {
    blend_face_with_contacts(topo, stripe, contact1_edge, contact2_edge, true)
}

/// [`create_blend_face_with_contacts`] for a chamfer, whose cross edges are
/// straight: its sections carry the chord's midpoint as their centre, so a
/// cross-section arc through them would be a semicircle.
pub fn create_chamfer_face_with_contacts(
    topo: &mut Topology,
    stripe: &Stripe,
    contact1_edge: Option<brepkit_topology::edge::EdgeId>,
    contact2_edge: Option<brepkit_topology::edge::EdgeId>,
) -> Result<BlendFaceInfo, BlendError> {
    blend_face_with_contacts(topo, stripe, contact1_edge, contact2_edge, false)
}

#[allow(clippy::too_many_lines)]
fn blend_face_with_contacts(
    topo: &mut Topology,
    stripe: &Stripe,
    contact1_edge: Option<brepkit_topology::edge::EdgeId>,
    contact2_edge: Option<brepkit_topology::edge::EdgeId>,
    arcs: bool,
) -> Result<BlendFaceInfo, BlendError> {
    const WELD: f64 = 1e-5;
    let (t0_1, t1_1) = stripe.contact1.domain();
    let (t0_2, t1_2) = stripe.contact2.domain();

    let p1_start = stripe.contact1.evaluate(t0_1);
    let p1_end = stripe.contact1.evaluate(t1_1);
    let p2_start = stripe.contact2.evaluate(t0_2);
    let p2_end = stripe.contact2.evaluate(t1_2);

    // Adopt a trimmer contact edge when its endpoints match `(want_s, want_e)`
    // in either orientation: returns (edge, forward, start_vid, end_vid) in
    // the WIRE traversal direction.
    let adopt = |topo: &Topology,
                 eid: Option<brepkit_topology::edge::EdgeId>,
                 want_s: Point3,
                 want_e: Point3|
     -> Option<(brepkit_topology::edge::EdgeId, bool, VertexId, VertexId)> {
        let eid = eid?;
        let e = topo.edge(eid).ok()?;
        let (sv, ev) = (e.start(), e.end());
        let sp = topo.vertex(sv).ok()?.point();
        let ep = topo.vertex(ev).ok()?.point();
        if (sp - want_s).length() <= WELD && (ep - want_e).length() <= WELD {
            Some((eid, true, sv, ev))
        } else if (sp - want_e).length() <= WELD && (ep - want_s).length() <= WELD {
            Some((eid, false, ev, sv))
        } else {
            None
        }
    };
    let adopt1 = adopt(topo, contact1_edge, p1_start, p1_end);
    // Contact 2 traverses end -> start in the quad below.
    let adopt2 = adopt(topo, contact2_edge, p2_end, p2_start);

    // A variable-radius stripe can pinch to a point at an end: both
    // contact curves land on the same position. Detect it up front so the
    // pinched end SHARES one vertex entity between the two contact curves
    // (the cross edge is skipped below, and separate entities would leave
    // the wire closed only positionally, not at entity level — see the
    // closure tolerance note: validation treats vertices as coincident at
    // 1e-7, tighter than the 1e-5 weld distance used here).
    let end_degenerate = (p1_end - p2_end).length() < WELD;
    let start_degenerate = (p2_start - p1_start).length() < WELD;

    // Create/reuse vertices (snapshot then allocate).
    let (v1s, v1e) = adopt1.map_or_else(
        || {
            (
                topo.add_vertex(Vertex::new(p1_start, 1e-7)),
                topo.add_vertex(Vertex::new(p1_end, 1e-7)),
            )
        },
        |(_, _, s, e)| (s, e),
    );
    let (v2e, v2s) = adopt2.map_or_else(
        || {
            (
                if end_degenerate {
                    v1e
                } else {
                    topo.add_vertex(Vertex::new(p2_end, 1e-7))
                },
                if start_degenerate {
                    v1s
                } else {
                    topo.add_vertex(Vertex::new(p2_start, 1e-7))
                },
            )
        },
        |(_, _, s, e)| (s, e),
    );

    // Build quad: p1_start -> p1_end -> p2_end -> p2_start -> p1_start.
    // Use actual contact curves for e0 and e2 (the longitudinal edges along
    // the spine direction). Cross edges e1 and e3 are straight lines connecting
    // the two contact curves at the spine endpoints.
    let (e0, e0_fwd) = adopt1.map_or_else(
        || {
            (
                topo.add_edge(Edge::new(
                    v1s,
                    v1e,
                    EdgeCurve::NurbsCurve(stripe.contact1.clone()),
                )),
                true,
            )
        },
        |(eid, fwd, _, _)| (eid, fwd),
    );
    // Cross edges carry the true end cross-section arcs when the stripe has
    // sections: the fillet's end profile is a circular arc, and a straight
    // chord both misrepresents the surface boundary and can never be shared
    // with a notched end cap.
    let end_curve = stripe
        .sections
        .last()
        .filter(|_| arcs)
        .and_then(|sec| {
            let r = cross_section_curve(sec, p1_end, p2_end);
            if r.is_none() {
                log::debug!(
                    "cross END line fallback: sec c={:?} r={:.5} a={p1_end:?} b={p2_end:?}",
                    sec.center,
                    sec.radius
                );
            }
            r
        })
        .unwrap_or(EdgeCurve::Line);
    let start_curve = stripe
        .sections
        .first()
        .filter(|_| arcs)
        .and_then(|sec| {
            let r = cross_section_curve(sec, p2_start, p1_start);
            if r.is_none() {
                log::debug!(
                    "cross START line fallback: sec c={:?} r={:.5} a={p2_start:?} b={p1_start:?}",
                    sec.center,
                    sec.radius
                );
            }
            r
        })
        .unwrap_or(EdgeCurve::Line);
    // A pinched end's cross edge would be zero-length: minting it leaves a
    // degenerate use-1 edge no weld can pair; skip it.
    let e1 = if end_degenerate {
        Option::None
    } else {
        Some(topo.add_edge(Edge::new(v1e, v2e, end_curve)))
    };
    let (e2, e2_fwd) = adopt2.map_or_else(
        || {
            (
                topo.add_edge(Edge::new(
                    v2e,
                    v2s,
                    EdgeCurve::NurbsCurve(stripe.contact2.clone()),
                )),
                true,
            )
        },
        |(eid, fwd, _, _)| (eid, fwd),
    );
    let e3 = if start_degenerate {
        Option::None
    } else {
        Some(topo.add_edge(Edge::new(v2s, v1s, start_curve)))
    };

    let mut wire_edges = vec![OrientedEdge::new(e0, e0_fwd)];
    if let Some(e1) = e1 {
        wire_edges.push(OrientedEdge::new(e1, true));
    }
    wire_edges.push(OrientedEdge::new(e2, e2_fwd));
    if let Some(e3) = e3 {
        wire_edges.push(OrientedEdge::new(e3, true));
    }
    let wire = Wire::new(wire_edges, true)?;
    let wire_id = topo.add_wire(wire);

    let face = Face::new(wire_id, Vec::new(), stripe.surface.clone());
    let face_id = topo.add_face(face);

    Ok(BlendFaceInfo {
        face: face_id,
        cross_end: e1.map(|e| (e, v1e, v2e)),
        cross_start: e3.map(|e| (e, v2s, v1s)),
    })
}

/// A created blend face plus its two cross edges (the end cross-section
/// arcs), each with its (from, to) vertices in the blend wire's traversal
/// direction — the handles the end-cap notch surgery needs to SHARE those
/// arcs instead of leaving both sides use-1.
pub struct BlendFaceInfo {
    /// The blend face.
    pub face: FaceId,
    /// Cross edge at the spine end: `(edge, from, to)`.
    pub cross_end: Option<(brepkit_topology::edge::EdgeId, VertexId, VertexId)>,
    /// Cross edge at the spine start: `(edge, from, to)`. `None` when the
    /// stripe pinches to a point at that end and no cross edge exists.
    pub cross_start: Option<(brepkit_topology::edge::EdgeId, VertexId, VertexId)>,
}

#[allow(dead_code)]
/// Build a face directly from canonical registry boundaries.
///
/// Every wire edge is obtained from
/// [`crate::boundary_registry::BoundaryRegistry::oriented_edge`], so this
/// path preserves one materialized edge and the planner's orientation on both
/// owners. It deliberately does not convert the boundaries to a point-list
/// `FaceSpec`.
///
/// # Errors
///
/// Returns an error when fewer than two boundaries are supplied, a boundary
/// handle/owner is invalid, or the wire cannot be constructed.
pub fn create_face_from_registry(
    topo: &mut Topology,
    registry: &mut crate::boundary_registry::BoundaryRegistry,
    surface: FaceSurface,
    boundaries: &[(crate::boundary_registry::BoundaryHandle, usize)],
) -> Result<FaceId, BlendError> {
    if boundaries.len() < 2 {
        return Err(BlendError::PlanningFailure {
            reason: format!(
                "registry face needs at least two boundaries, got {}",
                boundaries.len()
            ),
        });
    }
    let oriented = boundaries
        .iter()
        .map(|&(handle, owner)| registry.oriented_edge(topo, handle, owner))
        .collect::<Result<Vec<_>, _>>()?;
    let wire_id = topo.add_wire(Wire::new(oriented, true)?);
    Ok(topo.add_face(Face::new(wire_id, Vec::new(), surface)))
}

#[allow(dead_code)]
/// Create a stripe face from four canonical registry boundaries.
///
/// The boundaries are ordered as contact-1, end cross-section, contact-2,
/// start cross-section. Cross-section handles are optional for pinched ends.
/// Unlike the compatibility constructor below, this function performs no
/// endpoint matching or geometric welding.
///
/// # Errors
/// Returns an error when a registry boundary is invalid or the wire cannot be
/// constructed.
pub fn create_blend_face_from_registry(
    topo: &mut Topology,
    stripe: &Stripe,
    registry: &mut crate::boundary_registry::BoundaryRegistry,
    contact1: &[(crate::boundary_registry::BoundaryHandle, usize)],
    contact2: &[(crate::boundary_registry::BoundaryHandle, usize)],
    cross_end: Option<(crate::boundary_registry::BoundaryHandle, usize)>,
    cross_start: Option<(crate::boundary_registry::BoundaryHandle, usize)>,
) -> Result<BlendFaceInfo, BlendError> {
    let mut boundaries = Vec::with_capacity(4);
    boundaries.extend_from_slice(contact1);
    if let Some(boundary) = cross_end {
        boundaries.push(boundary);
    }
    boundaries.extend_from_slice(contact2);
    if let Some(boundary) = cross_start {
        boundaries.push(boundary);
    }
    let face = create_face_from_registry(topo, registry, stripe.surface.clone(), &boundaries)?;
    let edge_vertices =
        |handle: crate::boundary_registry::BoundaryHandle,
         owner: usize,
         topo: &Topology,
         registry: &crate::boundary_registry::BoundaryRegistry|
         -> Result<(brepkit_topology::edge::EdgeId, VertexId, VertexId), BlendError> {
            let entry = registry
                .entry(handle)
                .ok_or_else(|| BlendError::PlanningFailure {
                    reason: format!("unknown registry boundary handle {handle}"),
                })?;
            let edge_id = entry.edge_id().ok_or_else(|| BlendError::PlanningFailure {
                reason: format!("registry boundary {:?} was not materialized", entry.key),
            })?;
            let forward = entry
                .owners
                .get(owner)
                .ok_or_else(|| BlendError::PlanningFailure {
                    reason: format!("boundary {:?} has invalid owner index {owner}", entry.key),
                })?
                .forward;
            let edge = topo.edge(edge_id)?;
            let (from, to) = if forward {
                (edge.start(), edge.end())
            } else {
                (edge.end(), edge.start())
            };
            Ok((edge_id, from, to))
        };
    let end = cross_end
        .map(|(handle, owner)| edge_vertices(handle, owner, topo, registry))
        .transpose()?;
    let start = cross_start
        .map(|(handle, owner)| edge_vertices(handle, owner, topo, registry))
        .transpose()?;
    Ok(BlendFaceInfo {
        face,
        cross_end: end,
        cross_start: start,
    })
}

/// Replace a face's two-edge corner path `from -> corner -> to` with the
/// single cross-section arc `edge`, notching the fillet's end profile out of
/// an end cap so the cap and the blend share one edge entity. Returns the
/// notched face, if a replacement happened.
pub fn notch_face_corner_with_arc(
    topo: &mut Topology,
    face_id: FaceId,
    arc: (brepkit_topology::edge::EdgeId, VertexId, VertexId),
) -> Result<Option<FaceId>, BlendError> {
    let (outer, holes) = {
        let face = topo.face(face_id)?;
        (face.outer_wire(), face.inner_wires().to_vec())
    };
    // A concave fillet ends on a cap's hole (a shelled cup's rim), a convex
    // one on its outer wire; the corner path lies on exactly one of them.
    let wires: Vec<brepkit_topology::wire::WireId> = std::iter::once(outer)
        .chain(holes.iter().copied())
        .collect();
    for (slot, wire_id) in wires.into_iter().enumerate() {
        let Some(new_oes) = notched_wire_edges(topo, wire_id, arc)? else {
            continue;
        };
        let new_wire = topo.add_wire(Wire::new(new_oes, true)?);
        let (surface, reversed) = {
            let f = topo.face(face_id)?;
            (f.surface().clone(), f.is_reversed())
        };
        let (outer_wire, inners) = if slot == 0 {
            (new_wire, holes)
        } else {
            let mut inners = holes;
            inners[slot - 1] = new_wire;
            (outer, inners)
        };
        let new_face = if reversed {
            Face::new_reversed(outer_wire, inners, surface)
        } else {
            Face::new(outer_wire, inners, surface)
        };
        return Ok(Some(topo.add_face(new_face)));
    }
    Ok(None)
}

/// The wire's edges with its two-edge corner path `va -> corner -> vb`
/// replaced by the arc, or `None` when the wire has no such path.
fn notched_wire_edges(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
    arc: (brepkit_topology::edge::EdgeId, VertexId, VertexId),
) -> Result<Option<Vec<OrientedEdge>>, BlendError> {
    let (arc_eid, va, vb) = arc;
    let oes = topo.wire(wire_id)?.edges().to_vec();
    let n = oes.len();
    if n < 3 {
        return Ok(None);
    }
    let ends = |oe: &OrientedEdge| -> Result<(VertexId, VertexId), BlendError> {
        let e = topo.edge(oe.edge())?;
        Ok((oe.oriented_start(e), oe.oriented_end(e)))
    };
    if std::env::var("BK_NOTCH_TRACE").is_ok() {
        let mut has_a = false;
        let mut has_b = false;
        for oe in &oes {
            let (s, e) = ends(oe)?;
            has_a |= s == va || e == va;
            has_b |= s == vb || e == vb;
        }
        if has_a || has_b {
            log::warn!("NOTCH-TRACE wire={wire_id:?} has_va={has_a} has_vb={has_b} wire_len={n}");
        }
    }
    for i in 0..n {
        let j = (i + 1) % n;
        let (s0, e0) = ends(&oes[i])?;
        let (s1, e1) = ends(&oes[j])?;
        if e0 != s1 || e0 == va || e0 == vb {
            continue;
        }
        let fwd = s0 == va && e1 == vb;
        let rev = s0 == vb && e1 == va;
        if !(fwd || rev) {
            continue;
        }
        // The arc is the blend's own cross-section circle at this cap: the
        // two-edge path the blend consumed lies outside that circle, the
        // kept path around its center (the ball's center sits at distance
        // `r` from both tangent faces, strictly inside the kept material).
        // Below the limit only one path ever spans `va -> vb`, and its
        // corner is the cap's own corner, at distance `r*sqrt(2)` from the
        // center, always outside the circle. At the exact limit `r = S` the
        // consumed corner has collapsed onto the arc's endpoint vertices, so
        // *both* of the cap's two-edge paths span `va -> vb` and wiring order
        // alone would replace the kept side. Judge the candidate by the arc's
        // own circle instead: replace the path whose corner is outside it,
        // never the path through its center.
        if let Ok(arc_edge) = topo.edge(arc_eid) {
            let corner = topo.vertex(e0)?.point();
            let kept_side = match arc_edge.curve() {
                EdgeCurve::Circle(circle) => {
                    (corner - circle.center()).length() <= circle.radius() * (1.0 + 1e-6)
                }
                // A tilted cap's arc: the same test, in the ellipse's own axes.
                EdgeCurve::Ellipse(ellipse) => {
                    let d = corner - ellipse.center();
                    let (x, y) = (
                        d.dot(ellipse.u_axis()) / ellipse.semi_major(),
                        d.dot(ellipse.v_axis()) / ellipse.semi_minor(),
                    );
                    x.hypot(y) <= 1.0 + 1e-6
                }
                EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => false,
            };
            if kept_side {
                continue;
            }
        }
        let mut new_oes: Vec<OrientedEdge> = Vec::with_capacity(n - 1);
        for (k, oe) in oes.iter().enumerate() {
            if k == i {
                new_oes.push(OrientedEdge::new(arc_eid, fwd));
            } else if k != j {
                new_oes.push(*oe);
            }
        }
        return Ok(Some(new_oes));
    }
    Ok(None)
}

/// Adapter that provides [`ParametricSurface`] for a `FaceSurface::Plane`.
///
/// Planes store only a normal and signed distance `d`, with no parametric
/// frame.  This adapter builds an orthonormal UV frame from the normal so
/// that the walking engine can evaluate, project, and differentiate the
/// plane surface uniformly.
pub struct PlaneAdapter {
    /// Origin point on the plane (the point closest to the world origin).
    pub origin: Point3,
    /// U-direction tangent (unit vector in the plane).
    pub u_dir: Vec3,
    /// V-direction tangent (unit vector in the plane, orthogonal to `u_dir`).
    pub v_dir: Vec3,
    /// Outward-facing unit normal.
    pub norm: Vec3,
}

impl PlaneAdapter {
    /// Build a `PlaneAdapter` from a plane normal and signed distance.
    ///
    /// The UV frame is constructed by choosing a non-parallel reference vector
    /// and computing the cross products.
    #[must_use]
    pub fn from_normal_and_d(normal: Vec3, d: f64) -> Self {
        let origin = Point3::new(normal.x() * d, normal.y() * d, normal.z() * d);

        // Pick a reference vector that is not parallel to the normal.
        let ref_vec = if normal.x().abs() < 0.9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };

        let u_dir = normal
            .cross(ref_vec)
            .normalize()
            .unwrap_or(Vec3::new(1.0, 0.0, 0.0));
        let v_dir = normal
            .cross(u_dir)
            .normalize()
            .unwrap_or(Vec3::new(0.0, 1.0, 0.0));

        Self {
            origin,
            u_dir,
            v_dir,
            norm: normal,
        }
    }
}

impl ParametricSurface for PlaneAdapter {
    fn evaluate(&self, u: f64, v: f64) -> Point3 {
        self.origin + self.u_dir * u + self.v_dir * v
    }

    fn normal(&self, _u: f64, _v: f64) -> Vec3 {
        self.norm
    }

    fn project_point(&self, point: Point3) -> (f64, f64) {
        let d = point - self.origin;
        (d.dot(self.u_dir), d.dot(self.v_dir))
    }

    fn partial_u(&self, _u: f64, _v: f64) -> Vec3 {
        self.u_dir
    }

    fn partial_v(&self, _u: f64, _v: f64) -> Vec3 {
        self.v_dir
    }
}

/// A [`ParametricSurface`] view that negates the wrapped surface's normal.
///
/// The walking engine's blend constraint places the rolling-ball centre on the
/// `+normal` side of each surface (`centre = p + r·normal`), so the surfaces
/// must present their **inward** (toward-material) normals. `PlaneAdapter`
/// flips a plane via its stored normal, but analytic/NURBS surfaces have an
/// intrinsic outward normal that can't be re-oriented in place — wrapping one
/// here flips it so a fillet against a curved neighbour solves the internal
/// (material-side) branch instead of the external common-tangent one.
pub struct FlippedNormalSurface<'a> {
    inner: &'a dyn ParametricSurface,
}

impl<'a> FlippedNormalSurface<'a> {
    /// Wrap a surface so its normal is negated.
    #[must_use]
    pub const fn new(inner: &'a dyn ParametricSurface) -> Self {
        Self { inner }
    }
}

impl ParametricSurface for FlippedNormalSurface<'_> {
    fn evaluate(&self, u: f64, v: f64) -> Point3 {
        self.inner.evaluate(u, v)
    }

    fn normal(&self, u: f64, v: f64) -> Vec3 {
        -self.inner.normal(u, v)
    }

    fn project_point(&self, point: Point3) -> (f64, f64) {
        self.inner.project_point(point)
    }

    fn partial_u(&self, u: f64, v: f64) -> Vec3 {
        self.inner.partial_u(u, v)
    }

    fn partial_v(&self, u: f64, v: f64) -> Vec3 {
        self.inner.partial_v(u, v)
    }

    fn closed_u(&self) -> Option<(f64, f64)> {
        self.inner.closed_u()
    }

    fn closed_v(&self) -> Option<(f64, f64)> {
        self.inner.closed_v()
    }
}

/// Extract a `&dyn ParametricSurface` from a `FaceSurface`, or build a
/// `PlaneAdapter` for plane faces.
///
/// Returns `Ok(adapter)` for planes and `Err(face_id)` for unsupported types.
/// For analytic and NURBS surfaces that already implement `ParametricSurface`,
/// the reference is extracted directly and the adapter is unused.
///
/// # Usage pattern
///
/// ```ignore
/// let mut adapter = None;
/// let surf: &dyn ParametricSurface = surface_ref_or_adapter(&face_surface, &mut adapter);
/// ```
#[must_use]
pub fn surface_ref_or_adapter<'a>(
    surface: &'a FaceSurface,
    adapter_slot: &'a mut Option<PlaneAdapter>,
) -> &'a dyn ParametricSurface {
    // For Plane faces, we need to populate the adapter_slot first,
    // then return a reference to it. For all other variants, we can
    // return a reference directly to the surface inside FaceSurface.
    if let FaceSurface::Plane { normal, d } = surface {
        let adapter = adapter_slot.insert(PlaneAdapter::from_normal_and_d(*normal, *d));
        return adapter as &dyn ParametricSurface;
    }
    match surface {
        FaceSurface::Plane { .. } => {
            // Already handled above; this arm is unreachable.
            adapter_slot.insert(PlaneAdapter::from_normal_and_d(
                Vec3::new(0.0, 0.0, 1.0),
                0.0,
            )) as &dyn ParametricSurface
        }
        FaceSurface::Cylinder(c) => c as &dyn ParametricSurface,
        FaceSurface::Cone(c) => c as &dyn ParametricSurface,
        FaceSurface::Sphere(s) => s as &dyn ParametricSurface,
        FaceSurface::Torus(t) => t as &dyn ParametricSurface,
        FaceSurface::Nurbs(n) => n as &dyn ParametricSurface,
    }
}

/// The period of `surface` in v: the torus's, and a NURBS surface's that
/// closes round in v.
#[must_use]
pub fn face_v_period(surface: &FaceSurface) -> Option<f64> {
    match surface {
        FaceSurface::Torus(_) => Some(std::f64::consts::TAU),
        FaceSurface::Nurbs(nurbs) if nurbs.is_periodic_v() => {
            let (v0, v1) = nurbs.domain_v();
            (v1 > v0).then_some(v1 - v0)
        }
        FaceSurface::Plane { .. }
        | FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Nurbs(_) => None,
    }
}

/// The pcurve on `surface` of `curve` run from `start` to `end`, over the
/// curve's own parameters between them: one fraction of each span gives one
/// point. The image of the curve in the surface's parameters is read along
/// the curve, each point of it on a B-spline surface found from the one
/// before, across the surface's seams, and moved by whole turns into the
/// domain of a surface that closes within it, where the surface is read
/// (a B-spline surface runs on past its domain's ends, so it is not read
/// there, but for a curve's end that a file's decimals leave beside the
/// seam). Where that image is a straight line run at an even rate (a
/// circle round a cylinder's or a cone's axis), the pcurve is that line.
/// Elsewhere a cubic interpolates the image at more and more points, until
/// between them it lies within `FIT` times one more than the curve's size
/// of the curve itself, and as far again as the curve stands off the
/// surface, in pieces that meet at the curve's corners. `None` when no such
/// cubic comes within it, when the curve stands far off the surface, or,
/// unless `across_seam`, when the image runs across the end of such a
/// domain (a trim that cuts its contacts at the face's seam takes one that
/// does).
///
/// At a sphere's pole, where every u gives one point, u is free and the
/// curve's image jumps there. Each piece of the image ends at the pole with
/// the u its own run leads to, and the pcurve runs along the pole's line
/// from one to the other, over a span of parameter so short that the curve
/// moves less than a tenth of the fit in it.
#[must_use]
pub fn pcurve_along(
    surface: &FaceSurface,
    curve: &EdgeCurve,
    ends: (Point3, Point3),
    across_seam: bool,
) -> Option<brepkit_topology::pcurve::PCurve> {
    pcurve_along_within(surface, curve, ends, across_seam, 1000.0, false)
}

/// [`pcurve_along`] for a curve that may stand off the surface by up to
/// `spread` times the fit: 1e-7 of the curve's size and one more. With
/// `image`, a curve no cubic follows closely enough (a long fitted contact
/// whose image wanders by more than the fit) takes the polyline through its
/// image at the densest sampling, at the curve's own parameters, so it is
/// read along the curve at the same rate; a curve crossing a pole does not.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn pcurve_along_within(
    surface: &FaceSurface,
    curve: &EdgeCurve,
    (start, end): (Point3, Point3),
    across_seam: bool,
    spread: f64,
    image_fallback: bool,
) -> Option<brepkit_topology::pcurve::PCurve> {
    use brepkit_math::curves2d::{Curve2D, Line2D, NurbsCurve2D};
    use brepkit_math::madd::Madd;
    use brepkit_math::vec::Point2;
    use brepkit_topology::pcurve::PCurve;

    const FIT: f64 = 1e-7;
    const FIRST: u32 = 16;
    const LAST: u32 = 4096;
    // A curve off the surface by `off` (a walked contact between its
    // sections, or below the edge of its wall's surface) is matched by the
    // pcurve within `fit` and `off` more. Farther off than `spread` times
    // `fit` (for `pcurve_along`, 1e-4 of the curve's size and one more, as
    // far as the trimmer lets a contact stand off its face), the curve is
    // not on the surface.
    let periods = [
        crate::fillet_builder::face_u_period(surface),
        face_v_period(surface),
    ];
    let poles: Vec<Point3> = match surface {
        FaceSurface::Sphere(sphere) => [1.0, -1.0]
            .iter()
            .map(|&side| sphere.center() + sphere.z_axis() * (side * sphere.radius()))
            .collect(),
        FaceSurface::Plane { .. }
        | FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Torus(_)
        | FaceSurface::Nurbs(_) => Vec::new(),
    };
    let mut adapter = None;
    let support = surface_ref_or_adapter(surface, &mut adapter);
    let (t0, t1) = curve.domain_with_endpoints(start, end);
    let at = |f: f64| curve.evaluate_with_endpoints((t1 - t0).madd(f, t0), start, end);
    let samples: Vec<Point3> = (0..=FIRST)
        .map(|k| at(f64::from(k) / f64::from(FIRST)))
        .collect();
    // The tolerance scales with the curve's size, not with where it lies.
    let size = brepkit_math::aabb::Aabb3::try_from_points(samples.iter().copied())
        .map_or(0.0, |aabb| (aabb.max - aabb.min).length());
    let fit = FIT * (1.0 + size);
    let length: f64 = samples.windows(2).map(|w| (w[1] - w[0]).length()).sum();
    let on = |uv: Point2| {
        let (u, v) = crate::walker::wrap_params(support, uv.x(), uv.y());
        support.evaluate(u, v)
    };
    // A point of the curve lies on the surface beside the one before it, as
    // far off it: Newton from there finds its foot where a search of the
    // whole surface can miss it (a small part's B-spline wall).
    let project = |point: Point3, before: Option<((f64, f64), f64)>| -> (f64, f64) {
        if let (FaceSurface::Nurbs(nurbs), Some((seed, off))) = (surface, before)
            && let Ok(found) = brepkit_math::nurbs::projection::project_point_to_surface_from(
                nurbs,
                point,
                seed,
                1e-3 * fit,
            )
            && found.distance <= 2.0f64.madd(off, fit)
        {
            return (found.u, found.v);
        }
        support.project_point(point)
    };
    let crossings = pole_crossings(&at, &poles, fit);
    let at_pole = |f: f64| crossings.iter().any(|&c| (c - f).abs() <= 1e-9);
    let mut pieces: Vec<f64> = curve_corners(curve)
        .into_iter()
        .map(|t| (t - t0) / (t1 - t0))
        .chain(crossings.iter().copied())
        .filter(|f| *f > 1e-9 && *f < 1.0 - 1e-9)
        .collect();
    pieces.sort_by(f64::total_cmp);
    pieces.dedup_by(|a, b| (*a - *b).abs() <= 1e-9);
    pieces.insert(0, 0.0);
    pieces.push(1.0);
    let gap = 0.1 * fit / length.max(fit);
    if !crossings.is_empty()
        && pieces
            .windows(2)
            .any(|piece| piece[1] - piece[0] <= 2.0 * gap)
    {
        return None;
    }
    let mut steps = FIRST;
    let mut densest: Option<(Vec<f64>, Vec<Point2>)> = None;
    while steps <= LAST {
        let count = 2 * steps;
        let step = |k: u32| f64::from(k) / f64::from(count);
        let mut fractions = vec![0.0];
        for piece in pieces.windows(2) {
            fractions.extend((1..=count).map(|k| (piece[1] - piece[0]).madd(step(k), piece[0])));
        }
        let mut on_curve: Vec<Point3> = Vec::with_capacity(fractions.len());
        let mut image: Vec<Point2> = Vec::with_capacity(fractions.len());
        let mut before = None;
        let mut farthest: f64 = 0.0;
        for &f in &fractions {
            let point = at(f);
            let (mut u, mut v) = project(point, before);
            let off = (support.evaluate(u, v) - point).length();
            if off > spread * fit {
                return None;
            }
            farthest = farthest.max(off);
            before = Some(((u, v), off));
            if let Some(last) = image.last() {
                if at_pole(f) {
                    u = last.x();
                }
                for (value, (period, reference)) in [
                    (&mut u, (periods[0], last.x())),
                    (&mut v, (periods[1], last.y())),
                ] {
                    if let Some(period) = period {
                        *value -= period * ((*value - reference) / period).round();
                    }
                }
            }
            on_curve.push(point);
            image.push(Point2::new(u, v));
        }
        // A surface that closes round within its own domain (a B-spline
        // wall) gives the curve's points there only: the image, read on
        // across the seam, moves back by whole turns to lie in the domain.
        // An image that runs across the domain's end has no pcurve here,
        // unless the trim cuts the curve at the seam.
        for (axis, domain) in [(0, support.closed_u()), (1, support.closed_v())] {
            let Some((lo, hi)) = domain else {
                continue;
            };
            let period = hi - lo;
            let value = |p: &Point2| if axis == 0 { p.x() } else { p.y() };
            let by_value = |a: &&Point2, b: &&Point2| value(a).total_cmp(&value(b));
            let (Some(&least), Some(&most)) =
                (image.iter().min_by(by_value), image.iter().max_by(by_value))
            else {
                continue;
            };
            let slack = 1e-9 * period;
            let mut shift = period * ((value(&least) - lo + slack) / period).floor();
            // An end beside the seam counts as on it, whichever side of it a
            // file's decimals leave it on.
            let beside = |p: Point2, seam: f64| {
                let foot = if axis == 0 {
                    Point2::new(seam, p.y())
                } else {
                    Point2::new(p.x(), seam)
                };
                (value(&p) - seam).abs() <= 1e-3 * period
                    && (on(p) - on(foot)).length() <= crate::trimmer::BESIDE_SEAM
            };
            let seam = hi + shift;
            if value(&most) - seam > seam - value(&least) && beside(least, seam) {
                shift += period;
            }
            let end = hi + shift;
            if value(&most) > end + slack && !beside(most, end) && !across_seam {
                return None;
            }
            for p in &mut image {
                *p = if axis == 0 {
                    Point2::new(p.x() - shift, p.y())
                } else {
                    Point2::new(p.x(), p.y() - shift)
                };
            }
        }
        // The pcurve read through the surface must lie on the curve itself,
        // as near as the curve lies to the surface.
        let within_fit = fit + farthest;
        let near = |at: Point2, k: usize| (on(at) - on_curve[k]).length() <= within_fit;
        let (first, chord) = (image[0], image[image.len() - 1] - image[0]);
        if crossings.is_empty()
            && fractions
                .iter()
                .enumerate()
                .all(|(k, &f)| near(first + chord * f, k))
        {
            let line = Line2D::new(first, chord).ok()?;
            return Some(PCurve::new(Curve2D::Line(line), 0.0, chord.length()));
        }
        let params: Vec<f64> = (0..=steps)
            .map(|k| f64::from(k) / f64::from(steps))
            .collect();
        let flat = |p: Point3| Point2::new(p.x(), p.y());
        // A run's end at a pole takes the u its next three points lead to.
        let lead = |a: Point2, b: Point2, c: Point2, end: Point2| {
            Point2::new(3.0_f64.madd(a.x() - b.x(), c.x()), end.y())
        };
        let mut fits = Vec::with_capacity(pieces.len() - 1);
        let mut within = true;
        for (index, piece) in pieces.windows(2).enumerate() {
            let base = index * count as usize;
            let mut run = image[base..=base + count as usize].to_vec();
            let last = run.len() - 1;
            if at_pole(piece[0]) {
                run[0] = lead(run[1], run[2], run[3], run[0]);
            }
            if at_pole(piece[1]) {
                run[last] = lead(run[last - 1], run[last - 2], run[last - 3], run[last]);
            }
            let nodes: Vec<Point3> = run
                .iter()
                .step_by(2)
                .map(|uv| Point3::new(uv.x(), uv.y(), 0.0))
                .collect();
            let cubic = brepkit_math::nurbs::fitting::interpolate_at(&nodes, &params, 3).ok()?;
            within &= (1..count)
                .step_by(2)
                .all(|k| near(flat(cubic.evaluate(step(k))), base + k as usize));
            fits.push(cubic);
        }
        if within {
            let mut knots = vec![0.0; 4];
            let mut points: Vec<Point2> = Vec::new();
            for (index, (piece, cubic)) in pieces.windows(2).zip(&fits).enumerate() {
                // A run that ends at a pole inside the curve gives way, just
                // short of it, to the pole's line, which runs to the next
                // run's start.
                let next = fits
                    .get(index + 1)
                    .filter(|_| at_pole(piece[1]))
                    .and_then(|cubic| cubic.control_points().first().copied().map(flat));
                let end = if next.is_some() {
                    piece[1] - gap
                } else {
                    piece[1]
                };
                let inner = &cubic.knots()[4..cubic.knots().len() - 4];
                knots.extend(inner.iter().map(|&k| (end - piece[0]).madd(k, piece[0])));
                knots.extend(std::iter::repeat_n(end, 3));
                let skip = usize::from(index > 0);
                points.extend(cubic.control_points()[skip..].iter().copied().map(flat));
                if let (Some(to), Some(&from)) = (next, points.last()) {
                    let along = to - from;
                    points.extend([from + along * (1.0 / 3.0), from + along * (2.0 / 3.0), to]);
                    knots.extend(std::iter::repeat_n(piece[1], 3));
                }
            }
            knots.push(1.0);
            let weights = vec![1.0; points.len()];
            let pcurve = NurbsCurve2D::new(3, knots, points, weights).ok()?;
            return Some(PCurve::new(Curve2D::Nurbs(pcurve), 0.0, 1.0));
        }
        if image_fallback && steps * 2 > LAST {
            // Between two samples the image runs straight, and the curve need
            // not: a surface whose parameters bend there takes it off the
            // edge. It may stray by 1e-5 of the curve's size and one more.
            let between = fractions.windows(2).zip(image.windows(2)).all(|(f, uv)| {
                let point = at(0.5 * (f[0] + f[1]));
                (on(uv[0] + (uv[1] - uv[0]) * 0.5) - point).length() <= within_fit + 100.0 * fit
            });
            if between {
                densest = Some((fractions, image));
            }
        }
        steps *= 2;
    }
    let (fractions, image) = densest.filter(|_| crossings.is_empty())?;
    let weights = vec![1.0; image.len()];
    let mut knots = Vec::with_capacity(fractions.len() + 2);
    knots.push(0.0);
    knots.extend_from_slice(&fractions);
    knots.push(1.0);
    let pcurve = NurbsCurve2D::new(1, knots, image, weights).ok()?;
    Some(PCurve::new(Curve2D::Nurbs(pcurve), 0.0, 1.0))
}

/// The fractions of the run of `at` over 0 to 1 where it passes within
/// `within` of one of `poles`.
fn pole_crossings(at: &dyn Fn(f64) -> Point3, poles: &[Point3], within: f64) -> Vec<f64> {
    const SAMPLES: u32 = 256;
    let mut found = Vec::new();
    for &pole in poles {
        let gap = |f: f64| (at(f) - pole).length();
        let mut nearest = (0.0, f64::INFINITY);
        for k in 0..=SAMPLES {
            let f = f64::from(k) / f64::from(SAMPLES);
            let d = gap(f);
            if d < nearest.1 {
                nearest = (f, d);
            }
        }
        let step = 1.0 / f64::from(SAMPLES);
        let (mut lo, mut hi) = ((nearest.0 - step).max(0.0), (nearest.0 + step).min(1.0));
        for _ in 0..200 {
            let third = (hi - lo) / 3.0;
            if gap(lo + third) < gap(hi - third) {
                hi -= third;
            } else {
                lo += third;
            }
        }
        let f = f64::midpoint(lo, hi);
        if gap(f) <= within {
            found.push(f);
        }
    }
    found
}

/// The parameters of `curve` where it may turn a corner: the knots of a
/// NURBS curve that reach its degree in number, inside its domain.
fn curve_corners(curve: &EdgeCurve) -> Vec<f64> {
    let EdgeCurve::NurbsCurve(nurbs) = curve else {
        return Vec::new();
    };
    let (d0, d1) = nurbs.domain();
    let same = 1e-12 * (d1 - d0).abs();
    let knots = nurbs.knots();
    let mut found = Vec::new();
    let mut i = 0;
    while i < knots.len() {
        let knot = knots[i];
        let run = knots[i..]
            .iter()
            .take_while(|&&k| (k - knot).abs() <= same)
            .count();
        if run >= nurbs.degree() && knot - d0 > same && d1 - knot > same {
            found.push(knot);
        }
        i += run;
    }
    found
}

struct SolidGraph {
    solid_id: SolidId,
    shell_ids: Vec<ShellId>,
    face_ids: Vec<FaceId>,
    wire_ids: Vec<WireId>,
    edge_ids: Vec<EdgeId>,
    vertex_ids: Vec<VertexId>,
    pcurves: Vec<(EdgeId, FaceId, brepkit_topology::pcurve::PCurve)>,
}

impl SolidGraph {
    fn capture(topo: &Topology, solid: SolidId) -> Result<Self, BlendError> {
        let source = topo.solid(solid)?;
        let mut shell_ids = vec![source.outer_shell()];
        shell_ids.extend_from_slice(source.inner_shells());
        shell_ids.sort_unstable();
        shell_ids.dedup();

        let mut face_ids = Vec::new();
        let mut seen_faces = HashSet::new();
        for &shell_id in &shell_ids {
            for &face_id in topo.shell(shell_id)?.faces() {
                if seen_faces.insert(face_id) {
                    face_ids.push(face_id);
                }
            }
        }

        let mut wire_ids = Vec::new();
        let mut seen_wires = HashSet::new();
        for &face_id in &face_ids {
            let face = topo.face(face_id)?;
            for wire_id in
                std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
            {
                if seen_wires.insert(wire_id) {
                    wire_ids.push(wire_id);
                }
            }
        }

        let mut edge_ids = Vec::new();
        let mut seen_edges = HashSet::new();
        for &wire_id in &wire_ids {
            for oriented_edge in topo.wire(wire_id)?.edges() {
                if seen_edges.insert(oriented_edge.edge()) {
                    edge_ids.push(oriented_edge.edge());
                }
            }
        }

        let mut vertex_ids = Vec::new();
        let mut seen_vertices = HashSet::new();
        for &edge_id in &edge_ids {
            let edge = topo.edge(edge_id)?;
            for vertex_id in [edge.start(), edge.end()] {
                if seen_vertices.insert(vertex_id) {
                    vertex_ids.push(vertex_id);
                }
            }
        }

        let mut pcurves = Vec::new();
        for &face_id in &face_ids {
            for (edge_id, pcurve) in topo.pcurves().pcurves_for_face(face_id) {
                if seen_edges.contains(&edge_id) {
                    pcurves.push((edge_id, face_id, pcurve.clone()));
                }
            }
        }

        Ok(Self {
            solid_id: solid,
            shell_ids,
            face_ids,
            wire_ids,
            edge_ids,
            vertex_ids,
            pcurves,
        })
    }
}
/// A solid's whole graph as it stood, put back after a builder edits it
/// in place, so the caller's solid comes through unchanged.
pub struct SolidSnapshot {
    graph: SolidGraph,
    vertices: Vec<Vertex>,
    edges: Vec<Edge>,
    wires: Vec<Wire>,
    faces: Vec<Face>,
    shells: Vec<Shell>,
    solid: Solid,
}

impl SolidSnapshot {
    /// Record every entity of `solid`'s shells.
    ///
    /// # Errors
    ///
    /// Returns [`BlendError`] if a topology lookup fails.
    pub fn capture(topo: &Topology, solid: SolidId) -> Result<Self, BlendError> {
        let graph = SolidGraph::capture(topo, solid)?;
        let vertices = graph
            .vertex_ids
            .iter()
            .map(|&id| topo.vertex(id).cloned())
            .collect::<Result<_, _>>()?;
        let edges = graph
            .edge_ids
            .iter()
            .map(|&id| topo.edge(id).cloned())
            .collect::<Result<_, _>>()?;
        let wires = graph
            .wire_ids
            .iter()
            .map(|&id| topo.wire(id).cloned())
            .collect::<Result<_, _>>()?;
        let faces = graph
            .face_ids
            .iter()
            .map(|&id| topo.face(id).cloned())
            .collect::<Result<_, _>>()?;
        let shells = graph
            .shell_ids
            .iter()
            .map(|&id| topo.shell(id).cloned())
            .collect::<Result<_, _>>()?;
        let solid = topo.solid(solid)?.clone();
        Ok(Self {
            graph,
            vertices,
            edges,
            wires,
            faces,
            shells,
            solid,
        })
    }

    /// Put the recorded entities back as they were.
    ///
    /// # Errors
    ///
    /// Returns [`BlendError`] if a topology lookup fails.
    pub fn restore(&self, topo: &mut Topology) -> Result<(), BlendError> {
        for (&id, value) in self.graph.vertex_ids.iter().zip(&self.vertices) {
            *topo.vertex_mut(id)? = value.clone();
        }
        for (&id, value) in self.graph.edge_ids.iter().zip(&self.edges) {
            *topo.edge_mut(id)? = value.clone();
        }
        for (&id, value) in self.graph.wire_ids.iter().zip(&self.wires) {
            *topo.wire_mut(id)? = value.clone();
        }
        for (&id, value) in self.graph.face_ids.iter().zip(&self.faces) {
            *topo.face_mut(id)? = value.clone();
        }
        for (&id, value) in self.graph.shell_ids.iter().zip(&self.shells) {
            *topo.shell_mut(id)? = value.clone();
        }
        *topo.solid_mut(self.graph.solid_id)? = self.solid.clone();

        topo.pcurves_mut().remove_between(
            &self.graph.edge_ids.iter().copied().collect(),
            &self.graph.face_ids.iter().copied().collect(),
        );
        for (edge_id, face_id, pcurve) in &self.graph.pcurves {
            topo.pcurves_mut().set(*edge_id, *face_id, pcurve.clone());
        }
        Ok(())
    }
    /// Clone source faces that the result shell still references before the
    /// source graph is restored. Trimming propagates boundary splits through
    /// every wire using the split edge, so a result that carries an
    /// untrimmed source face must retain that face's current wire while the
    /// original face and wire are put back for the caller.
    pub fn clone_result_source_faces(
        &self,
        topo: &mut Topology,
        result_solid: SolidId,
    ) -> Result<(), BlendError> {
        if result_solid == self.graph.solid_id {
            return Ok(());
        }

        let shell_id = topo.solid(result_solid)?.outer_shell();
        let result_faces = topo.shell(shell_id)?.faces().to_vec();
        let source_faces: HashSet<FaceId> = self.graph.face_ids.iter().copied().collect();
        let mut replacements = std::collections::HashMap::new();

        for face_id in result_faces {
            if !source_faces.contains(&face_id) || replacements.contains_key(&face_id) {
                continue;
            }

            let source_face = topo.face(face_id)?.clone();
            let source_wires: Vec<WireId> = std::iter::once(source_face.outer_wire())
                .chain(source_face.inner_wires().iter().copied())
                .collect();
            let wire_ids: Vec<WireId> = source_wires
                .iter()
                .map(|&wire_id| topo.wire(wire_id).cloned())
                .collect::<Result<Vec<Wire>, _>>()?
                .into_iter()
                .map(|wire| topo.add_wire(wire))
                .collect();
            let (&outer_wire, inner_wires) =
                wire_ids
                    .split_first()
                    .ok_or(brepkit_topology::TopologyError::Empty {
                        entity: "face wires",
                    })?;

            let mut replacement = Face::new(
                outer_wire,
                inner_wires.to_vec(),
                source_face.surface().clone(),
            );
            replacement.set_reversed(source_face.is_reversed());
            let replacement_id = topo.add_face(replacement);

            let pcurves: Vec<(EdgeId, brepkit_topology::pcurve::PCurve)> = topo
                .pcurves()
                .pcurves_for_face(face_id)
                .into_iter()
                .map(|(edge_id, pcurve)| (edge_id, pcurve.clone()))
                .collect();
            for (edge_id, pcurve) in pcurves {
                topo.pcurves_mut().set(edge_id, replacement_id, pcurve);
            }
            replacements.insert(face_id, replacement_id);
        }

        let shell = topo.shell_mut(shell_id)?;
        for face_id in shell.faces_mut() {
            if let Some(&replacement_id) = replacements.get(face_id) {
                *face_id = replacement_id;
            }
        }
        Ok(())
    }
}

/// Copies of `shells` sharing no vertex, edge, wire or face with them,
/// their pcurves carried over: a result given an input's shells as they
/// are would move with the input under an in-place transform of either.
///
/// # Errors
///
/// Returns [`BlendError`] if a topology lookup fails.
pub fn copy_shells(topo: &mut Topology, shells: &[ShellId]) -> Result<Vec<ShellId>, BlendError> {
    let mut vertices: std::collections::HashMap<VertexId, VertexId> =
        std::collections::HashMap::new();
    let mut edges: std::collections::HashMap<EdgeId, EdgeId> = std::collections::HashMap::new();
    let mut wires: std::collections::HashMap<WireId, WireId> = std::collections::HashMap::new();
    let mut copies = Vec::with_capacity(shells.len());
    for &shell in shells {
        let mut faces = Vec::new();
        for face_id in topo.shell(shell)?.faces().to_vec() {
            let face = topo.face(face_id)?.clone();
            let mut face_wires = Vec::new();
            for wire_id in
                std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
            {
                if let Some(&copy) = wires.get(&wire_id) {
                    face_wires.push(copy);
                    continue;
                }
                let wire = topo.wire(wire_id)?.clone();
                let mut oriented = Vec::with_capacity(wire.edges().len());
                for oe in wire.edges() {
                    let copy = if let Some(&copy) = edges.get(&oe.edge()) {
                        copy
                    } else {
                        let mut edge = topo.edge(oe.edge())?.clone();
                        for (vertex, set) in [(edge.start(), true), (edge.end(), false)] {
                            let copy = if let Some(&copy) = vertices.get(&vertex) {
                                copy
                            } else {
                                let v = topo.vertex(vertex)?.clone();
                                let copy = topo.add_vertex(v);
                                vertices.insert(vertex, copy);
                                copy
                            };
                            if set {
                                edge.set_start(copy);
                            } else {
                                edge.set_end(copy);
                            }
                        }
                        let copy = topo.add_edge(edge);
                        edges.insert(oe.edge(), copy);
                        copy
                    };
                    oriented.push(OrientedEdge::new(copy, oe.is_forward()));
                }
                let copy = topo.add_wire(Wire::new(oriented, wire.is_closed())?);
                wires.insert(wire_id, copy);
                face_wires.push(copy);
            }
            let (&outer, inner) =
                face_wires
                    .split_first()
                    .ok_or(brepkit_topology::TopologyError::Empty {
                        entity: "face wires",
                    })?;
            let mut copy = Face::new(outer, inner.to_vec(), face.surface().clone());
            copy.set_reversed(face.is_reversed());
            let copy_id = topo.add_face(copy);
            let pcurves: Vec<(EdgeId, brepkit_topology::pcurve::PCurve)> = topo
                .pcurves()
                .pcurves_for_face(face_id)
                .into_iter()
                .map(|(edge, pcurve)| (edge, pcurve.clone()))
                .collect();
            for (edge, pcurve) in pcurves {
                if let Some(&copy) = edges.get(&edge) {
                    topo.pcurves_mut().set(copy, copy_id, pcurve);
                }
            }
            faces.push(copy_id);
        }
        copies.push(topo.add_shell(Shell::new(faces)?));
    }
    Ok(copies)
}

/// The direction from the middle of `edge` into `face`, across it in the
/// face's tangent plane: the left of the edge as the face's wire runs along
/// it. `None` when no wire of the face runs along the edge or the direction
/// degenerates.
pub fn into_face_from_edge(
    topo: &Topology,
    face: FaceId,
    edge: EdgeId,
) -> Result<Option<Vec3>, BlendError> {
    into_face_along_edge(topo, face, edge, 0.5)
}

/// The direction [`into_face_from_edge`] gives, at the fraction `at` of the
/// way along the edge from its stored start.
pub fn into_face_along_edge(
    topo: &Topology,
    face: FaceId,
    edge: EdgeId,
    at: f64,
) -> Result<Option<Vec3>, BlendError> {
    let f = topo.face(face)?;
    let mut forward = None;
    for wid in std::iter::once(f.outer_wire()).chain(f.inner_wires().iter().copied()) {
        if let Some(oe) = topo.wire(wid)?.edges().iter().find(|oe| oe.edge() == edge) {
            forward = Some(oe.is_forward());
            break;
        }
    }
    let Some(forward) = forward else {
        return Ok(None);
    };
    let e = topo.edge(edge)?;
    let (ps, pe) = (
        topo.vertex(e.start())?.point(),
        topo.vertex(e.end())?.point(),
    );
    let (t0, t1) = e.curve().domain_with_endpoints(ps, pe);
    let t = (t1 - t0).madd(at, t0);
    let point = e.curve().evaluate_with_endpoints(t, ps, pe);
    // The curve's derivative runs backward along an edge whose domain runs down.
    let mut along = e.curve().tangent_with_endpoints(t, ps, pe);
    if (t1 < t0) == forward {
        along = -along;
    }
    // A wire winds about its surface's normal, and a reversed face flips
    // both, so the face lies on the left about the surface normal either way.
    let surface = f.surface();
    let (u, v) = surface.project_point(point).unwrap_or((0.0, 0.0));
    Ok(surface.normal(u, v).cross(along).normalize().ok())
}

/// Whether the hole `hole` of the plane face `face` is the foot of a boss:
/// every other face on its edges stands up from the plane, none of it below.
pub fn is_boss_foot(
    topo: &Topology,
    face: FaceId,
    hole: brepkit_topology::wire::WireId,
) -> Result<bool, BlendError> {
    const SAMPLES: u32 = 32;
    const BELOW: f64 = 1e-5;
    let Some(out) = topo.face(face)?.effective_plane_normal() else {
        return Ok(false);
    };
    let edges = topo.wire(hole)?.edges();
    let Some(first) = edges.first() else {
        return Ok(false);
    };
    let origin = topo.vertex(topo.edge(first.edge())?.start())?.point();
    for oe in edges {
        let mut stands = false;
        for beside in topo.faces_of_edge(oe.edge()) {
            if beside == face {
                continue;
            }
            for wall_edge in topo.wire(topo.face(beside)?.outer_wire())?.edges() {
                let edge = topo.edge(wall_edge.edge())?;
                let a = topo.vertex(edge.start())?.point();
                let b = topo.vertex(edge.end())?.point();
                let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                for k in 0..=SAMPLES {
                    let t = t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES);
                    let p = edge.curve().evaluate_with_endpoints(t, a, b);
                    let height = (p - origin).dot(out);
                    if height < -BELOW {
                        return Ok(false);
                    }
                    stands |= height > BELOW;
                }
            }
        }
        if !stands {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The closed curve `curve` starting at its parameter `t`: its run from `t`
/// to its end, then from its start to `t`, joined where the curve closes.
///
/// # Errors
///
/// Returns an error where the curve cannot be split there.
pub fn rotated(
    curve: &brepkit_math::nurbs::curve::NurbsCurve,
    t: f64,
) -> Result<brepkit_math::nurbs::curve::NurbsCurve, BlendError> {
    let (t0, t1) = curve.domain();
    if t - t0 <= 1e-12 * (t1 - t0) || t1 - t <= 1e-12 * (t1 - t0) {
        return Ok(curve.clone());
    }
    Ok(brepkit_math::nurbs::knot_ops::closed_curve_span(
        curve, t, t,
    )?)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_topology::edge::EdgeCurve;
    use brepkit_topology::face::FaceSurface;
    use brepkit_topology::vertex::Vertex;

    /// A quarter section of radius 2 about `center` in the plane `y = 0`,
    /// from `+x` to `+z`.
    fn quarter_section(center: Point3) -> crate::section::CircSection {
        crate::section::CircSection {
            p1: center + Vec3::new(2.0, 0.0, 0.0),
            p2: center + Vec3::new(0.0, 0.0, 2.0),
            center,
            radius: 2.0,
            uv1: (0.0, 0.0),
            uv2: (0.0, 0.0),
            t: 0.0,
        }
    }

    /// The point `f` of the way along `curve` from `a` to `b`, and its
    /// distance from `center`.
    fn along(curve: &EdgeCurve, a: Point3, b: Point3, f: f64, center: Point3) -> f64 {
        let (t0, t1) = curve.domain_with_endpoints(a, b);
        (curve.evaluate_with_endpoints((t1 - t0).madd(f, t0), a, b) - center).length()
    }

    /// A closed curve whose knots run on past its ends, as a file may hold
    /// it, started elsewhere is the same curve all along.
    #[test]
    fn a_closed_curve_with_knots_past_its_ends_starts_elsewhere() {
        for p in 1..=4_usize {
            let n = 7;
            let point = |k: usize| {
                let turn = std::f64::consts::TAU * (k % n) as f64 / n as f64;
                Point3::new(5.0 * turn.cos(), 3.0 * turn.sin(), (2.0 * turn).sin())
            };
            let curve = brepkit_math::nurbs::curve::NurbsCurve::new(
                p,
                (0..=n + 2 * p).map(|k| k as f64).collect(),
                (0..n + p).map(point).collect(),
                (0..n + p).map(|k| 1.0 + 0.1 * (k % n) as f64).collect(),
            )
            .unwrap();
            let (t0, t1) = curve.domain();
            for share in [0.05, 0.3, 3.0 / 7.0, 0.9] {
                let t = (t1 - t0).madd(share, t0);
                let turned = rotated(&curve, t).unwrap();
                let (s0, s1) = turned.domain();
                assert!((s0 - t).abs() < 1e-12 && (s1 - t - (t1 - t0)).abs() < 1e-12);
                for k in 0..=64 {
                    let s = (s1 - s0).madd(f64::from(k) / 64.0, s0);
                    let on = if s > t1 { s - (t1 - t0) } else { s };
                    let off = (turned.evaluate(s) - curve.evaluate(on)).length();
                    assert!(off < 1e-11, "degree {p}, from {share}: {off:e} off at {k}");
                }
            }
        }
    }

    /// A plane square to a cylinder cuts it in a circle, whichever two of the
    /// circle's points the arc runs between, and a tilted one in an ellipse.
    #[test]
    fn a_cylinders_section_arc_holds_its_own_ends() {
        let cylinder = brepkit_math::surfaces::CylindricalSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2.0,
        )
        .unwrap();
        let square = Vec3::new(0.0, 0.0, 1.0);
        let (a, b) = (Point3::new(2.0, 0.0, 3.0), Point3::new(0.0, 2.0, 3.0));
        let circle = cylinder_plane_arc(&cylinder, square, 3.0, a, b);
        assert!(matches!(circle, Some(EdgeCurve::Circle(_))));

        let tilted = Vec3::new(0.6, 0.0, 0.8);
        let at = |x: f64, y: f64| Point3::new(x, y, (3.0 - 0.6 * x) / 0.8);
        let (a, b) = (at(2.0, 0.0), at(0.0, 2.0));
        let ellipse = cylinder_plane_arc(&cylinder, tilted, 3.0, a, b);
        assert!(matches!(ellipse, Some(EdgeCurve::Ellipse(_))));

        let off = Point3::new(1.0, 0.0, 3.0);
        assert!(cylinder_plane_arc(&cylinder, square, 3.0, off, b).is_none());
    }

    #[test]
    fn a_walked_bands_seam_is_its_sections_arc() {
        let far = quarter_section(Point3::new(9.0, 9.0, 9.0));
        let near = quarter_section(Point3::new(1.0, 0.0, 1.0));
        let (a, b) = (near.p1, near.p2);
        let surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let curve = seam_curve(&surface, &[far, near.clone()], a, b);
        assert!(
            matches!(curve, EdgeCurve::Circle(_)),
            "{}",
            curve.type_tag()
        );
        for f in [0.25, 0.5, 0.75] {
            assert!((along(&curve, a, b, f, near.center) - 2.0).abs() < 1e-9);
        }
        // The shorter arc: a quarter turn, its middle toward the corner.
        let (t0, t1) = curve.domain_with_endpoints(a, b);
        assert!(((t1 - t0).abs() - std::f64::consts::FRAC_PI_2).abs() < 1e-9);
    }

    #[test]
    fn a_torus_bands_seam_is_its_tube_circle() {
        let torus =
            brepkit_math::surfaces::ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 5.0, 2.0)
                .unwrap();
        let (a, b) = (Point3::new(7.0, 0.0, 0.0), Point3::new(5.0, 0.0, 2.0));
        let curve = seam_curve(&FaceSurface::Torus(torus), &[], a, b);
        assert!(
            matches!(curve, EdgeCurve::Circle(_)),
            "{}",
            curve.type_tag()
        );
        for f in [0.25, 0.5, 0.75] {
            assert!((along(&curve, a, b, f, Point3::new(5.0, 0.0, 0.0)) - 2.0).abs() < 1e-9);
        }
    }

    #[test]
    fn a_seam_no_section_passes_through_stays_a_line() {
        let section = quarter_section(Point3::new(0.0, 0.0, 0.0));
        let surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let (a, b) = (Point3::new(3.0, 0.0, 0.0), Point3::new(0.0, 0.0, 3.0));
        assert!(matches!(
            seam_curve(&surface, &[section], a, b),
            EdgeCurve::Line
        ));
    }

    #[test]
    fn registry_faces_reuse_edges_without_geometric_welding() {
        let mut topo = Topology::new();
        let vertices = [
            topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7)),
            topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), 1e-7)),
            topo.add_vertex(Vertex::new(Point3::new(1.0, 1.0, 0.0), 1e-7)),
            topo.add_vertex(Vertex::new(Point3::new(0.0, 1.0, 0.0), 1e-7)),
        ];
        let mut registry = crate::boundary_registry::BoundaryRegistry::new();
        let mut handles = Vec::new();
        for (index, pair) in [(0, 1), (1, 2), (2, 3), (3, 0)].into_iter().enumerate() {
            handles.push(
                registry
                    .register(
                        crate::boundary_registry::BoundaryKey::contact(0, index, 0),
                        crate::boundary_registry::PlannedVertex::new(vertices[pair.0]),
                        crate::boundary_registry::PlannedVertex::new(vertices[pair.1]),
                        EdgeCurve::Line,
                        (0.0, 1.0),
                        [
                            crate::boundary_registry::BoundaryOwner::planned("face A", true),
                            crate::boundary_registry::BoundaryOwner::planned("face B", false),
                        ],
                    )
                    .unwrap(),
            );
        }
        let face_a = create_face_from_registry(
            &mut topo,
            &mut registry,
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
            &handles
                .iter()
                .map(|&handle| (handle, 0))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let face_b = create_face_from_registry(
            &mut topo,
            &mut registry,
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, -1.0),
                d: 0.0,
            },
            &handles
                .iter()
                .rev()
                .map(|&handle| (handle, 1))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        for &handle in &handles {
            registry.set_owner_face(handle, 0, face_a).unwrap();
            registry.set_owner_face(handle, 1, face_b).unwrap();
        }
        registry.preassembly_audit().unwrap();
        let report = registry
            .postassembly_audit(&topo, &[face_a, face_b])
            .unwrap();
        assert_eq!(report.len(), handles.len());
        assert!(report.iter().all(|incidence| incidence.uses == 2));
        assert!(report.iter().all(|incidence| incidence.key.is_some()));
    }

    /// The arc of the ellipse where the plane `z = 4 + 0.3 y` cuts a
    /// cylinder of radius 2, from 30 to 150 degrees round the axis, with
    /// both moved `shift` along x: how far its pcurve on the cylinder
    /// strays from it, and whether that pcurve is a line.
    fn ellipse_arc_pcurve(shift: f64) -> (f64, bool) {
        use brepkit_math::curves2d::Curve2D;
        use brepkit_math::surfaces::CylindricalSurface;
        let cylinder =
            CylindricalSurface::new(Point3::new(shift, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0)
                .unwrap();
        let root3 = 3.0_f64.sqrt();
        // The arc is the image of a circle's third under an affine map,
        // so it is exact as a rational quadratic.
        let contact = brepkit_math::nurbs::curve::NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(shift + root3, 1.0, 4.3),
                Point3::new(shift, 4.0, 5.2),
                Point3::new(shift - root3, 1.0, 4.3),
            ],
            vec![1.0, 0.5, 1.0],
        )
        .unwrap();
        let ends = (contact.evaluate(0.0), contact.evaluate(1.0));
        let curve = EdgeCurve::NurbsCurve(contact.clone());
        let pcurve = pcurve_along(
            &FaceSurface::Cylinder(cylinder.clone()),
            &curve,
            ends,
            false,
        )
        .unwrap();
        let (t0, t1) = (pcurve.t_start(), pcurve.t_end());
        let worst = (0..=200)
            .map(|k| {
                let f = f64::from(k) / 200.0;
                let uv = pcurve.evaluate(t0 + (t1 - t0) * f);
                (ParametricSurface::evaluate(&cylinder, uv.x(), uv.y()) - contact.evaluate(f))
                    .length()
            })
            .fold(0.0_f64, f64::max);
        (worst, matches!(pcurve.curve(), Curve2D::Line(_)))
    }

    /// A closed contact on a ball that starts and ends at one of the ball's
    /// poles: both of its ends take the u their runs lead to, and its
    /// pcurve follows it.
    #[test]
    fn a_closed_contact_from_a_pole_back_to_it_has_a_pcurve() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::SphericalSurface;
        let (radius, a) = (2.0, 0.22244_f64);
        let pole = Vec3::new(a.cos(), 0.0, a.sin());
        let ball = SphericalSurface::with_axis(Point3::new(0.0, 0.0, 0.0), radius, pole).unwrap();
        let poles = [
            Point3::new(0.0, 0.0, 0.0) + pole * radius,
            Point3::new(0.0, 0.0, 0.0) - pole * radius,
        ];
        let circle = Circle3D::new(
            Point3::new(0.0, 0.0, radius * a.sin()),
            Vec3::new(0.0, 0.0, 1.0),
            radius * a.cos(),
        )
        .unwrap();
        let start = poles[0];
        let curve = EdgeCurve::Circle(circle);
        let pcurve = pcurve_along(
            &FaceSurface::Sphere(ball.clone()),
            &curve,
            (start, start),
            false,
        )
        .expect("a pcurve");
        let (t0, t1) = curve.domain_with_endpoints(start, start);
        let (p0, p1) = (pcurve.t_start(), pcurve.t_end());
        let worst = (0..=400)
            .map(|k| {
                let f = f64::from(k) / 400.0;
                let uv = pcurve.evaluate(p0 + (p1 - p0) * f);
                let on_curve = curve.evaluate_with_endpoints(t0 + (t1 - t0) * f, start, start);
                (ParametricSurface::evaluate(&ball, uv.x(), uv.y()) - on_curve).length()
            })
            .fold(0.0_f64, f64::max);
        assert!(worst < 1e-6, "the pcurve strays {worst} off the contact");
    }

    /// The fit's tolerance follows the size of the contact, not where it
    /// lies: 1e7 from the origin, the pcurve comes as close as at the origin.
    #[test]
    fn pcurve_along_fits_as_closely_far_from_the_origin() {
        let (near, near_line) = ellipse_arc_pcurve(0.0);
        let (far, far_line) = ellipse_arc_pcurve(1e7);
        assert!(!near_line && !far_line, "a line for a curved image");
        assert!(near < 1e-6, "{near} off at the origin");
        assert!(far < 1e-6, "{far} off 1e7 from the origin");
    }
}
