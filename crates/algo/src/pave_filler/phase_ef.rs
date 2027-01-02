//! Phase EF: Edge-face intersection detection.
//!
//! For each (edge, face) pair across solids, finds points where the
//! edge crosses or touches the face surface. Records EF interferences
//! and adds extra paves to the edge for later splitting.

use brepkit_math::madd::Madd;
use std::collections::HashSet;

use crate::builder::classify_2d::{distance_to_polygon_boundary, point_in_polygon_2d};
use crate::builder::plane_frame::PlaneFrame;
use crate::ds::{GfaArena, Interference, Pave};
use crate::error::AlgoError;
use brepkit_math::aabb::Aabb3;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point2, Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::planar::PlanarRegion;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;

use super::helpers::{add_pave_to_edge, find_nearby_pave_vertex as find_nearby_vertex};

/// Number of samples along each edge for sign-change detection.
const N_SAMPLES: usize = 64;

/// Number of samples per boundary edge for face containment polygons.
const N_BOUNDARY_SAMPLES: usize = 32;

/// Detect edge-face intersections between the two solids.
///
/// Checks edges of A against faces of B, and edges of B against
/// faces of A. When an edge crosses a face surface (within tolerance),
/// an EF interference is recorded and an extra pave is added to the
/// edge's pave block.
///
/// # Errors
///
/// Returns [`AlgoError`] if any topology lookup fails.
pub fn perform(
    topo: &mut Topology,
    solid_a: SolidId,
    solid_b: SolidId,
    tol: Tolerance,
    arena: &mut GfaArena,
) -> Result<(), AlgoError> {
    let bbox_a = crate::classifier::compute_solid_bbox(topo, solid_a)?;
    let bbox_b = crate::classifier::compute_solid_bbox(topo, solid_b)?;
    if !bbox_a
        .expanded(tol.linear)
        .intersects(bbox_b.expanded(tol.linear))
    {
        log::debug!("EF: solids are disjoint, skipping");
        return Ok(());
    }

    let edges_a = brepkit_topology::explorer::solid_edges(topo, solid_a)?;
    let edges_b = brepkit_topology::explorer::solid_edges(topo, solid_b)?;
    let faces_a = brepkit_topology::explorer::solid_faces(topo, solid_a)?;
    let faces_b = brepkit_topology::explorer::solid_faces(topo, solid_b)?;

    // Collect face boundary edge sets to skip edges that are already
    // on the face boundary.
    let face_boundary_edges_b = collect_face_boundary_edges(topo, &faces_b)?;
    let face_boundary_edges_a = collect_face_boundary_edges(topo, &faces_a)?;

    check_edge_face_pairs(
        topo,
        &edges_a,
        (&faces_a, &face_boundary_edges_a),
        &faces_b,
        &face_boundary_edges_b,
        tol,
        arena,
    )?;
    check_edge_face_pairs(
        topo,
        &edges_b,
        (&faces_b, &face_boundary_edges_b),
        &faces_a,
        &face_boundary_edges_a,
        tol,
        arena,
    )?;

    Ok(())
}

/// Collect the set of boundary edge IDs for each face.
fn collect_face_boundary_edges(
    topo: &Topology,
    faces: &[FaceId],
) -> Result<Vec<HashSet<EdgeId>>, AlgoError> {
    let mut result = Vec::with_capacity(faces.len());
    for &fid in faces {
        let edges = brepkit_topology::explorer::face_edges(topo, fid)?;
        result.push(edges.into_iter().collect());
    }
    Ok(result)
}

/// Spatial containment test for a face, built from sampled boundary edges.
///
/// Surface crossings are found against infinite surfaces; this rejects
/// crossing points that lie outside the trimmed face region.
struct FaceContainment {
    bbox: Aabb3,
    planar: Option<PlanarContainment>,
}

struct PlanarContainment {
    frame: PlaneFrame,
    polygon: Vec<Point2>,
    /// The face's inner wires, sampled as the outer one is.
    holes: Vec<Vec<Point2>>,
    margin: f64,
    /// The outer wire read on its own lines, arcs and NURBS pieces, in
    /// `frame`. The polygon cuts inside each arc by up to a chord's
    /// sagitta, and the margin that covers that reaches up to twice the
    /// sagitta past the arc: 2.4 on a whole circle of radius 249.25.
    outer: Option<PlanarRegion>,
    /// A point this near the outer wire lies on it.
    near: f64,
}

impl PlanarContainment {
    /// Whether `p`, in the face's plane, lies in the face, and whether it
    /// lies within `near` of the face's boundary, which the sampled loops
    /// stand off by up to the margin.
    fn reads(&self, p: Point3, near: f64) -> (bool, bool) {
        let q = self.frame.project(p);
        let inside = point_in_polygon_2d(q, &self.polygon)
            && !self.holes.iter().any(|hole| point_in_polygon_2d(q, hole));
        let close = std::iter::once(&self.polygon)
            .chain(&self.holes)
            .any(|ring| distance_to_polygon_boundary(q, ring) <= near + self.margin);
        (inside, close)
    }
}

impl FaceContainment {
    fn accepts(&self, pt: Point3) -> bool {
        if !self.bbox.contains_point(pt) {
            return false;
        }
        let Some(planar) = &self.planar else {
            return true;
        };
        let p2 = planar.frame.project(pt);
        if let Some(inside) = planar
            .outer
            .as_ref()
            .and_then(|outer| outer.side(p2, planar.near))
        {
            return inside;
        }
        point_in_polygon_2d(p2, &planar.polygon)
            || distance_to_polygon_boundary(p2, &planar.polygon) <= planar.margin
    }
}

/// Sample a face's boundary into an AABB plus, for planar faces, an
/// in-plane outer-wire polygon for exact containment testing.
fn build_face_containment(
    topo: &Topology,
    fid: FaceId,
    tol: Tolerance,
) -> Result<FaceContainment, AlgoError> {
    let face = topo.face(fid)?;
    let surface = face.surface().clone();
    let outer_wire_id = face.outer_wire();

    let mut all_points = Vec::new();
    let mut outer_points = Vec::new();
    let mut max_sag = 0.0_f64;

    let outer_wire = topo.wire(outer_wire_id)?;
    let oriented: Vec<_> = outer_wire.edges().to_vec();
    let mut prev: Option<Point3> = None;
    for oe in &oriented {
        let edge = topo.edge(oe.edge())?;
        let start_pos = topo.vertex(edge.start())?.point();
        let end_pos = topo.vertex(edge.end())?.point();
        let (t0, t1) = edge.curve().domain_with_endpoints(start_pos, end_pos);
        // Only curved edges contribute to the sagitta margin: a straight Line
        // edge's sampled chords coincide with the edge exactly (zero sagitta).
        // The margin is each chord's own sagitta, measured at its
        // mid-parameter: half a chord (the bound for samples spanning half a
        // turn) let a quarter circle of radius 3.75 admit crossings 0.18
        // outside its face, and a lattice strut face's 0.84-long corner arc
        // admitted a wall line's crossing 0.0015 past the strut's edge.
        let is_curved = !matches!(edge.curve(), EdgeCurve::Line);
        let n = N_BOUNDARY_SAMPLES;
        // Sample inclusive of the edge's end vertex (0..=n) so the closing
        // segment of a closed wire reaches the true endpoint; consecutive
        // edges share a vertex, so dedup against the previous point.
        let mut prev_t: Option<f64> = None;
        for i in 0..=n {
            let frac = i as f64 / n as f64;
            let frac = if oe.is_forward() { frac } else { 1.0 - frac };
            let t = t0 + (t1 - t0) * frac;
            let pt = edge.curve().evaluate_with_endpoints(t, start_pos, end_pos);
            if let Some(p) = prev {
                if (pt - p).length() <= tol.linear {
                    // The shared vertex's sample still starts this edge's
                    // first chord.
                    prev_t = Some(t);
                    continue;
                }
                if is_curved && let Some(tp) = prev_t {
                    let mid =
                        edge.curve()
                            .evaluate_with_endpoints(0.5 * (t + tp), start_pos, end_pos);
                    max_sag = max_sag.max(point_to_segment(mid, p, pt));
                }
            }
            prev = Some(pt);
            prev_t = Some(t);
            outer_points.push(pt);
        }
    }
    // The last edge's end vertex coincides with the first edge's start
    // vertex on a closed wire; drop the duplicate so the closing polygon
    // segment isn't degenerate.
    if outer_points.len() >= 2
        && let (Some(&first), Some(&last)) = (outer_points.first(), outer_points.last())
        && (last - first).length() <= tol.linear
    {
        outer_points.pop();
    }
    all_points.extend_from_slice(&outer_points);

    let mut hole_points: Vec<Vec<Point3>> = Vec::new();
    for &inner_wid in face.inner_wires() {
        let inner_wire = topo.wire(inner_wid)?;
        let inner_edges: Vec<_> = inner_wire.edges().to_vec();
        let mut ring = Vec::new();
        for oe in &inner_edges {
            let edge = topo.edge(oe.edge())?;
            let start_pos = topo.vertex(edge.start())?.point();
            let end_pos = topo.vertex(edge.end())?.point();
            let (t0, t1) = edge.curve().domain_with_endpoints(start_pos, end_pos);
            let is_curved = !matches!(edge.curve(), EdgeCurve::Line);
            let n = N_BOUNDARY_SAMPLES;
            let at = |i: usize| {
                let frac = i as f64 / n as f64;
                let frac = if oe.is_forward() { frac } else { 1.0 - frac };
                t0 + (t1 - t0) * frac
            };
            // Up to the edge's end, which the next edge's first sample is.
            for i in 0..n {
                let (t, next) = (at(i), at(i + 1));
                let pt = edge.curve().evaluate_with_endpoints(t, start_pos, end_pos);
                if is_curved {
                    let end = edge
                        .curve()
                        .evaluate_with_endpoints(next, start_pos, end_pos);
                    let mid =
                        edge.curve()
                            .evaluate_with_endpoints(0.5 * (t + next), start_pos, end_pos);
                    max_sag = max_sag.max(point_to_segment(mid, pt, end));
                }
                ring.push(pt);
            }
        }
        all_points.extend_from_slice(&ring);
        hole_points.push(ring);
    }

    let Some(bbox) = Aabb3::try_from_points(all_points) else {
        return Ok(FaceContainment {
            bbox: Aabb3 {
                min: Point3::new(0.0, 0.0, 0.0),
                max: Point3::new(0.0, 0.0, 0.0),
            },
            planar: None,
        });
    };
    let diag = (bbox.max - bbox.min).length();

    if let FaceSurface::Plane { normal, .. } = &surface {
        if outer_points.len() >= 3 {
            // Sampled chords undercut curved boundary arcs by their sagitta;
            // twice the largest keeps true near-boundary crossings accepted.
            let margin = (2.0 * max_sag).max(tol.linear * 10.0);
            let frame = PlaneFrame::from_normal_and_point(*normal, outer_points[0]);
            let outer = brepkit_topology::planar::wire_region_2d(
                topo,
                outer_wire_id,
                frame.origin(),
                frame.u_axis(),
                frame.v_axis(),
                tol.linear,
            )?;
            let polygon: Vec<Point2> = outer_points.iter().map(|&p| frame.project(p)).collect();
            let holes = hole_points
                .iter()
                .map(|ring| ring.iter().map(|&p| frame.project(p)).collect())
                .collect();
            return Ok(FaceContainment {
                bbox: bbox.expanded(margin),
                planar: Some(PlanarContainment {
                    frame,
                    polygon,
                    holes,
                    margin,
                    outer,
                    near: 10.0 * tol.linear,
                }),
            });
        }
        return Ok(FaceContainment {
            bbox: bbox.expanded((diag * 0.5).max(tol.linear * 10.0)),
            planar: None,
        });
    }

    let held = match &surface {
        FaceSurface::Nurbs(n) => {
            let reach = face_tolerance(topo, fid, tol)?;
            Some(super::helpers::nurbs_face_box(topo, fid, n, tol, reach)?)
        }
        _ => super::helpers::analytic_face_box(topo, fid, tol)?
            .map(|b| super::helpers::analytic_rounding_box(&surface, b)),
    };
    Ok(FaceContainment {
        bbox: match held {
            Some(held) => held.expanded(face_tolerance(topo, fid, tol)?),
            None => bbox,
        },
        planar: None,
    })
}

/// How far a point found on a face's surface may lie past the face's box
/// and still be on the face: ten tolerances, or more where the face's edges
/// or vertices carry a wider tolerance of their own.
fn face_tolerance(topo: &Topology, fid: FaceId, tol: Tolerance) -> Result<f64, AlgoError> {
    crate::nurbs_sides::face_reach(topo, topo.face(fid)?, tol)
}

/// A box that holds an edge's curve from `t0` to `t1`, grown by the
/// tolerance: exact on a line, a circle or an ellipse, and the hulls of a
/// B-spline's Bezier pieces, or its samples where those cannot be read.
/// A sample of an arc misses the arc's extreme by up to its chord's sag.
fn edge_box(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    t0: f64,
    t1: f64,
    tol: Tolerance,
) -> Option<Aabb3> {
    let at = |t: f64| curve.evaluate_with_endpoints(t, start_pos, end_pos);
    let held = match curve {
        EdgeCurve::Line => Some(Aabb3::from_points([at(t0), at(t1)])),
        EdgeCurve::Circle(c) => Some(c.arc_aabb(t0, t1)),
        EdgeCurve::Ellipse(e) => Some(e.arc_aabb(t0, t1)),
        EdgeCurve::NurbsCurve(_) => curve_piece_boxes(curve, start_pos, end_pos, t0, t1)
            .and_then(|boxes| boxes.into_iter().reduce(Aabb3::union)),
    };
    held.or_else(|| {
        Aabb3::try_from_points(
            (0..=N_SAMPLES).map(|i| at(t0 + (t1 - t0) * (i as f64 / N_SAMPLES as f64))),
        )
    })
    .map(|a| a.expanded(tol.linear))
}

/// Distance from `p` to the segment `a`-`b`.
pub(super) fn point_to_segment(p: Point3, a: Point3, b: Point3) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 0.0 {
        return (p - a).length();
    }
    let f = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (p - (a + ab * f)).length()
}

/// A face's own trim, to read where a point of its surface lies on it.
#[derive(Clone, Copy)]
enum OnFace<'a> {
    Lateral(&'a crate::classifier::LateralTrim),
    Ball(&'a crate::classifier::SphereFaceTrim),
    Ring(&'a crate::classifier::TorusFaceTrim),
    /// A plane face bounded by lines and arcs, read on them exactly.
    Plane(&'a super::fill_face_info::PlaneRegion),
    /// A plane face with a NURBS edge in its boundary, read on sampled loops.
    Sampled(&'a PlanarContainment),
}

impl OnFace<'_> {
    /// Whether `p` lies on the face, within `near` of its boundary counting.
    fn holds(self, p: Point3, near: f64) -> bool {
        match self {
            Self::Lateral(trim) => trim.holds(p, near),
            Self::Ball(trim) => trim.holds(p, near),
            Self::Ring(trim) => trim.holds(p, near),
            Self::Plane(region) => region.holds(p, near),
            Self::Sampled(region) => {
                let (on, close) = region.reads(p, near);
                on || close
            }
        }
    }

    /// Whether `p` lies on the face, and whether it lies within `near` of
    /// its boundary. A plane face bounded by lines and arcs reads only the
    /// points clear of its boundary as on it.
    fn reads(self, p: Point3, near: f64) -> (bool, bool) {
        match self {
            Self::Lateral(trim) => trim.reads(p, near),
            Self::Ball(trim) => trim.reads(p, near),
            Self::Ring(trim) => trim.reads(p, near),
            Self::Plane(region) => {
                let clear = region.holds_clear(p, near);
                (clear, !clear && region.holds(p, near))
            }
            Self::Sampled(region) => region.reads(p, near),
        }
    }

    /// Whether `p` lies inside the face farther than `near` from its boundary.
    fn holds_clear(self, p: Point3, near: f64) -> bool {
        match self {
            Self::Lateral(trim) => trim.holds_clear(p, near),
            Self::Ball(trim) => trim.holds_clear(p, near),
            Self::Ring(trim) => trim.holds_clear(p, near),
            Self::Plane(region) => region.holds_clear(p, near),
            Self::Sampled(region) => {
                let (on, close) = region.reads(p, near);
                on && !close
            }
        }
    }
}

/// Whether `eid`, lying in the plane `normal · p = d` of the other solid's
/// face, is what splits that face: an edge of a NURBS face none of whose own
/// faces lies in the plane. The face-face phase drops a plane's section
/// along a NURBS face's own edge as being that edge, and where one of the
/// edge's faces shares the plane the coplanar pair splits the face instead.
fn stands_in_for_a_section(
    topo: &Topology,
    eid: EdgeId,
    (own_faces, own_boundaries): (&[FaceId], &[HashSet<EdgeId>]),
    normal: Vec3,
    d: f64,
    tol: Tolerance,
) -> bool {
    let mut on_nurbs = false;
    for (&fid, boundary) in own_faces.iter().zip(own_boundaries) {
        if !boundary.contains(&eid) {
            continue;
        }
        match topo.face(fid).map(brepkit_topology::face::Face::surface) {
            Ok(FaceSurface::Nurbs(_)) => on_nurbs = true,
            Ok(FaceSurface::Plane { normal: n, d: own }) => {
                let along = n.dot(normal);
                if along.abs() > 1.0 - tol.angular.max(1e-9)
                    && (own * along.signum() - d).abs() < tol.linear
                {
                    return false;
                }
            }
            _ => {}
        }
    }
    on_nurbs
}

/// Check each edge against each face.
#[allow(clippy::too_many_lines)]
fn check_edge_face_pairs(
    topo: &mut Topology,
    edges: &[EdgeId],
    own: (&[FaceId], &[HashSet<EdgeId>]),
    faces: &[FaceId],
    face_boundary_edges: &[HashSet<EdgeId>],
    tol: Tolerance,
    arena: &mut GfaArena,
) -> Result<(), AlgoError> {
    // Surface crossings are found against INFINITE surfaces; without a bounds
    // check an edge "crosses" a face far outside its trimmed region, creating
    // spurious paves that propagate bogus edge splits. The containment test
    // bounds-checks every crossing against the face's sampled boundary (bbox
    // for all faces, in-plane outer + inner-wire polygon for planar faces).
    let mut containments = Vec::with_capacity(faces.len());
    for &fid in faces {
        containments.push(build_face_containment(topo, fid, tol)?);
    }

    // Pre-expand each face's containment AABB by the linear tolerance so the
    // broad-phase reject below is conservative (never skips a real crossing,
    // which by definition lies inside the face's boundary region).
    let face_aabbs: Vec<Aabb3> = containments
        .iter()
        .map(|c| c.bbox.expanded(tol.linear))
        .collect();
    // A NURBS surface lies in its control points' box (the convex hull
    // property), so a point off that box is at least as far off the surface:
    // a far tighter bound than a curved face's grown boundary box, and one
    // that spares the surface projection wherever it already exceeds the
    // largest distance the crossing search compares against.
    let hulls: Vec<Option<Aabb3>> = faces
        .iter()
        .map(|&fid| {
            topo.face(fid).map(|f| match f.surface() {
                FaceSurface::Nurbs(n) if n.weights().iter().flatten().all(|&w| w > 0.0) => {
                    Some(n.aabb())
                }
                _ => None,
            })
        })
        .collect::<Result<_, _>>()?;

    let mut trims: Vec<Option<Option<crate::classifier::LateralTrim>>> =
        (0..faces.len()).map(|_| None).collect();
    let mut sphere_trims: Vec<Option<Option<crate::classifier::SphereFaceTrim>>> =
        (0..faces.len()).map(|_| None).collect();
    let mut ring_trims: Vec<Option<Option<crate::classifier::TorusFaceTrim>>> =
        (0..faces.len()).map(|_| None).collect();
    let mut regions: Vec<Option<Option<super::fill_face_info::PlaneRegion>>> =
        (0..faces.len()).map(|_| None).collect();
    let mut nurbs_trims: Vec<Option<Option<super::nurbs_trim::NurbsFaceTrim>>> =
        (0..faces.len()).map(|_| None).collect();
    let mut surveys = survey_pairs(
        topo,
        edges,
        faces,
        face_boundary_edges,
        &face_aabbs,
        &hulls,
        tol,
    );
    for (edge_idx, &eid) in edges.iter().enumerate() {
        // Snapshot edge data to avoid holding immutable borrow across add_vertex
        let (curve, start_pos, end_pos, t0, t1) = {
            let edge = topo.edge(eid)?;
            let sp = topo.vertex(edge.start())?.point();
            let ep = topo.vertex(edge.end())?.point();
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            (edge.curve().clone(), sp, ep, t0, t1)
        };

        // Broad-phase AABB for the edge, reused across all faces. The vast
        // majority of (edge, face) pairs are spatially disjoint; testing each
        // edge sample against every face surface (an iterative projection for
        // curved faces) is the dominant cost in booleans on solids with many
        // curved faces. Boxing the edge once and rejecting disjoint faces
        // collapses that quadratic to the pairs that actually overlap.
        let edge_aabb = edge_box(&curve, start_pos, end_pos, t0, t1, tol);

        for (face_idx, &fid) in faces.iter().enumerate() {
            if face_boundary_edges[face_idx].contains(&eid) {
                continue;
            }

            // Broad-phase: skip faces whose region cannot reach this edge.
            if let Some(ea) = &edge_aabb
                && !ea.intersects(face_aabbs[face_idx])
            {
                continue;
            }
            // A line's sampled box is its exact box, so it may also be held
            // to the surface's own box; a curve's samples can undercut it.
            if let (Some(ea), Some(hull), EdgeCurve::Line) = (&edge_aabb, hulls[face_idx], &curve)
                && !ea.intersects(hull.expanded(tol.linear))
            {
                continue;
            }
            let hull = hulls[face_idx];

            let face = topo.face(fid)?;
            let surface = face.surface();

            // A file's B-spline edge on a wall the face's surface coincides
            // with lies in that surface: it only wobbles across it, within
            // its recorded gap, and those wobbles are no crossings.
            if lies_on_a_wall_like(topo, eid, &curve, surface, tol) {
                log::debug!("EF: edge {eid:?} lies on a wall coinciding with face {fid:?}");
                continue;
            }

            // An edge lying entirely ON the face's surface is a coincidence
            // handled by the FF/same-domain machinery, not a set of
            // crossings; sampling it here would emit dozens of fake paves
            // (e.g. a cap circle lying in the opposing cap's plane).
            let n_chk = 16;
            let survey = surveys[edge_idx].remove(&face_idx).unwrap_or_else(|| {
                survey(&curve, start_pos, end_pos, t0, t1, surface, hull, None, tol)
            });
            if survey.is_none() {
                // Through the inside of a cylinder or cone face, the edge
                // bounds a region the two solids share there (a bin wall's
                // top arc on the coaxial air wall of a fillet that reaches
                // past it), and the face is split along it.
                let near = 10.0 * tol.linear;
                let lateral = matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_))
                    && matches!(curve, EdgeCurve::Line | EdgeCurve::Circle(_));
                // In a plane, the edge of a NURBS face is the section the
                // plane's face is split along, where it runs through the face.
                let planar = match surface {
                    FaceSurface::Plane { normal, d } => {
                        stands_in_for_a_section(topo, eid, own, *normal, *d, tol)
                    }
                    _ => false,
                };
                if lateral || planar {
                    let trim = if lateral {
                        trims[face_idx]
                            .get_or_insert_with(|| {
                                crate::classifier::LateralTrim::new(topo, fid)
                                    .ok()
                                    .flatten()
                            })
                            .as_ref()
                            .map(OnFace::Lateral)
                    } else {
                        regions[face_idx]
                            .get_or_insert_with(|| {
                                super::fill_face_info::PlaneRegion::of(topo, fid)
                            })
                            .as_ref()
                            .map(OnFace::Plane)
                            .or_else(|| containments[face_idx].planar.as_ref().map(OnFace::Sampled))
                    };
                    let at = |k: u32| {
                        let t = (t1 - t0).madd(f64::from(k) / f64::from(n_chk), t0);
                        curve.evaluate_with_endpoints(t, start_pos, end_pos)
                    };
                    // Every sample on the face: a circle can run through a
                    // cut-out between points that lie on it.
                    if trim.is_some_and(|trim| {
                        trim.holds_clear(at(n_chk / 2), near)
                            && trim.holds(start_pos, near)
                            && trim.holds(end_pos, near)
                            && (1..n_chk).all(|k| trim.holds(at(k), near))
                    }) {
                        log::debug!("EF: edge {eid:?} lies inside face {fid:?}");
                        if planar {
                            arena.plane_section_edges.insert(eid);
                        }
                        arena.interference.ef.push(Interference::EF {
                            edge: eid,
                            face: fid,
                            new_vertex: None,
                            parameter: None,
                            run: None,
                        });
                    } else if let Some(trim) = trim {
                        // An edge running over several faces of one surface
                        // (a corner arc across a wall split in two) lies in
                        // each along a run its paves already bound.
                        let paves: Vec<f64> = arena
                            .edge_pave_blocks
                            .get(&eid)
                            .into_iter()
                            .flatten()
                            .filter_map(|&pb| arena.pave_blocks.get(pb))
                            .flat_map(|pb| {
                                [pb.start.parameter, pb.end.parameter]
                                    .into_iter()
                                    .chain(pb.extra_paves.iter().map(|p| p.parameter))
                            })
                            .collect();
                        let t_at = |k: u32| (t1 - t0).madd(f64::from(k) / f64::from(n_chk), t0);
                        let eps = (t1 - t0).abs() * 1e-9;
                        let paved = |a: u32, b: u32| {
                            let (lo, hi) = (t_at(a).min(t_at(b)), t_at(a).max(t_at(b)));
                            paves.iter().any(|&p| (lo - eps..=hi + eps).contains(&p))
                        };
                        let clear: Vec<bool> =
                            (0..=n_chk).map(|k| trim.holds_clear(at(k), near)).collect();
                        let mut k = 0;
                        while k <= n_chk {
                            if !clear[k as usize] {
                                k += 1;
                                continue;
                            }
                            let first = k;
                            while k < n_chk && clear[k as usize + 1] {
                                k += 1;
                            }
                            let last = k;
                            let opens = first == 0 || paved(first - 1, first);
                            let closes = last == n_chk || paved(last, last + 1);
                            if opens && closes && (first, last) != (0, n_chk) {
                                let t_mid = 0.5 * (t_at(first) + t_at(last));
                                // The run reaches out to the paves bounding
                                // it, beyond its first and last samples.
                                let pave_near = |a: u32, b: u32, toward: f64| {
                                    let (lo, hi) = (t_at(a).min(t_at(b)), t_at(a).max(t_at(b)));
                                    paves
                                        .iter()
                                        .copied()
                                        .filter(|&p| (lo - eps..=hi + eps).contains(&p))
                                        .min_by(|p, q| {
                                            (p - toward).abs().total_cmp(&(q - toward).abs())
                                        })
                                        .unwrap_or(toward)
                                };
                                let from = if first == 0 {
                                    t_at(0)
                                } else {
                                    pave_near(first - 1, first, t_at(first))
                                };
                                let to = if last == n_chk {
                                    t_at(n_chk)
                                } else {
                                    pave_near(last, last + 1, t_at(last))
                                };
                                log::debug!(
                                    "EF: edge {eid:?} lies inside face {fid:?} around t={t_mid:.6}"
                                );
                                if planar {
                                    arena.plane_section_edges.insert(eid);
                                }
                                arena.interference.ef.push(Interference::EF {
                                    edge: eid,
                                    face: fid,
                                    new_vertex: None,
                                    parameter: Some(t_mid),
                                    run: Some((from.min(to), from.max(to))),
                                });
                            }
                            k += 1;
                        }
                    }
                }
                continue;
            }

            let mut crossings = survey.unwrap_or_default();
            // A curved edge crossing a cylinder or cone between two samples
            // (an envelope's corner curve through a pocket's floor fillet, a
            // half-disc's rim just poking through a frustum's wall) shows only
            // as the side of the surface flipping. Its unbounded surface
            // meets far more of the edge than the face does, and this face's
            // containment is a box, so a flip counts only where the face's
            // own wires hold it. A line's crossings are the roots of a
            // quadratic, exact wherever they fall between two samples.
            if matches!(
                curve,
                EdgeCurve::NurbsCurve(_)
                    | EdgeCurve::Line
                    | EdgeCurve::Circle(_)
                    | EdgeCurve::Ellipse(_)
            ) && matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_))
                && let Some(trim) = trims[face_idx]
                    .get_or_insert_with(|| {
                        crate::classifier::LateralTrim::new(topo, fid)
                            .ok()
                            .flatten()
                    })
                    .as_ref()
            {
                let (found, exact) = if matches!(curve, EdgeCurve::Line) {
                    // A chord standing in for a rim crosses the surface off
                    // the faces it bounds.
                    let on_faces = topo.edge(eid).is_ok_and(|e| {
                        e.tolerance()
                            .is_none_or(|t| t <= crate::ds::shape_store::MAX_WIDEN)
                    });
                    if !on_faces {
                        (Vec::new(), false)
                    } else if let Some(roots) =
                        analytic_side_roots(&curve, start_pos, end_pos, t0, t1, surface, tol)?
                    {
                        // On a cylinder, read about the line's point nearest
                        // the axis: the roots of the expanded quadratic of a
                        // long line lie far off the wall.
                        (roots.into_iter().map(SideRoot::at).collect(), true)
                    } else {
                        (line_crossings(start_pos, end_pos, t0, t1, surface), false)
                    }
                } else {
                    let (roots, exact) =
                        side_flips(&curve, start_pos, end_pos, t0, t1, surface, tol)?;
                    (roots.into_iter().map(SideRoot::at).collect(), exact)
                };
                // A rim meeting the face only on one of the face's own wires
                // (a knuckle neck's rim in the plane of a lid knuckle's end)
                // is the coplanar-rim configuration the splitters handle from
                // the faces' boundaries; such a flip adds no crossing.
                let rim = matches!(curve, EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_));
                let trim = OnFace::Lateral(trim);
                let held = |p: Point3| face_holds(topo, fid, trim, p, !rim, tol);
                let on_face = |p: Point3| face_holds(topo, fid, trim, p, true, tol);
                merge_roots(&mut crossings, found, exact, (held, on_face), tol);
            }
            // An edge crossing a ball or a ring between two samples (a
            // ring's rim through a ball across it, a rod's seam line out
            // through a ball's wall) shows only as the side of the surface
            // flipping, and counts where the face's own wires hold it.
            let round = match surface {
                FaceSurface::Sphere(_) => sphere_trims[face_idx]
                    .get_or_insert_with(|| {
                        crate::classifier::SphereFaceTrim::new(topo, fid)
                            .ok()
                            .flatten()
                    })
                    .as_ref()
                    .map(OnFace::Ball),
                FaceSurface::Torus(_) => ring_trims[face_idx]
                    .get_or_insert_with(|| {
                        crate::classifier::TorusFaceTrim::new(topo, fid)
                            .ok()
                            .flatten()
                    })
                    .as_ref()
                    .map(OnFace::Ring),
                FaceSurface::Plane { .. }
                | FaceSurface::Cylinder(_)
                | FaceSurface::Cone(_)
                | FaceSurface::Nurbs(_) => None,
            };
            if let Some(trim) = round {
                let rim = !matches!(curve, EdgeCurve::NurbsCurve(_));
                let (found, exact) = side_flips(&curve, start_pos, end_pos, t0, t1, surface, tol)?;
                let held = |p: Point3| face_holds(topo, fid, trim, p, !rim, tol);
                let on_face = |p: Point3| face_holds(topo, fid, trim, p, true, tol);
                let found = drop_grazing_pairs(
                    topo,
                    eid,
                    &curve,
                    start_pos,
                    end_pos,
                    surface,
                    tol,
                    found.into_iter().map(SideRoot::at).collect(),
                );
                merge_roots(&mut crossings, found, exact, (held, on_face), tol);
            }
            // A NURBS face's box also holds parts of its surface that are
            // not the face, as a hole in it: a crossing counts where the
            // face's pcurves hold it.
            if let FaceSurface::Nurbs(sheet) = surface
                && !crossings.is_empty()
                && let Some(trim) = nurbs_trims[face_idx]
                    .get_or_insert_with(|| {
                        face_tolerance(topo, fid, tol)
                            .and_then(|reach| {
                                super::nurbs_trim::NurbsFaceTrim::new(topo, fid, sheet, tol, reach)
                            })
                            .ok()
                            .flatten()
                    })
                    .as_ref()
            {
                crossings.retain(|&(_, p)| nurbs_face_holds(trim, p, tol));
            }

            // A line or conic that runs within the tolerance of a quadric
            // over several samples only touches it, at the one contact the
            // scan keeps. Exact geometry on an exact surface, it lies in the
            // face only where it stays within the tolerance: its pieces
            // reaching past that band (a ball's equator 3e-7 inside a rod's
            // wall) touch the face and do not split it.
            let bands: Vec<Option<(f64, f64)>> = crossings
                .iter()
                .map(|&(t, _)| {
                    if matches!(
                        curve,
                        EdgeCurve::Line | EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_)
                    ) && matches!(
                        surface,
                        FaceSurface::Cylinder(_)
                            | FaceSurface::Cone(_)
                            | FaceSurface::Sphere(_)
                            | FaceSurface::Torus(_)
                    ) {
                        tangent_band(&curve, start_pos, end_pos, (t0, t1), t, surface, tol)
                    } else {
                        None
                    }
                })
                .collect();

            // Endpoint-drop windows, one per crossing and per endpoint,
            // computed while the face's surface borrow is still live (the
            // loop below mutates `topo`). A TANGENTIAL (grazing) contact's
            // position along the curve is only accurate to sqrt-of-residual —
            // an arc grazing a coplanar wall at its endpoint solves to a
            // point microns along the arc from the true endpoint despite a
            // ~1e-12 residual. A fixed `tol.linear` window misses that point
            // and mints a near-duplicate vertex next to the edge's own
            // endpoint (the gridfinity lip-corner non-manifold STL family).
            //
            // The widened window (tol / |tangent·normal|, capped at 1e-3)
            // applies ONLY toward an endpoint that itself lies ON the
            // surface: then the contact IS that endpoint's vertex-face
            // incidence and the solver merely mislocated it. An endpoint off
            // the surface keeps the tight `tol.linear` window — a shallow
            // crossing near (but not at) an off-surface endpoint is genuine
            // topology and must keep its pave (dropping those regressed the
            // honeycomb wall-cut raw residual).
            let on_surface = |p: Point3| distance_to_surface(p, surface) <= tol.linear;
            let start_on_surface = on_surface(start_pos);
            let end_on_surface = on_surface(end_pos);
            let endpoint_windows: Vec<(f64, f64, f64)> = crossings
                .iter()
                .map(|&(t, pt)| {
                    let tangent = curve.tangent_with_endpoints(t, start_pos, end_pos);
                    let normal = match surface {
                        FaceSurface::Plane { normal, .. } => Some(*normal),
                        _ => surface.project_point(pt).map(|(u, v)| surface.normal(u, v)),
                    };
                    let sin_angle = match (tangent.normalize(), normal) {
                        (Ok(tangent_unit), Some(n)) => tangent_unit.dot(n).abs(),
                        _ => 1.0,
                    };
                    let widened = (tol.linear / sin_angle.max(1e-9)).min(1e-3);
                    if !start_on_surface && !end_on_surface {
                        return (tol.linear, tol.linear, widened);
                    }
                    // A fitted curve reaches its own end vertex only to its
                    // fit error, and a root solved on it lands that far off
                    // the surface again: a scoop rim fitted 1.4e-6 off its
                    // vertex crossed the plane through that vertex 7e-6 away.
                    let at_end = if matches!(curve, EdgeCurve::NurbsCurve(_)) {
                        widened.max(1e-5)
                    } else {
                        widened
                    };
                    (
                        if start_on_surface { at_end } else { tol.linear },
                        if end_on_surface { at_end } else { tol.linear },
                        widened,
                    )
                })
                .collect();

            // Mid-edge tangential junction snap. A grazing contact solved to
            // within the tolerance WELL (distance to the surface grows only
            // quadratically away from a tangency, so a whole ~sqrt(2r*tol)
            // band of the edge sits "on" the surface) lands microns from the
            // true junction, minting a near-duplicate vertex next to an
            // exact one that already exists in an operand (a socket outline
            // arc ending where the outline's straight run continues along
            // the bin wall). Snap the crossing to an existing pave vertex
            // within the angle-scaled window when that vertex genuinely lies
            // on BOTH the crossed surface and this edge's curve — the
            // incidence checks are what make the widened radius safe. The
            // pave parameter is recomputed for Line edges (exact foot);
            // other curve types keep the tight path.
            let snaps: Vec<Option<(brepkit_topology::vertex::VertexId, f64)>> = crossings
                .iter()
                .zip(&endpoint_windows)
                .map(|(&(t, pt), &(_, _, snap_window))| {
                    if snap_window <= tol.linear
                        || find_nearby_vertex(topo, arena, pt, tol).is_some()
                    {
                        return None;
                    }
                    let _ = t;
                    super::helpers::find_nearby_pave_vertex_widened(
                        topo,
                        arena,
                        pt,
                        snap_window,
                        tol.linear,
                        // The candidate itself must lie on the crossed surface
                        // AND inside the face's boundary region — the solved
                        // point passed containment, but the vertex sits up to
                        // the window away from it.
                        |p| {
                            distance_to_surface(p, surface) <= tol.linear
                                && containments[face_idx].accepts(p)
                        },
                    )
                    .and_then(|vid| {
                        let vp = topo.vertex(vid).ok()?.point();
                        let brepkit_topology::edge::EdgeCurve::Line = &curve else {
                            return None;
                        };
                        let d = end_pos - start_pos;
                        let len_sq = d.length_squared();
                        if len_sq < tol.linear * tol.linear {
                            return None;
                        }
                        let s = ((vp - start_pos).dot(d) / len_sq).clamp(0.0, 1.0);
                        let t_new = (t1 - t0).madd(s, t0);
                        let on_curve = (curve.evaluate_with_endpoints(t_new, start_pos, end_pos)
                            - vp)
                            .length()
                            <= tol.linear;
                        on_curve.then_some((vid, t_new))
                    })
                })
                .collect();

            for ((((t, pt), (start_window, end_window, _)), snap), band) in crossings
                .into_iter()
                .zip(endpoint_windows)
                .zip(snaps)
                .zip(bands)
            {
                if !containments[face_idx].accepts(pt) {
                    log::debug!(
                        "EF: dropping crossing of edge {eid:?} at t={t:.6} ({:.4},{:.4},{:.4}) — outside face {fid:?} boundary",
                        pt.x(),
                        pt.y(),
                        pt.z()
                    );
                    continue;
                }

                // A contact at the edge's own endpoint is a vertex-face
                // incidence (VF territory), not an edge crossing. Recording
                // it as EF marks the adjacent pave block as lying inside the
                // face even though the edge merely touches the face there
                // (e.g. a cap-rim arc tangent to a coplanar wall corner).
                if (pt - start_pos).length() <= start_window
                    || (pt - end_pos).length() <= end_window
                {
                    log::debug!(
                        "EF: dropping endpoint contact of edge {eid:?} at t={t:.6} on face {fid:?} (windows {start_window:.2e}/{end_window:.2e})",
                    );
                    continue;
                }

                let existing = find_nearby_vertex(topo, arena, pt, tol);
                let (vertex_id, t) = if let Some(vid) = existing {
                    (vid, t)
                } else if let Some((vid, t_new)) = snap {
                    log::debug!(
                        "EF: snapping tangential crossing of edge {eid:?} at t={t:.6} to \
                         existing vertex {vid:?} (t={t_new:.6})",
                    );
                    (vid, t_new)
                } else {
                    // The crossing is no closer to the faces than the edge
                    // and its own ends are.
                    let edge_tol = topo.edge(eid).ok().map_or(tol.linear, |e| {
                        [e.start(), e.end()]
                            .into_iter()
                            .filter_map(|v| topo.vertex(v).ok())
                            .map(Vertex::tolerance)
                            .fold(
                                e.tolerance()
                                    .filter(|&t| t <= crate::ds::shape_store::MAX_WIDEN)
                                    .unwrap_or(tol.linear),
                                f64::max,
                            )
                    });
                    let found = super::helpers::pave_vertex_within_tolerance(
                        topo, arena, pt, edge_tol, tol,
                    );
                    match found {
                        Some(vid) => {
                            // The pave sits at the shared vertex's foot, so
                            // the edge's pieces end where that vertex is.
                            let foot =
                                match (topo.edge(eid).map(|e| e.curve().clone()), topo.vertex(vid))
                                {
                                    (Ok(EdgeCurve::Line), Ok(v)) => {
                                        let dir = end_pos - start_pos;
                                        let len_sq = dir.dot(dir);
                                        if len_sq > 0.0 {
                                            let along = (v.point() - start_pos).dot(dir) / len_sq;
                                            (t1 - t0).madd(along, t0)
                                        } else {
                                            t
                                        }
                                    }
                                    _ => t,
                                };
                            (vid, foot)
                        }
                        None => (topo.add_vertex(Vertex::new(pt, edge_tol)), t),
                    }
                };

                let pave = Pave::new(vertex_id, t);
                add_pave_to_edge(arena, topo, eid, pave);

                arena.interference.ef.push(Interference::EF {
                    edge: eid,
                    face: fid,
                    new_vertex: Some(vertex_id),
                    parameter: Some(t),
                    run: band,
                });

                arena.face_info_mut(fid).vertices_in.insert(vertex_id);

                log::debug!("EF: edge {eid:?} crosses face {fid:?} at t={t:.6}");
            }
        }
    }

    Ok(())
}

/// Whether `p`, a root on a face's surface, counts on the face, read by its
/// `trim`. A point the trim reads clear of the face's wires takes the
/// trim's side. One it reads within [`trim_reach`] of a wire is placed by
/// its distance from the face's edges: within the tolerance of an edge it
/// is that edge's contact, kept only where `boundary` asks; farther, it
/// takes the trim's side again, which solves each wire's crossing on the
/// edge's own curve, so no point clear of an edge by the tolerance is
/// dropped from inside the face or kept from outside it.
fn face_holds(
    topo: &Topology,
    fid: FaceId,
    trim: OnFace<'_>,
    p: Point3,
    boundary: bool,
    tol: Tolerance,
) -> bool {
    let (on, close) = trim.reads(p, trim_reach(p, tol));
    if !close {
        return on;
    }
    if near_an_edge(topo, fid, p, tol).unwrap_or(true) {
        boundary
    } else {
        on
    }
}

/// Whether `p`, a crossing of a NURBS face's surface, counts on the face:
/// everywhere but where its `trim` proves it off the face
/// ([`super::nurbs_trim::NurbsFaceTrim::holds`]).
fn nurbs_face_holds(trim: &super::nurbs_trim::NurbsFaceTrim, p: Point3, tol: Tolerance) -> bool {
    trim.holds(p, trim_reach(p, tol), tol) != Some(false)
}

/// Whether `p` lies within the tolerance of an edge of face `fid`, or of
/// the edge's own tolerance or its vertices' where those are wider. The
/// distance to a line is to its segment; to a circle or a B-spline, to the
/// point its projection finds on the whole curve where that lies in the
/// edge's range, else to the edge's ends; to an ellipse, to the nearest of
/// the places in the edge's range where the distance comes least and the
/// edge's ends ([`ellipse_arc_least`]). Each distance is read with the
/// rounding of the coordinates' size, as [`trim_reach`] reads a wire, and
/// so lies within that much more. `None` where a lookup fails, or an
/// ellipse's range cannot be read.
fn near_an_edge(topo: &Topology, fid: FaceId, p: Point3, tol: Tolerance) -> Option<bool> {
    for eid in brepkit_topology::explorer::face_edges(topo, fid).ok()? {
        let edge = topo.edge(eid).ok()?;
        let (sv, ev) = (
            topo.vertex(edge.start()).ok()?,
            topo.vertex(edge.end()).ok()?,
        );
        let reach = edge_reach(edge, sv, ev, tol);
        if near_the_edge(edge.curve(), (sv.point(), ev.point()), p, reach, tol)? {
            return Some(true);
        }
    }
    Some(false)
}

/// How near an edge a point counts as on it: the tolerance, or the edge's
/// own tolerance or its vertices' where those are wider.
pub(super) fn edge_reach(
    edge: &brepkit_topology::edge::Edge,
    start: &Vertex,
    end: &Vertex,
    tol: Tolerance,
) -> f64 {
    tol.linear
        .max(
            edge.tolerance()
                .map_or(0.0, |t| t.min(crate::ds::shape_store::MAX_WIDEN)),
        )
        .max(start.tolerance())
        .max(end.tolerance())
}

/// Whether `p` lies within `reach` of the edge on `curve` from `start` to
/// `end`, read as [`near_an_edge`] reads each edge, with the rounding of
/// the coordinates' size. `None` where an ellipse's range cannot be read.
pub(super) fn near_the_edge(
    curve: &EdgeCurve,
    (start, end): (Point3, Point3),
    p: Point3,
    reach: f64,
    tol: Tolerance,
) -> Option<bool> {
    use std::f64::consts::TAU;
    let size = |q: Point3| q.x().abs() + q.y().abs() + q.z().abs();
    let rounding = 64.0 * f64::EPSILON * size(p).max(size(start)).max(size(end));
    let (t0, t1) = curve.domain_with_endpoints(start, end);
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    let ends = (p - start).length().min((p - end).length());
    let foot = match curve {
        EdgeCurve::Line => Some(point_to_segment(p, start, end)),
        EdgeCurve::Circle(c) => {
            let t = c.project(p);
            let t = lo + (t - lo).rem_euclid(TAU);
            (t <= hi).then(|| (c.evaluate(t) - p).length())
        }
        EdgeCurve::Ellipse(e) => Some(ellipse_arc_least(e, p, (lo, hi), tol.linear)?),
        EdgeCurve::NurbsCurve(n) => {
            brepkit_math::nurbs::projection::project_point_to_curve(n, p, 1e-12)
                .ok()
                .filter(|hit| (lo..=hi).contains(&hit.parameter))
                .map(|hit| hit.distance)
        }
    };
    Some(foot.map_or(ends, |d| d.min(ends)) <= reach + rounding)
}

/// The least distance from `p` to the arc of `ellipse` over the parameters
/// `lo` to `hi`, at the places inside the arc where the distance comes
/// least, which lie at the roots of `(E - p) . E'`, half the slope of the
/// squared distance. On a thin ellipse a point can have its nearest place
/// on the whole ellipse outside the arc, and another inside it. The slope
/// is `A sin t + B cos t + C sin 2t + D cos 2t`, for `E(t) = c + U cos t +
/// V sin t`, `w = c - p`, `A = -w . U`, `B = w . V`, `C = (|V|² - |U|²) / 2`
/// and `D = U . V`. Each piece of the range is halved until Taylor's bounds
/// about its middle, with the rounding, keep the slope off zero along it,
/// or keep its own slope off zero so that it holds at most one root, found
/// by halving where the slope changes sign, or until it moves the arc's
/// point by less than `step`: the distance at its middle, less how far its
/// point moves across it, then stands for it. `None` where the range takes
/// more pieces than that to read.
fn ellipse_arc_least(
    ellipse: &brepkit_math::curves::Ellipse3D,
    p: Point3,
    (lo, hi): (f64, f64),
    step: f64,
) -> Option<f64> {
    const MOST_PIECES: usize = 1 << 12;
    let (u, v) = (
        ellipse.u_axis() * ellipse.semi_major(),
        ellipse.v_axis() * ellipse.semi_minor(),
    );
    let w = ellipse.center() - p;
    let (a, b) = (-w.dot(u), w.dot(v));
    let (c, d) = (0.5 * (v.dot(v) - u.dot(u)), u.dot(v));
    let speed = u.length() + v.length();
    if !(speed.is_finite() && speed > 0.0 && hi > lo) {
        return None;
    }
    let shortest = step / speed;
    let size = a.abs() + b.abs();
    let bend = 4.0f64.madd(c.abs() + d.abs(), size);
    // The rounding in each of the slope and its own slope: of the four
    // coefficients, each a dot product, and of the sum of their terms.
    let err = 16.0 * f64::EPSILON * w.length().madd(speed, u.dot(u) + v.dot(v));
    let slope = |t: f64| {
        let (s, k) = t.sin_cos();
        let (s2, k2) = (2.0 * s * k, k.madd(k, -s * s));
        a.madd(s, b * k) + c.madd(s2, d * k2)
    };
    let turn = |t: f64| {
        let (s, k) = t.sin_cos();
        let (s2, k2) = (2.0 * s * k, k.madd(k, -s * s));
        a.madd(k, -b * s) + 2.0 * c.madd(k2, -d * s2)
    };
    let off = |t: f64| (ellipse.evaluate(t) - p).length();
    let mut least = f64::INFINITY;
    let mut pieces = vec![(lo, hi)];
    let mut read = 0;
    while let Some((x, y)) = pieces.pop() {
        read += 1;
        if read > MOST_PIECES {
            return None;
        }
        let (m, r) = (f64::midpoint(x, y), 0.5 * (y - x));
        let (f, f1) = (slope(m), turn(m));
        if f.abs() > f1.abs().madd(r, (0.5 * bend * r).madd(r, err.madd(r, err))) {
            continue;
        }
        if f1.abs() > bend.madd(r, err) {
            let (fx, fy) = (slope(x), slope(y));
            if fx.abs() <= err {
                least = least.min(off(x));
            }
            if fy.abs() <= err {
                least = least.min(off(y));
            }
            if fx.abs() > err && fy.abs() > err && (fx > 0.0) != (fy > 0.0) {
                let (mut x, mut y) = (x, y);
                for _ in 0..64 {
                    let h = f64::midpoint(x, y);
                    if h <= x || h >= y {
                        break;
                    }
                    if (slope(h) > 0.0) == (fx > 0.0) {
                        x = h;
                    } else {
                        y = h;
                    }
                }
                least = least.min(off(x).min(off(y)));
            }
            continue;
        }
        if y - x <= shortest {
            least = least.min((off(m) - speed * r).max(0.0));
            continue;
        }
        pieces.push((m, y));
        pieces.push((x, m));
    }
    Some(least)
}

/// How near a face's wire a point of its surface counts as on the wire:
/// ten tolerances, or more far from the origin, where reading the point's
/// place on the surface rounds its coordinates' size away.
pub(super) fn trim_reach(p: Point3, tol: Tolerance) -> f64 {
    let size = p.x().abs() + p.y().abs() + p.z().abs();
    (10.0 * tol.linear).max(64.0 * f64::EPSILON * size)
}

/// Adds to the sample scan's `crossings` the roots `found` on the surface
/// that the face holds (`held`), in order along the curve. Roots read
/// exactly cover the curve's whole range, every piece of which the exact
/// pass resolved: they are the whole answer, all kept however near each
/// other they lie (a thin tube's two walls lie its diameter apart), and
/// the scan's crossings and contacts go, however far from them they lie
/// (a sample 1e-4 from a touch reads a second contact). Roots read at
/// samples join the scan's crossings that the face holds, within its
/// wires' margin counting (`on_face`), each only away from every crossing
/// held so far, as two flips a sample step apart are still two crossings.
fn merge_roots(
    crossings: &mut Vec<(f64, Point3)>,
    found: Vec<(f64, Point3)>,
    exact: bool,
    (held, on_face): (impl Fn(Point3) -> bool, impl Fn(Point3) -> bool),
    tol: Tolerance,
) {
    let found = found.into_iter().filter(|&(_, p)| held(p));
    if exact {
        *crossings = found.collect();
    } else {
        let near = 100.0 * tol.linear;
        crossings.retain(|&(_, p)| on_face(p));
        for (t, p) in found {
            if crossings.iter().all(|&(_, cp)| (p - cp).length() >= near) {
                crossings.push((t, p));
            }
        }
    }
    crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
}

/// Find edge-plane crossings using algebraic ray-plane intersection.
#[allow(clippy::too_many_arguments)]
pub(super) fn find_edge_plane_crossings(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    t0: f64,
    t1: f64,
    normal: Vec3,
    d: f64,
    tol: Tolerance,
) -> Vec<(f64, Point3)> {
    if matches!(curve, EdgeCurve::Line) {
        let dir = end_pos - start_pos;
        let denom = dir.dot(normal);

        // 1e-15 checks for mathematical degeneracy (line parallel to
        // plane), not geometric tolerance.
        if denom.abs() < 1e-15 {
            // Line parallel to plane — no single crossing
            return Vec::new();
        }

        let origin_dot =
            start_pos.x() * normal.x() + start_pos.y() * normal.y() + start_pos.z() * normal.z();
        let s = (d - origin_dot) / denom;

        // s is in [0, 1] parameterization of start..end
        if !(-1e-7..=1.0 + 1e-7).contains(&s) {
            return Vec::new();
        }

        let s_clamped = s.clamp(0.0, 1.0);
        let pt = start_pos + dir * s_clamped;
        let t = s_clamped.madd(t1 - t0, t0);
        vec![(t, pt)]
    } else if matches!(curve, EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_)) {
        conic_plane_crossings(curve, start_pos, end_pos, t0, t1, normal, d, tol)
    } else {
        find_crossings_by_sampling(
            curve,
            start_pos,
            end_pos,
            t0,
            t1,
            &|pt: Point3| pt.x() * normal.x() + pt.y() * normal.y() + pt.z() * normal.z() - d,
            tol.linear,
        )
    }
}

/// A circle or ellipse edge's crossings of the plane `normal·p = d`.
///
/// `normal·C(t) - d` is a sinusoid in the conic's angle, so three evaluations
/// fix it and its roots are closed-form, exact where a sampled search lands a
/// grazing sample's neighbourhood a few 1e-8 off the root. A contact within
/// the tolerance of tangency counts once.
#[allow(clippy::too_many_arguments)]
fn conic_plane_crossings(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    t0: f64,
    t1: f64,
    normal: Vec3,
    d: f64,
    tol: Tolerance,
) -> Vec<(f64, Point3)> {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    let at = |t: f64| curve.evaluate_with_endpoints(t, start_pos, end_pos);
    let f = |t: f64| {
        let p = at(t);
        normal
            .x()
            .madd(p.x(), normal.y().madd(p.y(), normal.z() * p.z()))
            - d
    };
    let (f0, fq, fp) = (f(0.0), f(FRAC_PI_2), f(PI));
    let c = 0.5 * (f0 + fp);
    let (a, b) = (0.5 * (f0 - fp), fq - c);
    let amp = a.hypot(b);
    if amp <= 1e-12 {
        return Vec::new();
    }
    let ratio = -c / amp;
    if ratio.abs() > 1.0 + tol.linear / amp {
        return Vec::new();
    }
    let (phase, delta) = (b.atan2(a), ratio.clamp(-1.0, 1.0).acos());
    // Near tangency `acos` parts the double root by its rounding, so roots
    // whose points lie within the tolerance band are the one contact, at the
    // sinusoid's extreme on the plane's side.
    let extreme = if ratio < 0.0 { phase + PI } else { phase };
    let (pair, tangent) = ([phase - delta, phase + delta], [extreme]);
    let roots: &[f64] = if (at(pair[0]) - at(pair[1])).length() <= 10.0 * tol.linear {
        &tangent
    } else {
        &pair
    };
    // Each of two roots moves no more than halfway to the other.
    let reach = if roots.len() == 2 {
        0.5 * (at(pair[0]) - at(pair[1])).length()
    } else {
        0.0
    };
    // A closed edge runs a whole turn from its seam vertex, as
    // `EdgeCurve::domain_with_endpoints` reads it.
    let closed = (start_pos - end_pos).length() < 1e-9;
    let mut out: Vec<(f64, Point3)> = Vec::new();
    for &root in roots {
        let from_start = (root - t0).rem_euclid(TAU);
        let t = t0 + from_start;
        let (step, p) = match conic_axes(curve) {
            Some(axes) => settle_conic_crossing(at(t), t, axes, normal, d, reach),
            None => (0.0, at(t)),
        };
        // The settled crossing's angle from the edge's start, the step
        // added to the root's own: the edge holds it where that lies on
        // its span, a closed edge's taken round its seam, or where it lies
        // within the tolerance of one of the edge's ends.
        let along = from_start + step;
        if closed {
            // A step just below the seam, a ring's crossing at its own
            // angle 0, rounds up to a whole turn; it stays at the seam.
            let round = along.rem_euclid(TAU);
            out.push((t0 + if round < TAU { round } else { 0.0 }, p));
        } else if (0.0..=t1 - t0).contains(&along) {
            out.push((t0 + along, p));
        } else if (p - end_pos).length() <= tol.linear {
            out.push((t1, p));
        } else if (p - start_pos).length() <= tol.linear {
            out.push((t0, p));
        }
    }
    out.sort_by(|x, y| x.0.total_cmp(&y.0));
    out
}

/// The semi-axis vectors `a u` and `b v` of a circle or an ellipse
/// `centre + a u cos t + b v sin t`.
pub(super) fn conic_axes(curve: &EdgeCurve) -> Option<(Vec3, Vec3)> {
    match curve {
        EdgeCurve::Circle(c) => Some((c.u_axis() * c.radius(), c.v_axis() * c.radius())),
        EdgeCurve::Ellipse(e) => Some((e.u_axis() * e.semi_major(), e.v_axis() * e.semi_minor())),
        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => None,
    }
}

/// A conic's crossing of the plane `normal·p = d` from `point`, its point at
/// `t`, a root of the closed-form solve, and the crossing's step `δ` in
/// parameter from `t`. The step is kept apart from `t`: it can be under the
/// spacing of floats near `t` and still move the point by more than the
/// tolerance, so a caller reads which side of an arc's end the crossing
/// lies on from the step, not from `t + δ`.
///
/// The conic's point carries the rounding of its centre's coordinates and
/// the root that of the solve: a flat leaning 5e-8 off a bore's axis meets
/// the bore along an ellipse whose centre lies 1e8 away, where the two put
/// a crossing 1.2e-7 off the plane. The crossing is found again in a frame
/// at `point`: the conic's change from `t` over a step `δ`, `a u (cos(t+δ)
/// - cos t) + b v (sin(t+δ) - sin t)`, is written as products with
/// `2 sin(δ/2)`, free of the centre and of the rounding of `t + δ`, and
/// Newton steps on `δ` bring the point onto the plane. `point` is kept when
/// the crossing would move farther than `reach` or lie no nearer the plane.
pub(super) fn settle_conic_crossing(
    point: Point3,
    t: f64,
    (au, bv): (Vec3, Vec3),
    normal: Vec3,
    d: f64,
    reach: f64,
) -> (f64, Point3) {
    let off = |q: Point3| {
        normal
            .x()
            .madd(q.x(), normal.y().madd(q.y(), normal.z() * q.z()))
            - d
    };
    let change = |delta: f64| {
        let chord = 2.0 * (0.5 * delta).sin();
        let mid = 0.5f64.madd(delta, t);
        au * (-chord * mid.sin()) + bv * (chord * mid.cos())
    };
    let start = off(point);
    let mut delta = 0.0;
    for _ in 0..4 {
        let s = t + delta;
        let slope = normal.dot(bv * s.cos() - au * s.sin());
        let step = (start + normal.dot(change(delta))) / slope;
        if !step.is_finite() {
            return (0.0, point);
        }
        delta -= step;
    }
    let moved = change(delta);
    let settled = point + moved;
    if moved.length() <= reach && off(settled).abs() <= start.abs() {
        (delta, settled)
    } else {
        (0.0, point)
    }
}

/// What an edge's pass over a face finds before anything is added: `None`
/// when the edge lies on the face's surface (16 samples within the
/// tolerance), else where it crosses the surface.
type Survey = Option<Vec<(f64, Point3)>>;

/// [`Survey`] of one edge and one face's surface.
#[allow(clippy::too_many_arguments)]
fn survey(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    t0: f64,
    t1: f64,
    surface: &FaceSurface,
    hull: Option<Aabb3>,
    pieces: Option<&[Aabb3]>,
    tol: Tolerance,
) -> Survey {
    // An edge every point of which lies farther from a B-spline surface
    // than the scan below reads as near it crosses it nowhere: the scan's
    // distances are those of points of the surface, or bounds below them,
    // and it keeps only crossings within the tolerance of the surface.
    if let (FaceSurface::Nurbs(nurbs), Some(pieces)) = (surface, pieces)
        && let Some(index) = nurbs.span_index()
        && pieces
            .iter()
            .all(|b| index.box_clears(nurbs, b, 2.0 * NEAR_LIMIT * tol.linear))
    {
        return Some(Vec::new());
    }
    let n_chk = 16;
    let edge_on_surface = (0..=n_chk).all(|i| {
        let t = t0 + (t1 - t0) * (f64::from(i) / f64::from(n_chk));
        let pt = curve.evaluate_with_endpoints(t, start_pos, end_pos);
        distance_to_surface_near(pt, surface, hull, tol) < tol.linear
    });
    if edge_on_surface {
        return None;
    }
    Some(match surface {
        FaceSurface::Plane { normal, d } => {
            find_edge_plane_crossings(curve, start_pos, end_pos, t0, t1, *normal, *d, tol)
        }
        _ => find_edge_surface_crossings(curve, start_pos, end_pos, t0, t1, surface, hull, tol),
    })
}

/// The [`Survey`] of every edge and face pair that [`check_edge_face_pairs`]
/// examines, by edge index and then face index. A survey reads only the
/// edge's curve and the face's surface, which adding vertices leaves as they
/// are, so the pairs are surveyed in parallel up front; the pass then takes
/// them in its own order.
#[allow(clippy::too_many_arguments)]
fn survey_pairs(
    topo: &Topology,
    edges: &[EdgeId],
    faces: &[FaceId],
    face_boundary_edges: &[HashSet<EdgeId>],
    face_aabbs: &[Aabb3],
    hulls: &[Option<Aabb3>],
    tol: Tolerance,
) -> Vec<std::collections::HashMap<usize, Survey>> {
    /// An edge and a face to survey, with the edge's curve and ends.
    struct Pair<'a> {
        edge_idx: usize,
        face_idx: usize,
        curve: &'a EdgeCurve,
        start_pos: Point3,
        end_pos: Point3,
        t0: f64,
        t1: f64,
        surface: &'a FaceSurface,
    }
    let surfaces: Vec<Option<&FaceSurface>> = faces
        .iter()
        .map(|&fid| {
            topo.face(fid)
                .ok()
                .map(brepkit_topology::face::Face::surface)
        })
        .collect();
    let mut pieces: Vec<Option<Vec<Aabb3>>> = (0..edges.len()).map(|_| None).collect();
    let mut pairs = Vec::new();
    for (edge_idx, &eid) in edges.iter().enumerate() {
        let Some((curve, start_pos, end_pos, t0, t1)) = topo.edge(eid).ok().and_then(|edge| {
            let sp = topo.vertex(edge.start()).ok()?.point();
            let ep = topo.vertex(edge.end()).ok()?.point();
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            Some((edge.curve(), sp, ep, t0, t1))
        }) else {
            continue;
        };
        // The same box and the same rejections as the pass.
        let edge_aabb = edge_box(curve, start_pos, end_pos, t0, t1, tol);
        // An edge's piece boxes serve only its pairs with B-spline faces,
        // so they are made for the first such pair that is kept.
        let mut boxed = false;
        for (face_idx, surface) in surfaces.iter().enumerate() {
            let Some(surface) = surface else {
                continue;
            };
            if face_boundary_edges[face_idx].contains(&eid) {
                continue;
            }
            if let Some(ea) = &edge_aabb
                && !ea.intersects(face_aabbs[face_idx])
            {
                continue;
            }
            if let (Some(ea), Some(hull), EdgeCurve::Line) = (&edge_aabb, hulls[face_idx], curve)
                && !ea.intersects(hull.expanded(tol.linear))
            {
                continue;
            }
            if !boxed && matches!(surface, FaceSurface::Nurbs(_)) {
                pieces[edge_idx] = curve_piece_boxes(curve, start_pos, end_pos, t0, t1);
                boxed = true;
            }
            pairs.push(Pair {
                edge_idx,
                face_idx,
                curve,
                start_pos,
                end_pos,
                t0,
                t1,
                surface,
            });
        }
    }
    let run = |pair: &Pair<'_>| {
        survey(
            pair.curve,
            pair.start_pos,
            pair.end_pos,
            pair.t0,
            pair.t1,
            pair.surface,
            hulls[pair.face_idx],
            pieces[pair.edge_idx].as_deref(),
            tol,
        )
    };
    #[cfg(not(target_arch = "wasm32"))]
    let found: Vec<Survey> = {
        use rayon::prelude::*;
        pairs.par_iter().map(run).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let found: Vec<Survey> = pairs.iter().map(run).collect();
    let mut surveys: Vec<std::collections::HashMap<usize, Survey>> = (0..edges.len())
        .map(|_| std::collections::HashMap::new())
        .collect();
    for (pair, found) in pairs.iter().zip(found) {
        surveys[pair.edge_idx].insert(pair.face_idx, found);
    }
    surveys
}

/// Boxes that together hold every point an edge's curve takes over its
/// parameters `t0` to `t1`: a line's in eight pieces; a circle's or an
/// ellipse's in sixteen arcs, each the box of its ends grown by the arc's sag
/// bound (the most its second derivative reaches, times its angle squared
/// over eight); a
/// B-spline's the boxes of the nets of the Bezier pieces the range runs
/// over, each piece within the hull of its net. `None` where a weight is not
/// positive, the range reaches past the B-spline's knots (where its end
/// pieces run on out of their hulls), the pieces cannot be read, or a box
/// is not finite.
pub fn curve_piece_boxes(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    t0: f64,
    t1: f64,
) -> Option<Vec<Aabb3>> {
    let finite = |p: Point3| p.x().is_finite() && p.y().is_finite() && p.z().is_finite();
    piece_boxes(curve, start_pos, end_pos, t0, t1)
        .filter(|boxes| boxes.iter().all(|b| finite(b.min) && finite(b.max)))
}

/// [`curve_piece_boxes`], whose boxes may not be finite.
fn piece_boxes(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    t0: f64,
    t1: f64,
) -> Option<Vec<Aabb3>> {
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    if !(lo.is_finite() && hi.is_finite()) {
        return None;
    }
    let grown = |b: Aabb3, by: f64| {
        let size = b.min.x().abs().max(b.min.y().abs()).max(b.min.z().abs())
            + b.max.x().abs().max(b.max.y().abs()).max(b.max.z().abs());
        b.expanded(by + 1e-9 * size.max(1.0))
    };
    let arcs = |at: &dyn Fn(f64) -> Point3, radius: f64| -> Vec<Aabb3> {
        const ARCS: usize = 16;
        let step = (hi - lo) / ARCS as f64;
        (0..ARCS)
            .map(|k| {
                let a = (k as f64).madd(step, lo);
                let b = if k + 1 == ARCS { hi } else { a + step };
                let w = b - a;
                grown(Aabb3::from_points([at(a), at(b)]), radius * w * w / 8.0)
            })
            .collect()
    };
    match curve {
        EdgeCurve::Line => {
            const PIECES: usize = 8;
            let at = |t: f64| start_pos + (end_pos - start_pos) * t;
            let step = (hi - lo) / PIECES as f64;
            Some(
                (0..PIECES)
                    .map(|k| {
                        let a = (k as f64).madd(step, lo);
                        let b = if k + 1 == PIECES { hi } else { a + step };
                        grown(Aabb3::from_points([at(a), at(b)]), 0.0)
                    })
                    .collect(),
            )
        }
        EdgeCurve::Circle(c) => Some(arcs(
            &|t| c.evaluate(t),
            conic_reach(c.radius(), c.radius(), c.u_axis(), c.v_axis()),
        )),
        EdgeCurve::Ellipse(e) => Some(arcs(
            &|t| e.evaluate(t),
            conic_reach(e.semi_major(), e.semi_minor(), e.u_axis(), e.v_axis()),
        )),
        EdgeCurve::NurbsCurve(n) => {
            // A weight below the least normal float can carry the curve out
            // of its control box, as one that is not positive can.
            let unbounded = |w: &f64| *w <= 0.0 || !w.is_normal();
            let (first, last) = n.domain();
            if lo < first || hi > last || n.weights().iter().any(unbounded) {
                return None;
            }
            let segments = brepkit_math::nurbs::decompose::curve_to_bezier_segments(n).ok()?;
            let boxes: Vec<Aabb3> = segments
                .iter()
                .filter(|seg| {
                    let k = seg.knots();
                    k.first().is_some_and(|&a| a <= hi) && k.last().is_some_and(|&b| b >= lo)
                })
                .map(|seg| {
                    if seg.weights().iter().any(unbounded) {
                        return None;
                    }
                    Aabb3::try_from_points(seg.control_points().iter().copied())
                        .map(|b| grown(b, 0.0))
                })
                .collect::<Option<_>>()?;
            (!boxes.is_empty()).then_some(boxes)
        }
    }
}

/// The most `|a cos t u + b sin t v|` reaches over `t`, the size of the
/// second derivative of a conic on axes `u` and `v` that need not be unit or
/// square: its square is no more than the larger of `(a |u|)²` and
/// `(b |v|)²` plus `|a b u . v|`.
pub(super) fn conic_reach(a: f64, b: f64, u: Vec3, v: Vec3) -> f64 {
    // The axes are scaled before they are multiplied: a large radius on
    // short axes is an ordinary conic, but the product of the two lengths
    // can overflow on its own.
    let (u, v) = (u * a, v * b);
    let most = u.length().max(v.length());
    (most * most + u.dot(v).abs()).sqrt()
}

/// Find edge-surface crossings by sampling the distance to the surface and refining.
#[allow(clippy::too_many_arguments)]
fn find_edge_surface_crossings(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    t0: f64,
    t1: f64,
    surface: &FaceSurface,
    hull: Option<Aabb3>,
    tol: Tolerance,
) -> Vec<(f64, Point3)> {
    let n = N_SAMPLES;
    let mut crossings = Vec::new();
    let mut prev_dist = f64::MAX;
    let mut prev_t = t0;

    let samples: Vec<(f64, Point3)> = (0..=n)
        .map(|i| {
            let t = t0 + (t1 - t0) * (i as f64 / n as f64);
            (t, curve.evaluate_with_endpoints(t, start_pos, end_pos))
        })
        .collect();
    // On a NURBS face each sample's one projection gives its distance and,
    // within a sample step of the patch's hull (a crossing lies within a
    // step of the samples either side of it), the side of the surface it
    // lies on, for the sign-change scan below.
    let nurbs = matches!(surface, FaceSurface::Nurbs(_));
    let step = samples
        .windows(2)
        .map(|w| (w[1].1 - w[0].1).length())
        .fold(0.0_f64, f64::max);
    let hull_gap = |p: Point3| {
        hull.map_or(0.0, |h| {
            let gap = |x: f64, lo: f64, hi: f64| (lo - x).max(x - hi).max(0.0);
            gap(p.x(), h.min.x(), h.max.x())
                .hypot(gap(p.y(), h.min.y(), h.max.y()))
                .hypot(gap(p.z(), h.min.z(), h.max.z()))
        })
    };
    let probed: Vec<(f64, Option<f64>)> = samples
        .iter()
        .map(|&(_, p)| {
            let g = hull_gap(p);
            if !nurbs || g > step + tol.linear {
                return (distance_to_surface_near(p, surface, hull, tol), None);
            }
            let foot = surface
                .project_point(p)
                .and_then(|(u, v)| surface.evaluate(u, v).map(|q| (q, surface.normal(u, v))));
            match foot {
                Some((q, normal)) => {
                    let dist = if g > NEAR_LIMIT * tol.linear {
                        g
                    } else {
                        (p - q).length()
                    };
                    (dist, Some((p - q).dot(normal)))
                }
                None => (distance_to_surface_near(p, surface, hull, tol), None),
            }
        })
        .collect();

    // A run of samples within the tolerance of the surface holds a contact
    // where the edge comes nearest to it, not one at each sample. An edge
    // nearly tangent to the surface stays within the tolerance over a long
    // stretch (a ball's equator 3e-7 inside a rod's wall for a third of a
    // turn), and a crossing at each of its samples would cut it into pieces
    // that all lie on the surface. Where the edge passes to the other side
    // inside the run, each such crossing is kept: a line 6e-8 inside a ball
    // at its middle crosses it twice, 2385 tolerances apart. Each touch the
    // run also holds, a least of the distance apart from the crossings, is
    // kept as well.
    let mut run: Option<(usize, usize)> = None;
    let near_a_crossing = |t: f64, crossings: &[(f64, Point3)]| {
        crossings
            .iter()
            .any(|&(ct, _)| (t - ct).abs() < ((t1 - t0) / (n as f64) * 2.0).abs())
    };
    let close_run = |first: usize, last: usize, best: usize, crossings: &mut Vec<_>| {
        if first == last {
            let t = samples[first].0;
            if first > 0 && !near_a_crossing(t, crossings) {
                crossings.push(refine_crossing(
                    curve,
                    start_pos,
                    end_pos,
                    samples[first - 1].0,
                    t,
                    surface,
                    tol,
                ));
            }
        } else {
            let around: Vec<f64> = (first.saturating_sub(1)..=(last + 1).min(n))
                .map(|k| samples[k].0)
                .collect();
            let flips = run_contacts(curve, start_pos, end_pos, &around, surface, tol);
            if !flips.is_empty() {
                let before = crossings.len();
                for (t, p) in flips {
                    if !near_a_crossing(t, &crossings[..before]) {
                        crossings.push((t, p));
                    }
                }
                return;
            }
            let found = tangent_contact(curve, start_pos, end_pos, &around, surface, tol)
                .unwrap_or_else(|| {
                    refine_crossing(
                        curve,
                        start_pos,
                        end_pos,
                        samples[best.saturating_sub(1)].0,
                        samples[(best + 1).min(n)].0,
                        surface,
                        tol,
                    )
                });
            if !near_a_crossing(found.0, crossings) {
                crossings.push(found);
            }
        }
    };
    for (i, (&(t, _), &(dist, _))) in samples.iter().zip(&probed).enumerate() {
        if dist < tol.linear {
            run = Some(match run {
                Some((first, best)) if probed[best].0 <= dist => (first, best),
                Some((first, _)) => (first, i),
                None => (i, i),
            });
        } else if let Some((first, best)) = run.take() {
            close_run(first, i - 1, best, &mut crossings);
        } else if i > 0 && prev_dist > tol.linear && dist > tol.linear {
            let mid_t = f64::midpoint(prev_t, t);
            let mid_pt = curve.evaluate_with_endpoints(mid_t, start_pos, end_pos);
            let mid_dist = distance_to_surface_near(mid_pt, surface, hull, tol);
            if mid_dist < prev_dist.min(dist) && mid_dist < tol.linear * 2.0 {
                let refined = refine_crossing(curve, start_pos, end_pos, prev_t, t, surface, tol);
                if distance_to_surface(refined.1, surface) < tol.linear {
                    crossings.push(refined);
                }
            }

            // Tangent contact: near-surface sample triggers golden section minimum search
            if prev_dist < NEAR_LIMIT * tol.linear || dist < NEAR_LIMIT * tol.linear {
                let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
                let mut lo = prev_t;
                let mut hi = t;
                for _ in 0..30 {
                    let m1 = hi - phi * (hi - lo);
                    let m2 = lo + phi * (hi - lo);
                    let d1 = distance_to_surface(
                        curve.evaluate_with_endpoints(m1, start_pos, end_pos),
                        surface,
                    );
                    let d2 = distance_to_surface(
                        curve.evaluate_with_endpoints(m2, start_pos, end_pos),
                        surface,
                    );
                    if d1 < d2 {
                        hi = m2;
                    } else {
                        lo = m1;
                    }
                }
                let t_min = f64::midpoint(lo, hi);
                let pt_min = curve.evaluate_with_endpoints(t_min, start_pos, end_pos);
                if distance_to_surface(pt_min, surface) < tol.linear {
                    let is_dup = crossings.iter().any(|&(ct, _): &(f64, Point3)| {
                        (t_min - ct).abs() < ((t1 - t0) / (n as f64) * 2.0).abs()
                    });
                    if !is_dup {
                        let refined =
                            refine_crossing(curve, start_pos, end_pos, lo, hi, surface, tol);
                        crossings.push(refined);
                    }
                }
            }
        }

        prev_dist = dist;
        prev_t = t;
    }
    if let Some((first, best)) = run {
        close_run(first, n, best, &mut crossings);
    }

    // The samples find a crossing only where one lands within a few
    // tolerances of the surface; a transversal crossing between two of them
    // (a fillet's meridian arc through an envelope's NURBS corner) shows only
    // as the side of the surface flipping. On a NURBS face that flip is
    // bisected to the surface, and kept only where it lands on it: a flip
    // from the projection jumping to another part of the patch does not.
    if let FaceSurface::Nurbs(_) = surface {
        let side = |t: f64| -> Option<f64> {
            let pt = curve.evaluate_with_endpoints(t, start_pos, end_pos);
            let (u, v) = surface.project_point(pt)?;
            let on = surface.evaluate(u, v)?;
            Some((pt - on).dot(surface.normal(u, v)))
        };
        let mut prev: Option<(f64, f64)> = None;
        for (&(t, _), &(_, side_at)) in samples.iter().zip(&probed) {
            let Some(s) = side_at else {
                prev = None;
                continue;
            };
            if let Some((t_prev, s_prev)) = prev
                && (s_prev > 0.0) != (s > 0.0)
                && s_prev != 0.0
                && s != 0.0
            {
                let (mut lo, mut hi, mut s_lo) = (t_prev, t, s_prev);
                for _ in 0..60 {
                    let mid = f64::midpoint(lo, hi);
                    let Some(s_mid) = side(mid) else { break };
                    if (s_mid > 0.0) == (s_lo > 0.0) {
                        lo = mid;
                        s_lo = s_mid;
                    } else {
                        hi = mid;
                    }
                }
                let tc = f64::midpoint(lo, hi);
                let pc = curve.evaluate_with_endpoints(tc, start_pos, end_pos);
                // The sample scan may already hold this root; two roots a
                // sample step apart are still two crossings.
                if distance_to_surface(pc, surface) < tol.linear
                    && !crossings
                        .iter()
                        .any(|&(_, cp): &(f64, Point3)| (pc - cp).length() < tol.linear * 100.0)
                {
                    crossings.push((tc, pc));
                }
            }
            prev = Some((t, s));
        }
        crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
    }

    crossings
}

/// A line segment's crossings of a cylinder or cone, at their parameters.
fn line_crossings(
    start_pos: Point3,
    end_pos: Point3,
    t0: f64,
    t1: f64,
    surface: &FaceSurface,
) -> Vec<(f64, Point3)> {
    let d = end_pos - start_pos;
    let len_sq = d.dot(d);
    if len_sq <= 0.0 {
        return Vec::new();
    }
    super::phase_ff::line_segment_surface_crossings(start_pos, end_pos, surface)
        .into_iter()
        .map(|p| ((t1 - t0).madd((p - start_pos).dot(d) / len_sq, t0), p))
        .collect()
}

/// Where a curve nearly tangent to a surface comes nearest to it between
/// the first and last of the parameters `ts`: a root of its tangent's part
/// along the surface's normal that lies within the tolerance of the
/// surface, the nearest such root where there are several. The distance is
/// flat to second order there, so a search on it stops anywhere within the
/// square root of its rounding error (3e-5 along a ball's equator 3e-7
/// inside a rod's wall), but the tangent's normal part changes sign at a
/// rate that pins the point.
fn tangent_contact(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    ts: &[f64],
    surface: &FaceSurface,
    tol: Tolerance,
) -> Option<(f64, Point3)> {
    let across = |t: f64| -> Option<f64> {
        let p = curve.evaluate_with_endpoints(t, start_pos, end_pos);
        let (u, v) = surface.project_point(p)?;
        Some(
            curve
                .tangent_with_endpoints(t, start_pos, end_pos)
                .dot(surface.normal(u, v)),
        )
    };
    let mut best: Option<(f64, f64, Point3)> = None;
    let mut prev: Option<(f64, f64)> = None;
    for &t in ts {
        let Some(g) = across(t) else {
            prev = None;
            continue;
        };
        if let Some((t_prev, g_prev)) = prev
            && (g_prev > 0.0) != (g > 0.0)
        {
            let (mut lo, mut hi, mut g_lo) = (t_prev, t, g_prev);
            for _ in 0..60 {
                let mid = f64::midpoint(lo, hi);
                let Some(g_mid) = across(mid) else { break };
                if (g_mid > 0.0) == (g_lo > 0.0) {
                    lo = mid;
                    g_lo = g_mid;
                } else {
                    hi = mid;
                }
            }
            let tc = f64::midpoint(lo, hi);
            let pc = curve.evaluate_with_endpoints(tc, start_pos, end_pos);
            let d = distance_to_surface(pc, surface);
            if d < tol.linear && best.is_none_or(|(bd, _, _)| d < bd) {
                best = Some((d, tc, pc));
            }
        }
        prev = Some((t, g));
    }
    best.map(|(_, t, p)| (t, p))
}

/// Whether `eid`, a B-spline edge read from a file and standing off its own
/// faces by more than the tolerance (its recorded gap, at most 1e-2), bounds a
/// cylinder face whose cylinder is `surface` to within that gap: the edge lies
/// on `surface`, and its sampled crossings with it are its fit error.
fn lies_on_a_wall_like(
    topo: &Topology,
    eid: EdgeId,
    curve: &EdgeCurve,
    surface: &FaceSurface,
    tol: Tolerance,
) -> bool {
    let (EdgeCurve::NurbsCurve(_), FaceSurface::Cylinder(c)) = (curve, surface) else {
        return false;
    };
    let Some(gap) = topo
        .edge(eid)
        .ok()
        .and_then(brepkit_topology::edge::Edge::tolerance)
    else {
        return false;
    };
    if gap <= tol.linear || gap > 1e-2 {
        return false;
    }
    topo.faces_of_edge(eid).into_iter().any(|f| {
        let Ok(face) = topo.face(f) else {
            return false;
        };
        let FaceSurface::Cylinder(w) = face.surface() else {
            return false;
        };
        let (a, b) = (c.axis().normalize(), w.axis().normalize());
        let (Ok(a), Ok(b)) = (a, b) else {
            return false;
        };
        let off = w.origin() - c.origin();
        let across = off - a * off.dot(a);
        (c.radius() - w.radius()).abs() <= gap
            && a.cross(b).length() <= tol.angular.max(1e-9)
            && across.length() <= gap
    })
}

/// The crossings at `ts` (in order along the edge) less each pair of
/// neighbours where a B-spline edge read from a file, standing off its own
/// faces by more than the tolerance (its recorded gap), only wobbles across
/// `surface` and back: between the two it stays within that gap of the
/// surface. Such a pair is the edge's fit error where it runs tangent to the
/// surface (a boss's rim along a ring round the boss), not two crossings.
#[allow(clippy::too_many_arguments)]
fn drop_grazing_pairs(
    topo: &Topology,
    eid: EdgeId,
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    surface: &FaceSurface,
    tol: Tolerance,
    ts: Vec<(f64, Point3)>,
) -> Vec<(f64, Point3)> {
    const STEPS: u32 = 16;
    if !matches!(curve, EdgeCurve::NurbsCurve(_)) || ts.len() < 2 {
        return ts;
    }
    let Some(gap) = topo
        .edge(eid)
        .ok()
        .and_then(brepkit_topology::edge::Edge::tolerance)
    else {
        return ts;
    };
    if gap <= tol.linear || gap > 1e-2 {
        return ts;
    }
    let hugs = |a: f64, b: f64| {
        (1..STEPS).all(|k| {
            let t = a + (b - a) * f64::from(k) / f64::from(STEPS);
            distance_to_surface(
                curve.evaluate_with_endpoints(t, start_pos, end_pos),
                surface,
            ) <= gap
        })
    };
    let mut out = Vec::with_capacity(ts.len());
    let mut k = 0;
    while k < ts.len() {
        if k + 1 < ts.len() && hugs(ts[k].0, ts[k + 1].0) {
            log::debug!(
                "EF: edge {eid:?} (gap {gap:.2e}) grazes its face between t={:.6} and t={:.6}",
                ts[k].0,
                ts[k + 1].0
            );
            k += 2;
        } else {
            out.push(ts[k]);
            k += 1;
        }
    }
    out
}

/// The span of the samples that the crossing scan reads, lying within the
/// tolerance of `surface` next to each other around a contact at `t`, where
/// at least two do and the curve stays on one side of the surface across
/// them: the stretch along which the curve grazes the surface. A curve
/// that passes through the surface in that stretch crosses it there.
fn tangent_band(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    (t0, t1): (f64, f64),
    t: f64,
    surface: &FaceSurface,
    tol: Tolerance,
) -> Option<(f64, f64)> {
    let n = N_SAMPLES;
    let at = |i: usize| t0 + (t1 - t0) * (i as f64 / n as f64);
    let within = |i: usize| {
        distance_to_surface(
            curve.evaluate_with_endpoints(at(i), start_pos, end_pos),
            surface,
        ) < tol.linear
    };
    let along = ((t - t0) / (t1 - t0) * n as f64).clamp(0.0, n as f64);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (below, above) = (along.floor() as usize, along.ceil() as usize);
    let start = [below, above].into_iter().find(|&i| within(i))?;
    let (mut lo, mut hi) = (start, start);
    while lo > 0 && within(lo - 1) {
        lo -= 1;
    }
    while hi < n && within(hi + 1) {
        hi += 1;
    }
    if hi == lo {
        return None;
    }
    let around = (lo.saturating_sub(1)..=(hi + 1).min(n)).map(at);
    run_crossings(curve, start_pos, end_pos, around, surface, tol)
        .is_empty()
        .then(|| (at(lo).min(at(hi)), at(lo).max(at(hi))))
}

/// Where a curve passes from one side of a surface to the other between
/// the first and last of the parameters `ts`, each bisected onto the
/// surface and kept where it lands within the tolerance of it. A parameter
/// whose point lies within a thousandth of the tolerance of the surface
/// takes no side: where the curve touches the surface at a sample, as a
/// ball's equator touches a rod's wall, rounding alone sets that sample's
/// sign.
fn run_crossings(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    ts: impl IntoIterator<Item = f64>,
    surface: &FaceSurface,
    tol: Tolerance,
) -> Vec<(f64, Point3)> {
    let floor = 1e-3 * tol.linear;
    let side = |t: f64| -> Option<f64> {
        let pt = curve.evaluate_with_endpoints(t, start_pos, end_pos);
        let (u, v) = surface.project_point(pt)?;
        let on = surface.evaluate(u, v)?;
        Some((pt - on).dot(surface.normal(u, v)))
    };
    let mut out: Vec<(f64, Point3)> = Vec::new();
    let mut prev: Option<(f64, f64)> = None;
    for t in ts {
        let Some(s) = side(t) else {
            prev = None;
            continue;
        };
        if s.abs() <= floor {
            continue;
        }
        if let Some((t_prev, s_prev)) = prev
            && (s_prev > 0.0) != (s > 0.0)
        {
            let (mut lo, mut hi, mut s_lo) = (t_prev, t, s_prev);
            for _ in 0..60 {
                let mid = f64::midpoint(lo, hi);
                let Some(s_mid) = side(mid) else { break };
                if (s_mid > 0.0) == (s_lo > 0.0) {
                    lo = mid;
                    s_lo = s_mid;
                } else {
                    hi = mid;
                }
            }
            let tc = f64::midpoint(lo, hi);
            let pc = curve.evaluate_with_endpoints(tc, start_pos, end_pos);
            // Each change of side lies between its own two samples, so two
            // roots meet only where both land on one point.
            if distance_to_surface(pc, surface) < tol.linear
                && !out.iter().any(|&(_, q)| (pc - q).length() <= tol.linear)
            {
                out.push((tc, pc));
            }
        }
        prev = Some((t, s));
    }
    out
}

/// Where a curve meets a surface between the first and last of the
/// parameters `ts`: each change of side, as [`run_crossings`] finds them,
/// and each touch, where the distance comes down to a least within the
/// tolerance and rises again on the same side. A touch is a root of the
/// distance's rate, the curve's derivative along the surface's normal. A
/// touch and the contact beside it are one contact where the distance
/// between them rises less than a thousandth of the tolerance above the
/// higher of the two: a crossing is kept over a touch, and of two touches
/// the nearer to the surface. Two crossings stay apart as [`run_crossings`]
/// keeps them.
fn run_contacts(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    ts: &[f64],
    surface: &FaceSurface,
    tol: Tolerance,
) -> Vec<(f64, Point3)> {
    run_contacts_counted(curve, start_pos, end_pos, ts, surface, tol).0
}

/// [`run_contacts`], and how many intervals its search read.
///
/// Two roots of the rate can lie between two samples where it has one
/// sign, a touch and a most of the distance. Each interval is halved until
/// a bound on the rate's second derivative shows that it holds no root, or
/// one where the rate changes sign, or until it is shorter than the
/// tolerance or the distance can change across it by less than the merge
/// allows. A spline is cut at its knots first, where that derivative can
/// jump, and each knot span takes its own bound. Without a bound (a
/// B-spline surface) each interval is halved four times. Past
/// [`RUN_INTERVALS`] intervals, or [`MOST_HALVINGS`] halvings, an interval
/// is read once at its ends, as the samples alone are: a touch can then
/// hide in it, but no curve holds the search longer.
#[allow(clippy::too_many_lines)]
fn run_contacts_counted(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    ts: &[f64],
    surface: &FaceSurface,
    tol: Tolerance,
) -> (Vec<(f64, Point3)>, usize) {
    /// A contact's parameter, point and distance from the surface, and
    /// whether the curve passes through the surface there.
    struct Contact {
        t: f64,
        p: Point3,
        depth: f64,
        crossing: bool,
    }
    /// A parameter, the signed distance there and its rate.
    type Reading = (f64, f64, f64);
    /// Halvings without a bound on the rate.
    const UNBOUNDED_HALVINGS: u32 = 4;
    let floor = 1e-3 * tol.linear;
    // The point, the signed distance and its rate, the rate of a spline
    // read in its knot span `span` when one is given.
    let foot_on = |span: Option<usize>, t: f64| -> Option<(Point3, f64, f64)> {
        let pt = curve.evaluate_with_endpoints(t, start_pos, end_pos);
        let (u, v) = surface.project_point(pt)?;
        let normal = surface.normal(u, v);
        let side = (pt - surface.evaluate(u, v)?).dot(normal);
        let velocity = match (curve, span) {
            (EdgeCurve::NurbsCurve(n), Some(span)) => spline_velocity_in_span(n, span, t)?,
            _ => curve_velocity(curve, start_pos, end_pos, t),
        };
        Some((pt, side, velocity.dot(normal)))
    };
    let foot = |t: f64| foot_on(None, t);
    // The knot span of a spline that holds `[a, b]`.
    let span_of = |a: f64, b: f64| -> Option<usize> {
        let EdgeCurve::NurbsCurve(n) = curve else {
            return None;
        };
        let count = n.control_points().len();
        Some(brepkit_math::nurbs::basis::find_span(
            count,
            n.degree(),
            f64::midpoint(a, b),
            n.knots(),
        ))
    };
    // The bounds on the curve's first three derivatives over `[a, b]`,
    // which lies within one knot span of a spline.
    let speeds = |a: f64, b: f64| -> Option<[f64; 3]> {
        match (curve, span_of(a, b)) {
            (EdgeCurve::NurbsCurve(n), Some(span)) => spline_span_derivative_bounds(n, span),
            _ => curve_derivative_bounds(curve, start_pos, end_pos),
        }
    };
    // The bound on the curve's first derivative and on the rate's second
    // derivative over `[a, b]`.
    let bend = |a: f64, b: f64| -> Option<(f64, f64)> {
        let [c1, c2, c3] = speeds(a, b)?;
        let mid = curve.evaluate_with_endpoints(f64::midpoint(a, b), start_pos, end_pos);
        let (k2, k3) = distance_derivative_bounds(surface, mid, 0.5 * c1 * (b - a).abs())?;
        Some((c1, (k3 * c1).madd(c1 * c1, (3.0 * k2 * c1).madd(c2, c3))))
    };

    let mut contacts: Vec<Contact> =
        run_crossings(curve, start_pos, end_pos, ts.iter().copied(), surface, tol)
            .into_iter()
            .map(|(t, p)| Contact {
                t,
                p,
                depth: 0.0,
                crossing: true,
            })
            .collect();
    let mut cuts: Vec<f64> = ts.to_vec();
    // The mosts of the distance the search passes, for the rises below.
    let mut mosts: Vec<(f64, f64)> = Vec::new();
    // A spline is cut at its knots, and each interval reads its rates in
    // its own knot span: at a knot where the derivative jumps, a span
    // search reads it from the span after the knot. Where the rate changes
    // sign across a knot, the distance has a least or a most at the knot
    // itself. More knots in the run than the budget leave the run to its
    // samples alone.
    let mut over = false;
    if let (EdgeCurve::NurbsCurve(nurbs), [first, .., last]) = (curve, ts) {
        let (lo, hi) = (first.min(*last), first.max(*last));
        let knots = nurbs.knots();
        let inside =
            &knots[knots.partition_point(|&k| k <= lo)..knots.partition_point(|&k| k < hi)];
        over = inside.len() + cuts.len() > RUN_INTERVALS;
        if !over {
            let count = nurbs.control_points().len();
            let degree = nurbs.degree();
            let span_at = |end: usize| end.checked_sub(1).map(|s| s.clamp(degree, count - 1));
            let mut previous = f64::NEG_INFINITY;
            for &k in inside {
                if k <= previous {
                    continue;
                }
                previous = k;
                cuts.push(k);
                let (Some(before), Some(after)) = (
                    span_at(knots.partition_point(|&u| u < k)),
                    span_at(knots.partition_point(|&u| u <= k)),
                ) else {
                    continue;
                };
                let (Some((p, s, g_in)), Some((_, _, g_out))) =
                    (foot_on(Some(before), k), foot_on(Some(after), k))
                else {
                    continue;
                };
                if (g_in > 0.0) == (g_out > 0.0) {
                    continue;
                }
                let sign = if s < 0.0 { -1.0 } else { 1.0 };
                if s.abs() <= floor || (sign * g_in <= 0.0 && sign * g_out >= 0.0) {
                    if distance_to_surface(p, surface) < tol.linear {
                        contacts.push(Contact {
                            t: k,
                            p,
                            depth: s.abs(),
                            crossing: false,
                        });
                    }
                } else {
                    mosts.push((k, s.abs()));
                }
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    let mut stack: Vec<(Reading, Reading, u32)> = Vec::new();
    for pair in cuts.windows(2) {
        let on = span_of(pair[0], pair[1]);
        if let (Some((_, sa, ga)), Some((_, sb, gb))) = (foot_on(on, pair[0]), foot_on(on, pair[1]))
        {
            stack.push(((pair[0], sa, ga), (pair[1], sb, gb), 0));
        }
    }
    // Each parameter the search reads, with the signed distance there.
    let mut readings: Vec<(f64, f64)> = Vec::new();
    let mut read = 0_usize;
    while let Some(((a, s_a, g_a), (b, s_b, g_b), halvings)) = stack.pop() {
        read += 1;
        readings.push((a, s_a));
        readings.push((b, s_b));
        let width = b - a;
        let changes = (g_a > 0.0) != (g_b > 0.0);
        let spent = over || read > RUN_INTERVALS || halvings >= MOST_HALVINGS;
        let bound = if spent { None } else { bend(a, b) };
        let settled = spent
            || match bound {
                // One root where the rate's slope keeps its sign, none where
                // the rate cannot come down to zero from its values at the
                // ends.
                Some((_, m)) if changes => (g_b - g_a).abs() > m * width * width,
                Some((_, m)) => g_a.abs().min(g_b.abs()) > 0.125 * m * width * width,
                None => halvings >= UNBOUNDED_HALVINGS,
            };
        let short = bound.is_some_and(|(c1, m)| {
            c1 * width <= tol.linear
                || width * (0.125 * m).madd(width * width, g_a.abs().max(g_b.abs())) < floor
        });
        let on = span_of(a, b);
        if !(settled || short) {
            let mid = f64::midpoint(a, b);
            if let Some((_, s_m, g_m)) = foot_on(on, mid) {
                stack.push(((a, s_a, g_a), (mid, s_m, g_m), halvings + 1));
                stack.push(((mid, s_m, g_m), (b, s_b, g_b), halvings + 1));
                continue;
            }
        }
        if !changes {
            continue;
        }
        let (mut lo, mut hi, mut g_at_lo) = (a, b, g_a);
        for _ in 0..60 {
            let mid = f64::midpoint(lo, hi);
            let Some((_, _, g_mid)) = foot_on(on, mid) else {
                break;
            };
            if (g_mid > 0.0) == (g_at_lo > 0.0) {
                lo = mid;
                g_at_lo = g_mid;
            } else {
                hi = mid;
            }
        }
        let tm = f64::midpoint(lo, hi);
        let Some((pm, s_m, _)) = foot_on(on, tm) else {
            continue;
        };
        readings.push((tm, s_m));
        // A touch: the distance falls into the root and rises out of it on
        // one side of the surface. A most of it, or a least of the signed
        // distance beyond the surface between two crossings, is no contact.
        let sign = if s_m < 0.0 { -1.0 } else { 1.0 };
        if s_m.abs() > floor && (sign * g_a > 0.0 || sign * g_b < 0.0) {
            mosts.push((tm, s_m.abs()));
            continue;
        }
        if distance_to_surface(pm, surface) < tol.linear {
            contacts.push(Contact {
                t: tm,
                p: pm,
                depth: s_m.abs(),
                crossing: false,
            });
        }
    }
    // A change of side between two readings that the samples do not show:
    // a dip through the surface and back between two samples, which
    // crosses it on each side of its least.
    readings.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut known: Vec<f64> = contacts
        .iter()
        .filter(|c| c.crossing)
        .map(|c| c.t)
        .collect();
    known.sort_by(f64::total_cmp);
    let mut previous: Option<(f64, f64)> = None;
    for &(t, side) in &readings {
        if side.abs() <= floor {
            continue;
        }
        if let Some((t_prev, s_prev)) = previous
            && (s_prev > 0.0) != (side > 0.0)
            && known.partition_point(|&k| k < t_prev) == known.partition_point(|&k| k <= t)
        {
            let (mut lo, mut hi) = (t_prev, t);
            for _ in 0..60 {
                let mid = f64::midpoint(lo, hi);
                let Some((_, s_mid, _)) = foot(mid) else {
                    break;
                };
                if (s_mid > 0.0) == (s_prev > 0.0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let tc = f64::midpoint(lo, hi);
            if let Some((pc, _, _)) = foot(tc)
                && distance_to_surface(pc, surface) < tol.linear
            {
                contacts.push(Contact {
                    t: tc,
                    p: pc,
                    depth: 0.0,
                    crossing: true,
                });
            }
        }
        previous = Some((t, side));
    }
    contacts.sort_by(|a, b| a.t.total_cmp(&b.t));
    mosts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut samples: Vec<f64> = ts.to_vec();
    samples.sort_by(f64::total_cmp);
    // The most of the mosts' distances over each run of `2^j` of them from
    // each index, so any range of them reads in two lookups.
    let mut most_over: Vec<Vec<f64>> = vec![mosts.iter().map(|&(_, s)| s).collect()];
    while let Some(last) = most_over.last()
        && 2 * (1 << (most_over.len() - 1)) <= mosts.len()
    {
        let half = 1 << (most_over.len() - 1);
        let next = (0..=mosts.len() - 2 * half)
            .map(|i| last[i].max(last[i + half]))
            .collect();
        most_over.push(next);
    }
    // The most the distance reaches strictly between two parameters, read
    // at the samples there, at the mosts found and midway.
    let rise = |a: f64, b: f64| {
        let within = |xs: &[f64]| xs.partition_point(|&x| x <= a)..xs.partition_point(|&x| x < b);
        let read = samples[within(&samples)]
            .iter()
            .copied()
            .chain(std::iter::once(f64::midpoint(a, b)))
            .filter_map(|t| foot(t).map(|(_, s, _)| s.abs()))
            .fold(0.0_f64, f64::max);
        let (lo, hi) = (
            mosts.partition_point(|&(t, _)| t <= a),
            mosts.partition_point(|&(t, _)| t < b),
        );
        if hi <= lo {
            return read;
        }
        let level = (usize::BITS - 1 - (hi - lo).leading_zeros()) as usize;
        let span = 1 << level;
        read.max(most_over[level][lo])
            .max(most_over[level][hi - span])
    };
    let mut kept: Vec<Contact> = Vec::new();
    for c in contacts {
        if let Some(last) = kept.last_mut()
            && !(last.crossing && c.crossing)
            && ((last.p - c.p).length() <= tol.linear
                || rise(last.t, c.t) < last.depth.max(c.depth) + floor)
        {
            if !last.crossing && (c.crossing || c.depth < last.depth) {
                *last = c;
            }
            continue;
        }
        kept.push(c);
    }
    (kept.into_iter().map(|c| (c.t, c.p)).collect(), read)
}

/// The most intervals one [`run_contacts`] search reads before it reads the
/// rest once at their ends: four times the most a run of the tests reads,
/// 7905, along a ball's equator 3e-7 inside a rod's wall.
const RUN_INTERVALS: usize = 1 << 15;

/// The most halvings of one sample interval in a [`run_contacts`] search:
/// the runs of the tests take at most 7.
const MOST_HALVINGS: u32 = 20;

/// Bounds on the lengths of the first three derivatives of a spline within
/// its knot span `span`, read from the control points of the derivatives
/// of its homogeneous form, `w (C - o)` and `w` about the span's first
/// control point `o`: `|C - o|` is at most the farthest of the span's
/// control points, `w` at least its least weight, and `C' w = (w (C - o))'
/// - (C - o) w'`, and so on for `C''` and `C'''`. Order `k` of the
/// derivative's control points `i` is `(p - k + 1)` times the difference of
/// order `k - 1`'s at `i + 1` and `i` over `U[i + p + 1] - U[i + k]`, and the
/// span holds those from `span - p` to `span - k`.
fn spline_span_derivative_bounds(
    n: &brepkit_math::nurbs::curve::NurbsCurve,
    span: usize,
) -> Option<[f64; 3]> {
    let (p, knots) = (n.degree(), n.knots());
    let first = span.checked_sub(p)?;
    let points = n.control_points().get(first..=span)?;
    let weights = n.weights().get(first..=span)?;
    let origin = *points.first()?;
    let least = weights.iter().copied().fold(f64::INFINITY, f64::min);
    if !(least > 0.0 && least.is_finite()) {
        return None;
    }
    let far = points
        .iter()
        .map(|&q| (q - origin).length())
        .fold(0.0_f64, f64::max);
    let mut level: Vec<[f64; 4]> = points
        .iter()
        .zip(weights)
        .map(|(&q, &w)| {
            let d = (q - origin) * w;
            [d.x(), d.y(), d.z(), w]
        })
        .collect();
    // The most of each homogeneous derivative's point part and weight, at
    // orders 1, 2 and 3.
    let mut most = [(0.0_f64, 0.0_f64); 3];
    for (k, slot) in (1..=3).zip(&mut most) {
        if k > p {
            break;
        }
        #[allow(clippy::cast_precision_loss)]
        let scale = (p - k + 1) as f64;
        level = (0..level.len() - 1)
            .map(|j| {
                let i = first + j;
                let gap = knots.get(i + p + 1).copied().unwrap_or(0.0)
                    - knots.get(i + k).copied().unwrap_or(0.0);
                if gap <= 0.0 {
                    return [0.0; 4];
                }
                let f = scale / gap;
                let (q0, q1) = (level[j], level[j + 1]);
                [
                    f * (q1[0] - q0[0]),
                    f * (q1[1] - q0[1]),
                    f * (q1[2] - q0[2]),
                    f * (q1[3] - q0[3]),
                ]
            })
            .collect();
        *slot = level.iter().fold((0.0_f64, 0.0_f64), |(a, w), q| {
            (
                a.max(Vec3::new(q[0], q[1], q[2]).length()),
                w.max(q[3].abs()),
            )
        });
    }
    let [(a1, w1), (a2, w2), (a3, w3)] = most;
    let c1 = far.madd(w1, a1) / least;
    let c2 = far.madd(w2, (2.0 * c1).madd(w1, a2)) / least;
    let c3 = far.madd(w3, (3.0 * c1).madd(w2, (3.0 * c2).madd(w1, a3))) / least;
    [c1, c2, c3]
        .iter()
        .all(|c| c.is_finite())
        .then_some([c1, c2, c3])
}

/// The derivative of `curve` at `t`, at the speed its parameter runs: a
/// line's from start to end over `[0, 1]`, a circle's or an ellipse's in
/// its angle.
fn curve_velocity(curve: &EdgeCurve, start_pos: Point3, end_pos: Point3, t: f64) -> Vec3 {
    let zero = Vec3::new(0.0, 0.0, 0.0);
    match curve {
        EdgeCurve::Line => end_pos - start_pos,
        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
            conic_axes(curve).map_or(zero, |(au, bv)| bv * t.cos() - au * t.sin())
        }
        EdgeCurve::NurbsCurve(n) => n.derivatives(t, 1).get(1).copied().unwrap_or(zero),
    }
}

/// A spline's derivative at `t` read in its knot span `span`, about the
/// span's first control point: at a knot that ends the span, the
/// derivative on the span's side, which a span search takes from the span
/// after the knot.
fn spline_velocity_in_span(
    n: &brepkit_math::nurbs::curve::NurbsCurve,
    span: usize,
    t: f64,
) -> Option<Vec3> {
    let p = n.degree();
    let first = span.checked_sub(p)?;
    let points = n.control_points().get(first..=span)?;
    let weights = n.weights().get(first..=span)?;
    let mut ders = vec![0.0; 2 * (p + 1)];
    brepkit_math::nurbs::basis::ders_basis_funs_into(span, t, p, 1, n.knots(), &mut ders);
    let origin = *points.first()?;
    let zero = Vec3::new(0.0, 0.0, 0.0);
    let (mut at, mut rate, mut w, mut w_rate) = (zero, zero, 0.0, 0.0);
    for (j, (&q, &weight)) in points.iter().zip(weights).enumerate() {
        let offset = q - origin;
        let (b0, b1) = (ders[j] * weight, ders[p + 1 + j] * weight);
        at += offset * b0;
        rate += offset * b1;
        w += b0;
        w_rate += b1;
    }
    (w > 0.0).then(|| (rate - at * (w_rate / w)) * (1.0 / w))
}

/// Bounds on the lengths of the first three derivatives of a line, a
/// circle or an ellipse; a spline's are read per knot span by
/// [`spline_span_derivative_bounds`].
fn curve_derivative_bounds(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
) -> Option<[f64; 3]> {
    match curve {
        EdgeCurve::Line => Some([(end_pos - start_pos).length(), 0.0, 0.0]),
        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
            curve_speed(curve, start_pos, end_pos).map(|reach| [reach; 3])
        }
        EdgeCurve::NurbsCurve(_) => None,
    }
}

/// A bound on the length of each derivative of a line, a circle or an
/// ellipse by its parameter: a line's from start to end, and a conic's
/// [`conic_reach`] of its two axes as they are stored, which need not be of
/// unit length (a circle of radius 1e-12 on axes 1e12 long is a unit
/// circle, and runs at speed 1). `None` for a B-spline.
fn curve_speed(curve: &EdgeCurve, start_pos: Point3, end_pos: Point3) -> Option<f64> {
    match curve {
        EdgeCurve::Line => Some((end_pos - start_pos).length()),
        EdgeCurve::Circle(c) => Some(conic_reach(c.radius(), c.radius(), c.u_axis(), c.v_axis())),
        EdgeCurve::Ellipse(e) => Some(conic_reach(
            e.semi_major(),
            e.semi_minor(),
            e.u_axis(),
            e.v_axis(),
        )),
        EdgeCurve::NurbsCurve(_) => None,
    }
}

/// Bounds on the second and third derivatives of `surface`'s signed
/// distance over the ball of radius `reach` about `p`. `None` where the
/// ball reaches the axis, centre or core circle the distance bends about,
/// and for a B-spline surface. The distance is `|x| - r` for `x` the point
/// off a cylinder's axis or a sphere's centre; a cone's is linear in the
/// distance off its axis and along it; a torus's is `|w| - r` for `w` the
/// point's offset from the core circle in its plane through the axis. At
/// distance `d`, `|x|` has a second derivative of `1/d` and a third under
/// `3/d²`; the torus's plane turns about the axis as well.
fn distance_derivative_bounds(surface: &FaceSurface, p: Point3, reach: f64) -> Option<(f64, f64)> {
    let off_axis = |origin: Point3, axis: Vec3| {
        let w = p - origin;
        (w - axis * w.dot(axis)).length()
    };
    let bend = |d: f64| (d > 0.0).then(|| (1.0 / d, 3.0 / (d * d)));
    match surface {
        FaceSurface::Plane { .. } => Some((0.0, 0.0)),
        FaceSurface::Cylinder(c) => bend(off_axis(c.origin(), c.axis()) - reach),
        FaceSurface::Cone(c) => bend(off_axis(c.apex(), c.axis()) - reach),
        FaceSurface::Sphere(s) => bend((p - s.center()).length() - reach),
        FaceSurface::Torus(t) => {
            let rho = off_axis(t.center(), t.z_axis());
            let height = (p - t.center()).dot(t.z_axis());
            let core = (rho - t.major_radius()).hypot(height);
            let ((k2_core, k3_core), (k2_axis, k3_axis)) =
                (bend(core - reach)?, bend(rho - reach)?);
            Some((
                k2_core + k2_axis,
                (3.0 * k2_core).madd(k2_axis, k3_core + k3_axis),
            ))
        }
        FaceSurface::Nurbs(_) => None,
    }
}

/// A root of a curve's side of a surface: where it passes through the
/// surface, or where it touches it and comes back on the side it came from.
#[derive(Debug, Clone, Copy)]
enum SideRoot {
    Crossing(f64, Point3),
    Touch(f64, Point3),
}

impl SideRoot {
    /// The root's parameter on the curve and its point.
    const fn at(self) -> (f64, Point3) {
        match self {
            Self::Crossing(t, p) | Self::Touch(t, p) => (t, p),
        }
    }
}

/// The side of a cylinder or a ball that a point of a line, a circle or an
/// ellipse lies on, as a function of the curve's parameter: the point's
/// squared distance from the axis or the centre less the squared radius,
/// which has the sign of its distance from the surface.
///
/// It is read from `x(t)`, the part across the axis of the point less the
/// centre: `base + first cos t + second sin t` for a conic, and
/// `base + first (t - mid)` for a line, whose `base` is its point nearest the
/// axis or the centre. No large terms cancel near a root then, and each value
/// carries a bound on its rounding.
#[derive(Debug, Clone, Copy)]
struct SideForm {
    conic: bool,
    mid: f64,
    base: Vec3,
    first: Vec3,
    second: Vec3,
    radius: f64,
    /// A bound on the rounding in `x(t)` from the points and vectors it is
    /// made from.
    slack: f64,
    /// The distance from the surface within which a point takes no side.
    floor: f64,
}

impl SideForm {
    /// The form of `curve` (between `start` and `end`) against `surface`, or
    /// `None` for any other curve or surface.
    fn new(
        curve: &EdgeCurve,
        start: Point3,
        end: Point3,
        surface: &FaceSurface,
        floor: f64,
    ) -> Option<Self> {
        let (center, axis, radius) = match surface {
            FaceSurface::Sphere(sp) => (sp.center(), None, sp.radius()),
            FaceSurface::Cylinder(c) => (c.origin(), Some(c.axis()), c.radius()),
            FaceSurface::Plane { .. }
            | FaceSurface::Cone(_)
            | FaceSurface::Torus(_)
            | FaceSurface::Nurbs(_) => return None,
        };
        // The part of a vector across the axis: all of it for a ball.
        let across = |x: Vec3| axis.map_or(x, |a| x - a * x.dot(a));
        let size = |p: Point3| p.x().abs() + p.y().abs() + p.z().abs();
        let zero = Vec3::new(0.0, 0.0, 0.0);
        let (conic, mid, base, first, second, made_of) = match curve {
            EdgeCurve::Line => {
                let (e, d) = (across(start - center), across(end - start));
                let dd = d.dot(d);
                // Any `mid` gives the same line; its nearest point keeps
                // `base` small where the line passes near the surface.
                let mid = if dd > 0.0 { -e.dot(d) / dd } else { 0.0 };
                let made_of =
                    size(start) + size(end) + d.length().madd(1.0 + mid.abs(), e.length());
                (false, mid, e + d * mid, d, zero, made_of)
            }
            EdgeCurve::Circle(c) => {
                let e = across(c.center() - center);
                let made_of = size(c.center())
                    + e.length()
                    + (c.u_axis() * c.radius()).length()
                    + (c.v_axis() * c.radius()).length();
                (
                    true,
                    0.0,
                    e,
                    across(c.u_axis() * c.radius()),
                    across(c.v_axis() * c.radius()),
                    made_of,
                )
            }
            EdgeCurve::Ellipse(el) => {
                let e = across(el.center() - center);
                let made_of = size(el.center())
                    + e.length()
                    + (el.u_axis() * el.semi_major()).length()
                    + (el.v_axis() * el.semi_minor()).length();
                (
                    true,
                    0.0,
                    e,
                    across(el.u_axis() * el.semi_major()),
                    across(el.v_axis() * el.semi_minor()),
                    made_of,
                )
            }
            EdgeCurve::NurbsCurve(_) => return None,
        };
        let slack = 4.0 * f64::EPSILON * (made_of + size(center) + base.length() + radius);
        Some(Self {
            conic,
            mid,
            base,
            first,
            second,
            radius,
            slack,
            floor,
        })
    }

    /// `x(t)`, its first derivative, and `x(t) - base`.
    fn frame(&self, t: f64) -> (Vec3, Vec3, Vec3) {
        if self.conic {
            let (s, c) = t.sin_cos();
            let w = self.first * c + self.second * s;
            (self.base + w, self.second * c - self.first * s, w)
        } else {
            let w = self.first * (t - self.mid);
            (self.base + w, self.first, w)
        }
    }
}

/// A function of a curve's parameter whose sign is the side of a surface
/// that the curve's point lies on, read with a bound on its rounding.
trait SideFunction {
    /// The function at `t`; the size below which its sign is not known, its
    /// rounding or the floor where that is more; and that size as a
    /// distance from the surface. `None` where the function cannot be read
    /// at `t`.
    fn value(&self, t: f64) -> Option<(f64, f64, f64)>;

    /// The function's first four derivatives at `t`, and a bound on the
    /// rounding in each, or `None` where they cannot be read.
    fn derivatives(&self, t: f64) -> Option<([f64; 4], [f64; 4])>;

    /// A bound on the size of the fifth derivative over the parameters
    /// `piece`, or `None` where none is known.
    fn fifth_bound(&self, piece: (f64, f64)) -> Option<f64>;

    /// A bound on the rounding in the curve's point from the points and
    /// vectors it is made from.
    fn slack(&self) -> f64;

    /// The point's distance from the surface at `t`, signed as the function
    /// is, read straight from the point: it carries only the rounding of
    /// the point itself, where the function's terms can cancel.
    fn side(&self, t: f64) -> f64;

    /// A bound on the function's size per unit of distance from the
    /// surface, over the points within `reach` of the curve's point at `t`:
    /// its size divided by this is at most that distance there.
    fn scale_over(&self, t: f64, reach: f64) -> f64;

    /// The least and the greatest distance from the surface over the
    /// points within `reach` of the curve's point at `t` where the function
    /// has the sign `positive` and a size from `least` to `most`.
    fn distance_bounds(&self, sizes: (f64, f64), positive: bool, t: f64, reach: f64) -> (f64, f64);
}

/// The least and the greatest of `|d - r|` where `d² - r²` has the sign
/// `positive` and a size from `least` to `most`: `d - r` is
/// `(d² - r²) / (d + r)` and `d` is the root of `r² ± size`, so the
/// distance grows with the size. Each bound is rounded outward.
fn square_gap_bounds((least, most): (f64, f64), positive: bool, r: f64) -> (f64, f64) {
    let (down, up) = (1.0 - 8.0 * f64::EPSILON, 1.0 + 8.0 * f64::EPSILON);
    let rr = r * r;
    if positive {
        (
            least / ((rr * up + least * up).sqrt() * up + r * up) * down,
            most / ((rr * down + most * down).sqrt() * down + r * down) * up,
        )
    } else {
        let root = |x: f64| x.max(0.0).sqrt();
        (
            least / (r * up + root((rr * up - least * down) * up) * up) * down,
            most / (r * down + root((rr * down - most * up) * down) * down) * up,
        )
    }
}

impl SideFunction for SideForm {
    fn value(&self, t: f64) -> Option<(f64, f64, f64)> {
        let (x, _, w) = self.frame(t);
        let (n, r) = (x.length(), self.radius);
        let f = (n - r) * (n + r);
        let off = (4.0 * f64::EPSILON).madd(w.length() + n + r, self.slack);
        let rounding = 2.0 * off * (n + r + self.slack);
        let floor = self.floor * (n + r);
        let unsure = rounding.max(floor);
        Some((f, unsure, unsure / (n + r)))
    }

    /// The rounding in the `j`th derivative is at most `2^(j + 1)` times
    /// that in one dot product of `x` and its derivatives.
    fn derivatives(&self, t: f64) -> Option<([f64; 4], [f64; 4])> {
        let (x, x1, w) = self.frame(t);
        let d = if self.conic {
            // x'' = -w, x''' = -x', x'''' = w.
            [
                2.0 * x.dot(x1),
                2.0 * (x1.dot(x1) - x.dot(w)),
                -2.0 * 3.0f64.madd(x1.dot(w), x.dot(x1)),
                2.0 * (3.0f64.madd(w.dot(w), x.dot(w)) - 4.0 * x1.dot(x1)),
            ]
        } else {
            [2.0 * x.dot(x1), 2.0 * x1.dot(x1), 0.0, 0.0]
        };
        let (big, step) = (x.length(), self.first.length() + self.second.length());
        let whole = big + step;
        let err = whole * (4.0 * f64::EPSILON).madd(step, self.slack)
            + 3.0 * f64::EPSILON * whole * whole;
        Some((d, [4.0 * err, 8.0 * err, 16.0 * err, 32.0 * err]))
    }

    fn fifth_bound(&self, _piece: (f64, f64)) -> Option<f64> {
        Some(if self.conic {
            // f^(5) = 2 (15 x'' . x''' + x . x'), with |x'|, |x''| at most
            // the root of the sum of the squares of the two axes.
            let a = self.first.length().hypot(self.second.length());
            2.0 * a * 16.0f64.madd(a, self.base.length())
        } else {
            0.0
        })
    }

    fn slack(&self) -> f64 {
        self.slack
    }

    fn side(&self, t: f64) -> f64 {
        self.frame(t).0.length() - self.radius
    }

    /// The form is `(n - r)(n + r)`, for `n` the point's distance from the
    /// axis or the centre, which moves by at most `reach`.
    fn scale_over(&self, t: f64, reach: f64) -> f64 {
        self.frame(t).0.length() + reach + self.radius
    }

    fn distance_bounds(&self, sizes: (f64, f64), positive: bool, _: f64, _: f64) -> (f64, f64) {
        square_gap_bounds(sizes, positive, self.radius)
    }
}

/// `C(n, i)` for `n` up to 5.
const CHOOSE: [[f64; 6]; 6] = [
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 2.0, 1.0, 0.0, 0.0, 0.0],
    [1.0, 3.0, 3.0, 1.0, 0.0, 0.0],
    [1.0, 4.0, 6.0, 4.0, 1.0, 0.0],
    [1.0, 5.0, 10.0, 10.0, 5.0, 1.0],
];

/// The side of a ring, a torus whose tube keeps clear of its axis, that a
/// point of a line, a circle or an ellipse lies on, as a function of the
/// curve's parameter. For `q` the point less the ring's centre, in the
/// ring's axes, it is `(|q|² + R² - r²)² - 4 R² ρ²`, where `ρ` is `q`'s
/// distance from the axis. That is `(d² - r²)(e² - r²)`, for `d` the
/// point's distance from the core circle and `e` its distance from the
/// core circle's point across the axis from the nearest. As `e` is at least
/// `R`, which exceeds `r`, it has the sign of the point's distance from the
/// ring. It is of degree four in `t` along a line, and in `cos t` and
/// `sin t` round a conic.
///
/// `q` is read as [`SideForm`] reads its point: `base + first cos t +
/// second sin t` for a conic, and `base + first (t - mid)` for a line, whose
/// `base` is its point nearest the centre. No large terms cancel near a
/// root then, and each value carries a bound on its rounding.
#[derive(Debug, Clone, Copy)]
struct RingForm {
    conic: bool,
    mid: f64,
    base: Vec3,
    first: Vec3,
    second: Vec3,
    /// The ring's axes: the two across its axis, then the axis.
    axes: [Vec3; 3],
    major: f64,
    minor: f64,
    /// A bound on the rounding in `q(t)` from the points and vectors it is
    /// made from.
    slack: f64,
    /// The distance from the ring within which a point takes no side.
    floor: f64,
}

impl RingForm {
    /// The form of `curve` (between `start` and `end`) against `ring`, or
    /// `None` for a B-spline curve or a torus whose tube reaches its axis.
    fn new(
        curve: &EdgeCurve,
        start: Point3,
        end: Point3,
        ring: &brepkit_math::surfaces::ToroidalSurface,
        floor: f64,
    ) -> Option<Self> {
        let (major, minor) = (ring.major_radius(), ring.minor_radius());
        if !(major > minor && minor > 0.0 && major.is_finite()) {
            return None;
        }
        let center = ring.center();
        let size = |p: Point3| p.x().abs() + p.y().abs() + p.z().abs();
        let zero = Vec3::new(0.0, 0.0, 0.0);
        let (conic, mid, base, first, second, made_of) = match curve {
            EdgeCurve::Line => {
                let (e, d) = (start - center, end - start);
                let dd = d.dot(d);
                let mid = if dd > 0.0 { -e.dot(d) / dd } else { 0.0 };
                let made_of =
                    size(start) + size(end) + d.length().madd(1.0 + mid.abs(), e.length());
                (false, mid, e + d * mid, d, zero, made_of)
            }
            EdgeCurve::Circle(c) => {
                let e = c.center() - center;
                let made_of = size(c.center())
                    + e.length()
                    + (c.u_axis() * c.radius()).length()
                    + (c.v_axis() * c.radius()).length();
                (
                    true,
                    0.0,
                    e,
                    c.u_axis() * c.radius(),
                    c.v_axis() * c.radius(),
                    made_of,
                )
            }
            EdgeCurve::Ellipse(el) => {
                let e = el.center() - center;
                let made_of = size(el.center())
                    + e.length()
                    + (el.u_axis() * el.semi_major()).length()
                    + (el.v_axis() * el.semi_minor()).length();
                (
                    true,
                    0.0,
                    e,
                    el.u_axis() * el.semi_major(),
                    el.v_axis() * el.semi_minor(),
                    made_of,
                )
            }
            EdgeCurve::NurbsCurve(_) => return None,
        };
        let slack = 4.0 * f64::EPSILON * (made_of + size(center) + base.length() + major + minor);
        let form = Self {
            conic,
            mid,
            base,
            first,
            second,
            axes: [ring.x_axis(), ring.y_axis(), ring.z_axis()],
            major,
            minor,
            slack,
            floor,
        };
        (form.fifth_bound((0.0, 0.0)).is_some_and(f64::is_finite) && slack.is_finite())
            .then_some(form)
    }

    /// `q(t)` and its first four derivatives, each in the ring's axes, with
    /// their lengths and a bound on the rounding in each of their parts.
    fn frame(&self, t: f64) -> ([[f64; 3]; 5], [f64; 5], [f64; 5]) {
        let eps = f64::EPSILON;
        let zero = Vec3::new(0.0, 0.0, 0.0);
        let (q, w, [d1, d2, d3, d4]) = if self.conic {
            // q'' = -w, q''' = -q', q'''' = w.
            let (s, c) = t.sin_cos();
            let w = self.first * c + self.second * s;
            let v = self.second * c - self.first * s;
            (self.base + w, w, [v, -w, -v, w])
        } else {
            let w = self.first * (t - self.mid);
            (self.base + w, w, [self.first, zero, zero, zero])
        };
        let step = self.first.length() + self.second.length();
        let all = [q, d1, d2, d3, d4];
        let lengths = all.map(Vec3::length);
        // `q` carries the rounding of the data it is made from and of its
        // sum; each derivative only that of the axes' sines and cosines.
        let mut offs = lengths.map(|length| 4.0 * eps * (length + step));
        offs[0] = (4.0 * eps).madd(w.length() + lengths[0], self.slack);
        let parts = |x: Vec3| self.axes.map(|axis| x.dot(axis));
        let part_offs = std::array::from_fn(|i| (4.0 * eps).madd(lengths[i], offs[i]));
        (all.map(parts), lengths, part_offs)
    }

    /// The form at `t` and its first four derivatives, each with a bound on
    /// its rounding, and `q(t)` in the ring's axes. For `S = |q|² + R² - r²`
    /// and `P = ρ²`, the `n`th derivative of `S² - 4 R² P` is the sum over
    /// `i` of `C(n, i) S^(i) S^(n - i)`, less `4 R² P^(n)`, and `S^(n)` and
    /// `P^(n)` are sums of `C(n, i)` products of `q^(i)` and `q^(n - i)`.
    fn readings(&self, t: f64) -> ([f64; 5], [f64; 5], [f64; 3]) {
        let eps = f64::EPSILON;
        let (q, lengths, parts) = self.frame(t);
        let (mut s, mut s_off, p, p_off) = squares(&q, &lengths, &parts);
        let (r2, rr) = (self.major * self.major, self.minor * self.minor);
        let k = (self.major - self.minor) * (self.major + self.minor);
        s[0] += k;
        s_off[0] += 4.0 * eps * (r2 + rr) + eps * s[0].abs();
        let four = 4.0 * r2;
        let (mut f, mut f_off) = ([0.0; 5], [0.0; 5]);
        for n in 0..5 {
            let (mut sum, mut spread, mut sizes) = (0.0, 0.0, 0.0);
            for i in 0..=n {
                let c = CHOOSE[n][i];
                let (a, b) = (s[i], s[n - i]);
                sum = c.madd(a * b, sum);
                sizes = c.madd((a * b).abs(), sizes);
                let product =
                    a.abs().madd(s_off[n - i], b.abs() * s_off[i]) + s_off[i] * s_off[n - i];
                spread = c.madd(product, spread);
            }
            #[allow(clippy::cast_precision_loss)]
            let terms = (n + 4) as f64 * eps;
            f[n] = four.madd(-p[n], sum);
            // Twice the sum of the bounds, for the rounding of the bounds
            // themselves.
            f_off[n] = 2.0 * (four.madd(p_off[n], spread) + terms * four.madd(p[n].abs(), sizes));
        }
        (f, f_off, q[0])
    }
}

/// `|q|²` and `ρ²`, the square of `q`'s distance from the axis, and their
/// first four derivatives, each with a bound on its rounding, from `q` and
/// its derivatives in a ring's axes (the axis last), their lengths, and a
/// bound on the rounding in each of their parts: each `n`th derivative is
/// the sum of `C(n, i)` products of `q^(i)` and `q^(n - i)`.
#[allow(clippy::type_complexity)]
fn squares(
    q: &[[f64; 3]; 5],
    lengths: &[f64; 5],
    parts: &[f64; 5],
) -> ([f64; 5], [f64; 5], [f64; 5], [f64; 5]) {
    let eps = f64::EPSILON;
    // A product of `q^(i)` and `q^(j)`, whose parts are each off by at
    // most `parts[i]` and `parts[j]`, is off by at most this.
    let dot = |i: usize, j: usize| {
        let (a, b) = (lengths[i], lengths[j]);
        2.0 * a.madd(parts[j], b * parts[i]) + 3.0 * parts[i] * parts[j] + 4.0 * eps * a * b
    };
    let (mut s, mut s_off, mut p, mut p_off) = ([0.0; 5], [0.0; 5], [0.0; 5], [0.0; 5]);
    for n in 0..5 {
        let (mut across, mut along, mut sizes, mut spread) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..=n {
            let (a, b) = (q[i], q[n - i]);
            let flat = a[0].madd(b[0], a[1] * b[1]);
            across = CHOOSE[n][i].madd(flat, across);
            along = CHOOSE[n][i].madd(a[2] * b[2], along);
            sizes = CHOOSE[n][i].madd(flat.abs() + (a[2] * b[2]).abs(), sizes);
            spread = CHOOSE[n][i].madd(dot(i, n - i), spread);
        }
        #[allow(clippy::cast_precision_loss)]
        let terms = (n + 3) as f64 * eps;
        s[n] = across + along;
        s_off[n] = terms.madd(sizes, spread);
        p[n] = across;
        p_off[n] = terms.madd(sizes, spread);
    }
    (s, s_off, p, p_off)
}

impl SideFunction for RingForm {
    fn value(&self, t: f64) -> Option<(f64, f64, f64)> {
        let (f, off, q) = self.readings(t);
        // Near the ring the form is the distance from it times
        // `(d + r)(e² - r²)`.
        let rho = q[0].hypot(q[1]);
        let (big, small) = (self.major, self.minor);
        let d = (rho - big).hypot(q[2]);
        let e2 = (rho + big).madd(rho + big, q[2] * q[2]);
        let scale = (d + small) * small.madd(-small, e2);
        let unsure = off[0].max(self.floor * scale);
        Some((f[0], unsure, unsure / scale))
    }

    fn derivatives(&self, t: f64) -> Option<([f64; 4], [f64; 4])> {
        let (f, off, _) = self.readings(t);
        Some(([f[1], f[2], f[3], f[4]], [off[1], off[2], off[3], off[4]]))
    }

    /// Along a line the form is of degree four. Round a conic, `|q|` is at
    /// most `|base| + a` and each derivative of `q` at most `a`, for `a`
    /// the root of the sum of the squares of the two axes, which bounds each
    /// `S^(n)` and `P^(n)`, and so the fifth derivative.
    fn fifth_bound(&self, _piece: (f64, f64)) -> Option<f64> {
        if !self.conic {
            return Some(0.0);
        }
        let a = self.first.length().hypot(self.second.length());
        let sizes = [self.base.length() + a, a, a, a, a, a];
        let mut s = [0.0; 6];
        for (n, slot) in s.iter_mut().enumerate() {
            *slot = (0..=n).fold(0.0, |acc: f64, i| {
                CHOOSE[n][i].madd(sizes[i] * sizes[n - i], acc)
            });
        }
        let p5 = s[5];
        s[0] += (self.major - self.minor) * (self.major + self.minor);
        let squares = (0..=5).fold(0.0, |acc: f64, i| CHOOSE[5][i].madd(s[i] * s[5 - i], acc));
        Some((4.0 * self.major * self.major).madd(p5, squares) * (1.0 + 1e-12))
    }

    fn slack(&self) -> f64 {
        self.slack
    }

    fn side(&self, t: f64) -> f64 {
        let q = self.frame(t).0[0];
        (q[0].hypot(q[1]) - self.major).hypot(q[2]) - self.minor
    }

    /// The form is `(d - r)(d + r)(e² - r²)`, and `d` and `e`, distances
    /// from points of the core circle, move by at most `reach`.
    fn scale_over(&self, t: f64, reach: f64) -> f64 {
        let q = self.frame(t).0[0];
        let rho = q[0].hypot(q[1]);
        let d = (rho - self.major).hypot(q[2]) + reach;
        let e = (rho + self.major).hypot(q[2]) + reach;
        (d + self.minor) * e.madd(e, -self.minor * self.minor)
    }

    /// The quartic's size bounds its distance only through its scale, and
    /// leaves the greatest distance unbounded.
    fn distance_bounds(&self, (least, _): (f64, f64), _: bool, t: f64, reach: f64) -> (f64, f64) {
        (least / self.scale_over(t, reach), f64::INFINITY)
    }
}

/// The side of a ring that a point of a line, a circle or an ellipse lies
/// on, read as `(ρ - R)² + h² - r²`, the square of the point's distance from
/// the core circle less the tube's: for `q` the point less the centre, `ρ`
/// its distance from the axis and `h` its height along it. Its rounding
/// grows with the distance from the core circle, where [`RingForm`]'s grows
/// with `R⁴`: on a thin ring the quartic cancels to more than the tube's
/// width, and this form still reads the tube's inside. It is read only
/// away from the axis, where `ρ` is smooth: each derivative of `ρ` comes
/// from those of `ρ² = P` by `2 ρ ρ^(n) = P^(n) - Σ C(n, k) ρ^(k) ρ^(n - k)`
/// over `0 < k < n`.
struct TubeForm(RingForm);

impl TubeForm {
    /// `ρ - R`, `h` and their first four derivatives at `t`, each with a bound
    /// on its rounding, or `None` where `ρ` is too near zero to divide by.
    #[allow(clippy::type_complexity)]
    fn parts(&self, t: f64) -> Option<([f64; 5], [f64; 5], [f64; 5], [f64; 5])> {
        let eps = f64::EPSILON;
        let ring = &self.0;
        let (q, lengths, parts) = ring.frame(t);
        let (_, _, p, p_off) = squares(&q, &lengths, &parts);
        let rho = q[0][0].hypot(q[0][1]);
        let rho_off = 2.0f64.madd(parts[0], eps * rho);
        if rho.is_nan() || rho <= 8.0 * rho_off {
            return None;
        }
        let (mut r, mut r_off) = ([0.0; 5], [0.0; 5]);
        (r[0], r_off[0]) = (rho, rho_off);
        for n in 1..5 {
            let (mut sum, mut spread, mut sizes) = (p[n], p_off[n], p[n].abs());
            for k in 1..n {
                let c = CHOOSE[n][k];
                let (a, b) = (r[k], r[n - k]);
                sum = c.madd(-(a * b), sum);
                sizes = c.madd((a * b).abs(), sizes);
                let product =
                    a.abs().madd(r_off[n - k], b.abs() * r_off[k]) + r_off[k] * r_off[n - k];
                spread = c.madd(product, spread);
            }
            #[allow(clippy::cast_precision_loss)]
            let terms = (n + 2) as f64 * eps;
            r[n] = sum / (2.0 * rho);
            // Twice the sum, for the rounding of `ρ` in the divisor, which
            // is at most an eighth of it.
            r_off[n] = 2.0
                * (terms.madd(sizes, spread) / (2.0 * rho)
                    + r[n].abs() * (rho_off / rho + 2.0 * eps));
        }
        let mut u = r;
        u[0] = rho - ring.major;
        let mut u_off = r_off;
        u_off[0] = eps.madd(u[0].abs(), rho_off);
        let h = std::array::from_fn(|n| q[n][2]);
        let h_off = std::array::from_fn(|n| parts[n]);
        Some((u, u_off, h, h_off))
    }

    /// The form and its first four derivatives at `t`, each with a bound on
    /// its rounding, and the point's distance from the core circle.
    fn readings(&self, t: f64) -> Option<([f64; 5], [f64; 5], f64)> {
        let eps = f64::EPSILON;
        let (u, u_off, h, h_off) = self.parts(t)?;
        let small = self.0.minor;
        let (mut g, mut g_off) = ([0.0; 5], [0.0; 5]);
        for n in 0..5 {
            let (mut sum, mut spread, mut sizes) = (0.0, 0.0, 0.0);
            for k in 0..=n {
                let c = CHOOSE[n][k];
                for (x, x_off) in [(&u, &u_off), (&h, &h_off)] {
                    let (a, b) = (x[k], x[n - k]);
                    sum = c.madd(a * b, sum);
                    sizes = c.madd((a * b).abs(), sizes);
                    let product =
                        a.abs().madd(x_off[n - k], b.abs() * x_off[k]) + x_off[k] * x_off[n - k];
                    spread = c.madd(product, spread);
                }
            }
            #[allow(clippy::cast_precision_loss)]
            let terms = (n + 4) as f64 * eps;
            g[n] = sum;
            g_off[n] = terms.madd(sizes, spread);
        }
        g[0] = small.madd(-small, g[0]);
        g_off[0] = 2.0 * (eps.madd(small * small + g[0].abs(), g_off[0]));
        for off in &mut g_off[1..] {
            *off *= 2.0;
        }
        Some((g, g_off, u[0].hypot(h[0])))
    }
}

impl SideFunction for TubeForm {
    fn value(&self, t: f64) -> Option<(f64, f64, f64)> {
        let (g, off, d) = self.readings(t)?;
        // Near the tube the form is the distance from it times `d + r`.
        let scale = d + self.0.minor;
        let unsure = off[0].max(self.0.floor * scale);
        Some((g[0], unsure, unsure / scale))
    }

    fn derivatives(&self, t: f64) -> Option<([f64; 4], [f64; 4])> {
        let (g, off, _) = self.readings(t)?;
        Some(([g[1], g[2], g[3], g[4]], [off[1], off[2], off[3], off[4]]))
    }

    /// Over the piece `|q|`, `ρ - R` and `h` move from their values at its
    /// middle by at most the curve's speed times half the piece, and `ρ`
    /// stays at least its value there less that. Each derivative of `q` is
    /// at most the speed for a line's first and zero past it, and for a
    /// conic the root of the sum of the squares of its two axes, which
    /// bounds those of `P`, then of `ρ` by the recurrence above, and so the
    /// fifth derivative. `None` where `ρ` may reach zero on the piece.
    fn fifth_bound(&self, (a, b): (f64, f64)) -> Option<f64> {
        let ring = &self.0;
        let m = f64::midpoint(a, b);
        let half = 0.5 * (b - a).abs();
        let (u, u_off, h, h_off) = self.parts(m)?;
        let (q, lengths, parts) = ring.frame(m);
        let speed = if ring.conic {
            ring.first.length().hypot(ring.second.length())
        } else {
            ring.first.length()
        };
        let reach = speed * half;
        let rho = q[0][0].hypot(q[0][1]);
        let least = rho - reach - 2.0f64.madd(parts[0], f64::EPSILON * rho);
        if least.is_nan() || least <= 0.0 {
            return None;
        }
        let mut sizes = [speed; 6];
        sizes[0] = lengths[0] + parts[0] + reach;
        if !ring.conic {
            sizes[2..].fill(0.0);
        }
        let product = |x: &[f64; 6], n: usize| {
            (0..=n).fold(0.0, |acc: f64, k| CHOOSE[n][k].madd(x[k] * x[n - k], acc))
        };
        let mut rho_d = [0.0; 6];
        for n in 1..6 {
            let mixed = (1..n).fold(0.0, |acc: f64, k| {
                CHOOSE[n][k].madd(rho_d[k] * rho_d[n - k], acc)
            });
            rho_d[n] = (product(&sizes, n) + mixed) / (2.0 * least);
        }
        let mut us = rho_d;
        us[0] = u[0].abs() + u_off[0] + reach;
        let mut hs = sizes;
        hs[0] = h[0].abs() + h_off[0] + reach;
        Some((product(&us, 5) + product(&hs, 5)) * (1.0 + 1e-12))
    }

    fn slack(&self) -> f64 {
        self.0.slack
    }

    fn side(&self, t: f64) -> f64 {
        self.0.side(t)
    }

    /// The form is `(d - r)(d + r)`, and `d` moves by at most `reach`.
    fn scale_over(&self, t: f64, reach: f64) -> f64 {
        let q = self.0.frame(t).0[0];
        (q[0].hypot(q[1]) - self.0.major).hypot(q[2]) + reach + self.0.minor
    }

    fn distance_bounds(&self, sizes: (f64, f64), positive: bool, _: f64, _: f64) -> (f64, f64) {
        square_gap_bounds(sizes, positive, self.0.minor)
    }
}

/// Where a line, a circle or an ellipse meets a cylinder, a ball or a ring
/// between parameters `t0` and `t1`, found by [`side_roots`] on its
/// [`SideForm`], or its [`RingForm`] and [`TubeForm`]. `None` for any other
/// curve or surface, or where [`side_roots`] cannot read the curve.
///
/// # Errors
///
/// As [`side_roots`].
fn analytic_side_roots(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    t0: f64,
    t1: f64,
    surface: &FaceSurface,
    tol: Tolerance,
) -> Result<Option<Vec<SideRoot>>, AlgoError> {
    let floor = 1e-3 * tol.linear;
    let ends = (start_pos, end_pos);
    if let FaceSurface::Torus(ring) = surface {
        let Some(form) = RingForm::new(curve, start_pos, end_pos, ring, floor) else {
            return Ok(None);
        };
        let tube = TubeForm(form);
        side_roots(&[&form, &tube], curve, ends, (t0, t1), surface, tol)
    } else {
        let Some(form) = SideForm::new(curve, start_pos, end_pos, surface, floor) else {
            return Ok(None);
        };
        side_roots(&[&form], curve, ends, (t0, t1), surface, tol)
    }
}

/// Where a line, a circle or an ellipse between `ends` meets `surface`
/// between its parameters `range`, found on `forms`, readings of its side
/// of the surface that share their signs: each piece of the range is halved
/// until Taylor's bounds about its middle, on one of the forms with the
/// rounding, show that it keeps clear of zero along it, or that its slope
/// does, so that it holds at most one root. Below the parameter step that
/// moves the curve by the tolerance, or where an end's side is not known on
/// any form, a piece holds a place where the curve may meet the surface.
///
/// Such places with no stretch on one side for sure between them, or
/// nearer each other than four steps, are one contact: a crossing where
/// the curve lies on two sides of it, a touch where it lies on one. Within
/// a stretch whose sides the forms leave unknown only because the curve
/// comes within the floor of the surface, a crossing and a touch are one
/// contact. A crossing lies between two parameters whose sides a form
/// proves, and is bisected there down to two neighbouring values on the
/// curve's own distance from the surface ([`SideFunction::side`]), whose
/// terms do not cancel as a form's can on a thin ring. Of the two, the one
/// whose point lies nearer the surface is kept (a crossing of a line that
/// lands on a vertex lands there exactly). A touch is read where a form
/// turns, or failing that where the distance comes least, and is kept
/// where its point lies within the tolerance of the surface. A stretch on
/// one side that may come within the tolerance is read on pieces proved
/// clear of it, proved within it throughout, or neither: a stretch within
/// it throughout is one contact, and each other holds a touch at each
/// place it comes nearest the surface within the tolerance. `None` for a
/// curve whose rounding is not well below the tolerance, or a curve so near
/// the surface along its length that its pieces cannot be read.
///
/// # Errors
///
/// Returns [`AlgoError::IntersectionFailed`] for a crossing a form proves
/// whose point, so bisected, still lies past the tolerance of the surface,
/// and for a contact longer than two steps where the forms leave a side
/// unknown for their rounding alone: two crossings can hide there; and for
/// a stretch within the tolerance whose nearest places cannot be told apart.
#[allow(clippy::too_many_lines)]
fn side_roots(
    forms: &[&dyn SideFunction],
    curve: &EdgeCurve,
    (start_pos, end_pos): (Point3, Point3),
    (t0, t1): (f64, f64),
    surface: &FaceSurface,
    tol: Tolerance,
) -> Result<Option<Vec<SideRoot>>, AlgoError> {
    // Pieces a curve within the tolerance of the surface along much of its
    // length would leave unread.
    const MOST_PIECES: usize = 1 << 14;
    /// What a piece shows, in order along the curve: a stretch on one side
    /// for sure; such a stretch that may come within the tolerance of the
    /// surface, from parameter to parameter; or a place where the forms may
    /// be zero, whether the curve passes through zero there for sure, and
    /// whether a side there is unknown for the rounding alone.
    enum Mark {
        Side(bool),
        Near(f64, f64, bool),
        Root(f64, bool, bool),
    }
    /// What a piece of a stretch that may come within the tolerance shows:
    /// clear of the surface by the tolerance for sure, within it throughout
    /// for sure, or neither.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Off {
        Clear,
        Within,
        Unsure,
    }
    let Some(&form) = forms.first() else {
        return Ok(None);
    };
    if form.slack() > 0.1 * tol.linear {
        return Ok(None);
    }
    let Some(speed) = curve_speed(curve, start_pos, end_pos) else {
        return Ok(None);
    };
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    if hi - lo <= 0.0 || speed <= 0.0 || !speed.is_finite() {
        return Ok(None);
    }
    let shortest = tol.linear / speed;
    let whole_turn = matches!(curve, EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_))
        && ((hi - lo) - std::f64::consts::TAU).abs() <= 1e-9;
    let point_at = |t: f64| curve.evaluate_with_endpoints(t, start_pos, end_pos);
    let sure = |t: f64| {
        forms.iter().find_map(|f| {
            f.value(t)
                .and_then(|(v, unsure, _)| (v.abs() > unsure).then_some(v > 0.0))
        })
    };
    // No form's side at `t` is sure, and each that can be read there leaves
    // it unknown as far as the tolerance from the surface or farther. A
    // stretch whose sides are unknown only closer than that lies on the
    // surface within the tolerance, whatever it crosses there: its floor
    // is a thousandth of the tolerance, and its rounding grows with how far
    // the curve and the surface lie from the origin.
    let rounded = |t: f64| {
        sure(t).is_none()
            && forms
                .iter()
                .all(|f| f.value(t).is_none_or(|(_, _, band)| band >= tol.linear))
    };
    // The last bracket in which `sign` changes between `a` and `b`, by
    // halving to two neighbouring values.
    let halve = |mut a: f64, mut b: f64, sign: &dyn Fn(f64) -> bool| {
        let from = sign(a);
        if sign(b) == from {
            return None;
        }
        for _ in 0..100 {
            let m = f64::midpoint(a, b);
            if m <= a || m >= b {
                break;
            }
            if sign(m) == from {
                a = m;
            } else {
                b = m;
            }
        }
        Some((a, b))
    };
    // Of a bracket's two ends, the one whose point lies nearer the surface.
    let nearer = |(a, b): (f64, f64)| {
        let off = |t: f64| distance_to_surface(point_at(t), surface);
        if off(b) < off(a) { b } else { a }
    };
    let above = |t: f64| form.value(t).is_some_and(|(v, _, _)| v > 0.0);
    let outside = |t: f64| form.side(t) > 0.0;
    // The sign of the slope of the last form that can be read at `t`.
    let rising = |t: f64| {
        forms
            .iter()
            .rev()
            .find_map(|f| f.derivatives(t))
            .is_some_and(|(d, _)| d[0] > 0.0)
    };
    // A crossing between `a`, on the side `from` for sure, and `b`, on the
    // other: bisected on the curve's distance where its signs agree with
    // the form's at both ends, as they do unless rounding swamps it, else
    // on the form.
    let cross = |a: f64, b: f64, from: bool| {
        let fine = outside(a) == from && outside(b) != from;
        halve(a, b, if fine { &outside } else { &above })
    };
    // The first parameter past `t` along `way` whose side is sure, and that
    // side.
    let beyond_at = |t: f64, way: f64| {
        let mut step = shortest;
        (0..64).find_map(|_| {
            let at = way.madd(step, t);
            step *= 2.0;
            sure(at).map(|side| (at, side))
        })
    };
    let beyond = |t: f64, way: f64| beyond_at(t, way).map(|(_, side)| side);
    // Where the curve's distance from the surface comes least between `a`
    // and `b`, by golden-section search, which reads only between them.
    let least = |mut a: f64, mut b: f64| {
        let g = 0.5 * (5.0_f64.sqrt() - 1.0);
        let off = |t: f64| form.side(t).abs();
        let (mut c, mut d) = (g.madd(a - b, b), g.madd(b - a, a));
        let (mut fc, mut fd) = (off(c), off(d));
        for _ in 0..100 {
            if fc < fd {
                (b, d, fd) = (d, c, fc);
                c = g.madd(a - b, b);
                fc = off(c);
            } else {
                (a, c, fc) = (c, d, fd);
                d = g.madd(b - a, a);
                fd = off(d);
            }
        }
        f64::midpoint(a, b)
    };
    let mut marks: Vec<Mark> = Vec::new();
    // The pieces are read first half first, so the marks come in order.
    let mut pieces = vec![(lo, hi)];
    let mut read = 0;
    while let Some((a, b)) = pieces.pop() {
        read += 1;
        if read > MOST_PIECES {
            return Ok(None);
        }
        let (h, m) = (b - a, f64::midpoint(a, b));
        let (mut side, mut one_way, mut near) = (None, false, false);
        for f in forms {
            let Some(([v, unsure, reach], [d0, err0, slope_reach])) = taylor_reach(*f, (a, b))
            else {
                continue;
            };
            if v.abs() > unsure + reach {
                side = Some(v > 0.0);
                // The least distance the piece may come to the surface, on
                // the first form that bounds it past the tolerance.
                let sizes = (v.abs() - unsure - reach, v.abs() + unsure + reach);
                let (least, _) = f.distance_bounds(sizes, v > 0.0, m, speed * 0.5 * h);
                near = least < tol.linear;
                if !near {
                    break;
                }
            } else if side.is_none() && d0.abs() > err0 + slope_reach {
                one_way = true;
                break;
            }
        }
        if let Some(side) = side {
            marks.push(if near {
                Mark::Near(a, b, side)
            } else {
                Mark::Side(side)
            });
            continue;
        }
        if one_way || h <= shortest {
            let (side_a, side_b) = (sure(a), sure(b));
            marks.extend(side_a.map(Mark::Side));
            match (side_a, side_b) {
                (Some(x), Some(y)) if x != y => {
                    marks.push(Mark::Root(cross(a, b, x).map_or(m, nearer), true, false));
                }
                (Some(_), Some(_)) if one_way => {}
                (Some(_), None) => marks.push(Mark::Root(b, false, rounded(b))),
                (None, Some(_)) => marks.push(Mark::Root(a, false, rounded(a))),
                _ => marks.push(Mark::Root(m, false, rounded(a) || rounded(m) || rounded(b))),
            }
            marks.extend(side_b.map(Mark::Side));
            continue;
        }
        pieces.push((m, b));
        pieces.push((a, m));
    }
    let mut roots = Vec::new();
    let mut before: Option<bool> = None;
    let mut k = 0;
    while k < marks.len() {
        let first = match marks[k] {
            Mark::Side(side) | Mark::Near(_, _, side) => {
                before = Some(side);
                k += 1;
                continue;
            }
            Mark::Root(t, ..) => t,
        };
        let from = before.or_else(|| beyond(first, -1.0));
        let (mut last, mut crossed, mut at, mut unread) = (first, 0usize, first, false);
        let mut after: Option<bool> = None;
        while k < marks.len() {
            match marks[k] {
                Mark::Root(t, sure_crossing, by_rounding)
                    if after.is_none() || t - last <= 4.0 * shortest =>
                {
                    last = t;
                    after = None;
                    unread |= by_rounding;
                    if sure_crossing {
                        crossed += 1;
                        at = t;
                    }
                }
                Mark::Root(..) => break,
                Mark::Side(side) | Mark::Near(_, _, side) => {
                    after = after.or(Some(side));
                    before = Some(side);
                }
            }
            k += 1;
        }
        if unread && last - first > 2.0 * shortest {
            return Err(AlgoError::IntersectionFailed(format!(
                "a {} runs from t = {first} to {last} where the rounding of a {} hides its \
                 side by the tolerance or more, and it may cross it more than once",
                curve.type_tag(),
                surface.type_tag()
            )));
        }
        let to = after.or_else(|| beyond(last, 1.0));
        let (Some(from), Some(to)) = (from, to) else {
            return Ok(None);
        };
        let crossing = from != to;
        let within = |t: f64| distance_to_surface(point_at(t), surface) < tol.linear;
        if crossing {
            // Several places, or one where no end's side was sure: the
            // crossing lies between the sure sides either side of them,
            // which can lie past the curve's ends. Round a whole turn of a
            // conic that is the same place a turn back. Past an end of any
            // other curve it is not the curve's: its part on the curve is a
            // contact at that end, which lies in the same stretch without a
            // sure side.
            let t = if crossed == 1 {
                at
            } else {
                match (beyond_at(first, -1.0), beyond_at(last, 1.0)) {
                    (Some((a, x)), Some((b, y))) if x == from && y == to => {
                        cross(a, b, from).map_or_else(|| f64::midpoint(first, last), nearer)
                    }
                    _ => f64::midpoint(first, last),
                }
            };
            let t = if whole_turn && !(lo..=hi).contains(&t) {
                (t - lo).rem_euclid(std::f64::consts::TAU) + lo
            } else {
                t.clamp(lo, hi)
            };
            if !within(t) {
                return Err(AlgoError::IntersectionFailed(format!(
                    "a crossing of a {} with a {} at t = {t} lies past the tolerance of the surface",
                    curve.type_tag(),
                    surface.type_tag()
                )));
            }
            roots.push(SideRoot::Crossing(t, point_at(t)));
        } else {
            let (a, b) = ((first - shortest).max(lo), (last + shortest).min(hi));
            let t = halve(first - shortest, last + shortest, &rising)
                .map_or_else(|| f64::midpoint(first, last), nearer)
                .clamp(lo, hi);
            let t = if within(t) { t } else { least(a, b) };
            if within(t) {
                roots.push(SideRoot::Touch(t, point_at(t)));
            }
        }
    }
    // A run of pieces on one side for sure that may come within the
    // tolerance of the surface is halved, down to the step, into pieces
    // proved clear of the surface by the tolerance, pieces proved within it
    // throughout, and pieces neither is proved on, before its leasts are
    // sought: along a curve a constant distance off the surface, the form
    // has no least to find. A stretch within the tolerance throughout is
    // one contact, a touch where the curve comes nearest the surface along
    // it. Each other stretch holds a touch at each place inside it where
    // the curve comes nearest the surface, if that is within the
    // tolerance. A stretch within the tolerance that reaches an end of the
    // curve, or a place where the forms may be zero, is the contact there:
    // the vertex's, or the one read above. A least within a step of an end
    // of the run, or of a stretch within the tolerance, falls on into what
    // lies beside: such a contact, a piece on one side for sure along which
    // the distance runs one way on to the next contact, or the stretch's
    // own touch.
    // A piece whose distance from the surface is proved to move by less
    // than a small share of the tolerance across it takes the side of the
    // tolerance that its middle lies on: the floor below which a form
    // takes no side leaves the pieces where the curve runs at the
    // tolerance's distance unproved either way, however short.
    let fine = tol.linear / 256.0;
    let off_of = |(a, b): (f64, f64)| {
        let m = f64::midpoint(a, b);
        let mut off = Off::Unsure;
        for f in forms {
            let Some(([v, unsure, reach], _)) = taylor_reach(*f, (a, b)) else {
                continue;
            };
            if v.abs() <= unsure + reach {
                continue;
            }
            let sizes = (v.abs() - unsure - reach, v.abs() + unsure + reach);
            let (least, most) = f.distance_bounds(sizes, v > 0.0, m, speed * 0.5 * (b - a));
            if least >= tol.linear {
                return Off::Clear;
            }
            if most < tol.linear {
                off = Off::Within;
            } else if most - least <= fine && off == Off::Unsure {
                off = if f.side(m).abs() < tol.linear {
                    Off::Within
                } else {
                    Off::Clear
                };
            }
        }
        off
    };
    let within_tolerance = |t: f64| distance_to_surface(point_at(t), surface) < tol.linear;
    let mut halved = 0;
    let mut k = 0;
    while k < marks.len() {
        let Mark::Near(..) = marks[k] else {
            k += 1;
            continue;
        };
        // Whether the run starts or ends at an end of the curve, or at the
        // end of a piece that holds a place where the forms may be zero:
        // its contact is the one there. Along such a piece read for one
        // root, the form runs one way from the root to the run.
        let root_at = |i: usize| matches!(marks.get(i), Some(Mark::Root(..)));
        let side_at = |i: usize| matches!(marks.get(i), Some(Mark::Side(_)));
        let held_before = k == 0 || root_at(k - 1) || (k >= 2 && side_at(k - 1) && root_at(k - 2));
        let mut positive = true;
        let mut parts: Vec<(f64, f64, Off)> = Vec::new();
        while let Some(&Mark::Near(a, b, side)) = marks.get(k) {
            positive = side;
            k += 1;
            let mut pieces = vec![(a, b)];
            while let Some((a, b)) = pieces.pop() {
                let off = off_of((a, b));
                if off == Off::Unsure && b - a > shortest && halved < MOST_PIECES {
                    halved += 1;
                    let m = f64::midpoint(a, b);
                    pieces.push((m, b));
                    pieces.push((a, m));
                    continue;
                }
                match parts.last_mut() {
                    Some(last) if last.2 == off => last.1 = b,
                    _ => parts.push((a, b, off)),
                }
            }
        }
        let held_after = k == marks.len() || root_at(k) || (side_at(k) && root_at(k + 1));
        for (j, &(a, b, off)) in parts.iter().enumerate() {
            let (first, last) = (j == 0, j + 1 == parts.len());
            match off {
                Off::Clear => {}
                Off::Within => {
                    if (first && held_before) || (last && held_after) {
                        continue;
                    }
                    let t = least(a, b);
                    let inside = (!first || t - a > shortest) && (!last || b - t > shortest);
                    if inside && within_tolerance(t) {
                        roots.push(SideRoot::Touch(t, point_at(t)));
                    }
                }
                Off::Unsure => {
                    // The last form reads the side nearest to a distance,
                    // whose leasts lie where the distance's do: the ring's
                    // quartic carries a factor that changes by half along a
                    // curve round the tube.
                    let Some(lows) = forms
                        .iter()
                        .rev()
                        .find_map(|f| lows_of(*f, (a, b), positive, shortest))
                    else {
                        return Err(AlgoError::IntersectionFailed(format!(
                            "where a {} runs within the tolerance of a {} from t = {a} to {b}, \
                             its nearest places cannot be told apart",
                            curve.type_tag(),
                            surface.type_tag()
                        )));
                    };
                    let open_before = first || parts[j - 1].2 == Off::Within;
                    let open_after = last || parts[j + 1].2 == Off::Within;
                    for (la, lb) in lows {
                        let t = least(la, lb);
                        let inside =
                            (!open_before || t - a > shortest) && (!open_after || b - t > shortest);
                        if inside && within_tolerance(t) {
                            roots.push(SideRoot::Touch(t, point_at(t)));
                        }
                    }
                }
            }
        }
    }
    roots.sort_by(|x, y| x.at().0.total_cmp(&y.at().0));
    Ok(Some(roots))
}

/// Taylor's bounds about the middle of `piece` on `form`, with the fifth
/// derivative's bound for the remainder and each derivative's rounding: the
/// form's value there, the size below which its sign is not known, and how
/// far the form can move from that value across the piece; then its slope
/// there, that slope's rounding, and how far the slope can move. `None`
/// where the form cannot be read on the piece.
fn taylor_reach(form: &dyn SideFunction, (a, b): (f64, f64)) -> Option<([f64; 3], [f64; 3])> {
    let m = f64::midpoint(a, b);
    let (v, unsure, _) = form.value(m)?;
    let (d, err) = form.derivatives(m)?;
    let rest = form.fifth_bound((a, b))?;
    let r = 0.5 * (b - a);
    let (r2, r3, r4) = (r * r, r * r * r, r * r * r * r);
    let size = |j: usize| d[j - 1].abs() + err[j - 1];
    let reach = (rest * r4 * r).madd(1.0 / 120.0, size(4) * r4 / 24.0)
        + size(3) * r3 / 6.0
        + size(2) * r2 / 2.0
        + size(1) * r;
    let slope_reach =
        (rest * r4).madd(1.0 / 24.0, size(4) * r3 / 6.0) + size(3) * r2 / 2.0 + size(2) * r;
    Some(([v, unsure, reach], [d[0], err[0], slope_reach]))
}

/// The brackets in the parameters `run`, along which `form` keeps one sign
/// (`positive`), each holding one place where its size comes least, or a
/// cluster of its turns shorter than `shortest`, the step that moves the
/// curve by the tolerance. The form's slope is read on the pieces of the
/// run as [`side_roots`] reads the form: a piece where Taylor's bounds,
/// with the rounding, keep the slope off zero has the size rising or
/// falling along it; one where they keep the slope's own slope off zero
/// has at most one turn, a least where the size falls into it and rises
/// out of it. Other pieces are halved down to `shortest`. A least is where
/// the size falls before a stretch of turns and rises after it, read on
/// the stretches beside it or at its own ends where those are sure. `None`
/// where the form cannot be read on the run, or its pieces outrun the
/// budget.
fn lows_of(
    form: &dyn SideFunction,
    (from, to): (f64, f64),
    positive: bool,
    shortest: f64,
) -> Option<Vec<(f64, f64)>> {
    const MOST_PIECES: usize = 1 << 14;
    /// Along the run: a stretch where the size rises (`true`) or falls for
    /// sure, or a piece that may hold a turn, with the way the size runs at
    /// its ends where that is sure.
    enum Slope {
        Way(bool),
        Turn(f64, f64, Option<bool>, Option<bool>),
    }
    let sign = if positive { 1.0 } else { -1.0 };
    let rising = |t: f64| {
        let (d, err) = form.derivatives(t)?;
        Some((d[0].abs() > err[0]).then_some(sign * d[0] > 0.0))
    };
    let mut slopes = Vec::new();
    let mut pieces = vec![(from, to)];
    let mut read = 0;
    while let Some((a, b)) = pieces.pop() {
        read += 1;
        if read > MOST_PIECES {
            return None;
        }
        let (h, m) = (b - a, f64::midpoint(a, b));
        let (d, err) = form.derivatives(m)?;
        // A form bounded only on short pieces (the tube's, which reads the
        // curve only away from the ring's axis) is read on halves.
        let Some(rest) = form.fifth_bound((a, b)) else {
            if h <= shortest {
                return None;
            }
            pieces.push((m, b));
            pieces.push((a, m));
            continue;
        };
        let r = 0.5 * h;
        let (r2, r3, r4) = (r * r, r * r * r, r * r * r * r);
        let size = |j: usize| d[j - 1].abs() + err[j - 1];
        let slope_reach =
            (rest * r4).madd(1.0 / 24.0, size(4) * r3 / 6.0) + size(3) * r2 / 2.0 + size(2) * r;
        if d[0].abs() > err[0] + slope_reach {
            slopes.push(Slope::Way(sign * d[0] > 0.0));
            continue;
        }
        let bend_reach = (rest * r3).madd(1.0 / 6.0, size(4) * r2 / 2.0) + size(3) * r;
        let one_turn = d[1].abs() > err[1] + bend_reach;
        if one_turn || h <= shortest {
            let (into, out) = (rising(a)?, rising(b)?);
            match (into, out) {
                (Some(x), Some(y)) if x == y && one_turn => slopes.push(Slope::Way(x)),
                _ => slopes.push(Slope::Turn(a, b, into, out)),
            }
            continue;
        }
        pieces.push((m, b));
        pieces.push((a, m));
    }
    let mut lows = Vec::new();
    let mut before: Option<bool> = None;
    let mut k = 0;
    while k < slopes.len() {
        let Slope::Turn(start, _, into, _) = slopes[k] else {
            if let Slope::Way(way) = slopes[k] {
                before = Some(way);
            }
            k += 1;
            continue;
        };
        let falls = before.or(into);
        let (mut end, mut out) = (start, None);
        while let Some(&Slope::Turn(_, b, _, way)) = slopes.get(k) {
            (end, out) = (b, way);
            k += 1;
        }
        let rises = match slopes.get(k) {
            Some(Slope::Way(way)) => Some(*way),
            Some(Slope::Turn(..)) | None => out,
        };
        if falls == Some(false) && rises == Some(true) {
            lows.push((start, end));
        }
        before = rises;
    }
    Some(lows)
}

/// Where a curve meets a surface: each crossing, and each touch where it
/// comes back on the side it came from.
///
/// A line, a circle or an ellipse against a cylinder, a ball or a ring is
/// read exactly ([`analytic_side_roots`]). Any other curve and surface are read at
/// samples: a change of side between two of them is bisected onto the
/// surface (a flip where the projection jumps to another part of the surface
/// lands off it and is dropped), and a sample on the surface exactly is a
/// crossing where the nearest samples clear of the surface either side lie
/// on two sides, and a touch where they lie on one.
///
/// # Errors
///
/// As [`analytic_side_roots`].
#[cfg(test)]
fn find_side_flips(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    t0: f64,
    t1: f64,
    surface: &FaceSurface,
    tol: Tolerance,
) -> Result<Vec<SideRoot>, AlgoError> {
    side_flips(curve, start_pos, end_pos, t0, t1, surface, tol).map(|(roots, _)| roots)
}

/// [`find_side_flips`], and whether they were read exactly.
fn side_flips(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    t0: f64,
    t1: f64,
    surface: &FaceSurface,
    tol: Tolerance,
) -> Result<(Vec<SideRoot>, bool), AlgoError> {
    let side = |t: f64| -> Option<f64> {
        let pt = curve.evaluate_with_endpoints(t, start_pos, end_pos);
        let (u, v) = surface.project_point(pt)?;
        let on = surface.evaluate(u, v)?;
        Some((pt - on).dot(surface.normal(u, v)))
    };
    if let Some(roots) = analytic_side_roots(curve, start_pos, end_pos, t0, t1, surface, tol)? {
        return Ok((roots, true));
    }
    let mut samples: Vec<(f64, Option<f64>)> = (0..=N_SAMPLES)
        .map(|i| {
            let t = (t1 - t0).madd(i as f64 / N_SAMPLES as f64, t0);
            (t, side(t))
        })
        .collect();
    if let EdgeCurve::NurbsCurve(spline) = curve {
        add_dips(&mut samples, spline, &side, tol);
    }
    // A side within this of zero can take either sign from the projection's
    // rounding, so it neither starts nor ends a change of side.
    let floor = 1e-3 * tol.linear;
    // The side of the nearest sample clear of the surface before and after
    // one on it.
    let clear_side = |range: &mut dyn Iterator<Item = usize>| {
        range
            .filter_map(|k| samples[k].1)
            .find(|&s| s.abs() > tol.linear)
            .map(|s| s > 0.0)
    };
    let mut out: Vec<SideRoot> = Vec::new();
    let mut prev: Option<(f64, f64)> = None;
    for (k, &(t, s)) in samples.iter().enumerate() {
        let Some(s) = s else {
            prev = None;
            continue;
        };
        if s == 0.0 {
            let pc = curve.evaluate_with_endpoints(t, start_pos, end_pos);
            // Samples on the surface beside each other are one root.
            if out
                .last()
                .is_none_or(|root| (root.at().1 - pc).length() > 100.0 * tol.linear)
            {
                let before = clear_side(&mut (0..k).rev());
                let after = clear_side(&mut (k + 1..samples.len()));
                out.push(match (before, after) {
                    (Some(b), Some(a)) if a != b => SideRoot::Crossing(t, pc),
                    _ => SideRoot::Touch(t, pc),
                });
            }
            prev = None;
            continue;
        }
        // A side this near zero has no sign the projection's rounding keeps.
        if s.abs() <= floor {
            continue;
        }
        if let Some((t_prev, s_prev)) = prev
            && (s_prev > 0.0) != (s > 0.0)
        {
            let (mut lo, mut hi, mut s_lo) = (t_prev, t, s_prev);
            for _ in 0..60 {
                let mid = f64::midpoint(lo, hi);
                let Some(s_mid) = side(mid) else { break };
                if (s_mid > 0.0) == (s_lo > 0.0) {
                    lo = mid;
                    s_lo = s_mid;
                } else {
                    hi = mid;
                }
            }
            let tc = f64::midpoint(lo, hi);
            let pc = curve.evaluate_with_endpoints(tc, start_pos, end_pos);
            if distance_to_surface(pc, surface) < tol.linear {
                out.push(SideRoot::Crossing(tc, pc));
            }
        }
        prev = Some((t, s));
    }
    Ok((out, false))
}

/// Adds to `samples` of an edge's `side` of a surface one on the other side
/// wherever the edge passes through the surface and back between two of them:
/// a bore far smaller than the samples' step lies so on a long edge.
///
/// The edge moves no farther than its speed bound times the step, and its
/// distance from the surface changes by no more than it moves. So between two
/// samples on one side whose distances add up to more than that, it stays
/// there; any other stretch is halved until it does, or is too short to tell.
fn add_dips(
    samples: &mut Vec<(f64, Option<f64>)>,
    spline: &brepkit_math::nurbs::curve::NurbsCurve,
    side: &dyn Fn(f64) -> Option<f64>,
    tol: Tolerance,
) {
    // The most places looked at for one edge.
    const MOST: usize = 1 << 12;
    let knots = spline.knots();
    let mut speeds = Vec::new();
    for span in spline.degree()..knots.len().saturating_sub(spline.degree() + 1) {
        if knots[span + 1] <= knots[span] {
            continue;
        }
        let Some([speed, ..]) = spline_span_derivative_bounds(spline, span) else {
            return;
        };
        speeds.push((knots[span], knots[span + 1], speed));
    }
    let moved = |a: f64, b: f64| {
        let speed = speeds
            .iter()
            .filter(|&&(from, to, _)| from < b && to > a)
            .map(|&(.., speed)| speed)
            .fold(0.0_f64, f64::max);
        speed * (b - a)
    };
    let mut looked = 0;
    // Every place looked at clear of the surface, those between two dips too:
    // without one there, two dips read as one.
    let mut seen = Vec::new();
    let mut dips = false;
    for pair in samples.windows(2) {
        let ((t_a, Some(s_a)), (t_b, Some(s_b))) = (pair[0], pair[1]) else {
            continue;
        };
        if s_a * s_b <= 0.0 {
            continue;
        }
        let mut open = vec![(t_a, s_a, t_b, s_b)];
        while let Some((a, near_a, b, near_b)) = open.pop() {
            let far = moved(a.min(b), a.max(b));
            // On the surface all along, or clear of it all along.
            if near_a.abs().max(near_b.abs()) <= tol.linear
                || near_a.abs() + near_b.abs() > far
                || far <= 100.0 * tol.linear
                || looked == MOST
            {
                continue;
            }
            looked += 1;
            let mid = f64::midpoint(a, b);
            let Some(at) = side(mid) else {
                continue;
            };
            if at.abs() > tol.linear {
                seen.push((mid, Some(at)));
                if at * s_a < 0.0 {
                    dips = true;
                    continue;
                }
            }
            open.push((a, near_a, mid, at));
            open.push((mid, at, b, near_b));
        }
    }
    if dips {
        samples.append(&mut seen);
        samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
}

/// Find crossings by sampling a signed distance function and detecting sign changes.
fn find_crossings_by_sampling(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    t0: f64,
    t1: f64,
    signed_dist: &dyn Fn(Point3) -> f64,
    tol_linear: f64,
) -> Vec<(f64, Point3)> {
    let n = N_SAMPLES;
    let mut crossings = Vec::new();

    let mut samples: Vec<(f64, f64)> = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let t = t0 + (t1 - t0) * (i as f64 / n as f64);
        let pt = curve.evaluate_with_endpoints(t, start_pos, end_pos);
        let sd = signed_dist(pt);
        samples.push((t, sd));
    }

    for i in 0..n {
        let (t_a, sd_a) = samples[i];
        let (t_b, sd_b) = samples[i + 1];

        if sd_a * sd_b < 0.0 {
            let mut lo = t_a;
            let mut hi = t_b;
            let mut sd_lo = sd_a;

            for _ in 0..30 {
                let mid = f64::midpoint(lo, hi);
                let pt_mid = curve.evaluate_with_endpoints(mid, start_pos, end_pos);
                let sd_mid = signed_dist(pt_mid);

                if sd_mid * sd_lo < 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                    sd_lo = sd_mid;
                }
            }

            let t = f64::midpoint(lo, hi);
            let pt = curve.evaluate_with_endpoints(t, start_pos, end_pos);
            crossings.push((t, pt));
        }
        // Tangent contact: minimum approaches zero without sign change
        else if sd_a.abs() < 4.0 * tol_linear || sd_b.abs() < 4.0 * tol_linear {
            let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
            let mut lo = t_a;
            let mut hi = t_b;
            for _ in 0..30 {
                let m1 = hi - phi * (hi - lo);
                let m2 = lo + phi * (hi - lo);
                let d1 = signed_dist(curve.evaluate_with_endpoints(m1, start_pos, end_pos)).abs();
                let d2 = signed_dist(curve.evaluate_with_endpoints(m2, start_pos, end_pos)).abs();
                if d1 < d2 {
                    hi = m2;
                } else {
                    lo = m1;
                }
            }
            let t_min = f64::midpoint(lo, hi);
            let pt_min = curve.evaluate_with_endpoints(t_min, start_pos, end_pos);
            let d_min = signed_dist(pt_min).abs();
            if d_min < tol_linear {
                let is_dup = crossings.iter().any(|&(ct, _): &(f64, Point3)| {
                    (t_min - ct).abs() < ((t1 - t0) / (n as f64) * 2.0).abs()
                });
                if !is_dup {
                    crossings.push((t_min, pt_min));
                }
            }
        }
    }

    crossings
}

/// Every threshold the crossing search compares a distance against (1, 2
/// and 4 tolerances) is at most this many tolerances, and its one relative
/// comparison (a midpoint nearer than its neighbours) counts only with the
/// midpoint under 2 tolerances. So past it a lower bound on the distance
/// reads every comparison as the distance itself does.
const NEAR_LIMIT: f64 = 4.0;
const _: () = assert!(2.0 <= NEAR_LIMIT);

/// [`distance_to_surface`], or a lower bound on it once that exceeds
/// `NEAR_LIMIT` tolerances: the distance to the surface's `hull`, a box
/// holding the whole surface.
fn distance_to_surface_near(
    pt: Point3,
    surface: &FaceSurface,
    hull: Option<Aabb3>,
    tol: Tolerance,
) -> f64 {
    if let Some(h) = hull {
        let gap = |x: f64, lo: f64, hi: f64| (lo - x).max(x - hi).max(0.0);
        let off = gap(pt.x(), h.min.x(), h.max.x())
            .hypot(gap(pt.y(), h.min.y(), h.max.y()))
            .hypot(gap(pt.z(), h.min.z(), h.max.z()));
        if off > NEAR_LIMIT * tol.linear {
            return off;
        }
    }
    distance_to_surface(pt, surface)
}

/// Compute distance from point to surface.
fn distance_to_surface(pt: Point3, surface: &FaceSurface) -> f64 {
    // A cylinder's and a sphere's distances have closed forms: the point's
    // distance from the axis or the centre less the radius. They equal the
    // projection's foot distance without its trigonometry, and the scans
    // here ask for them at every sample of every edge near the face.
    match surface {
        FaceSurface::Plane { normal, d } => {
            return (pt.x() * normal.x() + pt.y() * normal.y() + pt.z() * normal.z() - d).abs();
        }
        FaceSurface::Cylinder(c) => {
            let w = pt - c.origin();
            let radial = w - c.axis() * w.dot(c.axis());
            return (radial.length() - c.radius()).abs();
        }
        FaceSurface::Sphere(sp) => {
            return ((pt - sp.center()).length() - sp.radius()).abs();
        }
        FaceSurface::Cone(_) | FaceSurface::Torus(_) | FaceSurface::Nurbs(_) => {}
    }
    if let Some((u, v)) = surface.project_point(pt) {
        if let Some(surf_pt) = surface.evaluate(u, v) {
            (pt - surf_pt).length()
        } else {
            f64::MAX
        }
    } else {
        f64::MAX
    }
}

/// Refine a crossing between two parameter values using ternary search.
fn refine_crossing(
    curve: &EdgeCurve,
    start_pos: Point3,
    end_pos: Point3,
    t_lo: f64,
    t_hi: f64,
    surface: &FaceSurface,
    _tol: Tolerance,
) -> (f64, Point3) {
    let mut lo = t_lo;
    let mut hi = t_hi;
    let (mut lo_moved, mut hi_moved) = (false, false);

    for _ in 0..30 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        let d1 = distance_to_surface(
            curve.evaluate_with_endpoints(m1, start_pos, end_pos),
            surface,
        );
        let d2 = distance_to_surface(
            curve.evaluate_with_endpoints(m2, start_pos, end_pos),
            surface,
        );
        if d1 < d2 {
            hi = m2;
            hi_moved = true;
        } else {
            lo = m1;
            lo_moved = true;
        }
    }

    // A search that never left one bracket end closed on that end without
    // reaching it: a crossing at the edge's own vertex would stop a few 1e-7
    // short of it and outlive the endpoint-contact window as a sliver pave.
    // A search that left both ends found its point inside, where a nearer
    // end is another contact (a rib touching a rim a millimetre from the
    // rim edge's vertex).
    let at = |t: f64| {
        let pt = curve.evaluate_with_endpoints(t, start_pos, end_pos);
        (distance_to_surface(pt, surface), t, pt)
    };
    let mid = at(f64::midpoint(lo, hi));
    let pinned = match (lo_moved, hi_moved) {
        (false, true) => Some(at(t_lo)),
        (true, false) => Some(at(t_hi)),
        _ => None,
    };
    let best = pinned.filter(|end| end.0 <= mid.0).unwrap_or(mid);
    (best.1, best.2)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use brepkit_math::vec::Point3;
    use brepkit_topology::edge::EdgeCurve;

    /// A long B-spline edge through a bore far smaller than the step between
    /// its samples, wherever the bore stands: it goes in and comes out.
    #[test]
    fn a_long_spline_crosses_a_small_bore_twice() {
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        let points: Vec<Point3> = (0..=12)
            .map(|k| {
                let x = 125.0 * f64::from(k);
                Point3::new(x, 40.0 * (x / 300.0).sin(), 0.0)
            })
            .collect();
        let spline = brepkit_math::nurbs::fitting::interpolate(&points, 3).unwrap();
        let tol = Tolerance::new();
        for k in 0..23_u32 {
            let middle = spline.evaluate(0.04f64.madd(f64::from(k), 0.053));
            let bore = FaceSurface::Cylinder(
                CylindricalSurface::new(middle, Vec3::new(0.0, 0.0, 1.0), 1.5).unwrap(),
            );
            let curve = EdgeCurve::NurbsCurve(spline.clone());
            let roots =
                find_side_flips(&curve, points[0], points[12], 0.0, 1.0, &bore, tol).unwrap();
            assert_eq!(roots.len(), 2, "bore {k}");
            for root in roots {
                assert!(matches!(root, SideRoot::Crossing(..)), "bore {k}");
                let off = (root.at().1 - middle).length() - 1.5;
                assert!(off.abs() < 1e-6, "bore {k}: {off}");
            }
        }
    }

    /// The closed-form distances to a cylinder and a sphere equal the
    /// projection's foot distance they replace, for surfaces placed off the
    /// axes and points on them and moved off them inward and outward.
    #[test]
    fn closed_form_distances_match_the_projection() {
        use brepkit_math::surfaces::{CylindricalSurface, SphericalSurface};
        use brepkit_math::vec::Vec3;
        let foot = |p: Point3, s: &FaceSurface| {
            let (u, v) = s.project_point(p).unwrap();
            (p - s.evaluate(u, v).unwrap()).length()
        };
        let surfaces = [
            FaceSurface::Cylinder(
                CylindricalSurface::new(Point3::new(1.0, -2.0, 3.0), Vec3::new(1.0, 2.0, 2.0), 1.5)
                    .unwrap(),
            ),
            FaceSurface::Sphere(SphericalSurface::new(Point3::new(-4.0, 0.5, 2.0), 2.25).unwrap()),
        ];
        for s in &surfaces {
            // Points on each surface, then moved off it along its normal by
            // amounts inside it, near it and out past it.
            for k in 0..30_u32 {
                let t = f64::from(k);
                let (u, v) = (0.7 * t, 0.4 * t - 4.0);
                let on = s.evaluate(u, v.clamp(-1.4, 1.4)).unwrap();
                let n = s.normal(u, v.clamp(-1.4, 1.4));
                let offset = [0.0, 1e-9, -1e-6, -0.8, 0.5, 6.0][usize::try_from(k % 6).unwrap()];
                let p = on + n * offset;
                let (closed, projected) = (distance_to_surface(p, s), foot(p, s));
                assert!(
                    (closed - projected).abs() < 1e-9,
                    "{}: {closed} vs {projected}",
                    s.type_tag()
                );
            }
        }
    }

    /// A cylindrical band `z` in `[0, 6]` around the `z` axis at radius 2,
    /// seamed at angle 0, with a window between 60 and 120 degrees and `z` 2
    /// to 4 when `window` is set; and the full circle at `z` = 3 whose vertex
    /// sits on the seam. Whether that circle is recorded as lying in the band.
    fn circle_recorded_in_band(window: bool) -> bool {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::new();
        let z_axis = Vec3::new(0.0, 0.0, 1.0);
        let at = |deg: f64, z: f64| {
            let a = deg.to_radians();
            Point3::new(2.0 * a.cos(), 2.0 * a.sin(), z)
        };
        let circle = |z: f64| {
            EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, z), z_axis, 2.0).unwrap())
        };
        let (v_bot, v_top) = (
            topo.add_vertex(Vertex::new(at(0.0, 0.0), 1e-7)),
            topo.add_vertex(Vertex::new(at(0.0, 6.0), 1e-7)),
        );
        let e_bot = topo.add_edge(Edge::new(v_bot, v_bot, circle(0.0)));
        let e_top = topo.add_edge(Edge::new(v_top, v_top, circle(6.0)));
        let e_seam = topo.add_edge(Edge::new(v_bot, v_top, EdgeCurve::Line));
        let outer = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(e_bot, true),
                    OrientedEdge::new(e_seam, true),
                    OrientedEdge::new(e_top, false),
                    OrientedEdge::new(e_seam, false),
                ],
                true,
            )
            .unwrap(),
        );
        let mut holes = Vec::new();
        if window {
            let corner = [at(60.0, 2.0), at(120.0, 2.0), at(120.0, 4.0), at(60.0, 4.0)];
            let v = corner.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
            let low = topo.add_edge(Edge::new(v[0], v[1], circle(2.0)));
            let right = topo.add_edge(Edge::new(v[1], v[2], EdgeCurve::Line));
            let high = topo.add_edge(Edge::new(v[3], v[2], circle(4.0)));
            let left = topo.add_edge(Edge::new(v[0], v[3], EdgeCurve::Line));
            holes.push(
                topo.add_wire(
                    Wire::new(
                        vec![
                            OrientedEdge::new(left, true),
                            OrientedEdge::new(high, true),
                            OrientedEdge::new(right, false),
                            OrientedEdge::new(low, false),
                        ],
                        true,
                    )
                    .unwrap(),
                ),
            );
        }
        let surface = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z_axis, 2.0).unwrap();
        let band = topo.add_face(Face::new(outer, holes, FaceSurface::Cylinder(surface)));
        let v_ring = topo.add_vertex(Vertex::new(at(0.0, 3.0), 1e-7));
        let ring = topo.add_edge(Edge::new(v_ring, v_ring, circle(3.0)));
        let mut arena = GfaArena::new();
        check_edge_face_pairs(
            &mut topo,
            &[ring],
            (&[], &[]),
            &[band],
            &[HashSet::new()],
            Tolerance::new(),
            &mut arena,
        )
        .unwrap();
        arena.interference.ef.iter().any(|interference| {
            matches!(
                interference,
                Interference::EF { edge, face, parameter: None, .. } if *edge == ring && *face == band
            )
        })
    }

    /// A rim circle through a plane holding its centre crosses it twice,
    /// exactly, though a sample of the circle lands on the plane.
    #[test]
    fn a_rim_crosses_a_plane_through_its_centre_twice_exactly() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::vec::Vec3;
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
        let start = circle.evaluate(0.0);
        let crossings = find_edge_plane_crossings(
            &EdgeCurve::Circle(circle),
            start,
            start,
            0.0,
            std::f64::consts::TAU,
            Vec3::new(1.0, 0.0, 0.0),
            0.0,
            Tolerance::new(),
        );
        assert_eq!(crossings.len(), 2, "{crossings:?}");
        for (_, p) in &crossings {
            assert!(
                p.x().abs() < 1e-12 && (p.y().abs() - 3.0).abs() < 1e-12,
                "{p:?}"
            );
        }
    }

    /// A rim circle touching a plane crosses it once, at the touch point.
    #[test]
    fn a_rim_touching_a_plane_crosses_it_once() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::vec::Vec3;
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
        let start = circle.evaluate(0.0);
        let crossings = find_edge_plane_crossings(
            &EdgeCurve::Circle(circle),
            start,
            start,
            0.0,
            std::f64::consts::TAU,
            Vec3::new(0.6, 0.8, 0.0),
            3.0 * (1.0 - 2e-16),
            Tolerance::new(),
        );
        assert_eq!(crossings.len(), 1, "{crossings:?}");
        let p = crossings[0].1;
        assert!((p - Point3::new(1.8, 2.4, 0.0)).length() < 1e-7, "{p:?}");
    }

    /// A rim touching a plane on the far side of its angle's phase crosses it
    /// at that touch, not at the opposite extreme.
    #[test]
    fn a_rim_touching_a_plane_behind_it_crosses_it_there() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::vec::Vec3;
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
        let start = circle.evaluate(0.0);
        let crossings = find_edge_plane_crossings(
            &EdgeCurve::Circle(circle),
            start,
            start,
            0.0,
            std::f64::consts::TAU,
            Vec3::new(0.6, 0.8, 0.0),
            -3.0 * (1.0 - 2e-16),
            Tolerance::new(),
        );
        assert_eq!(crossings.len(), 1, "{crossings:?}");
        let p = crossings[0].1;
        assert!((p - Point3::new(-1.8, -2.4, 0.0)).length() < 1e-7, "{p:?}");
    }

    /// A flat leaning 5e-8 off a bore's axis meets the bore along an ellipse
    /// whose centre lies 1e8 along the axis. Its crossings of a plane square
    /// to the axis lie on that plane, and on the bore and the flat.
    #[test]
    fn a_long_ellipse_crosses_a_plane_on_the_plane() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::vec::Vec3;
        let tilt = 5e-8;
        let flat = Vec3::new(0.0, 1.0, tilt).normalize().unwrap();
        let along = Vec3::new(0.0, -tilt, 1.0).normalize().unwrap();
        let ellipse = Ellipse3D::new_with_ref(
            Point3::new(0.0, 0.0, 5.0 / tilt),
            flat,
            10.0 / flat.z(),
            10.0,
            along,
        )
        .unwrap();
        let start = ellipse.evaluate(0.0);
        for (normal, d) in [
            (Vec3::new(0.0, 0.0, 1.0), 0.0),
            (Vec3::new(0.0, 0.0, 1.0), 60.0),
            (Vec3::new(0.0, 0.0, -1.0), -100.0),
        ] {
            let crossings = find_edge_plane_crossings(
                &EdgeCurve::Ellipse(ellipse.clone()),
                start,
                start,
                0.0,
                std::f64::consts::TAU,
                normal,
                d,
                Tolerance::new(),
            );
            assert_eq!(crossings.len(), 2, "{crossings:?}");
            for (_, p) in crossings {
                let off_plane = normal.dot(Vec3::new(p.x(), p.y(), p.z())) - d;
                let off_bore = p.x().hypot(p.y()) - 10.0;
                let off_flat = flat.dot(Vec3::new(p.x(), p.y(), p.z())) - flat.y() * 5.0;
                assert!(
                    off_plane.abs() < 1e-12 && off_bore.abs() < 1e-7 && off_flat.abs() < 1e-7,
                    "{p:?}: off the plane {off_plane:.2e}, the bore {off_bore:.2e}, the flat {off_flat:.2e}"
                );
            }
        }
    }

    /// A straight edge through a cylinder band crosses it where no sample of
    /// the edge lands on the surface; both crossings take vertices on it.
    #[test]
    fn a_line_through_a_band_crosses_it_between_samples() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::new();
        let z_axis = Vec3::new(0.0, 0.0, 1.0);
        let circle = |z: f64| {
            EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, z), z_axis, 2.0).unwrap())
        };
        let v_bot = topo.add_vertex(Vertex::new(Point3::new(2.0, 0.0, 0.0), 1e-7));
        let v_top = topo.add_vertex(Vertex::new(Point3::new(2.0, 0.0, 6.0), 1e-7));
        let e_bot = topo.add_edge(Edge::new(v_bot, v_bot, circle(0.0)));
        let e_top = topo.add_edge(Edge::new(v_top, v_top, circle(6.0)));
        let e_seam = topo.add_edge(Edge::new(v_bot, v_top, EdgeCurve::Line));
        let outer = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(e_bot, true),
                    OrientedEdge::new(e_seam, true),
                    OrientedEdge::new(e_top, false),
                    OrientedEdge::new(e_seam, false),
                ],
                true,
            )
            .unwrap(),
        );
        let surface = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z_axis, 2.0).unwrap();
        let band = topo.add_face(Face::new(outer, vec![], FaceSurface::Cylinder(surface)));
        let a = topo.add_vertex(Vertex::new(Point3::new(-3.0, 0.37, 1.1), 1e-7));
        let b = topo.add_vertex(Vertex::new(Point3::new(3.0, 0.41, 4.9), 1e-7));
        let line = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
        let mut arena = GfaArena::new();
        check_edge_face_pairs(
            &mut topo,
            &[line],
            (&[], &[]),
            &[band],
            &[HashSet::new()],
            Tolerance::new(),
            &mut arena,
        )
        .unwrap();
        let radii: Vec<f64> = arena
            .interference
            .ef
            .iter()
            .filter_map(|i| match i {
                Interference::EF {
                    new_vertex: Some(v),
                    ..
                } => topo
                    .vertex(*v)
                    .ok()
                    .map(|v| v.point().x().hypot(v.point().y())),
                _ => None,
            })
            .collect();
        assert_eq!(radii.len(), 2, "{radii:?}");
        assert!(radii.iter().all(|r| (r - 2.0).abs() < 1e-9), "{radii:?}");
    }

    /// A circle on a cylinder face splits the face along it, unless it runs
    /// through a window in the face between points that lie on the face.
    #[test]
    fn a_circle_through_a_window_in_a_band_is_not_in_the_band() {
        assert!(circle_recorded_in_band(false));
        assert!(!circle_recorded_in_band(true));
    }

    /// The hull bound spares projections only where the distance is past
    /// every threshold the search compares, so it finds exactly the crossings
    /// the plain search does, and a line whose box misses the grown hull has
    /// none. Seeded patches (bilinear and rational, up to cubic) against
    /// lines through them, lines skimming them at up to 8 tolerances, and
    /// lines running just outside a face of their hull.
    #[test]
    fn hull_bound_keeps_every_nurbs_crossing() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Vec3;
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[allow(clippy::cast_precision_loss)]
            let f = (state >> 11) as f64 / (1_u64 << 53) as f64;
            f
        };
        let tol = Tolerance::new();
        let (mut cases, mut crossing_cases, mut near_cases) = (0, 0, 0);
        for patch in 0..24_u32 {
            let degree = 1 + (patch as usize % 3);
            let n = degree + 2;
            let mut knots = vec![0.0; degree + 1];
            knots.push(0.5);
            knots.extend(vec![1.0; degree + 1]);
            let rational = patch % 2 == 1;
            let (mut points, mut weights) = (Vec::new(), Vec::new());
            for i in 0..n {
                let (mut row, mut wrow) = (Vec::new(), Vec::new());
                for j in 0..n {
                    #[allow(clippy::cast_precision_loss)]
                    row.push(Point3::new(
                        i as f64 + 0.6 * next() - 0.3,
                        j as f64 + 0.6 * next() - 0.3,
                        2.0 * next() - 1.0,
                    ));
                    wrow.push(if rational { 0.2 + 4.8 * next() } else { 1.0 });
                }
                points.push(row);
                weights.push(wrow);
            }
            let patch =
                NurbsSurface::new(degree, degree, knots.clone(), knots, points, weights).unwrap();
            let hull = patch.aabb();
            let surface = FaceSurface::Nurbs(patch.clone());
            for kind in 0..9_u32 {
                let (u, v) = (next(), next());
                let at = patch.evaluate(u, v);
                let normal = patch.normal(u, v).unwrap_or(Vec3::new(0.0, 0.0, 1.0));
                let dir = Vec3::new(next() - 0.5, next() - 0.5, next() - 0.5)
                    .normalize()
                    .unwrap_or(Vec3::new(1.0, 0.0, 0.0));
                let gap = 8.0 * next() * tol.linear;
                let (a, b) = match kind % 3 {
                    0 => (at - dir * 2.0, at + dir * 3.0),
                    1 => {
                        let along = (dir - normal * dir.dot(normal)).normalize().unwrap_or(dir);
                        let q = at + normal * gap;
                        (q - along * 0.5, q + along * 0.5)
                    }
                    _ => {
                        let q = Point3::new(at.x(), at.y(), hull.max.z() + gap);
                        let flat = Vec3::new(dir.x(), dir.y(), 0.0);
                        (q - flat * 2.0, q + flat * 2.0)
                    }
                };
                let plain = find_edge_surface_crossings(
                    &EdgeCurve::Line,
                    a,
                    b,
                    0.0,
                    1.0,
                    &surface,
                    None,
                    tol,
                );
                let bounded = find_edge_surface_crossings(
                    &EdgeCurve::Line,
                    a,
                    b,
                    0.0,
                    1.0,
                    &surface,
                    Some(hull),
                    tol,
                );
                assert_eq!(plain, bounded, "line {a:?} -> {b:?}");
                let edge_box = Aabb3::try_from_points([a, b]).unwrap();
                if !edge_box.intersects(hull.expanded(tol.linear)) {
                    assert!(plain.is_empty(), "a line clear of the hull crossed it");
                }
                for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
                    let p = a + (b - a) * t;
                    let exact = distance_to_surface(p, &surface);
                    let near = distance_to_surface_near(p, &surface, Some(hull), tol);
                    assert_eq!(exact < tol.linear, near < tol.linear);
                    if exact < NEAR_LIMIT * tol.linear {
                        near_cases += 1;
                    }
                }
                cases += 1;
                if !plain.is_empty() {
                    crossing_cases += 1;
                }
            }
        }
        assert_eq!(cases, 216);
        assert!(crossing_cases >= 20, "only {crossing_cases} lines crossed");
        assert!(near_cases >= 20, "only {near_cases} samples came near");

        // A vertical line down through the saddle `z = u + v - 2uv` near the
        // corner (1, 0, 1), where the patch meets its hull's top: its sample
        // above the crossing lies 3.5 tolerances over the hull but some 6e-4
        // off the patch. Read by the hull alone it would trigger the tangent
        // search the plain distance does not.
        let saddle = NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 1.0, 1.0)],
                vec![Point3::new(1.0, 0.0, 1.0), Point3::new(1.0, 1.0, 0.0)],
            ],
            vec![vec![1.0, 1.0], vec![1.0, 1.0]],
        )
        .unwrap();
        let hull = saddle.aabb();
        let surface = FaceSurface::Nurbs(saddle);
        let (y, step) = (0.0005, 0.01);
        let x = (0.999 - y) / 2.0f64.madd(-y, 1.0);
        let z_top = 3.5f64.madd(tol.linear, 1.0) + step;
        let (a, b) = (
            Point3::new(x, y, 64.0f64.madd(-step, z_top)),
            Point3::new(x, y, z_top),
        );
        let plain =
            find_edge_surface_crossings(&EdgeCurve::Line, a, b, 0.0, 1.0, &surface, None, tol);
        let bounded = find_edge_surface_crossings(
            &EdgeCurve::Line,
            a,
            b,
            0.0,
            1.0,
            &surface,
            Some(hull),
            tol,
        );
        assert_eq!(plain, bounded);
    }

    /// An envelope's leaning corner edge reaching a corner cylinder at its
    /// own end vertex crosses it exactly there, so the contact drops as the
    /// vertex's; a search that stops short of the end left a sliver pave.
    #[test]
    fn a_crossing_at_an_edge_end_lands_on_the_end() {
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(
                Point3::new(-41.0, -20.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                3.03,
            )
            .unwrap(),
        );
        let (start, end) = (
            Point3::new(-38.0, -20.03, 0.0),
            Point3::new(-41.0, -23.03, 6.0),
        );
        let crossings = find_edge_surface_crossings(
            &EdgeCurve::Line,
            start,
            end,
            0.0,
            1.0,
            &surface,
            None,
            Tolerance::new(),
        );
        let last = crossings.last().expect("the end crossing");
        assert!((last.1 - end).length() < 1e-12, "{crossings:?}");
    }

    /// Two roots in adjacent sample intervals, a fraction of a sample step
    /// apart, are two crossings.
    #[test]
    fn two_nearby_crossings_of_a_nurbs_patch_both_land() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::nurbs::surface::NurbsSurface;
        // z = 100 (t - 0.404)(t - 0.421) along x = t.
        let parabola = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(0.0, 0.0, 17.0084),
                Point3::new(0.5, 0.0, -24.2416),
                Point3::new(1.0, 0.0, 34.5084),
            ],
            vec![1.0; 3],
        )
        .unwrap();
        let patch = FaceSurface::Nurbs(
            NurbsSurface::new(
                1,
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![0.0, 0.0, 1.0, 1.0],
                vec![
                    vec![Point3::new(-1.0, -1.0, 0.0), Point3::new(-1.0, 1.0, 0.0)],
                    vec![Point3::new(2.0, -1.0, 0.0), Point3::new(2.0, 1.0, 0.0)],
                ],
                vec![vec![1.0, 1.0], vec![1.0, 1.0]],
            )
            .unwrap(),
        );
        let (start, end) = (parabola.evaluate(0.0), parabola.evaluate(1.0));
        let crossings = find_edge_surface_crossings(
            &EdgeCurve::NurbsCurve(parabola),
            start,
            end,
            0.0,
            1.0,
            &patch,
            None,
            Tolerance::new(),
        );
        assert_eq!(crossings.len(), 2, "{crossings:?}");
        assert!((crossings[0].1.x() - 0.404).abs() < 1e-6, "{crossings:?}");
        assert!((crossings[1].1.x() - 0.421).abs() < 1e-6, "{crossings:?}");
    }

    /// Two crossings in one run of samples near a ball, 90 tolerances apart:
    /// a line at `y = sqrt(0.001² - (4.5e-6)²)` crosses a ball of radius
    /// 0.001 at `x = ±4.5e-6`.
    #[test]
    fn two_crossings_of_a_small_ball_90_tolerances_apart_are_both_kept() {
        use brepkit_math::surfaces::SphericalSurface;
        let (radius, x) = (1e-3_f64, 4.5e-6_f64);
        let y = radius.madd(radius, -x * x).sqrt();
        let surface =
            FaceSurface::Sphere(SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), radius).unwrap());
        let (a, b) = (Point3::new(-5e-5, y, 0.0), Point3::new(5e-5, y, 0.0));
        let crossings = find_edge_surface_crossings(
            &EdgeCurve::Line,
            a,
            b,
            0.0,
            1.0,
            &surface,
            None,
            Tolerance::new(),
        );
        let xs: Vec<f64> = crossings.iter().map(|(_, p)| p.x()).collect();
        assert_eq!(xs.len(), 2, "crossings at {xs:?}");
        for (got, want) in xs.iter().zip([-x, x]) {
            assert!(
                (got - want).abs() < 1e-10,
                "crossing at {got}, expected {want}"
            );
        }
    }

    /// A line within the tolerance of a ball over a run of samples that
    /// passes through the ball's surface twice in that run: radius
    /// `2002001 s` and the line at `y = 2002000 s`, with `s = 2^-24`, cross
    /// at `x = ±2001 s`, about 2385 tolerances apart.
    #[test]
    fn a_shallow_line_through_a_ball_keeps_both_crossings() {
        use brepkit_math::surfaces::SphericalSurface;
        let s = 2.0_f64.powi(-24);
        let surface = FaceSurface::Sphere(
            SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 2_002_001.0 * s).unwrap(),
        );
        let (a, b) = (
            Point3::new(-16.0 * 2001.0 * s, 2_002_000.0 * s, 0.0),
            Point3::new(16.0 * 2001.0 * s, 2_002_000.0 * s, 0.0),
        );
        let tol = Tolerance::new();
        let crossings =
            find_edge_surface_crossings(&EdgeCurve::Line, a, b, 0.0, 1.0, &surface, None, tol);
        let xs: Vec<f64> = crossings.iter().map(|(_, p)| p.x()).collect();
        assert_eq!(xs.len(), 2, "crossings at {xs:?}");
        for (x, want) in xs.iter().zip([-2001.0 * s, 2001.0 * s]) {
            assert!((x - want).abs() < 1e-9, "crossing at {x}, expected {want}");
        }
    }

    /// Where the edge `(x, 0, k (x - r0)(x - r1)...)`, for `x` from -1 to 1
    /// and its height a polynomial with the roots `roots`, meets the wall
    /// of a rod of radius `radius` along `x`, from `x = -2` to `x = 2`,
    /// whose top lies at `z = 0`: the `x` of the vertices phase EF makes on
    /// the edge.
    /// Along `y = 0` the edge's height is its signed distance from the wall.
    fn contacts_with_a_wall(k: f64, roots: &[f64], radius: f64) -> Vec<f64> {
        use brepkit_math::nurbs::curve::NurbsCurve;
        // The height in powers of `u`, with `x = 2u - 1`, then as a Bézier
        // curve's control heights.
        let mut power = vec![k];
        for &r in roots {
            let mut next = vec![0.0; power.len() + 1];
            for (i, &c) in power.iter().enumerate() {
                next[i] += c * (-1.0 - r);
                next[i + 1] += c * 2.0;
            }
            power = next;
        }
        let n = roots.len();
        let choose = |a: usize, b: usize| -> f64 {
            (0..b).fold(1.0, |acc, i| acc * (a - i) as f64 / (i + 1) as f64)
        };
        let points: Vec<Point3> = (0..=n)
            .map(|j| {
                let z = (0..=j)
                    .map(|i| choose(j, i) / choose(n, i) * power[i])
                    .sum();
                Point3::new(2.0f64.madd(j as f64 / n as f64, -1.0), 0.0, z)
            })
            .collect();
        let knots = [vec![0.0; n + 1], vec![1.0; n + 1]].concat();
        contacts_of_a_spline_with_a_wall(
            &NurbsCurve::new(n, knots, points, vec![1.0; n + 1]).unwrap(),
            radius,
        )
    }

    /// The wall of a rod of radius `radius` along x, from `x = -2` to
    /// `x = 2`, whose top lies along `z = 0`.
    fn wall_of_a_rod(topo: &mut Topology, radius: f64) -> FaceId {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let x_axis = Vec3::new(1.0, 0.0, 0.0);
        let wall = CylindricalSurface::with_ref_dir(
            Point3::new(-2.0, 0.0, -radius),
            x_axis,
            radius,
            Vec3::new(0.0, 0.0, -1.0),
        )
        .unwrap();
        let rim = |topo: &mut Topology, x: f64| {
            let v = topo.add_vertex(Vertex::new(Point3::new(x, 0.0, -2.0 * radius), 1e-7));
            let circle = Circle3D::new(Point3::new(x, 0.0, -radius), x_axis, radius).unwrap();
            (v, topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle))))
        };
        let ((v_lo, e_lo), (v_hi, e_hi)) = (rim(topo, -2.0), rim(topo, 2.0));
        let seam = topo.add_edge(Edge::new(v_lo, v_hi, EdgeCurve::Line));
        let outer = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(e_lo, true),
                    OrientedEdge::new(seam, true),
                    OrientedEdge::new(e_hi, false),
                    OrientedEdge::new(seam, false),
                ],
                true,
            )
            .unwrap(),
        );
        topo.add_face(Face::new(outer, vec![], FaceSurface::Cylinder(wall)))
    }

    /// The `x` of the vertices phase EF makes on an edge along `curve`,
    /// against the wall of a rod like that of [`contacts_with_a_wall`], of
    /// radius `radius`.
    fn contacts_of_a_spline_with_a_wall(
        curve: &brepkit_math::nurbs::curve::NurbsCurve,
        radius: f64,
    ) -> Vec<f64> {
        use brepkit_topology::edge::Edge;
        use brepkit_topology::vertex::Vertex;
        let (d0, d1) = curve.domain();
        let (first, last) = (curve.evaluate(d0), curve.evaluate(d1));
        let curve = curve.clone();
        let mut topo = Topology::new();
        let face = wall_of_a_rod(&mut topo, radius);
        let (a, b) = (
            topo.add_vertex(Vertex::new(first, 1e-7)),
            topo.add_vertex(Vertex::new(last, 1e-7)),
        );
        let edge = topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(curve)));
        let mut arena = GfaArena::new();
        check_edge_face_pairs(
            &mut topo,
            &[edge],
            (&[], &[]),
            &[face],
            &[HashSet::new()],
            Tolerance::new(),
            &mut arena,
        )
        .unwrap();
        let mut xs: Vec<f64> = arena
            .interference
            .ef
            .iter()
            .filter_map(|i| match i {
                Interference::EF {
                    new_vertex: Some(v),
                    ..
                } => topo.vertex(*v).ok().map(|v| v.point().x()),
                _ => None,
            })
            .collect();
        xs.sort_by(f64::total_cmp);
        xs
    }

    /// A line two million long across the wall of a unit rod, and one
    /// through the upper half of a unit ball at height 0.5: phase EF puts a
    /// vertex at each of the two crossings of each, within the tolerance of
    /// the surface.
    #[test]
    fn a_long_line_crosses_a_wall_and_a_ball_on_them() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::SphericalSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let tol = Tolerance::new();
        let crossings = |topo: &mut Topology, face: FaceId, from: Point3, to: Point3| {
            let (a, b) = (
                topo.add_vertex(Vertex::new(from, 1e-7)),
                topo.add_vertex(Vertex::new(to, 1e-7)),
            );
            let edge = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
            let mut arena = GfaArena::new();
            check_edge_face_pairs(
                topo,
                &[edge],
                (&[], &[]),
                &[face],
                &[HashSet::new()],
                tol,
                &mut arena,
            )
            .unwrap();
            arena
                .interference
                .ef
                .iter()
                .filter_map(|i| match i {
                    Interference::EF {
                        new_vertex: Some(v),
                        ..
                    } => topo.vertex(*v).ok().map(Vertex::point),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };

        let mut topo = Topology::new();
        let wall = wall_of_a_rod(&mut topo, 1.0);
        let found = crossings(
            &mut topo,
            wall,
            Point3::new(0.0, -1e6, -1.0),
            Point3::new(0.0, 1e6, -1.0),
        );
        assert_eq!(found.len(), 2, "{found:?}");
        for p in &found {
            let off = p.y().hypot(p.z() + 1.0) - 1.0;
            assert!(off.abs() < tol.linear, "{p:?} lies {off} off the wall");
        }

        let mut topo = Topology::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let v = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), 1e-7));
        let (z_axis, x_axis) = (Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.0));
        let circle = Circle3D::new_with_ref(origin, z_axis, 1.0, x_axis).unwrap();
        let equator = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle)));
        let outer = topo.add_wire(Wire::new(vec![OrientedEdge::new(equator, true)], true).unwrap());
        let ball = SphericalSurface::new(origin, 1.0).unwrap();
        let face = topo.add_face(Face::new(outer, vec![], FaceSurface::Sphere(ball)));
        let found = crossings(
            &mut topo,
            face,
            Point3::new(-1e6, 0.0, 0.5),
            Point3::new(1e6, 0.0, 0.5),
        );
        assert_eq!(found.len(), 2, "{found:?}");
        for p in &found {
            let off = (*p - origin).length() - 1.0;
            assert!(off.abs() < tol.linear, "{p:?} lies {off} off the ball");
        }
    }

    /// An edge whose samples lie within the tolerance of a wall from
    /// `x = -0.62` to `x = 0.48`, touching it at `x = -0.3` and crossing it
    /// at `x = 0.3`: each takes a vertex.
    #[test]
    fn a_run_that_touches_and_crosses_a_wall_keeps_both() {
        let xs = contacts_with_a_wall(1e-6, &[-0.3, -0.3, 0.3], 1.0);
        assert_eq!(xs.len(), 2, "contacts at {xs:?}");
        for (x, want) in xs.iter().zip([-0.3, 0.3]) {
            assert!((x - want).abs() < 1e-9, "contact at {x}, expected {want}");
        }
    }

    /// An edge whose samples lie within the tolerance of a wall from
    /// `x = -0.65` to `x = 0.65`, touching it at `x = -0.3` and `x = 0.3`
    /// and 8.1e-9 off it between: each touch takes a vertex.
    #[test]
    fn a_run_that_touches_a_wall_twice_keeps_both_touches() {
        let xs = contacts_with_a_wall(1e-6, &[-0.3, -0.3, 0.3, 0.3], 1.0);
        assert_eq!(xs.len(), 2, "contacts at {xs:?}");
        for (x, want) in xs.iter().zip([-0.3, 0.3]) {
            assert!((x - want).abs() < 1e-9, "contact at {x}, expected {want}");
        }
    }

    /// An edge that touches a wall at `x = -0.3` and crosses it at
    /// `x = -0.28`, its distance 2.37e-9 off the wall between them at
    /// `x = -0.2867`: the touch and the most of the distance both lie
    /// between the samples at `x = -0.3125` and `x = -0.28125`, where the
    /// distance's rate has one sign. Each contact takes a vertex.
    #[test]
    fn a_touch_and_a_most_between_two_samples_keep_the_touch() {
        let xs = contacts_with_a_wall(2e-3, &[-0.3, -0.3, -0.28], 1.0);
        assert_eq!(xs.len(), 2, "contacts at {xs:?}");
        for (x, want) in xs.iter().zip([-0.3, -0.28]) {
            assert!((x - want).abs() < 1e-9, "contact at {x}, expected {want}");
        }
    }

    /// A quadratic spline with a double knot at `x = 0`, where it turns
    /// from one parabola to another: it touches the wall of a rod of radius
    /// 1000 at `x = -0.01` and at `x = 0.5`, and is 1e-8 off it at the knot
    /// between, where its rate falls from up to down. Read on the whole
    /// spline, the rate at the knot comes from the span after it, and the
    /// bound then shows no root in the interval before, which holds the
    /// first touch. Each touch takes a vertex.
    #[test]
    fn a_spline_touching_a_wall_before_and_after_a_kink_keeps_both_touches() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let at = |x: f64, z: f64| Point3::new(x, 0.0, z);
        // `1e-4 (x + 0.01)^2` on `[-1, 0]` and `4e-8 (x - 0.5)^2` on `[0, 1]`.
        let spline = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
            vec![
                at(-1.0, 9.801e-5),
                at(-0.5, -9.9e-7),
                at(0.0, 1e-8),
                at(0.5, -1e-8),
                at(1.0, 1e-8),
            ],
            vec![1.0; 5],
        )
        .unwrap();
        let xs = contacts_of_a_spline_with_a_wall(&spline, 1000.0);
        assert_eq!(xs.len(), 2, "contacts at {xs:?}");
        for (x, want) in xs.iter().zip([-0.01, 0.5]) {
            assert!((x - want).abs() < 1e-6, "contact at {x}, expected {want}");
        }
    }

    /// A cubic spline with `inner` knots inside its domain, laid along the
    /// top of a rod of radius 1: the search reads it span by span, and a
    /// spline with more knots in the run than the budget by its samples
    /// alone, neither splitting it nor reading past the budget.
    #[test]
    fn a_spline_with_many_knots_stays_within_the_budget() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        let rod = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, -1.0), Vec3::new(1.0, 0.0, 0.0), 1.0)
                .unwrap(),
        );
        #[allow(clippy::cast_precision_loss)]
        let ts: Vec<f64> = (0..=N_SAMPLES)
            .map(|i| i as f64 / N_SAMPLES as f64)
            .collect();
        for (inner, most) in [(10_000_usize, RUN_INTERVALS), (40_000, N_SAMPLES)] {
            #[allow(clippy::cast_precision_loss)]
            let knots: Vec<f64> = std::iter::repeat_n(0.0, 4)
                .chain((1..=inner).map(|i| i as f64 / (inner + 1) as f64))
                .chain(std::iter::repeat_n(1.0, 4))
                .collect();
            let count = inner + 4;
            #[allow(clippy::cast_precision_loss)]
            let points: Vec<Point3> = (0..count)
                .map(|i| Point3::new(2.0f64.madd(i as f64 / (count - 1) as f64, -1.0), 0.0, 0.0))
                .collect();
            let (a, b) = (points[0], points[count - 1]);
            let spline =
                EdgeCurve::NurbsCurve(NurbsCurve::new(3, knots, points, vec![1.0; count]).unwrap());
            let started = std::time::Instant::now();
            let (_, read) = run_contacts_counted(&spline, a, b, &ts, &rod, Tolerance::new());
            let took = started.elapsed().as_secs_f64();
            assert!(read <= most, "{inner} knots: read {read}");
            assert!(took < 30.0, "{inner} knots: took {took} s");
        }
    }

    /// A line 1 long along the top of a rod of radius 0.005 lies on the
    /// rod's wall: its distance's rate is zero along it, and the bound on
    /// the rate's second derivative, `3 c1³ / r²`, is 1.2e5. The search
    /// would read 131008 intervals before the distance could change across
    /// each by less than the merge allows; it stops reading past its
    /// budget.
    #[test]
    fn a_line_along_a_thin_rod_stops_at_the_budget() {
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        let rod = FaceSurface::Cylinder(
            CylindricalSurface::new(
                Point3::new(0.0, 0.0, -0.005),
                Vec3::new(1.0, 0.0, 0.0),
                0.005,
            )
            .unwrap(),
        );
        let (a, b) = (Point3::new(-0.5, 0.0, 0.0), Point3::new(0.5, 0.0, 0.0));
        #[allow(clippy::cast_precision_loss)]
        let ts: Vec<f64> = (0..=N_SAMPLES)
            .map(|i| i as f64 / N_SAMPLES as f64)
            .collect();
        let (_, read) = run_contacts_counted(&EdgeCurve::Line, a, b, &ts, &rod, Tolerance::new());
        assert!(read > RUN_INTERVALS, "read {read}: the bound settled");
        assert!(
            read <= RUN_INTERVALS + 2 * (ts.len() + MOST_HALVINGS as usize),
            "read {read}"
        );
    }

    /// An edge that passes through two small balls between two samples, the
    /// first look half way landing between them: each is entered and left.
    #[test]
    fn two_dips_between_two_samples_stay_apart() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let (from, to) = (Point3::new(0.0, 0.0, 0.0), Point3::new(100.0, 0.0, 0.0));
        let line = NurbsCurve::new(1, vec![0.0, 0.0, 1.0, 1.0], vec![from, to], vec![1.0; 2]);
        let line = line.unwrap();
        let side = |t: f64| {
            let x = line.evaluate(t).x();
            Some((x - 49.0).abs().min((x - 51.2).abs()) - 0.3)
        };
        let mut samples = vec![(0.0, side(0.0)), (1.0, side(1.0))];
        add_dips(&mut samples, &line, &side, Tolerance::new());
        let flips = samples
            .windows(2)
            .filter(|w| w[0].1.unwrap() * w[1].1.unwrap() < 0.0)
            .count();
        assert_eq!(flips, 4, "{samples:?}");
    }

    /// An edge that dips 6.4e-10 into the wall of a rod of radius 1000
    /// between `x = -0.308` and `x = -0.292`, both within one sample
    /// interval where the distance has one sign at the samples. The least
    /// of the distance at `x = -0.3`, between the two crossings, is no
    /// touch; each crossing takes a vertex.
    #[test]
    fn a_dip_between_two_samples_crosses_twice_and_touches_nowhere() {
        let xs = contacts_with_a_wall(1e-5, &[-0.308, -0.292], 1000.0);
        assert_eq!(xs.len(), 2, "contacts at {xs:?}");
        for (x, want) in xs.iter().zip([-0.308, -0.292]) {
            assert!((x - want).abs() < 1e-9, "contact at {x}, expected {want}");
        }
    }

    /// The ellipse where a flat leaning 5e-12 off a bore of radius 10
    /// meets it, its centre 1e12 along the axis: an arc of it that starts
    /// where it crosses `z = 0`. That crossing settled onto the plane lies
    /// behind the arc's start, by more than the tolerance where the
    /// centre's rounding puts the start: it is the arc's only if it lies
    /// within the tolerance of the start.
    #[test]
    fn a_crossing_settled_past_an_arcs_start_is_not_the_arcs() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::vec::Vec3;
        let tilt = 5e-12;
        let flat = Vec3::new(0.0, 1.0, tilt).normalize().unwrap();
        let along = Vec3::new(0.0, -tilt, 1.0).normalize().unwrap();
        let ellipse = Ellipse3D::new_with_ref(
            Point3::new(0.0, 0.0, 5.0 / tilt),
            flat,
            10.0 / flat.z(),
            10.0,
            along,
        )
        .unwrap();
        let t0 = 2.094_395_102_393_195_7;
        let t1 = t0 + 5e-11;
        let (start, end) = (ellipse.evaluate(t0), ellipse.evaluate(t1));
        let tol = Tolerance::new();
        let crossings = find_edge_plane_crossings(
            &EdgeCurve::Ellipse(ellipse),
            start,
            end,
            t0,
            t1,
            Vec3::new(0.0, 0.0, 1.0),
            0.0,
            tol,
        );
        assert!(crossings.is_empty(), "crossings {crossings:?}");
    }

    /// The ellipse of [`a_crossing_settled_past_an_arcs_start_is_not_the_arcs`]
    /// whole, its seam vertex where it crosses `z = 0`: that crossing
    /// settles just below the seam's parameter, a full turn from the end,
    /// and both crossings stay on the plane.
    #[test]
    fn a_closed_long_ellipse_keeps_both_crossings() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::vec::Vec3;
        let tilt = 5e-12;
        let flat = Vec3::new(0.0, 1.0, tilt).normalize().unwrap();
        let along = Vec3::new(0.0, -tilt, 1.0).normalize().unwrap();
        let ellipse = Ellipse3D::new_with_ref(
            Point3::new(0.0, 0.0, 5.0 / tilt),
            flat,
            10.0 / flat.z(),
            10.0,
            along,
        )
        .unwrap();
        let t0 = 2.094_395_102_393_195_7;
        let seam = ellipse.evaluate(t0);
        let crossings = find_edge_plane_crossings(
            &EdgeCurve::Ellipse(ellipse),
            seam,
            seam,
            t0,
            t0 + std::f64::consts::TAU,
            Vec3::new(0.0, 0.0, 1.0),
            0.0,
            Tolerance::new(),
        );
        assert_eq!(crossings.len(), 2, "crossings {crossings:?}");
        for (t, p) in crossings {
            assert!(
                (t0..=t0 + std::f64::consts::TAU).contains(&t) && p.z().abs() < 1e-12,
                "crossing at {t} ({p:?})"
            );
        }
    }

    /// An arc of an ellipse centred 1e12 up `z`, its major axis 2e12 along
    /// `z`, that starts at an angle of 2.0943951023931966: `z = -0.001953`
    /// meets it 1.25e-7 behind its start, a step in angle under the
    /// spacing of floats near the start's. The step, not the rounded
    /// angle, says the crossing is off the arc.
    #[test]
    fn a_crossing_a_sub_spacing_step_behind_an_arcs_start_is_not_the_arcs() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::vec::Vec3;
        let ellipse = Ellipse3D::new_with_ref(
            Point3::new(0.0, 0.0, 1e12),
            Vec3::new(0.0, 1.0, 0.0),
            2e12,
            10.0,
            Vec3::new(0.0, 0.0, 1.0),
        )
        .unwrap();
        let t0 = 2.094_395_102_393_196_6;
        let t1 = t0 + 5e-11;
        let (start, end) = (ellipse.evaluate(t0), ellipse.evaluate(t1));
        let crossings = find_edge_plane_crossings(
            &EdgeCurve::Ellipse(ellipse),
            start,
            end,
            t0,
            t1,
            Vec3::new(0.0, 0.0, 1.0),
            -0.001_953,
            Tolerance::new(),
        );
        assert!(crossings.is_empty(), "crossings {crossings:?}");
    }

    /// A ball's equator turned 1.57 about `x`, against a rod of the ball's
    /// radius along `y`: the circle runs up to 3.2e-7 inside the rod's wall
    /// and touches it at `(1, 0, 0)` only, whether that point falls between
    /// two samples or on one.
    #[test]
    fn a_circle_nearly_tangent_inside_a_wall_touches_it_once() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        let spin = 1.57_f64;
        let circle = Circle3D::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, -spin.sin(), spin.cos()),
            1.0,
        )
        .unwrap();
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), 1.0)
                .unwrap(),
        );
        let touch = circle.project(Point3::new(1.0, 0.0, 0.0));
        let curve = EdgeCurve::Circle(circle.clone());
        for (t0, t1) in [(touch - 1.0, touch + 1.5), (touch - 1.5, touch + 1.5)] {
            let crossings = find_edge_surface_crossings(
                &curve,
                circle.evaluate(t0),
                circle.evaluate(t1),
                t0,
                t1,
                &surface,
                None,
                Tolerance::new(),
            );
            assert_eq!(crossings.len(), 1, "crossings {crossings:?}");
            let p = crossings[0].1;
            assert!(
                (p - Point3::new(1.0, 0.0, 0.0)).length() < 1e-9,
                "touch at {p:?}"
            );
        }
    }

    #[test]
    fn sampling_detects_tangent_touch() {
        // Signed distance: parabola touching zero at t=0.5 (exact tangent)
        let curve = EdgeCurve::Line;
        let start = Point3::new(0.0, 0.0, 0.0);
        let end = Point3::new(1.0, 0.0, 0.0);
        let signed_dist = |pt: Point3| -> f64 {
            let t = pt.x();
            (t - 0.5) * (t - 0.5) // minimum = 0 at t=0.5
        };

        let crossings =
            find_crossings_by_sampling(&curve, start, end, 0.0, 1.0, &signed_dist, 1e-7);

        assert!(
            !crossings.is_empty(),
            "tangent touch (minimum=0) should be detected"
        );
        let (t, _) = crossings[0];
        assert!(
            (t - 0.5).abs() < 0.02,
            "tangent point should be near t=0.5, got {t}"
        );
    }

    /// Every point a curve takes over an edge's parameters lies in one of
    /// its piece boxes: a line, a circle's arc, an ellipse's arc past a half
    /// turn, and a rational B-spline's sub-span, sampled densely.
    #[test]
    fn curve_piece_boxes_hold_the_curve() {
        use brepkit_math::curves::{Circle3D, Ellipse3D};
        use brepkit_math::nurbs::curve::NurbsCurve;
        let n = Vec3::new(0.3, -0.4, 0.866);
        let nurbs = NurbsCurve::new(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 3.0, -1.0),
                Point3::new(4.0, -2.0, 2.0),
                Point3::new(5.0, 1.0, 0.5),
                Point3::new(7.0, 0.0, 3.0),
            ],
            vec![1.0, 0.5, 2.0, 0.8, 1.0],
        )
        .unwrap();
        let (a, b) = (Point3::new(1.0, 2.0, 3.0), Point3::new(-4.0, 0.5, 7.0));
        let cases = [
            (EdgeCurve::Line, a, b, 0.0, 1.0),
            (
                EdgeCurve::Circle(Circle3D::new(a, n, 2.5).unwrap()),
                a,
                a,
                0.4,
                2.9,
            ),
            (
                EdgeCurve::Ellipse(Ellipse3D::new(a, n, 6.0, 1.5).unwrap()),
                a,
                a,
                5.0,
                -0.3,
            ),
            (EdgeCurve::NurbsCurve(nurbs), a, b, 0.25, 0.9),
            // Axes that are neither unit nor square, as a copy through a
            // scaling or shearing transform keeps them.
            (
                EdgeCurve::Circle(
                    Circle3D::with_axes(
                        a,
                        n,
                        2.5,
                        Vec3::new(3.0, 0.0, 0.0),
                        Vec3::new(1.5, 0.5, 0.0),
                    )
                    .unwrap(),
                ),
                a,
                a,
                0.4,
                2.9,
            ),
            (
                EdgeCurve::Ellipse(
                    Ellipse3D::with_axes(
                        a,
                        n,
                        6.0,
                        1.5,
                        Vec3::new(0.0, 4.0, 0.0),
                        Vec3::new(2.0, -3.0, 1.0),
                    )
                    .unwrap(),
                ),
                a,
                a,
                5.0,
                -0.3,
            ),
            // A unit circle, its radius and axes each far from unit: the
            // product of the radius by itself overflows.
            (
                EdgeCurve::Circle(
                    Circle3D::with_axes(
                        a,
                        Vec3::new(0.0, 1.0, 0.0),
                        1e160,
                        Vec3::new(1e-160, 0.0, 0.0),
                        Vec3::new(0.0, 0.0, 1e-160),
                    )
                    .unwrap(),
                ),
                a,
                a,
                0.4,
                2.9,
            ),
        ];
        // Weights below the least normal float give no boxes.
        let tiny = f64::from_bits(1);
        let line = NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![Point3::new(1.0, 0.0, 1.0), Point3::new(1.0, 1.0, 1.0)],
            vec![tiny, tiny],
        )
        .unwrap();
        let (s, e) = (Point3::new(1.0, 0.0, 1.0), Point3::new(1.0, 1.0, 1.0));
        assert!(curve_piece_boxes(&EdgeCurve::NurbsCurve(line), s, e, 0.0, 1.0).is_none());
        for (curve, start, end, t0, t1) in &cases {
            let boxes = curve_piece_boxes(curve, *start, *end, *t0, *t1).unwrap();
            for k in 0..=2000 {
                let t = t0 + (t1 - t0) * f64::from(k) / 2000.0;
                let p = curve.evaluate_with_endpoints(t, *start, *end);
                assert!(
                    boxes.iter().any(|bx| bx.contains_point(p)),
                    "{curve:?} at {t}: {p:?} in no box"
                );
            }
        }
    }

    /// The radii in `z = 60` at which lines through the ring `245 <= r <=
    /// 249.25` there cross it, each line through the plane at one of
    /// `radii` and at the angle `deg`, its outer circle cut at `cuts`.
    fn ring_crossings(radii: &[f64], deg: f64, cuts: &[f64]) -> Vec<f64> {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::new();
        let z_axis = Vec3::new(0.0, 0.0, 1.0);
        let center = Point3::new(0.0, 0.0, 60.0);
        let at = |r: f64, a: f64| Point3::new(r * a.cos(), r * a.sin(), 60.0);
        let mut outer_edges = Vec::new();
        let outer_circle = Circle3D::new(center, z_axis, 249.25).unwrap();
        let ends: Vec<_> = cuts
            .iter()
            .map(|&a| topo.add_vertex(Vertex::new(at(249.25, a), 1e-7)))
            .collect();
        for (k, &v) in ends.iter().enumerate() {
            let next = ends[(k + 1) % ends.len()];
            let arc = Edge::new(v, next, EdgeCurve::Circle(outer_circle.clone()));
            outer_edges.push(OrientedEdge::new(topo.add_edge(arc), true));
        }
        let outer = topo.add_wire(Wire::new(outer_edges, true).unwrap());
        let inner_circle = Circle3D::new(center, z_axis, 245.0).unwrap();
        let v_in = topo.add_vertex(Vertex::new(at(245.0, 0.0), 1e-7));
        let rim = topo.add_edge(Edge::new(v_in, v_in, EdgeCurve::Circle(inner_circle)));
        let hole = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, false)], true).unwrap());
        let ring = topo.add_face(Face::new(
            outer,
            vec![hole],
            FaceSurface::Plane {
                normal: z_axis,
                d: 60.0,
            },
        ));
        let a = deg.to_radians();
        let lines: Vec<_> = radii
            .iter()
            .map(|&r| {
                let p = at(r, a);
                let lean = Vec3::new(0.3, -0.2, 5.0);
                let s = topo.add_vertex(Vertex::new(p - lean, 1e-7));
                let e = topo.add_vertex(Vertex::new(p + lean, 1e-7));
                topo.add_edge(Edge::new(s, e, EdgeCurve::Line))
            })
            .collect();
        let mut arena = GfaArena::new();
        check_edge_face_pairs(
            &mut topo,
            &lines,
            (&[], &[]),
            &[ring],
            &[HashSet::new()],
            Tolerance::new(),
            &mut arena,
        )
        .unwrap();
        arena
            .interference
            .ef
            .iter()
            .filter_map(|i| match i {
                Interference::EF {
                    new_vertex: Some(v),
                    ..
                } => topo
                    .vertex(*v)
                    .ok()
                    .map(|v| v.point().x().hypot(v.point().y())),
                _ => None,
            })
            .collect()
    }

    /// A line through the plane of a ring of radius 249.25 crosses the ring
    /// only where the ring's own circle holds the crossing: not 0.066 or
    /// 0.098 past it, whether the circle is one edge or three, at a sample
    /// of the circle or between two, and up to it from inside.
    #[test]
    fn a_ring_holds_crossings_only_inside_its_circle() {
        for cuts in [vec![0.0], vec![0.0, 2.0, 4.1]] {
            for deg in [0.0, 5.625 / 2.0, 47.3, 200.0] {
                let past = ring_crossings(&[249.316, 249.348, 249.25 + 1e-4], deg, &cuts);
                assert!(past.is_empty(), "cuts {cuts:?}, {deg} deg: {past:?}");
                let held = ring_crossings(&[249.25 - 1e-4, 249.2, 247.0], deg, &cuts);
                assert_eq!(held.len(), 3, "cuts {cuts:?}, {deg} deg: {held:?}");
            }
        }
        let rim = ring_crossings(&[249.25], 47.3, &[0.0]);
        assert_eq!(rim.len(), 1, "{rim:?}");
    }

    /// A ball's equator passing 5e-4 inside a rod's wall crosses the wall
    /// twice on each side of the ball, 0.028 apart, between two of the 64
    /// samples. All four crossings are found, each on the circle and on the
    /// wall, in several turns of the scene.
    #[test]
    fn a_circle_crossing_a_wall_twice_between_two_samples_crosses_it_twice() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::mat::Mat4;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        let tol = Tolerance::new();
        // The pair of crossings lies about 0.035 and 0.063 round the circle,
        // between its samples at 0 and pi / 32.
        let (rho, y0) = (0.2, 0.049);
        let z0 = 5e-4_f64.sin() - rho;
        for turn in [
            Mat4::identity(),
            Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::rotation_y(1.1),
            Mat4::rotation_y(2.0) * Mat4::rotation_x(-0.9),
        ] {
            let at = |p: Point3| turn.mul_point(p);
            let along = |v: Vec3| {
                turn.mul_point(Point3::new(v.x(), v.y(), v.z())) - at(Point3::new(0.0, 0.0, 0.0))
            };
            let circle = Circle3D::new_with_ref(
                at(Point3::new(0.0, 0.0, 0.0)),
                along(Vec3::new(0.0, 0.0, 1.0)),
                1.0,
                along(Vec3::new(1.0, 0.0, 0.0)),
            )
            .unwrap();
            let wall = FaceSurface::Cylinder(
                CylindricalSurface::new(
                    at(Point3::new(0.0, y0, z0)),
                    along(Vec3::new(1.0, 0.0, 0.0)),
                    rho,
                )
                .unwrap(),
            );
            let start = circle.evaluate(0.0);
            let curve = EdgeCurve::Circle(circle);
            let found: Vec<_> =
                find_side_flips(&curve, start, start, 0.0, std::f64::consts::TAU, &wall, tol)
                    .unwrap()
                    .into_iter()
                    .map(SideRoot::at)
                    .collect();
            assert_eq!(found.len(), 4, "{found:?}");
            for (k, (t, p)) in found.into_iter().enumerate() {
                assert!(distance_to_surface(p, &wall) < tol.linear, "{p:?}");
                assert!((curve.evaluate_with_endpoints(t, start, start) - p).length() < 1e-12);
                let side = if k < 2 { 0.0 } else { std::f64::consts::PI };
                assert!((t - side).abs() < std::f64::consts::PI / 32.0, "{k}: {t}");
            }
        }
    }

    /// A line from (-3, 0, 0) to (509, 0, 0) crosses the unit ball at
    /// t = 1/256 and 1/128, both between two of the 64 samples and each on
    /// the sphere exactly: each is a crossing. A line along y through
    /// (1, 0, 0) touches the ball there, at t = 3/512: a touch, and no
    /// crossing.
    #[test]
    fn a_sample_on_the_surface_is_a_crossing_or_a_touch() {
        use brepkit_math::surfaces::SphericalSurface;
        let tol = Tolerance::new();
        let ball =
            FaceSurface::Sphere(SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 1.0).unwrap());
        let found = find_side_flips(
            &EdgeCurve::Line,
            Point3::new(-3.0, 0.0, 0.0),
            Point3::new(509.0, 0.0, 0.0),
            0.0,
            1.0,
            &ball,
            tol,
        )
        .unwrap();
        assert_eq!(found.len(), 2, "{found:?}");
        for (root, want) in found.iter().zip([1.0 / 256.0, 1.0 / 128.0]) {
            assert!(matches!(root, SideRoot::Crossing(..)), "{root:?}");
            let (t, p) = root.at();
            assert!((t - want).abs() < 1e-12, "{t} against {want}");
            assert!(distance_to_surface(p, &ball) < tol.linear, "{p:?}");
        }
        let touched = find_side_flips(
            &EdgeCurve::Line,
            Point3::new(1.0, -3.0, 0.0),
            Point3::new(1.0, 509.0, 0.0),
            0.0,
            1.0,
            &ball,
            tol,
        )
        .unwrap();
        assert_eq!(touched.len(), 1, "{touched:?}");
        assert!(matches!(touched[0], SideRoot::Touch(..)), "{touched:?}");
        let (t, p) = touched[0].at();
        assert!((t - 3.0 / 512.0).abs() < 1e-15, "{t}");
        assert!((p - Point3::new(1.0, 0.0, 0.0)).length() < 1e-15, "{p:?}");
    }

    /// A line two million long through the middle of a unit ball, and
    /// through a unit cylinder across it, crosses each twice; a segment
    /// tangent to a ball of radius 175 at (175, 0, 0) touches it there. Read
    /// about the line's point nearest the centre, no large terms cancel near
    /// these roots.
    #[test]
    fn a_long_line_and_a_tangent_segment_keep_their_contacts() {
        use brepkit_math::surfaces::{CylindricalSurface, SphericalSurface};
        use brepkit_math::vec::Vec3;
        let tol = Tolerance::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        for surface in [
            FaceSurface::Sphere(SphericalSurface::new(origin, 1.0).unwrap()),
            FaceSurface::Cylinder(
                CylindricalSurface::new(origin, Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap(),
            ),
        ] {
            let found = find_side_flips(
                &EdgeCurve::Line,
                Point3::new(-1e6, 0.0, 0.0),
                Point3::new(1e6, 0.0, 0.0),
                0.0,
                1.0,
                &surface,
                tol,
            )
            .unwrap();
            assert_eq!(found.len(), 2, "{} {found:?}", surface.type_tag());
            for (root, x) in found.iter().zip([-1.0, 1.0]) {
                assert!(matches!(root, SideRoot::Crossing(..)), "{root:?}");
                let (t, p) = root.at();
                assert!((t - 0.5e-6f64.madd(x, 0.5)).abs() < 5e-14, "{t}");
                assert!(
                    (p - Point3::new(x, 0.0, 0.0)).length() < tol.linear,
                    "{p:?}"
                );
            }
        }
        let ball = FaceSurface::Sphere(SphericalSurface::new(origin, 175.0).unwrap());
        let touched = find_side_flips(
            &EdgeCurve::Line,
            Point3::new(175.0, -0.7 * 175.0, 0.0),
            Point3::new(175.0, 0.3 * 175.0, 0.0),
            0.0,
            1.0,
            &ball,
            tol,
        )
        .unwrap();
        assert_eq!(touched.len(), 1, "{touched:?}");
        assert!(matches!(touched[0], SideRoot::Touch(..)), "{touched:?}");
        let (t, p) = touched[0].at();
        assert!((t - 0.7).abs() < 1e-12, "{t}");
        assert!((p - Point3::new(175.0, 0.0, 0.0)).length() < 1e-9, "{p:?}");
    }

    /// Curves read at samples: a sample landing on the surface exactly is a
    /// crossing where the curve lies on two sides of it and a touch where it
    /// lies on one. A degree-one spline along x from (-3, 0, 0) crosses the
    /// unit ball at x = -1 between samples and at sample 4 (x = 1) exactly; one
    /// along y through (1, 0, 0) touches it at sample 3. A polyline spline
    /// through a point of a cone at its middle knot crosses the cone there
    /// along the cone's normal, and a vee through that point touches it.
    #[test]
    fn a_spline_sample_on_the_surface_is_a_crossing_or_a_touch() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::surfaces::{ConicalSurface, SphericalSurface};
        use brepkit_math::vec::Vec3;
        let tol = Tolerance::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let spline = |points: Vec<Point3>| {
            let knots = if points.len() == 2 {
                vec![0.0, 0.0, 1.0, 1.0]
            } else {
                vec![0.0, 0.0, 0.5, 1.0, 1.0]
            };
            let weights = vec![1.0; points.len()];
            EdgeCurve::NurbsCurve(NurbsCurve::new(1, knots, points, weights).unwrap())
        };
        let flips = |curve: &EdgeCurve, surface: &FaceSurface| {
            let (start, end) = (
                curve.evaluate_with_endpoints(0.0, origin, origin),
                curve.evaluate_with_endpoints(1.0, origin, origin),
            );
            find_side_flips(curve, start, end, 0.0, 1.0, surface, tol).unwrap()
        };
        let ball = FaceSurface::Sphere(SphericalSurface::new(origin, 1.0).unwrap());
        let along_x = spline(vec![
            Point3::new(-3.0, 0.0, 0.0),
            Point3::new(61.0, 0.0, 0.0),
        ]);
        let found = flips(&along_x, &ball);
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(matches!(found[0], SideRoot::Crossing(..)), "{found:?}");
        assert!((found[0].at().0 - 2.0 / 64.0).abs() < 1e-12, "{found:?}");
        assert!(matches!(found[1], SideRoot::Crossing(..)), "{found:?}");
        assert_eq!(found[1].at(), (4.0 / 64.0, Point3::new(1.0, 0.0, 0.0)));
        let along_y = spline(vec![
            Point3::new(1.0, -3.0, 0.0),
            Point3::new(1.0, 61.0, 0.0),
        ]);
        let touched = flips(&along_y, &ball);
        assert_eq!(touched.len(), 1, "{touched:?}");
        assert!(matches!(touched[0], SideRoot::Touch(..)), "{touched:?}");
        assert_eq!(touched[0].at(), (3.0 / 64.0, Point3::new(1.0, 0.0, 0.0)));

        let cone = ConicalSurface::new(origin, Vec3::new(0.0, 0.0, 1.0), 0.5).unwrap();
        let on = cone.evaluate(0.0, 2.0);
        let (u, v) = cone.project_point(on);
        assert_eq!(
            cone.evaluate(u, v),
            on,
            "the cone's own point reads as on it"
        );
        let (normal, along) = (cone.normal(0.0, 2.0), cone.evaluate(0.0, 3.0) - on);
        let cone = FaceSurface::Cone(cone);
        let through = spline(vec![on - normal * 0.5, on, on + normal * 0.5]);
        let found = flips(&through, &cone);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(matches!(found[0], SideRoot::Crossing(..)), "{found:?}");
        assert_eq!(found[0].at(), (0.5, on));
        let vee = spline(vec![
            on + normal * 0.5 - along * 0.5,
            on,
            on + normal * 0.5 + along * 0.5,
        ]);
        let touched = flips(&vee, &cone);
        assert_eq!(touched.len(), 1, "{touched:?}");
        assert!(matches!(touched[0], SideRoot::Touch(..)), "{touched:?}");
        assert_eq!(touched[0].at(), (0.5, on));
    }

    /// An ellipse in the plane z = 0 whose end of the major axis reaches
    /// 7.6e-7 past the unit circle crosses it four times within 0.05 of that
    /// end, three of them inside the first of 64 samples when its parameter
    /// starts at -0.03 and the fourth beside its last. Against the unit ball
    /// and against a unit cylinder along z all four are found, each a
    /// crossing on the surface.
    #[test]
    fn an_ellipse_crossing_four_times_by_its_seam_keeps_all_four() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::surfaces::{CylindricalSurface, SphericalSurface};
        use brepkit_math::vec::Vec3;
        let tol = Tolerance::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let ellipse = Ellipse3D::new_with_ref(
            Point3::new(-1.790_353_327_806, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2.790_354_083_840,
            1.669_154_250_872,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap();
        let (t0, t1) = (-0.03, std::f64::consts::TAU - 0.03);
        let start = ellipse.evaluate(t0);
        let curve = EdgeCurve::Ellipse(ellipse);
        for surface in [
            FaceSurface::Sphere(SphericalSurface::new(origin, 1.0).unwrap()),
            FaceSurface::Cylinder(
                CylindricalSurface::new(origin, Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap(),
            ),
        ] {
            let found = find_side_flips(&curve, start, start, t0, t1, &surface, tol).unwrap();
            assert_eq!(found.len(), 4, "{} {found:?}", surface.type_tag());
            let mut ts = Vec::new();
            for root in &found {
                assert!(matches!(root, SideRoot::Crossing(..)), "{root:?}");
                let (t, p) = root.at();
                assert!(distance_to_surface(p, &surface) < 1e-9, "{p:?}");
                ts.push(t - std::f64::consts::TAU * (t / std::f64::consts::TAU).round());
            }
            ts.sort_by(f64::total_cmp);
            assert!(
                ts[0] < 0.0 && ts[1] < 0.0 && ts[2] > 0.0 && ts[3] > 0.0,
                "{ts:?}"
            );
            assert!(ts.iter().all(|t| t.abs() < 0.06), "{ts:?}");
        }
    }

    /// The points where phase EF puts a vertex on `curve`, a closed edge
    /// from `start` back to it when `end` is `None`, against `face`.
    fn ef_vertices(
        topo: &mut Topology,
        face: FaceId,
        curve: EdgeCurve,
        start: Point3,
        end: Option<Point3>,
    ) -> Vec<Point3> {
        use brepkit_topology::edge::Edge;
        let a = topo.add_vertex(Vertex::new(start, 1e-7));
        let b = end.map_or(a, |end| topo.add_vertex(Vertex::new(end, 1e-7)));
        let edge = topo.add_edge(Edge::new(a, b, curve));
        let mut arena = GfaArena::new();
        check_edge_face_pairs(
            topo,
            &[edge],
            (&[], &[]),
            &[face],
            &[HashSet::new()],
            Tolerance::new(),
            &mut arena,
        )
        .unwrap();
        arena
            .interference
            .ef
            .iter()
            .filter_map(|i| match i {
                Interference::EF {
                    new_vertex: Some(v),
                    ..
                } => topo.vertex(*v).ok().map(Vertex::point),
                _ => None,
            })
            .collect()
    }

    /// `v` turned by the rotation `turn`.
    fn turned(
        turn: brepkit_math::mat::Mat4,
        v: brepkit_math::vec::Vec3,
    ) -> brepkit_math::vec::Vec3 {
        let p = turn.mul_point(Point3::new(v.x(), v.y(), v.z()));
        brepkit_math::vec::Vec3::new(p.x(), p.y(), p.z())
    }

    /// The face of a ball of radius 2 at `centre`, turned by `turn`, less
    /// the cap past the plane `0.95 r` out along the turned `z`: bounded by
    /// the cap's circle alone, run so the face is the rest of the ball.
    fn ball_less_a_cap(
        topo: &mut Topology,
        centre: Point3,
        turn: brepkit_math::mat::Mat4,
    ) -> FaceId {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::SphericalSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let (r, h) = (2.0_f64, 0.95 * 2.0);
        let up = turned(turn, Vec3::new(0.0, 0.0, 1.0));
        let across = turned(turn, Vec3::new(1.0, 0.0, 0.0));
        let small = r.madd(r, -h * h).sqrt();
        let rim = Circle3D::new_with_ref(centre + up * h, up, small, across).unwrap();
        let v = topo.add_vertex(Vertex::new(rim.evaluate(0.0), 1e-7));
        let e = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(rim)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, false)], true).unwrap());
        let ball = SphericalSurface::new(centre, r).unwrap();
        topo.add_face(Face::new(wire, vec![], FaceSurface::Sphere(ball)))
    }

    /// A line, a circle and an ellipse crossing a ball less a small cap far
    /// from the cap, in three poses: phase EF puts a vertex at each crossing,
    /// on the ball, though the face's only wire is the cap's small circle.
    #[test]
    fn edges_crossing_a_ball_less_a_small_cap_far_from_it_find_it() {
        use brepkit_math::curves::{Circle3D, Ellipse3D};
        use brepkit_math::mat::Mat4;
        use brepkit_math::vec::Vec3;
        let poses = [
            (Point3::new(0.0, 0.0, 0.0), Mat4::identity()),
            (
                Point3::new(0.4, -1.3, 2.2),
                Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1) * Mat4::rotation_y(0.3),
            ),
            (
                Point3::new(-3.0, 0.5, 0.0),
                Mat4::rotation_x(std::f64::consts::PI),
            ),
        ];
        for (centre, turn) in poses {
            let at = |x: f64, y: f64, z: f64| centre + turned(turn, Vec3::new(x, y, z));
            let dir = |x: f64, y: f64, z: f64| turned(turn, Vec3::new(x, y, z));
            let mut topo = Topology::new();
            let face = ball_less_a_cap(&mut topo, centre, turn);
            // A line along x at height -1, through the ball at x = ±√3.
            let line = ef_vertices(
                &mut topo,
                face,
                EdgeCurve::Line,
                at(-3.0, 0.0, -1.0),
                Some(at(3.0, 0.0, -1.0)),
            );
            // A circle about x at height -1 of radius 1.6: 2.56 + 1 - 3.2 sin t = 4.
            let circle = Circle3D::new_with_ref(
                at(0.0, 0.0, -1.0),
                dir(1.0, 0.0, 0.0),
                1.6,
                dir(0.0, 1.0, 0.0),
            )
            .unwrap();
            let start = circle.evaluate(0.0);
            let circle = ef_vertices(&mut topo, face, EdgeCurve::Circle(circle), start, None);
            // An ellipse at height -1 of semi-axes 2.4 along x and 0.8 along
            // y: 5.76 cos² t + 0.64 sin² t = 3 four times.
            let ellipse = Ellipse3D::new_with_ref(
                at(0.0, 0.0, -1.0),
                dir(0.0, 0.0, 1.0),
                2.4,
                0.8,
                dir(1.0, 0.0, 0.0),
            )
            .unwrap();
            let start = ellipse.evaluate(0.3);
            let ellipse = ef_vertices(&mut topo, face, EdgeCurve::Ellipse(ellipse), start, None);
            for (what, found, count) in [
                ("line", line, 2),
                ("circle", circle, 2),
                ("ellipse", ellipse, 4),
            ] {
                assert_eq!(found.len(), count, "{what} {centre:?}: {found:?}");
                for p in &found {
                    let off = (*p - centre).length() - 2.0;
                    assert!(off.abs() < 1e-7, "{what}: {p:?} lies {off} off the ball");
                    let height = (*p - centre).dot(dir(0.0, 0.0, 1.0));
                    assert!(height < 0.0, "{what}: {p:?} at height {height}");
                }
            }
        }
    }

    /// A patch of a cylinder of radius 2 inside a small loop, from 60 to 120
    /// degrees round it and 2 to 4 up it: the box phase EF holds it in holds
    /// every point of the patch, its bulge at 90 degrees too.
    #[test]
    fn a_cylinder_patch_inside_a_small_loop_is_boxed_whole() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let z_axis = Vec3::new(0.0, 0.0, 1.0);
        let at = |deg: f64, z: f64| {
            let a = deg.to_radians();
            Point3::new(2.0 * a.cos(), 2.0 * a.sin(), z)
        };
        let circle = |z: f64| {
            EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, z), z_axis, 2.0).unwrap())
        };
        let mut topo = Topology::new();
        let corner = [at(60.0, 2.0), at(120.0, 2.0), at(120.0, 4.0), at(60.0, 4.0)];
        let v = corner.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
        let low = topo.add_edge(Edge::new(v[0], v[1], circle(2.0)));
        let right = topo.add_edge(Edge::new(v[1], v[2], EdgeCurve::Line));
        let high = topo.add_edge(Edge::new(v[3], v[2], circle(4.0)));
        let left = topo.add_edge(Edge::new(v[0], v[3], EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(low, true),
                    OrientedEdge::new(right, true),
                    OrientedEdge::new(high, false),
                    OrientedEdge::new(left, false),
                ],
                true,
            )
            .unwrap(),
        );
        let wall = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z_axis, 2.0).unwrap();
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(wall)));
        let held = build_face_containment(&topo, face, Tolerance::new())
            .unwrap()
            .bbox;
        for i in 0..=12_u32 {
            for j in 0..=4_u32 {
                let p = at(60.0 + 5.0 * f64::from(i), 2.0 + 0.5 * f64::from(j));
                assert!(held.contains_point(p), "{p:?} off {held:?}");
            }
        }
    }

    /// An arc of the circle about `centre` on the axes `u` and `v` of
    /// radius `radius`, from angle `a0` to `a1` (less than half a turn), as a
    /// rational quadratic B-spline whose weights all lie below the least
    /// normal float, which its pieces' boxes cannot bound. Its points come
    /// out within 1e-12 of the circle.
    fn subnormal_arc(
        centre: Point3,
        (u, v): (brepkit_math::vec::Vec3, brepkit_math::vec::Vec3),
        radius: f64,
        (a0, a1): (f64, f64),
    ) -> EdgeCurve {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let at = |a: f64, r: f64| centre + u * (r * a.cos()) + v * (r * a.sin());
        let half = 0.5 * (a1 - a0);
        let tiny = 1e-308_f64;
        assert!(!tiny.is_normal() && tiny > 0.0);
        let curve = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                at(a0, radius),
                at(a0 + half, radius / half.cos()),
                at(a1, radius),
            ],
            vec![tiny, tiny * half.cos(), tiny],
        )
        .unwrap();
        let (start, end) = (at(a0, radius), at(a1, radius));
        let edge = EdgeCurve::NurbsCurve(curve);
        let (t0, t1) = edge.domain_with_endpoints(start, end);
        assert!(curve_piece_boxes(&edge, start, end, t0, t1).is_none());
        for k in 0..=16_u32 {
            let p =
                edge.evaluate_with_endpoints((t1 - t0).madd(f64::from(k) / 16.0, t0), start, end);
            let off = (p - centre).length() - radius;
            assert!(off.abs() < 1e-12, "{p:?} lies {off} off the circle");
        }
        edge
    }

    /// A hole in a ring about `z`, the window from ring angle `u.0` to `u.1`
    /// and tube angle `v.0` to `v.1`: two arcs about the axis and two round
    /// the tube, run clockwise about the ring's outward normal; the lower
    /// arc about the axis is a [`subnormal_arc`] where `unboxable` is set.
    /// Each arc is read along its span to lie on the ring and in the window.
    fn ring_window(
        topo: &mut Topology,
        ring: &brepkit_math::surfaces::ToroidalSurface,
        (u0, u1): (f64, f64),
        (v0, v1): (f64, f64),
        unboxable: bool,
    ) -> brepkit_topology::wire::WireId {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let (big, small) = (ring.major_radius(), ring.minor_radius());
        let z = Vec3::new(0.0, 0.0, 1.0);
        // About the axis at tube angle `v`, its angle the ring angle.
        let along = |v: f64| {
            let (sin, cos) = v.sin_cos();
            Circle3D::new_with_ref(
                Point3::new(0.0, 0.0, small * sin),
                z,
                small.madd(cos, big),
                Vec3::new(1.0, 0.0, 0.0),
            )
            .unwrap()
        };
        // Round the tube at ring angle `u`, its angle the tube angle.
        let round = |u: f64| {
            let (sin, cos) = u.sin_cos();
            Circle3D::new_with_ref(
                Point3::new(big * cos, big * sin, 0.0),
                Vec3::new(sin, -cos, 0.0),
                small,
                Vec3::new(cos, sin, 0.0),
            )
            .unwrap()
        };
        let corner = |topo: &mut Topology, u: f64, v: f64| {
            topo.add_vertex(Vertex::new(ring.evaluate(u, v), 1e-7))
        };
        let (a, b, c, d) = (
            corner(topo, u0, v0),
            corner(topo, u1, v0),
            corner(topo, u1, v1),
            corner(topo, u0, v1),
        );
        let left = topo.add_edge(Edge::new(a, d, EdgeCurve::Circle(round(u0))));
        let top = topo.add_edge(Edge::new(d, c, EdgeCurve::Circle(along(v1))));
        let right = topo.add_edge(Edge::new(b, c, EdgeCurve::Circle(round(u1))));
        let low = if unboxable {
            let (sin, cos) = v0.sin_cos();
            subnormal_arc(
                Point3::new(0.0, 0.0, small * sin),
                (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
                small.madd(cos, big),
                (u0, u1),
            )
        } else {
            EdgeCurve::Circle(along(v0))
        };
        let bottom = topo.add_edge(Edge::new(a, b, low));
        for e in [left, top, right, bottom] {
            let edge = topo.edge(e).unwrap();
            let (p, q) = (
                topo.vertex(edge.start()).unwrap().point(),
                topo.vertex(edge.end()).unwrap().point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(p, q);
            for k in 0..=16_u32 {
                let x = edge.curve().evaluate_with_endpoints(
                    (t1 - t0).madd(f64::from(k) / 16.0, t0),
                    p,
                    q,
                );
                let off = (x.x().hypot(x.y()) - big).hypot(x.z()) - small;
                assert!(
                    off.abs() < 1e-12 * big.max(1.0),
                    "{x:?} lies {off} off the ring"
                );
                let (u, v) = (x.y().atan2(x.x()), x.z().atan2(x.x().hypot(x.y()) - big));
                assert!(
                    u > u0 - 1e-9 && u < u1 + 1e-9 && v > v0 - 1e-9 && v < v1 + 1e-9,
                    "{x:?} at ({u}, {v}) is out of the window"
                );
            }
        }
        topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(left, true),
                    OrientedEdge::new(top, true),
                    OrientedEdge::new(right, false),
                    OrientedEdge::new(bottom, false),
                ],
                true,
            )
            .unwrap(),
        )
    }

    /// A whole ring, its one face bounded by its seams collapsed to a point,
    /// and the ring less a small window on top of its tube: the box phase EF
    /// holds each face in holds every point of the ring.
    #[test]
    fn a_ring_bounded_by_small_loops_is_boxed_whole() {
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let ring = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 2.0, 0.5).unwrap();
        for windowed in [true, false] {
            let mut topo = Topology::new();
            let v = topo.add_vertex(Vertex::new(Point3::new(2.5, 0.0, 0.0), 1e-7));
            let a = topo.add_edge(Edge::new(v, v, EdgeCurve::Line));
            let b = topo.add_edge(Edge::new(v, v, EdgeCurve::Line));
            let wire = topo.add_wire(
                Wire::new(
                    vec![
                        OrientedEdge::new(a, true),
                        OrientedEdge::new(b, true),
                        OrientedEdge::new(a, false),
                        OrientedEdge::new(b, false),
                    ],
                    true,
                )
                .unwrap(),
            );
            let holes = if windowed {
                vec![ring_window(&mut topo, &ring, (0.3, 0.6), (1.2, 1.9), false)]
            } else {
                Vec::new()
            };
            let face = topo.add_face(Face::new(wire, holes, FaceSurface::Torus(ring.clone())));
            let held = build_face_containment(&topo, face, Tolerance::new())
                .unwrap()
                .bbox;
            for i in 0..24_u32 {
                for j in 0..24_u32 {
                    let (u, v) = (
                        std::f64::consts::TAU * f64::from(i) / 24.0,
                        std::f64::consts::TAU * f64::from(j) / 24.0,
                    );
                    let p = ring.evaluate(u, v);
                    assert!(
                        held.contains_point(p),
                        "windowed {windowed}: {p:?} off {held:?}"
                    );
                }
            }
        }
    }

    /// A slender cone's tip, bounded by the circle at its base alone: a line
    /// across it one unit under the apex, ten from the base, crosses it
    /// twice, and phase EF puts a vertex at each crossing, on the cone.
    #[test]
    fn a_line_across_a_cones_tip_far_from_its_base_finds_it() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ConicalSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let angle = std::f64::consts::FRAC_PI_2 - 0.1;
        let cone = ConicalSurface::new(
            Point3::new(0.0, 0.0, 10.0),
            Vec3::new(0.0, 0.0, -1.0),
            angle,
        )
        .unwrap();
        let base = 10.0 * angle.cos() / angle.sin();
        let mut topo = Topology::new();
        let rim =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), base).unwrap();
        let v = topo.add_vertex(Vertex::new(rim.evaluate(0.0), 1e-7));
        let e = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(rim)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cone(cone)));
        let found = ef_vertices(
            &mut topo,
            face,
            EdgeCurve::Line,
            Point3::new(-2.0, 0.02, 9.0),
            Some(Point3::new(2.0, 0.02, 9.0)),
        );
        assert_eq!(found.len(), 2, "{found:?}");
        let radius = 0.1 * base;
        for p in &found {
            let off = p.x().hypot(p.y()) - radius;
            assert!(off.abs() < 1e-7, "{p:?} lies {off} off the cone");
        }
    }

    /// A ball less a small cap whose rim is three quarters of a circle and
    /// a quarter as a B-spline that cannot be boxed, and a whole ring less a
    /// window with such an edge: a line and a circle across the ball far
    /// from the cap, and a line across the ring far from the window, each
    /// cross it twice, and phase EF puts a vertex at each crossing. Along
    /// the ring's line, its crossings fall on its samples.
    #[test]
    fn edges_crossing_faces_whose_wires_cannot_be_boxed_find_them() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::{SphericalSurface, ToroidalSurface};
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );

        let mut topo = Topology::new();
        let (r, h) = (2.0_f64, 1.9);
        let small = r.madd(r, -h * h).sqrt();
        let centre = Point3::new(0.0, 0.0, h);
        let first = topo.add_vertex(Vertex::new(centre + x * small, 1e-7));
        let quarter = topo.add_vertex(Vertex::new(centre + y * small, 1e-7));
        let rest = Circle3D::new_with_ref(centre, z, small, x).unwrap();
        let rest = topo.add_edge(Edge::new(quarter, first, EdgeCurve::Circle(rest)));
        let spline = subnormal_arc(centre, (x, y), small, (0.0, std::f64::consts::FRAC_PI_2));
        let spline = topo.add_edge(Edge::new(first, quarter, spline));
        // Clockwise seen from above: the face is the rest of the ball.
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(rest, false),
                    OrientedEdge::new(spline, false),
                ],
                true,
            )
            .unwrap(),
        );
        let ball = SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), r).unwrap();
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Sphere(ball)));
        let line = ef_vertices(
            &mut topo,
            face,
            EdgeCurve::Line,
            Point3::new(-3.0, 0.0, -1.0),
            Some(Point3::new(3.0, 0.0, -1.0)),
        );
        let circle = Circle3D::new_with_ref(Point3::new(0.0, 0.0, -1.0), x, 1.6, y).unwrap();
        let start = circle.evaluate(0.0);
        let circle = ef_vertices(&mut topo, face, EdgeCurve::Circle(circle), start, None);
        for (what, found) in [("line", line), ("circle", circle)] {
            assert_eq!(found.len(), 2, "{what}: {found:?}");
            for p in &found {
                let off = (*p - Point3::new(0.0, 0.0, 0.0)).length() - r;
                assert!(off.abs() < 1e-7, "{what}: {p:?} lies {off} off the ball");
                assert!(p.z() < 0.0, "{what}: {p:?}");
            }
        }

        let mut topo = Topology::new();
        let ring = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 2.0, 0.5).unwrap();
        let v = topo.add_vertex(Vertex::new(Point3::new(2.5, 0.0, 0.0), 1e-7));
        let a = topo.add_edge(Edge::new(v, v, EdgeCurve::Line));
        let b = topo.add_edge(Edge::new(v, v, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(a, true),
                    OrientedEdge::new(b, true),
                    OrientedEdge::new(a, false),
                    OrientedEdge::new(b, false),
                ],
                true,
            )
            .unwrap(),
        );
        let window = ring_window(&mut topo, &ring, (0.3, 0.6), (1.2, 1.9), true);
        let face = topo.add_face(Face::new(wire, vec![window], FaceSurface::Torus(ring)));
        let found = ef_vertices(
            &mut topo,
            face,
            EdgeCurve::Line,
            Point3::new(-2.0, -3.0, 0.0),
            Some(Point3::new(-2.0, 3.0, 0.0)),
        );
        assert_eq!(found.len(), 2, "ring: {found:?}");
        for p in &found {
            let off = (p.x().hypot(p.y()) - 2.0).hypot(p.z()) - 0.5;
            assert!(off.abs() < 1e-7, "ring: {p:?} lies {off} off the ring");
            assert!((p.y().abs() - 1.5).abs() < 1e-7, "ring: {p:?}");
        }
    }

    /// The cylinder patch of [`a_cylinder_patch_inside_a_small_loop_is_boxed_whole`]
    /// with one of its arcs a B-spline that cannot be boxed: nothing bounds
    /// the patch along the axis, so phase EF refuses the face.
    #[test]
    fn a_wall_with_an_edge_that_cannot_be_boxed_is_refused() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let at = |deg: f64, h: f64| {
            let a = deg.to_radians();
            Point3::new(2.0 * a.cos(), 2.0 * a.sin(), h)
        };
        let mut topo = Topology::new();
        let corner = [at(60.0, 2.0), at(120.0, 2.0), at(120.0, 4.0), at(60.0, 4.0)];
        let v = corner.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
        let low = subnormal_arc(
            Point3::new(0.0, 0.0, 2.0),
            (x, y),
            2.0,
            (60.0_f64.to_radians(), 120.0_f64.to_radians()),
        );
        let low = topo.add_edge(Edge::new(v[0], v[1], low));
        let right = topo.add_edge(Edge::new(v[1], v[2], EdgeCurve::Line));
        let high = Circle3D::new(Point3::new(0.0, 0.0, 4.0), z, 2.0).unwrap();
        let high = topo.add_edge(Edge::new(v[3], v[2], EdgeCurve::Circle(high)));
        let left = topo.add_edge(Edge::new(v[0], v[3], EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(low, true),
                    OrientedEdge::new(right, true),
                    OrientedEdge::new(high, false),
                    OrientedEdge::new(left, false),
                ],
                true,
            )
            .unwrap(),
        );
        let wall = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z, 2.0).unwrap();
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(wall)));
        assert!(build_face_containment(&topo, face, Tolerance::new()).is_err());
    }

    /// The face of a whole ring of radii 2 and 0.5 about `centre`, its axis
    /// the turned `z`: bounded by its two seams, collapsed to one point.
    fn whole_ring(
        topo: &mut Topology,
        centre: Point3,
        turn: brepkit_math::mat::Mat4,
    ) -> (FaceId, brepkit_math::surfaces::ToroidalSurface) {
        whole_ring_of(topo, centre, turn, (2.0, 0.5))
    }

    /// [`whole_ring`] of radii `big` and `small`.
    fn whole_ring_of(
        topo: &mut Topology,
        centre: Point3,
        turn: brepkit_math::mat::Mat4,
        (big, small): (f64, f64),
    ) -> (FaceId, brepkit_math::surfaces::ToroidalSurface) {
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let ring = ToroidalSurface::with_axis_and_ref_dir(
            centre,
            big,
            small,
            turned(turn, Vec3::new(0.0, 0.0, 1.0)),
            turned(turn, Vec3::new(1.0, 0.0, 0.0)),
        )
        .unwrap();
        let v = topo.add_vertex(Vertex::new(ring.evaluate(0.0, 0.0), 1e-7));
        let a = topo.add_edge(Edge::new(v, v, EdgeCurve::Line));
        let b = topo.add_edge(Edge::new(v, v, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(a, true),
                    OrientedEdge::new(b, true),
                    OrientedEdge::new(a, false),
                    OrientedEdge::new(b, false),
                ],
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Torus(ring.clone())));
        (face, ring)
    }

    /// How far `p` lies from the ring: its distance from the core circle
    /// less the tube's radius.
    fn off_the_ring(ring: &brepkit_math::surfaces::ToroidalSurface, p: Point3) -> f64 {
        let q = p - ring.center();
        let (h, rho) = (
            q.dot(ring.z_axis()),
            q.dot(ring.x_axis()).hypot(q.dot(ring.y_axis())),
        );
        (rho - ring.major_radius()).hypot(h) - ring.minor_radius()
    }

    /// Lines, a circle and an ellipse that cross a whole ring of radii 2 and
    /// 0.5 between the 64 samples, and a line that touches it there, in
    /// three poses. Phase EF puts a vertex at each crossing and at the
    /// touch, on the ring and on the edge.
    ///
    /// The line `x = -2` along `y` at height `z` crosses at `y = ±√(ρ² - 4)`
    /// for `ρ = 2 + √(0.25 - z²)`; at `z = 0` its samples land on the
    /// crossings, at `y = ±1.5`, unless the line moves 0.1 along `y`. The
    /// circle of radius 0.5 about `(-2.5, 0, 0)` in the plane `y = 0` crosses
    /// the tube at `(-2.25, 0, ±0.433)`. The ellipse about `(-2, 0, 0)` of
    /// semi-axes 0.8 along `x` and 0.3 along `z` crosses it where
    /// `cos² t = 0.16 / 0.55`, four times. The line through `(-2.5, 0, 0)`
    /// along `(0, 1, 1)` touches the outer equator there, 0.01 past its middle.
    #[test]
    fn edges_crossing_a_ring_between_samples_find_each_crossing() {
        use brepkit_math::curves::{Circle3D, Ellipse3D};
        use brepkit_math::mat::Mat4;
        use brepkit_math::vec::Vec3;
        let poses = [
            (Point3::new(0.0, 0.0, 0.0), Mat4::identity()),
            (
                Point3::new(0.4, -1.3, 2.2),
                Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1) * Mat4::rotation_y(0.3),
            ),
            (
                Point3::new(-3.0, 0.5, 0.0),
                Mat4::rotation_x(std::f64::consts::PI),
            ),
        ];
        let mut missed = Vec::new();
        for (centre, turn) in poses {
            let at = |x: f64, y: f64, z: f64| centre + turned(turn, Vec3::new(x, y, z));
            let dir = |x: f64, y: f64, z: f64| turned(turn, Vec3::new(x, y, z));
            let mut topo = Topology::new();
            let (face, ring) = whole_ring(&mut topo, centre, turn);
            let mut cases: Vec<(String, EdgeCurve, Point3, Option<Point3>, usize)> = Vec::new();
            for (z, shift) in [(0.0, 0.0), (0.1, 0.0), (0.2, 0.0), (0.33, 0.0), (0.0, 0.1)] {
                cases.push((
                    format!("line at z {z} moved {shift}"),
                    EdgeCurve::Line,
                    at(-2.0, -3.0 + shift, z),
                    Some(at(-2.0, 3.0 + shift, z)),
                    2,
                ));
            }
            let circle = Circle3D::new_with_ref(
                at(-2.5, 0.0, 0.0),
                dir(0.0, 1.0, 0.0),
                0.5,
                dir(1.0, 0.0, 0.0),
            )
            .unwrap();
            let start = circle.evaluate(0.0);
            cases.push(("circle".into(), EdgeCurve::Circle(circle), start, None, 2));
            let ellipse = Ellipse3D::new_with_ref(
                at(-2.0, 0.0, 0.0),
                dir(0.0, 1.0, 0.0),
                0.8,
                0.3,
                dir(1.0, 0.0, 0.0),
            )
            .unwrap();
            let start = ellipse.evaluate(0.2);
            cases.push((
                "ellipse".into(),
                EdgeCurve::Ellipse(ellipse),
                start,
                None,
                4,
            ));
            let along = Vec3::new(0.0, 1.0, 1.0) * std::f64::consts::FRAC_1_SQRT_2;
            cases.push((
                "tangent line".into(),
                EdgeCurve::Line,
                at(-2.5, 0.0, 0.0) - turned(turn, along) * 1.01,
                Some(at(-2.5, 0.0, 0.0) + turned(turn, along) * 0.99),
                1,
            ));
            for (what, curve, start, end, count) in cases {
                let found = ef_vertices(&mut topo, face, curve.clone(), start, end);
                if found.len() != count {
                    missed.push(format!("{what} at {centre:?}: {} of {count}", found.len()));
                }
                let end = end.unwrap_or(start);
                for p in &found {
                    let off = off_the_ring(&ring, *p);
                    assert!(off.abs() < 1e-7, "{what}: {p:?} lies {off} off the ring");
                    let from_edge = match &curve {
                        EdgeCurve::Line => point_to_segment(*p, start, end),
                        EdgeCurve::Circle(c) => (c.evaluate(c.project(*p)) - *p).length(),
                        EdgeCurve::Ellipse(e) => (e.evaluate(e.project(*p)) - *p).length(),
                        EdgeCurve::NurbsCurve(_) => f64::INFINITY,
                    };
                    assert!(
                        from_edge < 1e-7,
                        "{what}: {p:?} lies {from_edge} off the edge"
                    );
                }
            }
        }
        assert!(missed.is_empty(), "{missed:#?}");
    }

    /// A ring of radii 2 and 0.5 less a window on top of its tube, from
    /// ring angle 0.3 to 0.6 and tube angle 1.2 to 1.9, and the patch of the
    /// window alone. A line along the axis through the window's middle
    /// crosses the tube twice, between two samples: the ring keeps only its
    /// crossing under the tube, and the patch only its crossing in the
    /// window. The line `x = -2` at height 0.1, far from the window, crosses
    /// the ring twice and the patch nowhere.
    #[test]
    fn a_ring_face_keeps_only_the_crossings_it_holds() {
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let ring = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 2.0, 0.5).unwrap();
        let (u, v) = (0.45_f64, 1.55_f64);
        let rho = 0.5f64.madd(v.cos(), 2.0);
        let through = (
            Point3::new(rho * u.cos(), rho * u.sin(), -1.0),
            Point3::new(rho * u.cos(), rho * u.sin(), 1.0),
        );
        let far = (Point3::new(-2.0, -3.0, 0.1), Point3::new(-2.0, 3.0, 0.1));
        for patch in [false, true] {
            let mut topo = Topology::new();
            let origin = Point3::new(0.0, 0.0, 0.0);
            let (windowed, _) = whole_ring(&mut topo, origin, brepkit_math::mat::Mat4::identity());
            let window = ring_window(&mut topo, &ring, (0.3, 0.6), (1.2, 1.9), false);
            let face = if patch {
                let edges: Vec<OrientedEdge> = topo
                    .wire(window)
                    .unwrap()
                    .edges()
                    .iter()
                    .rev()
                    .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
                    .collect();
                let outer = topo.add_wire(Wire::new(edges, true).unwrap());
                topo.add_face(Face::new(outer, vec![], FaceSurface::Torus(ring.clone())))
            } else {
                let outer = topo.face(windowed).unwrap().outer_wire();
                topo.add_face(Face::new(
                    outer,
                    vec![window],
                    FaceSurface::Torus(ring.clone()),
                ))
            };
            let found = ef_vertices(&mut topo, face, EdgeCurve::Line, through.0, Some(through.1));
            assert_eq!(found.len(), 1, "patch {patch}: {found:?}");
            let p = found[0];
            assert!(off_the_ring(&ring, p).abs() < 1e-7, "patch {patch}: {p:?}");
            assert_eq!(p.z() > 0.0, patch, "patch {patch}: {p:?}");
            let found = ef_vertices(&mut topo, face, EdgeCurve::Line, far.0, Some(far.1));
            assert_eq!(
                found.len(),
                if patch { 0 } else { 2 },
                "patch {patch}: {found:?}"
            );
        }
    }

    /// A ring of radii 2 and 0.5 is read exactly on its side form: the
    /// line `x = -2` at height 0.1 crosses it at `y = ±1.4832` and the
    /// circle of radius 0.5 about `(-2.5, 0, 0)` at angles `±π/3`, each a
    /// crossing; a line through `(-2.5, 0, 0)` along `(0, 1, 1)` touches it
    /// there, and a line along the top of the tube, which keeps within the
    /// tolerance of it for 0.07, touches it once at `(-2, 0, 0.5)`. A line
    /// two million long through the centre along `x` crosses it four times,
    /// at `x = ±1.5` and `±2.5`, and one that passes over it, none.
    #[test]
    fn a_ring_is_read_exactly_on_its_side_form() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_math::vec::Vec3;
        let tol = Tolerance::new();
        let ring =
            FaceSurface::Torus(ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 2.0, 0.5).unwrap());
        let read = |curve: &EdgeCurve, start: Point3, end: Point3, (t0, t1): (f64, f64)| {
            let roots = analytic_side_roots(curve, start, end, t0, t1, &ring, tol).unwrap();
            assert!(roots.is_some(), "{start:?} to {end:?} does not read");
            let roots = roots.unwrap();
            for root in &roots {
                let (t, p) = root.at();
                assert!(distance_to_surface(p, &ring) < tol.linear, "{root:?}");
                let on = curve.evaluate_with_endpoints(t, start, end);
                assert!((on - p).length() < 1e-12, "{root:?} against {on:?}");
            }
            roots
        };
        let crossings = |roots: &[SideRoot]| {
            assert!(
                roots
                    .iter()
                    .all(|root| matches!(root, SideRoot::Crossing(..))),
                "{roots:?}"
            );
            roots.iter().map(|root| root.at().0).collect::<Vec<_>>()
        };

        let y = (2.0 + 0.24_f64.sqrt()).powi(2) - 4.0;
        let found = read(
            &EdgeCurve::Line,
            Point3::new(-2.0, -3.0, 0.1),
            Point3::new(-2.0, 3.0, 0.1),
            (0.0, 1.0),
        );
        let ts = crossings(&found);
        assert_eq!(ts.len(), 2, "{found:?}");
        for (t, want) in ts.iter().zip([-y.sqrt(), y.sqrt()]) {
            assert!(
                (6.0f64.madd(*t, -3.0) - want).abs() < 1e-12,
                "{t} against {want}"
            );
        }

        let circle = Circle3D::new_with_ref(
            Point3::new(-2.5, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            0.5,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap();
        let start = circle.evaluate(0.0);
        let found = read(
            &EdgeCurve::Circle(circle),
            start,
            start,
            (0.0, std::f64::consts::TAU),
        );
        let ts = crossings(&found);
        assert_eq!(ts.len(), 2, "{found:?}");
        let third = std::f64::consts::FRAC_PI_3;
        for (t, want) in ts.iter().zip([third, std::f64::consts::TAU - third]) {
            assert!((t - want).abs() < 1e-12, "{t} against {want}");
        }

        let along = Vec3::new(0.0, 1.0, 1.0) * std::f64::consts::FRAC_1_SQRT_2;
        let touch = Point3::new(-2.5, 0.0, 0.0);
        for (start, end, want, at) in [
            (touch - along * 1.01, touch + along * 0.99, 0.505, touch),
            (
                Point3::new(-2.0, -3.05, 0.5),
                Point3::new(-2.0, 2.95, 0.5),
                3.05 / 6.0,
                Point3::new(-2.0, 0.0, 0.5),
            ),
        ] {
            let found = read(&EdgeCurve::Line, start, end, (0.0, 1.0));
            assert_eq!(found.len(), 1, "{found:?}");
            assert!(matches!(found[0], SideRoot::Touch(..)), "{found:?}");
            let (t, p) = found[0].at();
            assert!((t - want).abs() < 1e-3, "{t} against {want}");
            assert!((p - at).length() < 1e-2, "{p:?} against {at:?}");
        }

        let found = read(
            &EdgeCurve::Line,
            Point3::new(-1e6, 0.0, 0.0),
            Point3::new(1e6, 0.0, 0.0),
            (0.0, 1.0),
        );
        let ts = crossings(&found);
        assert_eq!(ts.len(), 4, "{found:?}");
        for (t, x) in ts.iter().zip([-2.5, -1.5, 1.5, 2.5]) {
            assert!(
                (t - 0.5e-6f64.madd(x, 0.5)).abs() < 5e-14,
                "{t} against {x}"
            );
        }
        let over = read(
            &EdgeCurve::Line,
            Point3::new(-3.0, 0.0, 0.5 + 1e-6),
            Point3::new(3.0, 0.0, 0.5 + 1e-6),
            (0.0, 1.0),
        );
        assert!(over.is_empty(), "{over:?}");
    }

    /// A dome about the turned `z` at `centre`: a B-spline surface whose
    /// rows round `u` are the rational quadratic unit circle, scaled along
    /// `v` by the profile `(r, z)` from `(1, 0)` up to `(0, 4)` over four
    /// knot spans. Its last row stands 1e-6 off its first, so it closes on
    /// itself only to that, as a fitted surface may. Its one face is bounded
    /// by its rim, the unit circle at the foot, alone.
    fn dome(
        topo: &mut Topology,
        centre: Point3,
        turn: brepkit_math::mat::Mat4,
    ) -> (FaceId, brepkit_math::nurbs::surface::NurbsSurface) {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let at = |x: f64, y: f64, z: f64| centre + turned(turn, Vec3::new(x, y, z));
        let corner = std::f64::consts::FRAC_1_SQRT_2;
        let round = [
            (1.0, 0.0, 1.0),
            (1.0, 1.0, corner),
            (0.0, 1.0, 1.0),
            (-1.0, 1.0, corner),
            (-1.0, 0.0, 1.0),
            (-1.0, -1.0, corner),
            (0.0, -1.0, 1.0),
            (1.0, -1.0, corner),
            (1.0, 0.0, 1.0),
        ];
        let profile = [
            (1.0, 0.0),
            (1.0, 1.0),
            (1.0, 2.0),
            (0.9, 3.0),
            (0.5, 4.0),
            (0.0, 4.0),
        ];
        let rows: Vec<Vec<Point3>> = round
            .iter()
            .enumerate()
            .map(|(i, &(x, y, _))| {
                let off = if i == round.len() - 1 { 1e-6 } else { 0.0 };
                profile
                    .iter()
                    .map(|&(r, z)| at(r * x, r.madd(y, off), z))
                    .collect()
            })
            .collect();
        let weights = round.iter().map(|&(_, _, w)| vec![w; 6]).collect();
        let surface = NurbsSurface::new(
            2,
            2,
            vec![
                0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
            ],
            vec![0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0],
            rows,
            weights,
        )
        .unwrap();
        assert!(!surface.is_periodic_u() && !surface.is_periodic_v());
        let rim = Circle3D::new_with_ref(
            at(0.0, 0.0, 0.0),
            turned(turn, Vec3::new(0.0, 0.0, 1.0)),
            1.0,
            turned(turn, Vec3::new(1.0, 0.0, 0.0)),
        )
        .unwrap();
        let v = topo.add_vertex(Vertex::new(rim.evaluate(0.0), 1e-7));
        let e = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(rim)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface.clone())));
        (face, surface)
    }

    /// A dome bounded by its rim alone rises to 4 over a rim of radius 1,
    /// whose box grown by half its diagonal reaches 1.41: the box phase EF
    /// holds the face in holds every point of it, and a line across the
    /// dome at height 3.5, far above the rim, crosses it twice, in three
    /// poses. Each crossing lies on the dome and on the line.
    #[test]
    fn a_line_far_above_a_domes_rim_crosses_the_dome() {
        use brepkit_math::mat::Mat4;
        use brepkit_math::nurbs::projection::project_point_to_surface;
        use brepkit_math::vec::Vec3;
        let poses = [
            (Point3::new(0.0, 0.0, 0.0), Mat4::identity()),
            (
                Point3::new(0.4, -1.3, 2.2),
                Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1) * Mat4::rotation_y(0.3),
            ),
            (
                Point3::new(-3.0, 0.5, 0.0),
                Mat4::rotation_x(std::f64::consts::PI),
            ),
        ];
        for (centre, turn) in poses {
            let at = |x: f64, y: f64, z: f64| centre + turned(turn, Vec3::new(x, y, z));
            let mut topo = Topology::new();
            let (face, surface) = dome(&mut topo, centre, turn);
            let held = build_face_containment(&topo, face, Tolerance::new())
                .unwrap()
                .bbox;
            let off_box: Vec<Point3> = (0..=32_u32)
                .flat_map(|i| (0..=32_u32).map(move |j| (i, j)))
                .map(|(i, j)| surface.evaluate(f64::from(i) / 32.0, f64::from(j) / 32.0))
                .filter(|&p| !held.contains_point(p))
                .collect();
            let (start, end) = (at(0.0, -3.0, 3.5), at(0.0, 3.0, 3.5));
            let found = ef_vertices(&mut topo, face, EdgeCurve::Line, start, Some(end));
            assert!(
                off_box.is_empty() && found.len() == 2,
                "{centre:?}: {} points off {held:?}, crossings {found:?}",
                off_box.len()
            );
            for p in &found {
                let off = project_point_to_surface(&surface, *p, 1e-12)
                    .unwrap()
                    .distance;
                assert!(off < 1e-7, "{p:?} lies {off} off the dome");
                let from_line = point_to_segment(*p, start, end);
                assert!(from_line < 1e-7, "{p:?} lies {from_line} off the line");
            }
        }
    }

    /// A biquadratic B-spline sheet over `[0, 1]²` with `x = u` and `y = v`,
    /// flat but for a bump of height 4.5 at its middle, and its face bounded
    /// by the square `[0.1, 0.9]²`, where the sheet is flat: four lines with
    /// their pcurves on the face. `shift` moves the first pcurve off its
    /// edge by that much in `u`.
    fn bumped_sheet(
        topo: &mut Topology,
        shift: f64,
    ) -> (FaceId, brepkit_math::nurbs::surface::NurbsSurface) {
        bumped_sheet_at(topo, shift, brepkit_math::vec::Vec3::new(0.0, 0.0, 0.0))
    }

    /// [`bumped_sheet`] moved by `offset`.
    fn bumped_sheet_at(
        topo: &mut Topology,
        shift: f64,
        offset: brepkit_math::vec::Vec3,
    ) -> (FaceId, brepkit_math::nurbs::surface::NurbsSurface) {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Point2;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        // The knots' Greville points, which make `x` and `y` the parameters.
        let at = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0];
        let rows: Vec<Vec<Point3>> = at
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                at.iter()
                    .enumerate()
                    .map(|(j, &y)| {
                        Point3::new(x, y, if (i, j) == (3, 3) { 8.0 } else { 0.0 }) + offset
                    })
                    .collect()
            })
            .collect();
        let knots = vec![0.0, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0, 1.0];
        let surface =
            NurbsSurface::new(2, 2, knots.clone(), knots, rows, vec![vec![1.0; 7]; 7]).unwrap();
        let corners = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)];
        let v = corners
            .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0) + offset, 1e-7)));
        let mut sides = Vec::new();
        let mut lines = Vec::new();
        for k in 0..4 {
            let (a, b) = (corners[k], corners[(k + 1) % 4]);
            let e = topo.add_edge(Edge::new(v[k], v[(k + 1) % 4], EdgeCurve::Line));
            sides.push(OrientedEdge::new(e, true));
            let from = Point2::new(a.0 + if k == 0 { shift } else { 0.0 }, a.1);
            let to = Point2::new(b.0, b.1);
            let line = Line2D::new(from, to - from).unwrap();
            lines.push((
                e,
                PCurve::new(Curve2D::Line(line), 0.0, (to - from).length()),
            ));
        }
        let wire = topo.add_wire(Wire::new(sides, true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface.clone())));
        for (e, pcurve) in lines {
            topo.pcurves_mut().set(e, face, pcurve);
        }
        (face, surface)
    }

    /// A NURBS face whose pcurves bound the square `[0.1, 0.9]²` of a sheet
    /// over `[0, 1]²` is boxed by the sheet cut to that square: the box holds
    /// every point of the face, and reaches no more than its tolerance past
    /// the square along `x` and `y`. Its bump rises to 4.5 far inside a
    /// boundary that lies flat, and a line across it at height 3 crosses it
    /// at `x = 0.4` and `0.6`. With a pcurve that does not end on its edge's
    /// vertex, the face takes the box of the whole sheet's control points.
    #[test]
    fn a_nurbs_face_with_pcurves_is_boxed_by_its_surface_cut_to_them() {
        let tol = Tolerance::new();
        let mut topo = Topology::new();
        let (face, surface) = bumped_sheet(&mut topo, 0.0);
        let held = build_face_containment(&topo, face, tol).unwrap().bbox;
        for i in 0..=40_u32 {
            for j in 0..=40_u32 {
                let (u, v) = (
                    0.02f64.madd(f64::from(i), 0.1),
                    0.02f64.madd(f64::from(j), 0.1),
                );
                let p = surface.evaluate(u, v);
                assert!(held.contains_point(p), "({u}, {v}) at {p:?} off {held:?}");
            }
        }
        let reach = 1e-5;
        for (low, high) in [(held.min.x(), held.max.x()), (held.min.y(), held.max.y())] {
            assert!(low > 0.1 - reach && high < 0.9 + reach, "{held:?}");
        }
        let (start, end) = (Point3::new(-1.0, 0.5, 3.0), Point3::new(2.0, 0.5, 3.0));
        let found = ef_vertices(&mut topo, face, EdgeCurve::Line, start, Some(end));
        assert_eq!(found.len(), 2, "{found:?}");
        for (p, x) in found.iter().zip([0.4, 0.6]) {
            assert!((*p - Point3::new(x, 0.5, 3.0)).length() < 1e-7, "{p:?}");
        }

        let mut topo = Topology::new();
        let (face, surface) = bumped_sheet(&mut topo, 0.05);
        let held = build_face_containment(&topo, face, tol).unwrap().bbox;
        let whole = surface.aabb();
        assert!(
            held.contains_point(whole.min) && held.contains_point(whole.max),
            "{held:?} against {whole:?}"
        );
    }

    /// A NURBS face whose surface has a weight that is zero, or below the
    /// least normal float, has no box its control points prove: phase EF
    /// refuses it.
    #[test]
    fn a_nurbs_face_with_a_weight_that_bounds_nothing_is_refused() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        for weight in [0.0, 1e-310] {
            let mut topo = Topology::new();
            let (face, surface) = bumped_sheet(&mut topo, 0.0);
            let mut weights = surface.weights().to_vec();
            weights[3][3] = weight;
            let odd = NurbsSurface::new(
                2,
                2,
                surface.knots_u().to_vec(),
                surface.knots_v().to_vec(),
                surface.control_points().to_vec(),
                weights,
            )
            .unwrap();
            topo.face_mut(face)
                .unwrap()
                .set_surface(FaceSurface::Nurbs(odd));
            assert!(
                build_face_containment(&topo, face, Tolerance::new()).is_err(),
                "weight {weight}"
            );
        }
    }

    /// A face bounded by one small loop with its pcurve, run so the face is
    /// the rest of its surface, on a surface whose sides do not keep apart:
    /// a sheet folded across a corner, a tube closed to a hundred millionth
    /// of its size, one run past its start, one closed exactly a million from
    /// the origin, and a ball with its poles for sides. Its box holds every point of the
    /// surface, read densely.
    #[test]
    fn a_face_on_a_surface_whose_sides_meet_is_boxed_whole() {
        use crate::nurbs_sides::tests::{ball, corner_sheet, tube};
        use brepkit_math::curves::Circle3D;
        use brepkit_math::curves2d::{Circle2D, Curve2D};
        use brepkit_math::vec::{Point2, Vec3};
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let cases = [
            ("fold", corner_sheet(true)),
            ("tube closed to 1e-8", tube(2e-8, Vec3::new(0.0, 0.0, 0.0))),
            (
                "tube run past its start",
                tube(-2e-3, Vec3::new(0.0, 0.0, 0.0)),
            ),
            ("closed tube far off", tube(0.0, Vec3::new(1e6, -2e6, 5e5))),
            ("ball", ball(Point3::new(0.0, 0.0, 0.0))),
        ];
        for (name, surface) in cases {
            let mut topo = Topology::new();
            let loop_uv = Circle2D::new(Point2::new(0.75, 0.6), 0.05).unwrap();
            let start = loop_uv.evaluate(0.0);
            let corner = surface.evaluate(start.x(), start.y());
            let v = topo.add_vertex(Vertex::new(corner, 1e-7));
            let round = Circle3D::new_with_ref(
                corner - Vec3::new(0.0, 0.0, 0.01),
                Vec3::new(1.0, 0.0, 0.0),
                0.01,
                Vec3::new(0.0, 0.0, 1.0),
            )
            .unwrap();
            let e = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(round)));
            let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, false)], true).unwrap());
            let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface.clone())));
            topo.pcurves_mut().set(
                e,
                face,
                PCurve::new(Curve2D::Circle(loop_uv), 0.0, std::f64::consts::TAU),
            );
            let held = build_face_containment(&topo, face, Tolerance::new())
                .unwrap()
                .bbox;
            let off_box = (0..=40_u32)
                .flat_map(|i| (0..=40_u32).map(move |j| (i, j)))
                .map(|(i, j)| surface.evaluate(f64::from(i) / 40.0, f64::from(j) / 40.0))
                .filter(|&p| !held.contains_point(p))
                .count();
            assert_eq!(off_box, 0, "{name}: {held:?}");
        }
    }

    /// A patch of degrees 2 and 1 whose side at `v = 0` is the point
    /// `(0, 0, 0)` and whose side at `v = 1` is the arch from `(-1, 1, 0)`
    /// over `(0, 1, 0.5)` to `(1, 1, 0)`, a fan like a cone's. Its face is
    /// the whole patch: a point edge at the pole whose pcurve runs along
    /// `v = 0`, the lines from the pole up its sides at `u = 0` and `u = 1`,
    /// and the arch, each with its pcurve.
    fn pole_fan(topo: &mut Topology) -> FaceId {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Point2;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let pole = Point3::new(0.0, 0.0, 0.0);
        let arch = [
            Point3::new(-1.0, 1.0, 0.0),
            Point3::new(0.0, 1.0, 0.5),
            Point3::new(1.0, 1.0, 0.0),
        ];
        let rows = arch.iter().map(|&a| vec![pole, a]).collect();
        let fan = NurbsSurface::new(
            2,
            1,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            rows,
            vec![vec![1.0; 2]; 3],
        )
        .unwrap();
        let (p, left, right) = (
            topo.add_vertex(Vertex::new(pole, 1e-7)),
            topo.add_vertex(Vertex::new(arch[0], 1e-7)),
            topo.add_vertex(Vertex::new(arch[2], 1e-7)),
        );
        let curve = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            arch.to_vec(),
            vec![1.0; 3],
        )
        .unwrap();
        let edges = [
            (
                topo.add_edge(Edge::new(p, p, EdgeCurve::Line)),
                (0.0, 0.0),
                (1.0, 0.0),
            ),
            (
                topo.add_edge(Edge::new(p, right, EdgeCurve::Line)),
                (1.0, 0.0),
                (1.0, 1.0),
            ),
            (
                topo.add_edge(Edge::new(right, left, EdgeCurve::NurbsCurve(curve))),
                (1.0, 1.0),
                (0.0, 1.0),
            ),
            (
                topo.add_edge(Edge::new(left, p, EdgeCurve::Line)),
                (0.0, 1.0),
                (0.0, 0.0),
            ),
        ];
        let wire = topo.add_wire(
            Wire::new(
                edges
                    .iter()
                    .map(|&(e, _, _)| OrientedEdge::new(e, true))
                    .collect(),
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(fan)));
        for (e, a, b) in edges {
            let (from, to) = (Point2::new(a.0, a.1), Point2::new(b.0, b.1));
            let line = Line2D::new(from, to - from).unwrap();
            topo.pcurves_mut().set(
                e,
                face,
                PCurve::new(Curve2D::Line(line), 0.0, (to - from).length()),
            );
        }
        face
    }

    /// A face on a patch with a pole side, whose wire runs a point edge
    /// along that side: lines along `z` through the face near the pole and
    /// away from it each cross it once, at its point. The pole's side holds
    /// its control points at one point, so the face takes no trim.
    #[test]
    fn a_face_with_a_point_edge_at_a_pole_keeps_its_crossings() {
        let mut topo = Topology::new();
        let face = pole_fan(&mut topo);
        let FaceSurface::Nurbs(fan) = topo.face(face).unwrap().surface().clone() else {
            unreachable!()
        };
        let tol = Tolerance::new();
        let reach = face_tolerance(&topo, face, tol).unwrap();
        assert!(
            super::super::nurbs_trim::NurbsFaceTrim::new(&topo, face, &fan, tol, reach)
                .unwrap()
                .is_none()
        );
        let mut misread = Vec::new();
        for (u, v) in [(0.5, 0.01), (0.3, 0.02), (0.5, 0.5), (0.2, 0.8), (0.9, 0.3)] {
            let hit = fan.evaluate(u, v);
            let up = brepkit_math::vec::Vec3::new(0.0, 0.0, 1.0);
            let found = ef_vertices(
                &mut topo,
                face,
                EdgeCurve::Line,
                hit + up * 0.31,
                Some(hit - up * 0.27),
            );
            if found.len() != 1 || (found[0] - hit).length() > 1e-7 {
                misread.push((u, v, found));
            }
        }
        assert!(misread.is_empty(), "{misread:?}");
    }

    /// The flat sheet's square face with a point edge added at its corner
    /// `(0.9, 0.1)`, whose pcurve is a line read over an interval of no
    /// length, or a B-spline read so: lines through the face cross it once.
    /// The line's point pcurve is a point piece, past which the next
    /// pcurve's joint closes the loop, and lines 1e-5 off the face cross it
    /// nowhere. The B-spline's has no pieces, so its face takes no trim and
    /// keeps the crossings in its box, which its control points reach down
    /// to `y = 0.05`.
    #[test]
    fn a_point_pcurve_in_a_wire_keeps_the_loop_closed() {
        use brepkit_math::curves2d::{Curve2D, Line2D, NurbsCurve2D};
        use brepkit_math::vec::{Point2, Vec2};
        use brepkit_topology::edge::Edge;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        for spline in [false, true] {
            let mut topo = Topology::new();
            let face = sheet_with_shifted_pcurves(&mut topo, 0.0);
            let outer = topo.face(face).unwrap().outer_wire();
            let mut edges: Vec<OrientedEdge> = topo.wire(outer).unwrap().edges().to_vec();
            let corner = topo.edge(edges[0].edge()).unwrap().end();
            let point = topo.add_edge(Edge::new(corner, corner, EdgeCurve::Line));
            edges.insert(1, OrientedEdge::new(point, true));
            let wire = topo.add_wire(Wire::new(edges, true).unwrap());
            topo.face_mut(face).unwrap().set_outer_wire(wire);
            let at = Point2::new(0.9, 0.1);
            let pcurve = if spline {
                let line = NurbsCurve2D::new(
                    1,
                    vec![0.0, 0.0, 1.0, 1.0],
                    vec![at - Vec2::new(0.0, 0.05), at + Vec2::new(0.0, 0.05)],
                    vec![1.0; 2],
                )
                .unwrap();
                PCurve::new(Curve2D::Nurbs(line), 0.5, 0.5)
            } else {
                let line = Line2D::new(at, Vec2::new(0.0, 1.0)).unwrap();
                PCurve::new(Curve2D::Line(line), 0.0, 0.0)
            };
            topo.pcurves_mut().set(point, face, pcurve);
            let FaceSurface::Nurbs(sheet) = topo.face(face).unwrap().surface().clone() else {
                unreachable!()
            };
            let tol = Tolerance::new();
            let reach = face_tolerance(&topo, face, tol).unwrap();
            let trim =
                super::super::nurbs_trim::NurbsFaceTrim::new(&topo, face, &sheet, tol, reach)
                    .unwrap();
            assert_eq!(trim.is_some(), !spline, "spline {spline}");
            for ((x, y), want) in [
                ((0.5, 0.5), 1),
                ((0.85, 0.15), 1),
                ((0.9 - 1e-5, 0.1 + 1e-5), 1),
                ((0.9 + 1e-5, 0.5), 0),
                ((0.5, 0.1 - 1e-5), usize::from(spline)),
            ] {
                let found = ef_vertices(
                    &mut topo,
                    face,
                    EdgeCurve::Line,
                    Point3::new(x, y, 0.31),
                    Some(Point3::new(x, y, -0.27)),
                );
                assert_eq!(
                    found.len(),
                    want,
                    "spline {spline} at ({x}, {y}): {found:?}"
                );
            }
        }
    }

    /// A flat sheet over `[0, 1]²` with `x = scale u` and `y = scale v`, its
    /// face bounded by one wire of lines, each with its pcurve, through the
    /// points `at` of the parameters by their places in `path`, a line of the
    /// wire for each step. A step back along a line already taken reuses that
    /// line's edge where `twins`, else takes an edge of its own.
    fn sheet_with_wire(
        topo: &mut Topology,
        at: &[(f64, f64)],
        path: &[usize],
        twins: bool,
        scale: f64,
    ) -> FaceId {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Point2;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let rows = [0.0, scale]
            .iter()
            .map(|&x| {
                [0.0, scale]
                    .iter()
                    .map(|&y| Point3::new(x, y, 0.0))
                    .collect()
            })
            .collect();
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let sheet =
            NurbsSurface::new(1, 1, knots.clone(), knots, rows, vec![vec![1.0; 2]; 2]).unwrap();
        let v: Vec<_> = at
            .iter()
            .map(|&(x, y)| topo.add_vertex(Vertex::new(sheet.evaluate(x, y), 1e-7)))
            .collect();
        let mut made: Vec<(usize, usize, brepkit_topology::edge::EdgeId)> = Vec::new();
        let mut steps = Vec::new();
        for w in path.windows(2) {
            let (a, b) = (w[0], w[1]);
            let back = made
                .iter()
                .find(|&&(s, e, _)| (s, e) == (b, a))
                .map(|&(_, _, id)| id);
            if let Some(id) = back.filter(|_| twins) {
                steps.push(OrientedEdge::new(id, false));
            } else {
                let id = topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Line));
                made.push((a, b, id));
                steps.push(OrientedEdge::new(id, true));
            }
        }
        let wire = topo.add_wire(Wire::new(steps, true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(sheet)));
        for (a, b, e) in made {
            let (from, to) = (Point2::new(at[a].0, at[a].1), Point2::new(at[b].0, at[b].1));
            let line = Line2D::new(from, to - from).unwrap();
            topo.pcurves_mut().set(
                e,
                face,
                PCurve::new(Curve2D::Line(line), 0.0, (to - from).length()),
            );
        }
        face
    }

    /// A face whose one wire runs round the square `[0.1, 0.9]²`, then in
    /// along a bridge and round the inner square `[0.5, 0.7]²` the same way,
    /// and back out along the bridge, by an edge of its own or by the same
    /// edge: the inner square is wound twice, so a parity read of the wire
    /// reads it outside. Its loop is no simple curve, so the face takes no
    /// trim, and a line through the inner square crosses the face, as lines
    /// through the rest of it do.
    #[test]
    fn a_wire_that_winds_twice_round_a_region_takes_no_trim() {
        let at = [
            (0.1, 0.1),
            (0.9, 0.1),
            (0.9, 0.9),
            (0.1, 0.9),
            (0.1, 0.5),
            (0.5, 0.5),
            (0.7, 0.5),
            (0.7, 0.7),
            (0.5, 0.7),
        ];
        let path = [0, 1, 2, 3, 4, 5, 6, 7, 8, 5, 4, 0];
        let tol = Tolerance::new();
        for twins in [false, true] {
            let mut topo = Topology::new();
            let face = sheet_with_wire(&mut topo, &at, &path, twins, 1.0);
            let FaceSurface::Nurbs(sheet) = topo.face(face).unwrap().surface().clone() else {
                unreachable!()
            };
            let reach = face_tolerance(&topo, face, tol).unwrap();
            assert!(
                super::super::nurbs_trim::NurbsFaceTrim::new(&topo, face, &sheet, tol, reach)
                    .unwrap()
                    .is_none(),
                "twins {twins}"
            );
            for (x, y) in [(0.6, 0.6), (0.3, 0.3), (0.8, 0.8)] {
                let found = ef_vertices(
                    &mut topo,
                    face,
                    EdgeCurve::Line,
                    Point3::new(x, y, 0.31),
                    Some(Point3::new(x, y, -0.27)),
                );
                assert_eq!(found.len(), 1, "twins {twins} at ({x}, {y}): {found:?}");
            }
        }
    }

    /// A disc on a flat sheet over `[0, 1]²` with `x = u` and `y = v`,
    /// bounded by the whole circle of radius 0.3 about `(0.5, 0.5)`, whose
    /// pcurve is a polyline: once round at radius 0.3 where `round`, else
    /// 270 degrees round, in to radius 0.29, back, and out to its start.
    fn disc_with_polyline_pcurve(topo: &mut Topology, round: bool) -> FaceId {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::curves2d::{Curve2D, NurbsCurve2D};
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::{Point2, Vec3};
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let rows = [0.0, 1.0]
            .iter()
            .map(|&x| [0.0, 1.0].iter().map(|&y| Point3::new(x, y, 0.0)).collect())
            .collect();
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let sheet =
            NurbsSurface::new(1, 1, knots.clone(), knots, rows, vec![vec![1.0; 2]; 2]).unwrap();
        let rim = Circle3D::new_with_ref(
            Point3::new(0.5, 0.5, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            0.3,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap();
        let v = topo.add_vertex(Vertex::new(rim.evaluate(0.0), 1e-7));
        let e = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(rim)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(sheet)));
        let at = |r: f64, a: f64| Point2::new(r.madd(a.cos(), 0.5), r.madd(a.sin(), 0.5));
        let steps = 64_u32;
        let turn = if round {
            std::f64::consts::TAU
        } else {
            1.5 * std::f64::consts::PI
        };
        let mut points: Vec<Point2> = (0..=steps)
            .map(|k| at(0.3, turn * f64::from(k) / f64::from(steps)))
            .collect();
        if !round {
            points.extend(
                (0..=steps)
                    .rev()
                    .map(|k| at(0.29, turn * f64::from(k) / f64::from(steps))),
            );
            points.push(at(0.3, 0.0));
        }
        let n = points.len();
        #[allow(clippy::cast_precision_loss)]
        let knots: Vec<f64> = std::iter::once(0.0)
            .chain((0..n).map(|k| k as f64 / (n - 1) as f64))
            .chain(std::iter::once(1.0))
            .collect();
        let polyline = NurbsCurve2D::new(1, knots, points, vec![1.0; n]).unwrap();
        topo.pcurves_mut()
            .set(e, face, PCurve::new(Curve2D::Nurbs(polyline), 0.0, 1.0));
        face
    }

    /// A disc whose pcurve runs 270 degrees round its circle, in by 0.01,
    /// back, and out: the pcurve stays within 0.01 of the circle, but its
    /// loop holds only that band, not the disc. It does not run along its
    /// edge in order, so the trim keeps the crossing of a line through the
    /// disc's centre. With the pcurve once round, the trim keeps it too and
    /// drops a line's crossing outside the circle, inside the face's box.
    #[test]
    fn a_pcurve_run_out_along_its_edge_and_back_keeps_the_crossings() {
        for (round, (x, y), want) in [
            (false, (0.5, 0.5), 1),
            (true, (0.5, 0.5), 1),
            (true, (0.75, 0.75), 0),
        ] {
            let mut topo = Topology::new();
            let face = disc_with_polyline_pcurve(&mut topo, round);
            let found = ef_vertices(
                &mut topo,
                face,
                EdgeCurve::Line,
                Point3::new(x, y, 0.31),
                Some(Point3::new(x, y, -0.27)),
            );
            assert_eq!(found.len(), want, "round {round} at ({x}, {y}): {found:?}");
        }
    }

    /// The sheet scaled by 1e6, its square's bottom side running round a
    /// square of side 1e-6 in its parameters, 1 on the sheet, the way the
    /// square turns: the small square is wound twice, and its middle lies
    /// half a unit from its edges. Its pieces are small in the parameters,
    /// so they are read as a joint, whose region the trim does not read by
    /// parity: a line through the middle keeps its crossing.
    #[test]
    fn a_square_wound_twice_inside_a_joint_keeps_its_crossing() {
        let at = [
            (0.1, 0.1),
            (0.5, 0.1),
            (0.500_001, 0.1),
            (0.500_001, 0.100_001),
            (0.5, 0.100_001),
            (0.9, 0.1),
            (0.9, 0.9),
            (0.1, 0.9),
        ];
        let path = [0, 1, 2, 3, 4, 1, 5, 6, 7, 0];
        for (x, y) in [(500_000.5, 100_000.5), (500_000.0, 500_000.0)] {
            let mut topo = Topology::new();
            let face = sheet_with_wire(&mut topo, &at, &path, false, 1e6);
            let found = ef_vertices(
                &mut topo,
                face,
                EdgeCurve::Line,
                Point3::new(x, y, 0.31),
                Some(Point3::new(x, y, -0.27)),
            );
            assert_eq!(found.len(), 1, "({x}, {y}): {found:?}");
        }
    }

    /// A square face whose bottom side runs up a step of 1e-6, its own edge,
    /// and then back left at a slope of 1e-4, so it crosses the side it came
    /// along 0.01 before the step: the thin region between them is wound
    /// twice, and a parity read takes it off the face. The two sides leave
    /// the step 0.006 degrees apart, from ends 1e-6 apart, so the loop takes
    /// no trim, and a line through that region, 2.5e-7 from each side,
    /// keeps its crossing, as one through the rest of the face does.
    #[test]
    fn sides_crossing_just_past_a_step_keep_their_crossings() {
        let at = [
            (0.1, 0.1),
            (0.5, 0.1),
            (0.5, 0.100_001),
            (0.3, 0.099_981),
            (0.3, 0.05),
            (0.9, 0.05),
            (0.9, 0.9),
            (0.1, 0.9),
        ];
        let path = [0, 1, 2, 3, 4, 5, 6, 7, 0];
        let tol = Tolerance::new();
        for (x, y) in [(0.495, 0.100_000_25), (0.4, 0.5)] {
            let mut topo = Topology::new();
            let face = sheet_with_wire(&mut topo, &at, &path, false, 1.0);
            let FaceSurface::Nurbs(sheet) = topo.face(face).unwrap().surface().clone() else {
                unreachable!()
            };
            let reach = face_tolerance(&topo, face, tol).unwrap();
            assert!(
                super::super::nurbs_trim::NurbsFaceTrim::new(&topo, face, &sheet, tol, reach)
                    .unwrap()
                    .is_none()
            );
            let found = ef_vertices(
                &mut topo,
                face,
                EdgeCurve::Line,
                Point3::new(x, y, 0.31),
                Some(Point3::new(x, y, -0.27)),
            );
            assert_eq!(found.len(), 1, "({x}, {y}): {found:?}");
        }
    }

    /// A flat sheet over `[0, 1]²` with `x = u` and `y = v`, its face the
    /// square `[0.1, 0.9]²` whose wire runs a slit from `(0.5, 0.1)` up to
    /// `(0.5, 0.5)` and back down it, one edge used twice: its loop is no
    /// simple curve, so the face takes no trim; lines through the face
    /// beside the slit, on either side, cross it once, and a line past the
    /// square, outside its box, crosses it nowhere.
    #[test]
    fn a_slit_edge_run_out_and_back_keeps_both_sides_of_it() {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Point2;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::new();
        let rows = [0.0, 1.0]
            .iter()
            .map(|&x| [0.0, 1.0].iter().map(|&y| Point3::new(x, y, 0.0)).collect())
            .collect();
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let sheet =
            NurbsSurface::new(1, 1, knots.clone(), knots, rows, vec![vec![1.0; 2]; 2]).unwrap();
        let at = [
            (0.1, 0.1),
            (0.5, 0.1),
            (0.9, 0.1),
            (0.9, 0.9),
            (0.1, 0.9),
            (0.5, 0.5),
        ];
        let v = at.map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)));
        let mut lines = Vec::new();
        let mut edge = |topo: &mut Topology, a: usize, b: usize| {
            let e = topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Line));
            lines.push((e, a, b));
            e
        };
        let bottom_left = edge(&mut topo, 0, 1);
        let slit = edge(&mut topo, 1, 5);
        let bottom_right = edge(&mut topo, 1, 2);
        let right = edge(&mut topo, 2, 3);
        let top = edge(&mut topo, 3, 4);
        let left = edge(&mut topo, 4, 0);
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(bottom_left, true),
                    OrientedEdge::new(slit, true),
                    OrientedEdge::new(slit, false),
                    OrientedEdge::new(bottom_right, true),
                    OrientedEdge::new(right, true),
                    OrientedEdge::new(top, true),
                    OrientedEdge::new(left, true),
                ],
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(sheet.clone())));
        for (e, a, b) in lines {
            let (from, to) = (Point2::new(at[a].0, at[a].1), Point2::new(at[b].0, at[b].1));
            let line = Line2D::new(from, to - from).unwrap();
            topo.pcurves_mut().set(
                e,
                face,
                PCurve::new(Curve2D::Line(line), 0.0, (to - from).length()),
            );
        }
        let tol = Tolerance::new();
        let reach = face_tolerance(&topo, face, tol).unwrap();
        assert!(
            super::super::nurbs_trim::NurbsFaceTrim::new(&topo, face, &sheet, tol, reach)
                .unwrap()
                .is_none()
        );
        for ((x, y), want) in [
            ((0.5 - 1e-3, 0.3), 1),
            ((0.5 + 1e-3, 0.3), 1),
            ((0.5, 0.7), 1),
            ((0.5, 0.05), 0),
        ] {
            let found = ef_vertices(
                &mut topo,
                face,
                EdgeCurve::Line,
                Point3::new(x, y, 0.31),
                Some(Point3::new(x, y, -0.27)),
            );
            assert_eq!(found.len(), want, "({x}, {y}): {found:?}");
        }
    }

    /// A sheet of degree one along `u` over four rows: `x` from 0 to 1 at
    /// `z = 0` for `u` up to 1/3, back from 1 to 0.2 rising to `z = rise` for
    /// `u` up to 2/3, then up to `z = 1`; `y = v`. It folds back over
    /// itself, `rise (1 - x) / 0.8` above its first part. Its face is the
    /// part `u` from 0.05 to 0.3 and `v` from 0.2 to 0.8, `x` from 0.15 to
    /// 0.9 at `z = 0`: four lines, each with its pcurve. All of it is placed
    /// by `centre` and `turn`.
    fn hairpin_sheet(
        topo: &mut Topology,
        rise: f64,
        centre: Point3,
        turn: brepkit_math::mat::Mat4,
    ) -> FaceId {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Point2;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let place =
            |x: f64, y: f64, z: f64| centre + turned(turn, brepkit_math::vec::Vec3::new(x, y, z));
        let rows = [(0.0, 0.0), (1.0, 0.0), (0.2, rise), (0.2, 1.0)]
            .iter()
            .map(|&(x, z)| [0.0, 1.0].iter().map(|&y| place(x, y, z)).collect())
            .collect();
        let sheet = NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            rows,
            vec![vec![1.0; 2]; 4],
        )
        .unwrap();
        let corners = [(0.05, 0.2), (0.3, 0.2), (0.3, 0.8), (0.05, 0.8)];
        let v = corners.map(|(u, w)| topo.add_vertex(Vertex::new(sheet.evaluate(u, w), 1e-7)));
        let mut sides = Vec::new();
        let mut pcurves = Vec::new();
        for k in 0..4 {
            let (a, b) = (corners[k], corners[(k + 1) % 4]);
            let e = topo.add_edge(Edge::new(v[k], v[(k + 1) % 4], EdgeCurve::Line));
            sides.push(OrientedEdge::new(e, true));
            let (from, to) = (Point2::new(a.0, a.1), Point2::new(b.0, b.1));
            let line = Line2D::new(from, to - from).unwrap();
            pcurves.push((
                e,
                PCurve::new(Curve2D::Line(line), 0.0, (to - from).length()),
            ));
        }
        let wire = topo.add_wire(Wire::new(sides, true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(sheet)));
        for (e, pcurve) in pcurves {
            topo.pcurves_mut().set(e, face, pcurve);
        }
        face
    }

    /// A sheet that folds back 8e-8 or less over its face, in two poses: a
    /// line through the face crosses both, within the tolerance of each
    /// other, and its crossing is read on the sheet that runs back, outside
    /// the face's pcurves. The face runs within the tolerance of it too, so
    /// phase EF keeps it, within 1e-7 of the face. Lines past the face's
    /// pcurves, where no part of the face runs near, cross it nowhere.
    #[test]
    fn a_crossing_read_on_a_sheet_folded_back_over_the_face_is_kept() {
        use brepkit_math::mat::Mat4;
        use brepkit_math::vec::Vec3;
        let poses = [
            (Point3::new(0.0, 0.0, 0.0), Mat4::identity()),
            (
                Point3::new(0.4, -1.3, 2.2),
                Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1) * Mat4::rotation_y(0.3),
            ),
        ];
        let mut misread = Vec::new();
        for (centre, turn) in poses {
            let place = |x: f64, y: f64, z: f64| centre + turned(turn, Vec3::new(x, y, z));
            for rise in [8e-8, 4e-8] {
                for ((x, y), want) in [
                    ((0.3, 0.5), 1),
                    ((0.5, 0.5), 1),
                    ((0.95, 0.5), 0),
                    ((0.5, 0.1), 0),
                ] {
                    let mut topo = Topology::new();
                    let face = hairpin_sheet(&mut topo, rise, centre, turn);
                    let found = ef_vertices(
                        &mut topo,
                        face,
                        EdgeCurve::Line,
                        place(x, y, 0.31),
                        Some(place(x, y, -0.27)),
                    );
                    let on = place(x, y, 0.0);
                    if found.len() != want || found.iter().any(|p| (*p - on).length() > 1e-7) {
                        misread.push((centre.x(), rise, x, y, want, found));
                    }
                }
            }
        }
        assert!(misread.is_empty(), "{misread:?}");
    }

    /// A flat sheet over `[0, 1]²` with `x = u` and `y = v`, and its face
    /// bounded by the square `[0.1, 0.9]²`: four lines whose pcurves stand
    /// `shift` along `u` from them, within the reach a pcurve's ends may
    /// stand from its edge's vertices.
    fn sheet_with_shifted_pcurves(topo: &mut Topology, shift: f64) -> FaceId {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Point2;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let rows = [0.0, 1.0]
            .iter()
            .map(|&x| [0.0, 1.0].iter().map(|&y| Point3::new(x, y, 0.0)).collect())
            .collect();
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let sheet =
            NurbsSurface::new(1, 1, knots.clone(), knots, rows, vec![vec![1.0; 2]; 2]).unwrap();
        let corners = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)];
        let v = corners.map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)));
        let mut sides = Vec::new();
        let mut pcurves = Vec::new();
        for k in 0..4 {
            let (a, b) = (corners[k], corners[(k + 1) % 4]);
            let e = topo.add_edge(Edge::new(v[k], v[(k + 1) % 4], EdgeCurve::Line));
            sides.push(OrientedEdge::new(e, true));
            let (from, to) = (Point2::new(a.0 + shift, a.1), Point2::new(b.0 + shift, b.1));
            let line = Line2D::new(from, to - from).unwrap();
            pcurves.push((
                e,
                PCurve::new(Curve2D::Line(line), 0.0, (to - from).length()),
            ));
        }
        let wire = topo.add_wire(Wire::new(sides, true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(sheet)));
        for (e, pcurve) in pcurves {
            topo.pcurves_mut().set(e, face, pcurve);
        }
        face
    }

    /// A face whose pcurves stand 5e-7 along `u` from its edges, within the
    /// reach its pcurves' ends are read to: a line through the face 2.5e-7
    /// inside its edge at `x = 0.1`, which lies outside the pcurves' loop,
    /// crosses the face once; one 1e-4 outside the edge, none.
    #[test]
    fn a_crossing_between_an_edge_and_its_shifted_pcurve_is_kept() {
        let mut topo = Topology::new();
        let face = sheet_with_shifted_pcurves(&mut topo, 5e-7);
        for (x, want) in [(0.100_000_25, 1), (0.1 - 1e-4, 0), (0.5, 1)] {
            let found = ef_vertices(
                &mut topo,
                face,
                EdgeCurve::Line,
                Point3::new(x, 0.5, 0.31),
                Some(Point3::new(x, 0.5, -0.27)),
            );
            assert_eq!(found.len(), want, "x {x}: {found:?}");
        }
    }

    /// The sheet of [`bumped_sheet`] placed by `centre` and `turn`, whose
    /// bump spans `[0.2, 0.8]²`, with its face bounded by the square
    /// `[0.1, 0.9]²` and a round hole of radius 0.04 about `(0.85, 0.5)`,
    /// where the sheet is flat: lines and a circle, each with its pcurve on
    /// the face. The sheet's `x` and `y` are its parameters.
    fn holed_sheet(topo: &mut Topology, centre: Point3, turn: brepkit_math::mat::Mat4) -> FaceId {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::curves2d::{Circle2D, Curve2D, Line2D};
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::{Point2, Vec3};
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let place = |x: f64, y: f64, z: f64| centre + turned(turn, Vec3::new(x, y, z));
        let at = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0];
        let rows: Vec<Vec<Point3>> = at
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                at.iter()
                    .enumerate()
                    .map(|(j, &y)| place(x, y, if (i, j) == (3, 3) { 8.0 } else { 0.0 }))
                    .collect()
            })
            .collect();
        let knots = vec![0.0, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0, 1.0];
        let sheet =
            NurbsSurface::new(2, 2, knots.clone(), knots, rows, vec![vec![1.0; 7]; 7]).unwrap();
        let corners = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)];
        let v = corners.map(|(x, y)| topo.add_vertex(Vertex::new(place(x, y, 0.0), 1e-7)));
        let mut sides = Vec::new();
        let mut pcurves = Vec::new();
        for k in 0..4 {
            let (a, b) = (corners[k], corners[(k + 1) % 4]);
            let e = topo.add_edge(Edge::new(v[k], v[(k + 1) % 4], EdgeCurve::Line));
            sides.push(OrientedEdge::new(e, true));
            let (from, to) = (Point2::new(a.0, a.1), Point2::new(b.0, b.1));
            let line = Line2D::new(from, to - from).unwrap();
            pcurves.push((
                e,
                PCurve::new(Curve2D::Line(line), 0.0, (to - from).length()),
            ));
        }
        let rim = Circle3D::new_with_ref(
            place(0.85, 0.5, 0.0),
            turned(turn, Vec3::new(0.0, 0.0, 1.0)),
            0.04,
            turned(turn, Vec3::new(1.0, 0.0, 0.0)),
        )
        .unwrap();
        let start = topo.add_vertex(Vertex::new(rim.evaluate(0.0), 1e-7));
        let hole_edge = topo.add_edge(Edge::new(start, start, EdgeCurve::Circle(rim)));
        let round = Circle2D::new(Point2::new(0.85, 0.5), 0.04).unwrap();
        pcurves.push((
            hole_edge,
            PCurve::new(Curve2D::Circle(round), 0.0, std::f64::consts::TAU),
        ));
        let outer = topo.add_wire(Wire::new(sides, true).unwrap());
        let hole =
            topo.add_wire(Wire::new(vec![OrientedEdge::new(hole_edge, false)], true).unwrap());
        let face = topo.add_face(Face::new(outer, vec![hole], FaceSurface::Nurbs(sheet)));
        for (e, pcurve) in pcurves {
            topo.pcurves_mut().set(e, face, pcurve);
        }
        face
    }

    /// Lines along the normal of a sheet with a round hole, in four poses,
    /// two of them a million from the origin: through the hole, a line finds
    /// no crossing, though the sheet runs on under the hole inside the
    /// face's box; through the face, flat or on its bump, one. Lines `gap`
    /// from the outer wire, for gaps of three to nine tolerances, and 2e-3
    /// from the hole's wire, past how far its pcurve's image is proved to
    /// stand from it, cross the face only on its side of the wire, each at
    /// its point on the sheet.
    #[test]
    fn a_line_through_a_hole_in_a_nurbs_face_does_not_cross_it() {
        use brepkit_math::mat::Mat4;
        use brepkit_math::vec::Vec3;
        let poses = [
            (Point3::new(0.0, 0.0, 0.0), Mat4::identity()),
            (
                Point3::new(0.4, -1.3, 2.2),
                Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1) * Mat4::rotation_y(0.3),
            ),
            (
                Point3::new(1e6, -2e6, 5e5),
                Mat4::rotation_x(std::f64::consts::PI),
            ),
            (
                Point3::new(-1e6, 3e5, 1e6),
                Mat4::rotation_y(0.9) * Mat4::rotation_z(-0.4),
            ),
        ];
        let mut lines: Vec<((f64, f64), usize)> = vec![
            ((0.85, 0.5), 0),
            ((0.83, 0.52), 0),
            ((0.81 + 2e-3, 0.5), 0),
            ((0.81 - 2e-3, 0.5), 1),
            ((0.85, 0.46 + 2e-3), 0),
            ((0.85, 0.46 - 2e-3), 1),
            ((0.3, 0.85), 1),
            ((0.75, 0.25), 1),
            ((0.4, 0.4), 1),
        ];
        for gap in [3e-7, 5e-7, 9e-7] {
            lines.extend([
                ((0.9 - gap, 0.3), 1),
                ((0.9 + gap, 0.3), 0),
                ((0.5, 0.9 - gap), 1),
                ((0.5, 0.9 + gap), 0),
                ((0.3, 0.1 + gap), 1),
                ((0.3, 0.1 - gap), 0),
            ]);
        }
        let mut misread = Vec::new();
        for (centre, turn) in poses {
            let mut topo = Topology::new();
            let face = holed_sheet(&mut topo, centre, turn);
            let FaceSurface::Nurbs(sheet) = topo.face(face).unwrap().surface().clone() else {
                unreachable!()
            };
            let normal = turned(turn, Vec3::new(0.0, 0.0, 1.0));
            for &((x, y), want) in &lines {
                let hit = sheet.evaluate(x, y);
                let found = ef_vertices(
                    &mut topo,
                    face,
                    EdgeCurve::Line,
                    hit + normal * 0.31,
                    Some(hit - normal * 0.27),
                );
                let off = found
                    .iter()
                    .map(|p| (*p - hit).length())
                    .fold(0.0_f64, f64::max);
                if found.len() != want || off > 1e-7 {
                    misread.push((centre.x(), x, y, want, found.len(), off));
                }
            }
        }
        assert!(misread.is_empty(), "{misread:#?}");
    }

    /// On the patch of a ring of radii 2000 and 500 from ring angle 0.3 to
    /// 0.6 and tube angle 1.2 to 1.9, a line along the normal through a
    /// point 2.5e-4 inside the arc at tube angle 1.9 crosses the patch there,
    /// between two of its samples. The point lies 5e-7 of a radian inside
    /// in tube angle, which is far more than the tolerance along the tube:
    /// phase EF puts a vertex at the crossing.
    #[test]
    fn a_crossing_just_inside_a_large_ring_patchs_arc_is_kept() {
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let ring = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 2000.0, 500.0).unwrap();
        let mut topo = Topology::new();
        let window = ring_window(&mut topo, &ring, (0.3, 0.6), (1.2, 1.9), false);
        let edges: Vec<OrientedEdge> = topo
            .wire(window)
            .unwrap()
            .edges()
            .iter()
            .rev()
            .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
            .collect();
        let outer = topo.add_wire(Wire::new(edges, true).unwrap());
        let face = topo.add_face(Face::new(outer, vec![], FaceSurface::Torus(ring.clone())));
        let v = 1.9 - 2.5e-4 / 500.0;
        let (hit, normal) = (ring.evaluate(0.45, v), ring.normal(0.45, v));
        let found = ef_vertices(
            &mut topo,
            face,
            EdgeCurve::Line,
            hit + normal * 10.07,
            Some(hit - normal * 9.93),
        );
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            (found[0] - hit).length() < 1e-7,
            "{:?} against {hit:?}",
            found[0]
        );
    }

    /// A flat B-spline sheet over `[0, 1]²` with `x = u` and `y = v`, and
    /// its face bounded by the diamond through `(0.5, 0.1)`, `(0.9, 0.5)`,
    /// `(0.5, 0.9)` and `(0.1, 0.5)`. Each side's pcurve is a line of degree
    /// one: from end to end over its knots `[0, 1]`, or, where `beyond` is
    /// set, through the points 0.4 and 0.6 of the way along it and read
    /// over `[-2, 3]`, past its knots, where it runs on to the side's ends.
    fn diamond_sheet(topo: &mut Topology, beyond: bool) -> FaceId {
        use brepkit_math::curves2d::{Curve2D, NurbsCurve2D};
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Point2;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let rows = [0.0, 1.0]
            .iter()
            .map(|&x| [0.0, 1.0].iter().map(|&y| Point3::new(x, y, 0.0)).collect())
            .collect();
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let sheet = NurbsSurface::new(
            1,
            1,
            knots.clone(),
            knots.clone(),
            rows,
            vec![vec![1.0; 2]; 2],
        )
        .unwrap();
        let corners = [(0.5, 0.1), (0.9, 0.5), (0.5, 0.9), (0.1, 0.5)];
        let v = corners.map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)));
        let mut sides = Vec::new();
        let mut pcurves = Vec::new();
        for k in 0..4 {
            let (a, b) = (corners[k], corners[(k + 1) % 4]);
            let e = topo.add_edge(Edge::new(v[k], v[(k + 1) % 4], EdgeCurve::Line));
            sides.push(OrientedEdge::new(e, true));
            let at = |f: f64| Point2::new((b.0 - a.0).madd(f, a.0), (b.1 - a.1).madd(f, a.1));
            let (points, range) = if beyond {
                (vec![at(0.4), at(0.6)], (-2.0, 3.0))
            } else {
                (vec![at(0.0), at(1.0)], (0.0, 1.0))
            };
            let line = NurbsCurve2D::new(1, knots.clone(), points, vec![1.0; 2]).unwrap();
            pcurves.push((e, PCurve::new(Curve2D::Nurbs(line), range.0, range.1)));
        }
        let wire = topo.add_wire(Wire::new(sides, true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(sheet)));
        for (e, pcurve) in pcurves {
            topo.pcurves_mut().set(e, face, pcurve);
        }
        face
    }

    /// The diamond's box holds its corner at `(0.1, 0.5)`, and a line down
    /// through `(0.15, 0.5)` crosses the face, whether its pcurves are read
    /// over their knots or past them. Past them a pcurve leaves the box of
    /// its control points, which then bounds nothing.
    #[test]
    fn a_pcurve_read_past_its_knots_does_not_shrink_a_nurbs_faces_box() {
        for beyond in [false, true] {
            let mut topo = Topology::new();
            let face = diamond_sheet(&mut topo, beyond);
            let held = build_face_containment(&topo, face, Tolerance::new())
                .unwrap()
                .bbox;
            let corner = Point3::new(0.1, 0.5, 0.0);
            let found = ef_vertices(
                &mut topo,
                face,
                EdgeCurve::Line,
                Point3::new(0.15, 0.5, 1.0),
                Some(Point3::new(0.15, 0.5, -1.0)),
            );
            assert!(
                held.contains_point(corner) && found.len() == 1,
                "beyond {beyond}: {held:?}, crossings {found:?}"
            );
        }
    }

    /// A spline of degree one along `x` from `(0.4, 0, 0)` to `(0.6, 0, 0)`
    /// over its knots `[0, 1]`, read over `[-2, 3]`, runs from `x = 0` to
    /// `x = 1`, past the box of its control points: its pieces' boxes are
    /// not read past its knots, and within them they hold it.
    #[test]
    fn a_splines_piece_boxes_are_not_read_past_its_knots() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let spline = EdgeCurve::NurbsCurve(
            NurbsCurve::new(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![Point3::new(0.4, 0.0, 0.0), Point3::new(0.6, 0.0, 0.0)],
                vec![1.0; 2],
            )
            .unwrap(),
        );
        let (start, end) = (Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0));
        assert!(curve_piece_boxes(&spline, start, end, -2.0, 3.0).is_none());
        assert!(curve_piece_boxes(&spline, start, end, 3.0, -2.0).is_none());
        assert!(curve_piece_boxes(&spline, start, end, 0.0, 1.2).is_none());
        let held = curve_piece_boxes(&spline, start, end, 0.25, 1.0).unwrap();
        for k in 0..=8_u32 {
            let p =
                spline.evaluate_with_endpoints(0.75f64.madd(f64::from(k) / 8.0, 0.25), start, end);
            assert!(held.iter().any(|b| b.contains_point(p)), "{p:?}");
        }
    }

    /// Thin rings of major radius 1 and tube radius 1e-3, 1e-4 and 1e-6, in
    /// three poses. Each crossing of four edges, with points worked out in
    /// closed form, gets a vertex within 1e-7 of it, and no other vertex is
    /// made:
    ///
    /// - a line along `x` through the tube at `(-1, 0, 0)`, at `x = -1 ± r`;
    /// - a line along `y` at `x = -1` and height `r / 2`, which runs inside
    ///   the tube for a while and crosses its wall at a shallow angle, at
    ///   `y = ±√(s (2 + s))` for `s = √(r² - r² / 4)`;
    /// - a line in the plane `z = 0` through `(-1, 0, 0)` at 0.01 of a
    ///   radian to `y`, at its roots on the circles of radius `1 ± r`;
    /// - the unit circle about the axis tilted by 0.01 about `x`, through
    ///   the tube at a shallow angle four times, where
    ///   `sin² t = x (2 - x) / sin² 0.01` for `x = r² / 2`.
    #[test]
    fn edges_crossing_thin_rings_at_shallow_angles_find_each_crossing() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::mat::Mat4;
        use brepkit_math::vec::Vec3;
        let poses = [
            (Point3::new(0.0, 0.0, 0.0), Mat4::identity()),
            (
                Point3::new(0.4, -1.3, 2.2),
                Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1) * Mat4::rotation_y(0.3),
            ),
            (
                Point3::new(-3.0, 0.5, 0.0),
                Mat4::rotation_x(std::f64::consts::PI),
            ),
        ];
        let mut missed = Vec::new();
        for small in [1e-3, 1e-4, 1e-6] {
            let local: Vec<(&str, Vec<Point3>, (Point3, Point3))> = {
                let mut cases = Vec::new();
                cases.push((
                    "through",
                    vec![
                        Point3::new(-1.0 - small, 0.0, 0.0),
                        Point3::new(-1.0 + small, 0.0, 0.0),
                    ],
                    (Point3::new(-1.5, 0.0, 0.0), Point3::new(-0.57, 0.0, 0.0)),
                ));
                let h = 0.5 * small;
                let s = small.madd(small, -h * h).sqrt();
                let y = (s * (2.0 + s)).sqrt();
                cases.push((
                    "along",
                    vec![Point3::new(-1.0, -y, h), Point3::new(-1.0, y, h)],
                    (Point3::new(-1.0, -0.37, h), Point3::new(-1.0, 0.41, h)),
                ));
                let (sin, cos) = 0.01_f64.sin_cos();
                let mut roots = Vec::new();
                for (lean, rim) in [(1.0, 2.0 + small), (-1.0, 2.0 - small)] {
                    let gap = lean * small * rim;
                    let disc = sin.madd(sin, gap);
                    if disc > 0.0 {
                        let far = sin + disc.sqrt();
                        roots.extend([-gap / far, far]);
                    }
                }
                cases.push((
                    "oblique",
                    roots
                        .iter()
                        .map(|&t| Point3::new(sin.madd(t, -1.0), cos * t, 0.0))
                        .collect(),
                    (
                        Point3::new(sin.madd(-0.3, -1.0), -0.3 * cos, 0.0),
                        Point3::new(sin.madd(0.33, -1.0), 0.33 * cos, 0.0),
                    ),
                ));
                let x = 0.5 * small * small;
                let a = (x * (2.0 - x)).sqrt() / sin;
                let a = a.asin();
                cases.push((
                    "tilted circle",
                    [a, -a, std::f64::consts::PI - a, std::f64::consts::PI + a]
                        .iter()
                        .map(|&t| Point3::new(t.cos(), t.sin() * cos, t.sin() * sin))
                        .collect(),
                    (Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, -sin, cos)),
                ));
                cases
            };
            for (centre, turn) in poses {
                let at = |p: Point3| centre + turned(turn, Vec3::new(p.x(), p.y(), p.z()));
                let mut topo = Topology::new();
                let (face, _) = whole_ring_of(&mut topo, centre, turn, (1.0, small));
                for (what, want, (a, b)) in &local {
                    let found = if *what == "tilted circle" {
                        let circle = Circle3D::new_with_ref(
                            at(*a),
                            turned(turn, Vec3::new(b.x(), b.y(), b.z())),
                            1.0,
                            turned(turn, Vec3::new(1.0, 0.0, 0.0)),
                        )
                        .unwrap();
                        let start = circle.evaluate(0.3);
                        ef_vertices(&mut topo, face, EdgeCurve::Circle(circle), start, None)
                    } else {
                        ef_vertices(&mut topo, face, EdgeCurve::Line, at(*a), Some(at(*b)))
                    };
                    let want: Vec<Point3> = want.iter().map(|&p| at(p)).collect();
                    let held = want
                        .iter()
                        .all(|&w| found.iter().any(|&f| (f - w).length() < 1e-7));
                    if found.len() != want.len() || !held {
                        missed.push(format!(
                            "r {small}, {what} at {centre:?}: found {found:?}, want {want:?}"
                        ));
                    }
                }
            }
        }
        assert!(missed.is_empty(), "{} misses: {missed:#?}", missed.len());
    }

    /// A biquadratic B-spline sheet on the knots `0, 1, ..., 10` in each
    /// parameter, which are not clamped: its domain is `[2, 8]²` and its
    /// first and last control points lie off it. Its control points stand
    /// at their knots' Greville points, `i + 1.5`, so `x = u` and `y = v`,
    /// all at height 0 but the one at `(5.5, 5.5)`, at height 8. The face
    /// is the square `[2.5, 7.5]²`, where the sheet is flat, bounded by four
    /// lines, each with its pcurve on the face where `pcurves` is set.
    fn unclamped_sheet(
        topo: &mut Topology,
        pcurves: bool,
    ) -> (FaceId, brepkit_math::nurbs::surface::NurbsSurface) {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Point2;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let at: Vec<f64> = (0..8).map(|i| f64::from(i) + 1.5).collect();
        let rows: Vec<Vec<Point3>> = (0..8)
            .map(|i| {
                (0..8)
                    .map(|j| Point3::new(at[i], at[j], if (i, j) == (4, 4) { 8.0 } else { 0.0 }))
                    .collect()
            })
            .collect();
        let knots: Vec<f64> = (0..=10).map(f64::from).collect();
        let surface =
            NurbsSurface::new(2, 2, knots.clone(), knots, rows, vec![vec![1.0; 8]; 8]).unwrap();
        let corners = [(2.5, 2.5), (7.5, 2.5), (7.5, 7.5), (2.5, 7.5)];
        let v = corners.map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)));
        let mut sides = Vec::new();
        let mut lines = Vec::new();
        for k in 0..4 {
            let (a, b) = (corners[k], corners[(k + 1) % 4]);
            let e = topo.add_edge(Edge::new(v[k], v[(k + 1) % 4], EdgeCurve::Line));
            sides.push(OrientedEdge::new(e, true));
            let (from, to) = (Point2::new(a.0, a.1), Point2::new(b.0, b.1));
            let line = Line2D::new(from, to - from).unwrap();
            lines.push((
                e,
                PCurve::new(Curve2D::Line(line), 0.0, (to - from).length()),
            ));
        }
        let wire = topo.add_wire(Wire::new(sides, true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface.clone())));
        if pcurves {
            for (e, pcurve) in lines {
                topo.pcurves_mut().set(e, face, pcurve);
            }
        }
        (face, surface)
    }

    /// On a sheet whose knots are not clamped, the face's box holds every
    /// point of the face, and within its pcurves' square reaches no further
    /// than its tolerance past it along `x` and `y`. A line at height 3,
    /// far above the face's flat boundary, crosses the bump at `x = 5` and
    /// `x = 6`, with pcurves or without.
    #[test]
    fn a_sheet_on_knots_that_are_not_clamped_is_boxed_whole() {
        let tol = Tolerance::new();
        for pcurves in [true, false] {
            let mut topo = Topology::new();
            let (face, surface) = unclamped_sheet(&mut topo, pcurves);
            let held = build_face_containment(&topo, face, tol).unwrap().bbox;
            for i in 0..=50_u32 {
                for j in 0..=50_u32 {
                    let (u, v) = (
                        0.1f64.madd(f64::from(i), 2.5),
                        0.1f64.madd(f64::from(j), 2.5),
                    );
                    let p = surface.evaluate(u, v);
                    assert!(held.contains_point(p), "({u}, {v}) at {p:?} off {held:?}");
                }
            }
            if pcurves {
                let reach = 1e-5;
                assert!(
                    held.min.x() > 2.5 - reach
                        && held.max.x() < 7.5 + reach
                        && held.min.y() > 2.5 - reach
                        && held.max.y() < 7.5 + reach,
                    "{held:?}"
                );
            }
            let (start, end) = (Point3::new(1.0, 5.5, 3.0), Point3::new(9.0, 5.5, 3.0));
            let found = ef_vertices(&mut topo, face, EdgeCurve::Line, start, Some(end));
            assert_eq!(found.len(), 2, "pcurves {pcurves}: {found:?}");
            for (p, x) in found.iter().zip([5.0, 6.0]) {
                assert!((*p - Point3::new(x, 5.5, 3.0)).length() < 1e-7, "{p:?}");
            }
        }
    }

    /// A tube about `z` from height 0 to 4 whose rows round it are a
    /// quadratic B-spline on the knots `0, 1, ..., 12`, not clamped, whose
    /// control points run round an octagon and repeat its first two: the
    /// tube closes on itself along `u`, over its domain `[2, 10]`, though its
    /// first and last rows differ. Its face is the tube less a small patch,
    /// bounded by one loop whose pcurve is the circle of radius 0.2 about
    /// `(6, 0.5)`, run so the face is the rest of the tube. Its box holds the
    /// whole tube, and a line across the tube at height 3.5, far from the
    /// loop, crosses it twice.
    #[test]
    fn a_closed_tube_less_a_small_patch_is_boxed_whole() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::curves2d::{Circle2D, Curve2D};
        use brepkit_math::nurbs::projection::project_point_to_surface;
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::{Point2, Vec3};
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let ring: Vec<(f64, f64)> = (0..10)
            .map(|k| {
                let a = std::f64::consts::FRAC_PI_4 * f64::from(k % 8);
                (a.cos(), a.sin())
            })
            .collect();
        let rows: Vec<Vec<Point3>> = ring
            .iter()
            .map(|&(x, y)| vec![Point3::new(x, y, 0.0), Point3::new(x, y, 4.0)])
            .collect();
        let tube = NurbsSurface::new(
            2,
            1,
            (0..=12).map(f64::from).collect(),
            vec![0.0, 0.0, 1.0, 1.0],
            rows,
            vec![vec![1.0; 2]; 10],
        )
        .unwrap();
        assert!(!tube.is_periodic_u() && !tube.is_periodic_v());
        let seam = (tube.evaluate(2.0, 0.5) - tube.evaluate(10.0, 0.5)).length();
        assert!(seam < 1e-12, "the tube is open by {seam}");
        let mut topo = Topology::new();
        let loop_uv = Circle2D::new(Point2::new(6.0, 0.5), 0.2).unwrap();
        let start = loop_uv.evaluate(0.0);
        let corner = tube.evaluate(start.x(), start.y());
        let v = topo.add_vertex(Vertex::new(corner, 1e-7));
        let round = Circle3D::new_with_ref(
            corner - Vec3::new(0.0, 0.0, 0.01),
            Vec3::new(1.0, 0.0, 0.0),
            0.01,
            Vec3::new(0.0, 0.0, 1.0),
        )
        .unwrap();
        let e = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(round)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, false)], true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(tube.clone())));
        topo.pcurves_mut().set(
            e,
            face,
            PCurve::new(Curve2D::Circle(loop_uv), 0.0, std::f64::consts::TAU),
        );
        let held = build_face_containment(&topo, face, Tolerance::new())
            .unwrap()
            .bbox;
        let off_box = (0..=40_u32)
            .flat_map(|i| (0..=8_u32).map(move |j| (i, j)))
            .map(|(i, j)| tube.evaluate(0.2f64.madd(f64::from(i), 2.0), f64::from(j) / 8.0))
            .filter(|&p| !held.contains_point(p))
            .count();
        let (start, end) = (Point3::new(-3.0, 0.1, 3.5), Point3::new(3.0, 0.1, 3.5));
        let found = ef_vertices(&mut topo, face, EdgeCurve::Line, start, Some(end));
        assert!(
            off_box == 0 && found.len() == 2,
            "{off_box} points off {held:?}, crossings {found:?}"
        );
        for p in &found {
            let off = project_point_to_surface(&tube, *p, 1e-12).unwrap().distance;
            assert!(off < 1e-7, "{p:?} lies {off} off the tube");
            assert!(point_to_segment(*p, start, end) < 1e-7, "{p:?}");
        }
    }

    /// Lines whose crossings of a curved face's surface fall on the sample
    /// scan's samples, one of them off the face: phase EF keeps only the
    /// crossing on the face.
    ///
    /// - A ring of radii 2 and 0.5 less a window from ring angle 0.3 to 0.6
    ///   and tube angle 1.2 to 1.9: the segment along `z` at ring angle 0.45
    ///   and radius 2 from `z = -1` to `1` crosses at `z = ±0.5`, the upper
    ///   crossing in the window.
    /// - A ball of radius 2 less the cap past 1.9 along `(1, 1, 0)`, which
    ///   lies inside the box of the rest: the segment through its centre
    ///   along that way from `-4` to `4` crosses at `±2`, the one ahead in
    ///   the cap.
    /// - A wall of radius 2 from angle 0 to 270 degrees and height 0 to 4:
    ///   the segment through its axis at height 2 along 315 degrees, from
    ///   `-4` to `4`, crosses it at 135 degrees, and its surface at 315.
    #[test]
    fn crossings_on_samples_off_a_curved_face_are_dropped() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::mat::Mat4;
        use brepkit_math::surfaces::{CylindricalSurface, ToroidalSurface};
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut misread = Vec::new();
        let mut check = |what: &str, found: Vec<Point3>, want: Point3| {
            if found.len() != 1 || (found[0] - want).length() > 1e-7 {
                misread.push(format!("{what}: {found:?}, want {want:?}"));
            }
        };

        let mut topo = Topology::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let (whole, ring) = whole_ring(&mut topo, origin, Mat4::identity());
        let ring = ToroidalSurface::new(origin, ring.major_radius(), ring.minor_radius()).unwrap();
        let window = ring_window(&mut topo, &ring, (0.3, 0.6), (1.2, 1.9), false);
        let outer = topo.face(whole).unwrap().outer_wire();
        let face = topo.add_face(Face::new(outer, vec![window], FaceSurface::Torus(ring)));
        let (c, s) = (0.45_f64.cos(), 0.45_f64.sin());
        let found = ef_vertices(
            &mut topo,
            face,
            EdgeCurve::Line,
            Point3::new(2.0 * c, 2.0 * s, -1.0),
            Some(Point3::new(2.0 * c, 2.0 * s, 1.0)),
        );
        check("ring", found, Point3::new(2.0 * c, 2.0 * s, -0.5));

        let mut topo = Topology::new();
        let turn = Mat4::rotation_z(std::f64::consts::FRAC_PI_4)
            * Mat4::rotation_y(std::f64::consts::FRAC_PI_2);
        let face = ball_less_a_cap(&mut topo, origin, turn);
        let up = turned(turn, Vec3::new(0.0, 0.0, 1.0));
        let found = ef_vertices(
            &mut topo,
            face,
            EdgeCurve::Line,
            origin - up * 4.0,
            Some(origin + up * 4.0),
        );
        check("ball", found, origin - up * 2.0);

        let mut topo = Topology::new();
        let z = Vec3::new(0.0, 0.0, 1.0);
        let at = |deg: f64, h: f64| {
            let a = deg.to_radians();
            Point3::new(2.0 * a.cos(), 2.0 * a.sin(), h)
        };
        let circle =
            |h: f64| EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, h), z, 2.0).unwrap());
        let corner = [at(0.0, 0.0), at(270.0, 0.0), at(270.0, 4.0), at(0.0, 4.0)];
        let v = corner.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
        let low = topo.add_edge(Edge::new(v[0], v[1], circle(0.0)));
        let right = topo.add_edge(Edge::new(v[1], v[2], EdgeCurve::Line));
        let high = topo.add_edge(Edge::new(v[3], v[2], circle(4.0)));
        let left = topo.add_edge(Edge::new(v[0], v[3], EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(low, true),
                    OrientedEdge::new(right, true),
                    OrientedEdge::new(high, false),
                    OrientedEdge::new(left, false),
                ],
                true,
            )
            .unwrap(),
        );
        let wall = CylindricalSurface::new(origin, z, 2.0).unwrap();
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(wall)));
        let found = ef_vertices(
            &mut topo,
            face,
            EdgeCurve::Line,
            at(315.0, 2.0) + (at(315.0, 2.0) - Point3::new(0.0, 0.0, 2.0)),
            Some(at(135.0, 2.0) + (at(135.0, 2.0) - Point3::new(0.0, 0.0, 2.0))),
        );
        check("wall", found, at(135.0, 2.0));
        assert!(misread.is_empty(), "{misread:#?}");
    }

    /// A segment along `y` at `x = -2` just under the top of the tube of a
    /// ring of radii 2 and 0.5, from `y = 0.0076` to `0.1`, lies outside the
    /// ring; it would enter it only at `y ≈ 0.0065`, before its start. No
    /// root is read off the segment, and phase EF puts no vertex on it.
    #[test]
    fn a_segment_just_outside_a_ring_has_no_root_on_its_extension() {
        use brepkit_math::mat::Mat4;
        let tol = Tolerance::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let mut topo = Topology::new();
        let (face, ring) = whole_ring(&mut topo, origin, Mat4::identity());
        let (start, end) = (
            Point3::new(-2.0, 0.0076, 0.5 - 1.1e-10),
            Point3::new(-2.0, 0.1, 0.5 - 1.1e-10),
        );
        let surface = FaceSurface::Torus(ring);
        let roots = analytic_side_roots(&EdgeCurve::Line, start, end, 0.0, 1.0, &surface, tol)
            .unwrap()
            .unwrap_or_default();
        assert!(
            roots.iter().all(|r| (0.0..=1.0).contains(&r.at().0)),
            "{roots:?}"
        );
        let found = ef_vertices(&mut topo, face, EdgeCurve::Line, start, Some(end));
        assert!(found.is_empty(), "{found:?}");
    }

    /// A segment along `x` from `-100.5` to `-99.57` through the tube of a
    /// ring of radii 100 and 1e-5 crosses it twice, at `x = -100 ± 1e-5`,
    /// 200 tolerances apart: both crossings are read, and phase EF puts a
    /// vertex at each. The ring's quartic alone, whose rounding hides the
    /// tube's inside, reads no contact there and refuses.
    #[test]
    fn a_line_through_a_thin_tube_of_a_large_ring_crosses_it_twice() {
        use brepkit_math::mat::Mat4;
        let tol = Tolerance::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let mut topo = Topology::new();
        let (face, ring) = whole_ring_of(&mut topo, origin, Mat4::identity(), (100.0, 1e-5));
        let (start, end) = (Point3::new(-100.5, 0.0, 0.0), Point3::new(-99.57, 0.0, 0.0));
        let quartic =
            RingForm::new(&EdgeCurve::Line, start, end, &ring, 1e-3 * tol.linear).unwrap();
        let surface = FaceSurface::Torus(ring);
        let alone = side_roots(
            &[&quartic],
            &EdgeCurve::Line,
            (start, end),
            (0.0, 1.0),
            &surface,
            tol,
        );
        assert!(alone.is_err(), "{alone:?}");
        let roots = analytic_side_roots(&EdgeCurve::Line, start, end, 0.0, 1.0, &surface, tol);
        let crossings = roots.as_ref().map(|r| {
            r.as_ref().map(|r| {
                r.iter()
                    .filter(|root| matches!(root, SideRoot::Crossing(..)))
                    .count()
            })
        });
        assert!(matches!(crossings, Ok(Some(2))), "{roots:?}");
        let found = ef_vertices(&mut topo, face, EdgeCurve::Line, start, Some(end));
        assert_eq!(found.len(), 2, "{found:?}");
        for (p, x) in found.iter().zip([-100.0 - 1e-5, -100.0 + 1e-5]) {
            assert!((*p - Point3::new(x, 0.0, 0.0)).length() < 1e-7, "{p:?}");
        }
    }

    /// A line along `y` resting on a wall of radius 2 about `z`, both moved
    /// a million from the origin, touches the wall at one point. Its side
    /// is unknown along the stretch where it lies within the wall's
    /// rounding, which grows with the distance from the origin, but stays
    /// far inside the tolerance there: the exact pass reads one touch, where
    /// it refused it as two crossings that could hide there.
    #[test]
    fn a_line_touching_a_wall_far_from_the_origin_touches_it_once() {
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        let tol = Tolerance::new();
        let shift = Vec3::new(1e6, -2e6, 5e5);
        let origin = Point3::new(0.0, 0.0, 0.0) + shift;
        let wall = FaceSurface::Cylinder(
            CylindricalSurface::new(origin, Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap(),
        );
        let (start, end) = (
            Point3::new(2.0, -3.1, 1.0) + shift,
            Point3::new(2.0, 2.9, 1.0) + shift,
        );
        let roots = analytic_side_roots(&EdgeCurve::Line, start, end, 0.0, 1.0, &wall, tol);
        assert!(matches!(roots, Ok(Some(_))), "{roots:?}");
        let roots = roots.unwrap().unwrap();
        assert_eq!(roots.len(), 1, "{roots:?}");
        assert!(matches!(roots[0], SideRoot::Touch(..)), "{roots:?}");
        let p = roots[0].at().1;
        assert!(
            (p - (Point3::new(2.0, 0.0, 1.0) + shift)).length() < 1e-6,
            "{p:?}"
        );
    }

    /// Tangencies whose sample scan and exact pass both see the contact,
    /// a sample landing 1e-4 from it: phase EF makes one vertex for each.
    ///
    /// - The segment along `z` at `x = -2.5` from `z = -1.0001` to `0.9999`
    ///   touches a ring of radii 2 and 0.5 at `(-2.5, 0, 0)`, with a sample
    ///   at `z = -0.0001`, 1e-8 off the ring.
    /// - The circle of radius 1 about `(3, 0, 0)` in the plane `z = 0`
    ///   touches a ball of radius 2 less a cap at `(2, 0, 0)`, with a sample
    ///   1e-4 of a radian before it.
    #[test]
    fn a_tangency_seen_by_the_scan_and_the_exact_pass_is_one_contact() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::mat::Mat4;
        use brepkit_math::vec::Vec3;
        let origin = Point3::new(0.0, 0.0, 0.0);
        let mut topo = Topology::new();
        let (face, _) = whole_ring(&mut topo, origin, Mat4::identity());
        let found = ef_vertices(
            &mut topo,
            face,
            EdgeCurve::Line,
            Point3::new(-2.5, 0.0, -1.0001),
            Some(Point3::new(-2.5, 0.0, 0.9999)),
        );
        assert_eq!(found.len(), 1, "ring: {found:?}");
        let touch = Point3::new(-2.5, 0.0, 0.0);
        assert!((found[0] - touch).length() < 1e-6, "ring: {found:?}");

        let mut topo = Topology::new();
        let face = ball_less_a_cap(&mut topo, origin, Mat4::identity());
        let circle = Circle3D::new_with_ref(
            Point3::new(3.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.0,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap();
        let start = circle.evaluate(-1e-4);
        let found = ef_vertices(&mut topo, face, EdgeCurve::Circle(circle), start, None);
        assert_eq!(found.len(), 1, "ball: {found:?}");
        let touch = Point3::new(2.0, 0.0, 0.0);
        assert!((found[0] - touch).length() < 1e-6, "ball: {found:?}");
    }

    /// A line along a ruling of a wall of radius 2, 5e-8 outside it, lies on
    /// the wall within the tolerance along its whole length: phase EF makes
    /// no vertex on it and reads it as one stretch on the face.
    #[test]
    fn a_line_along_a_walls_ruling_is_one_stretch() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let z = Vec3::new(0.0, 0.0, 1.0);
        let at = |deg: f64, h: f64| {
            let a = deg.to_radians();
            Point3::new(2.0 * a.cos(), 2.0 * a.sin(), h)
        };
        let circle =
            |h: f64| EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, h), z, 2.0).unwrap());
        let mut topo = Topology::new();
        let corner = [at(0.0, 0.0), at(270.0, 0.0), at(270.0, 4.0), at(0.0, 4.0)];
        let v = corner.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
        let low = topo.add_edge(Edge::new(v[0], v[1], circle(0.0)));
        let right = topo.add_edge(Edge::new(v[1], v[2], EdgeCurve::Line));
        let high = topo.add_edge(Edge::new(v[3], v[2], circle(4.0)));
        let left = topo.add_edge(Edge::new(v[0], v[3], EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(low, true),
                    OrientedEdge::new(right, true),
                    OrientedEdge::new(high, false),
                    OrientedEdge::new(left, false),
                ],
                true,
            )
            .unwrap(),
        );
        let wall = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z, 2.0).unwrap();
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(wall)));
        let out = Vec3::new(-1.0, 1.0, 0.0) * (std::f64::consts::FRAC_1_SQRT_2 * (2.0 + 5e-8));
        let (a, b) = (
            topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 1.0) + out, 1e-7)),
            topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 3.0) + out, 1e-7)),
        );
        let edge = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
        let mut arena = GfaArena::new();
        check_edge_face_pairs(
            &mut topo,
            &[edge],
            (&[], &[]),
            &[face],
            &[HashSet::new()],
            Tolerance::new(),
            &mut arena,
        )
        .unwrap();
        let ef = &arena.interference.ef;
        assert_eq!(ef.len(), 1, "{ef:?}");
        assert!(
            matches!(
                ef[0],
                Interference::EF {
                    new_vertex: None,
                    ..
                }
            ),
            "{ef:?}"
        );
    }

    /// A unit circle about the origin tilted 0.4 of a radian about `x`, and
    /// the same circle stored with radius 1e-12 on axes 1e12 long, which
    /// give the same point at each parameter. Over `[0.3, 0.3 + 2π]` each
    /// meets a ring of radii 1 and 0.1, a ball of radius 1 about
    /// `(0.3, 0, 0)` and a wall of radius 0.7 about `z` through
    /// `(0.5, 0, 0)` at the same parameters.
    #[test]
    fn a_circle_on_scaled_axes_meets_surfaces_as_the_unit_circle_does() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::{CylindricalSurface, SphericalSurface, ToroidalSurface};
        use brepkit_math::vec::Vec3;
        let tol = Tolerance::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let (sin, cos) = 0.4_f64.sin_cos();
        let normal = Vec3::new(0.0, -sin, cos);
        let unit = Circle3D::new_with_ref(origin, normal, 1.0, Vec3::new(1.0, 0.0, 0.0)).unwrap();
        let scaled = Circle3D::with_axes(
            origin,
            unit.normal(),
            1e-12,
            unit.u_axis() * 1e12,
            unit.v_axis() * 1e12,
        )
        .unwrap();
        for k in 0..8_u32 {
            let t = f64::from(k);
            assert!((unit.evaluate(t) - scaled.evaluate(t)).length() < 1e-12);
        }
        let (t0, t1) = (0.3, 0.3 + std::f64::consts::TAU);
        let mut misread = Vec::new();
        for (what, surface, count) in [
            (
                "ring",
                FaceSurface::Torus(ToroidalSurface::new(origin, 1.0, 0.1).unwrap()),
                4,
            ),
            (
                "ball",
                FaceSurface::Sphere(
                    SphericalSurface::new(Point3::new(0.3, 0.0, 0.0), 1.0).unwrap(),
                ),
                2,
            ),
            (
                "wall",
                FaceSurface::Cylinder(
                    CylindricalSurface::new(
                        Point3::new(0.5, 0.0, 0.0),
                        Vec3::new(0.0, 0.0, 1.0),
                        0.7,
                    )
                    .unwrap(),
                ),
                2,
            ),
        ] {
            let read = |c: &Circle3D| {
                let curve = EdgeCurve::Circle(c.clone());
                let start = c.evaluate(t0);
                analytic_side_roots(&curve, start, start, t0, t1, &surface, tol)
                    .unwrap()
                    .map(|roots| roots.iter().map(|r| r.at().0).collect::<Vec<_>>())
            };
            let (a, b) = (read(&unit), read(&scaled));
            let same = matches!((&a, &b), (Some(a), Some(b)) if a.len() == count
                && b.len() == count
                && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9));
            if !same {
                misread.push(format!("{what}: unit {a:?}, scaled {b:?}"));
            }
        }
        assert!(misread.is_empty(), "{misread:#?}");
    }

    /// The patch of a wall of radius 2 about `z` from angle 0 to 270 degrees
    /// and height 0 to 4.
    fn wall_patch(topo: &mut Topology) -> FaceId {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let z = Vec3::new(0.0, 0.0, 1.0);
        let at = |deg: f64, h: f64| {
            let a = deg.to_radians();
            Point3::new(2.0 * a.cos(), 2.0 * a.sin(), h)
        };
        let circle =
            |h: f64| EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, h), z, 2.0).unwrap());
        let corner = [at(0.0, 0.0), at(270.0, 0.0), at(270.0, 4.0), at(0.0, 4.0)];
        let v = corner.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
        let low = topo.add_edge(Edge::new(v[0], v[1], circle(0.0)));
        let right = topo.add_edge(Edge::new(v[1], v[2], EdgeCurve::Line));
        let high = topo.add_edge(Edge::new(v[3], v[2], circle(4.0)));
        let left = topo.add_edge(Edge::new(v[0], v[3], EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(low, true),
                    OrientedEdge::new(right, true),
                    OrientedEdge::new(high, false),
                    OrientedEdge::new(left, false),
                ],
                true,
            )
            .unwrap(),
        );
        let wall = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z, 2.0).unwrap();
        topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(wall)))
    }

    /// Segments that pass a surface at a gap of 5e-8, inside the tolerance,
    /// without reaching it, each touch it once: along `y` past a ball of
    /// radius 2 at `(2, 0, 0)`, along `y` past a wall of radius 2 at
    /// `(-2, 0, 2)`, and along `z` past a ring of radii 2 and 0.5 at
    /// `(-2.5, 0, 0)`. At a gap of 2e-7 none touches.
    #[test]
    fn a_segment_passing_within_the_tolerance_touches_once() {
        use brepkit_math::mat::Mat4;
        use brepkit_math::vec::Vec3;
        let origin = Point3::new(0.0, 0.0, 0.0);
        let mut misread = Vec::new();
        for gap in [5e-8, 2e-7] {
            let want = usize::from(gap < 1e-7);
            for what in ["ball", "wall", "ring"] {
                let mut topo = Topology::new();
                let (face, touch, along) = match what {
                    "ball" => (
                        ball_less_a_cap(&mut topo, origin, Mat4::identity()),
                        Point3::new(2.0 + gap, 0.0, 0.0),
                        Vec3::new(0.0, 1.0, 0.0),
                    ),
                    "wall" => (
                        wall_patch(&mut topo),
                        Point3::new(-2.0 - gap, 0.0, 2.0),
                        Vec3::new(0.0, 1.0, 0.0),
                    ),
                    _ => (
                        whole_ring(&mut topo, origin, Mat4::identity()).0,
                        Point3::new(-2.5 - gap, 0.0, 0.0),
                        Vec3::new(0.0, 0.0, 1.0),
                    ),
                };
                let found = ef_vertices(
                    &mut topo,
                    face,
                    EdgeCurve::Line,
                    touch - along * 1.01,
                    Some(touch + along * 0.99),
                );
                let near = found.iter().all(|&p| (p - touch).length() < 1e-6);
                if found.len() != want || !near {
                    misread.push(format!("{what} at {gap}: {found:?}"));
                }
            }
        }
        assert!(misread.is_empty(), "{misread:#?}");
    }

    /// An ellipse of semi-axes `1 + 1.1e-7` and `1 + 5e-8` about the centre
    /// of a unit ball in its plane stays within 1.1e-7 of the ball, and
    /// comes within 5e-8 of it twice, at angles π/2 and 3π/2: the exact pass
    /// reads both touches. So do the same ellipse about the axis of a unit
    /// wall, across it, and about the centre of a ring's tube of radius 0.5
    /// in the plane through the ring's axis, its semi-axes 0.5 more.
    #[test]
    fn a_curve_twice_within_the_tolerance_touches_twice() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::surfaces::{CylindricalSurface, SphericalSurface, ToroidalSurface};
        use brepkit_math::vec::Vec3;
        let tol = Tolerance::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let mut misread = Vec::new();
        for (what, surface, centre, normal, across, size) in [
            (
                "ball",
                FaceSurface::Sphere(SphericalSurface::new(origin, 1.0).unwrap()),
                origin,
                z,
                x,
                1.0,
            ),
            (
                "wall",
                FaceSurface::Cylinder(CylindricalSurface::new(origin, z, 1.0).unwrap()),
                origin,
                z,
                x,
                1.0,
            ),
            (
                "ring",
                FaceSurface::Torus(ToroidalSurface::new(origin, 2.0, 0.5).unwrap()),
                Point3::new(2.0, 0.0, 0.0),
                y,
                x,
                0.5,
            ),
        ] {
            let ellipse =
                Ellipse3D::new_with_ref(centre, normal, size + 1.1e-7, size + 5e-8, across)
                    .unwrap();
            let curve = EdgeCurve::Ellipse(ellipse.clone());
            let (t0, t1) = (0.0, std::f64::consts::TAU);
            let start = ellipse.evaluate(t0);
            let roots = analytic_side_roots(&curve, start, start, t0, t1, &surface, tol);
            let found: Vec<f64> = roots
                .as_ref()
                .ok()
                .and_then(Option::as_ref)
                .map(|r| r.iter().map(|root| root.at().0).collect())
                .unwrap_or_default();
            let want = [
                std::f64::consts::FRAC_PI_2,
                3.0 * std::f64::consts::FRAC_PI_2,
            ];
            let held =
                found.len() == 2 && found.iter().zip(want).all(|(t, w)| (t - w).abs() < 1e-3);
            if !held {
                misread.push(format!("{what}: {roots:?}"));
            }
        }
        assert!(misread.is_empty(), "{misread:#?}");
    }

    /// Lines through a curved face along its normal, at a point of its
    /// surface 2e-7, 5e-7 and 9e-7 from one of its wires: past the
    /// tolerance of the wire, so no edge-edge contact stands for them, and
    /// within ten tolerances. Inside the face each crosses it at that point;
    /// outside it, none does. The faces: a ball of radius 2 less the cap
    /// above height 1.9, near the cap's circle; a wall of radius 2 from 0 to
    /// 270 degrees, near its foot at 135 degrees; and the patch of a ring
    /// of radii 2 and 0.5 from ring angle 0.3 to 0.6 and tube angle 1.2 to
    /// 1.9, near its arc at tube angle 1.9.
    #[test]
    fn a_crossing_near_a_wire_is_kept_inside_the_face_and_dropped_outside() {
        use brepkit_math::mat::Mat4;
        use brepkit_math::surfaces::{SphericalSurface, ToroidalSurface};
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let origin = Point3::new(0.0, 0.0, 0.0);
        let mut misread = Vec::new();
        for gap in [2e-7, 5e-7, 9e-7] {
            for inside in [true, false] {
                let way = if inside { 1.0 } else { -1.0 };
                // The ball: the cap's circle lies at polar angle acos(0.95);
                // a step of `gap` along a meridian is `gap / 2` of a radian.
                let mut topo = Topology::new();
                let face = ball_less_a_cap(&mut topo, origin, Mat4::identity());
                let ball = SphericalSurface::new(origin, 2.0).unwrap();
                let polar = 0.95_f64.acos() + way * gap / 2.0;
                let at = ball.evaluate(0.7, std::f64::consts::FRAC_PI_2 - polar);
                let normal = (at - origin) * 0.5;
                let found = ef_vertices(
                    &mut topo,
                    face,
                    EdgeCurve::Line,
                    at + normal * 0.31,
                    Some(at - normal * 0.27),
                );
                misread.push(("ball", gap, inside, found, at));

                // The wall: its foot lies at height 0.
                let mut topo = Topology::new();
                let face = wall_patch(&mut topo);
                let a = 135.0_f64.to_radians();
                let at = Point3::new(2.0 * a.cos(), 2.0 * a.sin(), way * gap);
                let out = brepkit_math::vec::Vec3::new(a.cos(), a.sin(), 0.0);
                let found = ef_vertices(
                    &mut topo,
                    face,
                    EdgeCurve::Line,
                    at + out * 0.31,
                    Some(at - out * 0.27),
                );
                misread.push(("wall", gap, inside, found, at));

                // The ring patch: a step of `gap` along the tube is `gap / r`
                // of a radian of tube angle.
                let mut topo = Topology::new();
                let ring = ToroidalSurface::new(origin, 2.0, 0.5).unwrap();
                let window = ring_window(&mut topo, &ring, (0.3, 0.6), (1.2, 1.9), false);
                let edges: Vec<OrientedEdge> = topo
                    .wire(window)
                    .unwrap()
                    .edges()
                    .iter()
                    .rev()
                    .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
                    .collect();
                let outer = topo.add_wire(Wire::new(edges, true).unwrap());
                let face =
                    topo.add_face(Face::new(outer, vec![], FaceSurface::Torus(ring.clone())));
                let v = 1.9 - way * gap / 0.5;
                let (at, normal) = (ring.evaluate(0.45, v), ring.normal(0.45, v));
                let found = ef_vertices(
                    &mut topo,
                    face,
                    EdgeCurve::Line,
                    at + normal * 0.31,
                    Some(at - normal * 0.27),
                );
                misread.push(("ring", gap, inside, found, at));
            }
        }
        misread.retain(|(_, _, inside, found, at)| {
            let want = usize::from(*inside);
            found.len() != want || found.iter().any(|p| (*p - *at).length() > 1e-8)
        });
        assert!(misread.is_empty(), "{misread:#?}");
    }

    /// The boxes phase EF holds faces in hold every point the surfaces'
    /// evaluators return over the faces, read densely, in a turned pose at
    /// the origin, a million from it and ten billion from it: a ball less a
    /// cap, a whole ring, a slender cone's tip, and a B-spline sheet cut to
    /// its pcurves' square and whole. Each box grows by roundings of the
    /// size of the terms its surface's evaluator sums, past which an
    /// evaluated point can stand.
    #[test]
    fn face_boxes_hold_the_evaluated_surface_far_from_the_origin() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::mat::Mat4;
        use brepkit_math::surfaces::{ConicalSurface, SphericalSurface};
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let tol = Tolerance::new();
        let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1) * Mat4::rotation_y(0.3);
        let grid = |n: u32, f: &mut dyn FnMut(f64, f64)| {
            for i in 0..=n {
                for j in 0..=n {
                    f(f64::from(i) / f64::from(n), f64::from(j) / f64::from(n));
                }
            }
        };
        let mut misread = Vec::new();
        for off in [0.0, 1e6, 1e10] {
            let shift = Vec3::new(off * 1.3, -2.1 * off, 0.57 * off);
            let centre = Point3::new(0.1, 0.2, 0.3) + shift;
            let mut check = |what: &str, held: Aabb3, p: Point3| {
                if !held.contains_point(p) {
                    misread.push(format!("{what} at {off:e}: {p:?} off {held:?}"));
                }
            };

            let mut topo = Topology::new();
            let face = ball_less_a_cap(&mut topo, centre, turn);
            let held = build_face_containment(&topo, face, tol).unwrap().bbox;
            let ball = SphericalSurface::new(centre, 2.0).unwrap();
            let up = turned(turn, Vec3::new(0.0, 0.0, 1.0));
            grid(360, &mut |a, b| {
                let p = ball.evaluate(
                    std::f64::consts::TAU * a,
                    std::f64::consts::PI.madd(b, -std::f64::consts::FRAC_PI_2),
                );
                if (p - centre).dot(up) <= 1.9 {
                    check("ball", held, p);
                }
            });

            let mut topo = Topology::new();
            let (face, ring) = whole_ring(&mut topo, centre, turn);
            let held = build_face_containment(&topo, face, tol).unwrap().bbox;
            grid(360, &mut |a, b| {
                let p = ring.evaluate(std::f64::consts::TAU * a, std::f64::consts::TAU * b);
                check("ring", held, p);
            });

            let mut topo = Topology::new();
            let angle = std::f64::consts::FRAC_PI_2 - 0.1;
            let axis = turned(turn, Vec3::new(0.0, 0.0, -1.0));
            let cone = ConicalSurface::new(centre - axis * 10.0, axis, angle).unwrap();
            let base = 10.0 * angle.cos() / angle.sin();
            let rim = Circle3D::new(centre, axis, base).unwrap();
            let v = topo.add_vertex(Vertex::new(rim.evaluate(0.0), 1e-7));
            let e = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(rim.clone())));
            let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap());
            let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cone(cone.clone())));
            let held = build_face_containment(&topo, face, tol).unwrap().bbox;
            let v_base = cone.project_point(rim.evaluate(0.0)).1;
            grid(360, &mut |a, b| {
                check(
                    "cone",
                    held,
                    cone.evaluate(std::f64::consts::TAU * a, v_base * b),
                );
            });

            for shifted in [0.0, 0.05] {
                let mut topo = Topology::new();
                let (face, surface) = bumped_sheet_at(&mut topo, shifted, shift);
                let held = build_face_containment(&topo, face, tol).unwrap().bbox;
                let what = if shifted > 0.0 {
                    "whole sheet"
                } else {
                    "cut sheet"
                };
                grid(400, &mut |a, b| {
                    check(
                        what,
                        held,
                        surface.evaluate(0.8f64.madd(a, 0.1), 0.8f64.madd(b, 0.1)),
                    );
                });
            }
        }
        assert!(
            misread.is_empty(),
            "{} misses: {:#?}",
            misread.len(),
            &misread[..misread.len().min(5)]
        );
    }

    /// A flat bilinear sheet whose control points stand at `x = ±1e12`, so
    /// that `x = 2e12 (u - 0.5)`, and its face cut by pcurves to `u` from
    /// `0.5 + 2^-40` to `0.5 + 2^-38` and `v` from 0.25 to 0.75, near
    /// `x` from 1.8 to 7.3. The evaluator reads `x` with the rounding of the
    /// control points' size, 1e12, far past the size of the face's own
    /// coordinates: the face's box holds every point it returns over the
    /// face, and a line across the face finds its crossing.
    #[test]
    fn a_face_cut_from_a_far_reaching_sheet_holds_its_evaluated_points() {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Point2;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let tol = Tolerance::new();
        let rows = vec![
            vec![Point3::new(-1e12, 0.0, 0.0), Point3::new(-1e12, 1.0, 0.0)],
            vec![Point3::new(1e12, 0.0, 0.0), Point3::new(1e12, 1.0, 0.0)],
        ];
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let sheet =
            NurbsSurface::new(1, 1, knots.clone(), knots, rows, vec![vec![1.0; 2]; 2]).unwrap();
        let (u0, u1) = (0.5 + 2f64.powi(-40), 0.5 + 2f64.powi(-38));
        let corners = [(u0, 0.25), (u1, 0.25), (u1, 0.75), (u0, 0.75)];
        let mut topo = Topology::new();
        let v = corners.map(|(u, w)| topo.add_vertex(Vertex::new(sheet.evaluate(u, w), 1e-7)));
        let mut sides = Vec::new();
        let mut lines = Vec::new();
        for k in 0..4 {
            let (a, b) = (corners[k], corners[(k + 1) % 4]);
            let e = topo.add_edge(Edge::new(v[k], v[(k + 1) % 4], EdgeCurve::Line));
            sides.push(OrientedEdge::new(e, true));
            let (from, to) = (Point2::new(a.0, a.1), Point2::new(b.0, b.1));
            let line = Line2D::new(from, to - from).unwrap();
            lines.push((
                e,
                PCurve::new(Curve2D::Line(line), 0.0, (to - from).length()),
            ));
        }
        let wire = topo.add_wire(Wire::new(sides, true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(sheet.clone())));
        for (e, pcurve) in lines {
            topo.pcurves_mut().set(e, face, pcurve);
        }
        let held = build_face_containment(&topo, face, tol).unwrap().bbox;
        let mut worst = 0.0_f64;
        for i in 0..=256_u32 {
            for j in 0..=8_u32 {
                let p = sheet.evaluate(
                    (u1 - u0).madd(f64::from(i) / 256.0, u0),
                    0.5f64.madd(f64::from(j) / 8.0, 0.25),
                );
                let gap = |x: f64, lo: f64, hi: f64| (lo - x).max(x - hi).max(0.0);
                worst = worst.max(gap(p.x(), held.min.x(), held.max.x()));
            }
        }
        assert!(worst == 0.0, "points stand {worst} past {held:?}");
        let at = sheet.evaluate(u0 + 1e-9 * 2f64.powi(-40), 0.5);
        let found = ef_vertices(
            &mut topo,
            face,
            EdgeCurve::Line,
            at + brepkit_math::vec::Vec3::new(0.0, 0.0, 1.0),
            Some(at - brepkit_math::vec::Vec3::new(0.0, 0.0, 1.0)),
        );
        assert_eq!(found.len(), 1, "{found:?}");
    }

    /// Strips of width 2 and height 2 near the origin on a cylinder of
    /// radius 1e12 whose axis stands 1e12 from them, on a turned axis, each
    /// on the rims' greatest `x`. The evaluator sums the axis's origin and
    /// the radius along the frame, terms of size 1e12 that cancel, so it
    /// reads a strip with their rounding: each strip's box holds every
    /// point the evaluator returns over the strip.
    #[test]
    fn a_small_strip_of_a_vast_wall_holds_its_evaluated_points() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::mat::Mat4;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let tol = Tolerance::new();
        let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1) * Mat4::rotation_y(0.3);
        let axis = turned(turn, Vec3::new(0.0, 0.0, 1.0));
        let out = (Vec3::new(1.0, 0.0, 0.0) - axis * axis.x())
            .normalize()
            .unwrap();
        let big = 1e12;
        let mut worst = 0.0_f64;
        for k in 0..16_u32 {
            let k = f64::from(k);
            let top = Point3::new(
                0.37f64.madd(k, 0.1),
                0.11f64.madd(-k, 0.2),
                0.05f64.madd(k, 0.3),
            );
            let wall = CylindricalSurface::new(top - out * big, axis, big).unwrap();
            let (u0, v0) = wall.project_point(top);
            let a = 1.0 / big;
            let corners = [
                (u0 - a, v0 - 1.0),
                (u0 + a, v0 - 1.0),
                (u0 + a, v0 + 1.0),
                (u0 - a, v0 + 1.0),
            ];
            let mut topo = Topology::new();
            let v = corners.map(|(u, h)| topo.add_vertex(Vertex::new(wall.evaluate(u, h), 1e-7)));
            let arc = |h: f64| {
                EdgeCurve::Circle(Circle3D::new(wall.origin() + axis * h, axis, big).unwrap())
            };
            let low = topo.add_edge(Edge::new(v[0], v[1], arc(v0 - 1.0)));
            let right = topo.add_edge(Edge::new(v[1], v[2], EdgeCurve::Line));
            let high = topo.add_edge(Edge::new(v[3], v[2], arc(v0 + 1.0)));
            let left = topo.add_edge(Edge::new(v[3], v[0], EdgeCurve::Line));
            let sides = vec![
                OrientedEdge::new(low, true),
                OrientedEdge::new(right, true),
                OrientedEdge::new(high, false),
                OrientedEdge::new(left, true),
            ];
            let wire = topo.add_wire(Wire::new(sides, true).unwrap());
            let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(wall.clone())));
            let held = build_face_containment(&topo, face, tol).unwrap().bbox;
            for i in 0..=256_u32 {
                for j in 0..=64_u32 {
                    let p = wall.evaluate(
                        (2.0 * a).madd(f64::from(i) / 256.0, u0 - a),
                        2.0f64.madd(f64::from(j) / 64.0, v0 - 1.0),
                    );
                    let gap = |x: f64, lo: f64, hi: f64| (lo - x).max(x - hi).max(0.0);
                    worst = worst
                        .max(gap(p.x(), held.min.x(), held.max.x()))
                        .max(gap(p.y(), held.min.y(), held.max.y()))
                        .max(gap(p.z(), held.min.z(), held.max.z()));
                }
            }
        }
        assert!(worst == 0.0, "points stand {worst} past their boxes");
    }

    /// A circle a constant distance off a surface: about the centre of a
    /// unit ball in a turned plane through it, and of a ball of radius 2 in
    /// its equator's plane, about the axis of a wall of radius 2, and a
    /// ring's core circle moved along its axis by the
    /// tube's radius and that distance. At 1.5e-7 off, outside or inside,
    /// the circle keeps clear of the surface by more than the tolerance and
    /// meets it nowhere. At 5e-8 off it lies within the tolerance along its
    /// whole length, one contact stretch that reaches its ends, whose
    /// contact is its vertex's. The exact pass reads neither as an error,
    /// and phase EF puts no vertex on either.
    #[test]
    fn a_circle_a_constant_distance_off_a_surface_is_clear_or_one_stretch() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::mat::Mat4;
        use brepkit_math::surfaces::SphericalSurface;
        use brepkit_math::vec::Vec3;
        let tol = Tolerance::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let z = Vec3::new(0.0, 0.0, 1.0);
        let mut misread = Vec::new();
        for gap in [1.5e-7, -1.5e-7, 5e-8, -5e-8] {
            let unit = Circle3D::new(origin, Vec3::new(0.3, -0.5, 0.8), 1.0 + gap).unwrap();
            let start = unit.evaluate(0.0);
            let roots = analytic_side_roots(
                &EdgeCurve::Circle(unit),
                start,
                start,
                0.0,
                std::f64::consts::TAU,
                &FaceSurface::Sphere(SphericalSurface::new(origin, 1.0).unwrap()),
                tol,
            );
            if !matches!(&roots, Ok(Some(r)) if r.is_empty()) {
                misread.push(format!("unit ball at {gap}: {roots:?}"));
            }
            for what in ["ball", "wall", "ring"] {
                let mut topo = Topology::new();
                let (face, circle) = match what {
                    "ball" => (
                        ball_less_a_cap(&mut topo, origin, Mat4::identity()),
                        Circle3D::new(origin, z, 2.0 + gap).unwrap(),
                    ),
                    "wall" => (
                        wall_patch(&mut topo),
                        Circle3D::new(Point3::new(0.0, 0.0, 2.0), z, 2.0 + gap).unwrap(),
                    ),
                    _ => (
                        whole_ring_of(&mut topo, origin, Mat4::identity(), (2.0, 0.5)).0,
                        Circle3D::new(Point3::new(0.0, 0.0, 0.5 + gap), z, 2.0).unwrap(),
                    ),
                };
                let surface = topo.face(face).unwrap().surface().clone();
                let curve = EdgeCurve::Circle(circle.clone());
                let start = circle.evaluate(0.0);
                let roots = analytic_side_roots(
                    &curve,
                    start,
                    start,
                    0.0,
                    std::f64::consts::TAU,
                    &surface,
                    tol,
                );
                if !matches!(&roots, Ok(Some(r)) if r.is_empty()) {
                    misread.push(format!("{what} at {gap}: {roots:?}"));
                }
                let a = topo.add_vertex(Vertex::new(start, 1e-7));
                let edge = topo.add_edge(brepkit_topology::edge::Edge::new(a, a, curve));
                let mut arena = GfaArena::new();
                let ran = check_edge_face_pairs(
                    &mut topo,
                    &[edge],
                    (&[], &[]),
                    &[face],
                    &[HashSet::new()],
                    tol,
                    &mut arena,
                );
                let made = arena
                    .interference
                    .ef
                    .iter()
                    .filter(|i| {
                        matches!(
                            i,
                            Interference::EF {
                                new_vertex: Some(_),
                                ..
                            }
                        )
                    })
                    .count();
                if ran.is_err() || made > 0 {
                    misread.push(format!("{what} at {gap} in EF: {ran:?}, {made} vertices"));
                }
            }
        }
        assert!(misread.is_empty(), "{misread:#?}");
    }

    /// A plane face bounded by the lower half of an ellipse of semi-axes 1
    /// and 1e-3, cut short `0.02` before the end of its longer axis, and
    /// three lines back round a unit square below it, with vertices of
    /// tolerance 1e-4. A point on the upper
    /// half at angle `0.03` has its nearest place on the whole ellipse
    /// there, outside the arc, and another inside it at angle `-0.03`, 6e-5
    /// off: it lies near the arc, though 2.6e-4 from the arc's ends. Points
    /// 2e-4 farther up, or across from the arc's middle, do not.
    #[test]
    fn a_point_near_a_thin_elliptic_arc_away_from_its_ends_is_near_it() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let tol = Tolerance::new();
        let (x, z) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        let thin = Ellipse3D::new_with_ref(Point3::new(0.0, 0.0, 0.0), z, 1.0, 1e-3, x).unwrap();
        let (from, to) = (std::f64::consts::PI, std::f64::consts::TAU - 0.02);
        let mut topo = Topology::new();
        let a = topo.add_vertex(Vertex::new(thin.evaluate(from), 1e-4));
        let b = topo.add_vertex(Vertex::new(thin.evaluate(to), 1e-4));
        let c = topo.add_vertex(Vertex::new(Point3::new(1.0, -1.0, 0.0), 1e-7));
        let d = topo.add_vertex(Vertex::new(Point3::new(-1.0, -1.0, 0.0), 1e-7));
        let arc = topo.add_edge(Edge::new(a, b, EdgeCurve::Ellipse(thin.clone())));
        let lines = [(b, c), (c, d), (d, a)]
            .map(|(p, q)| OrientedEdge::new(topo.add_edge(Edge::new(p, q, EdgeCurve::Line)), true));
        let mut sides = vec![OrientedEdge::new(arc, true)];
        sides.extend(lines);
        let wire = topo.add_wire(Wire::new(sides, true).unwrap());
        let face = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane { normal: z, d: 0.0 },
        ));
        let up = Vec3::new(0.0, 1.0, 0.0);
        let at = thin.evaluate(0.03);
        assert_eq!(near_an_edge(&topo, face, at, tol), Some(true));
        assert_eq!(near_an_edge(&topo, face, at + up * 2e-4, tol), Some(false));
        assert_eq!(
            near_an_edge(&topo, face, thin.evaluate(std::f64::consts::FRAC_PI_2), tol),
            Some(false)
        );
    }

    /// An ellipse about the axis of a unit wall, of semi-axes `1 + 3e-8`
    /// and `1 - 3e-8`, its centre moved along its longer axis by 4e-8 to
    /// 7e-8. Its distance from the wall, about `3e-8 cos 2t + shift cos t`,
    /// stays within the tolerance all round: it crosses the wall twice, and
    /// between the crossings, inside, comes nearest the wall again at
    /// `t = π`, 3e-8 or less off it. That stretch within the tolerance
    /// reaches both crossings and is their contact: from any start, the
    /// exact pass reads the two crossings and no touch.
    #[test]
    fn a_stretch_within_the_tolerance_between_crossings_is_theirs() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        let tol = Tolerance::new();
        let z = Vec3::new(0.0, 0.0, 1.0);
        let wall = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z, 1.0).unwrap(),
        );
        let mut misread = Vec::new();
        for shift in [4e-8, 5e-8, 6e-8, 7e-8] {
            let el = Ellipse3D::new_with_ref(
                Point3::new(0.0, shift, 0.0),
                z,
                1.0 + 3e-8,
                1.0 - 3e-8,
                Vec3::new(0.0, 1.0, 0.0),
            )
            .unwrap();
            let curve = EdgeCurve::Ellipse(el.clone());
            for lo in [0.0, 1.0, 2.5, 4.0] {
                let start = el.evaluate(lo);
                let roots = analytic_side_roots(
                    &curve,
                    start,
                    start,
                    lo,
                    lo + std::f64::consts::TAU,
                    &wall,
                    tol,
                );
                let crossings = roots.as_ref().ok().and_then(Option::as_ref).map(|r| {
                    r.iter()
                        .all(|root| matches!(root, SideRoot::Crossing(..)))
                        .then_some(r.len())
                });
                if crossings != Some(Some(2)) {
                    misread.push(format!("shift {shift} from {lo}: {roots:?}"));
                }
            }
        }
        assert!(misread.is_empty(), "{misread:#?}");
    }

    /// A unit sheet in the plane `z = 0` with a face bounded by an ellipse
    /// pcurve about `(0.5, 0.5)`, stored, as data read from a file can
    /// store it, with its first semi-axis 0.1 along `u` shorter than its
    /// second, 0.4 along `v`: the face reaches `v = 0.9`. A load refuses
    /// that order, and the face's box still holds all of it, and a line
    /// through `(0.5, 0.8)` crosses it there.
    #[test]
    fn a_face_bounded_by_an_ellipse_stored_short_axis_first_is_boxed_whole() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::curves2d::{Curve2D, Ellipse2D};
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::{Point2, Vec3};
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let tol = Tolerance::new();
        let rows = vec![
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 1.0, 0.0)],
            vec![Point3::new(1.0, 0.0, 0.0), Point3::new(1.0, 1.0, 0.0)],
        ];
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let sheet =
            NurbsSurface::new(1, 1, knots.clone(), knots, rows, vec![vec![1.0; 2]; 2]).unwrap();
        let mut stored =
            serde_json::to_value(Ellipse2D::new(Point2::new(0.5, 0.5), 0.4, 0.1, 0.0).unwrap())
                .unwrap();
        let long = stored["semi_major"].take();
        stored["semi_major"] = stored["semi_minor"].take();
        stored["semi_minor"] = long;
        let flat: Ellipse2D = serde_json::from_value(stored).unwrap();
        assert!(flat.semi_minor() > flat.semi_major());
        let pcurve = Curve2D::Ellipse(flat);
        assert!(!pcurve.is_well_formed());
        let z = Vec3::new(0.0, 0.0, 1.0);
        let rim = Ellipse3D::new_with_ref(
            Point3::new(0.5, 0.5, 0.0),
            z,
            0.4,
            0.1,
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap();
        let mut topo = Topology::new();
        let v = topo.add_vertex(Vertex::new(Point3::new(0.6, 0.5, 0.0), 1e-7));
        let e = topo.add_edge(Edge::new(v, v, EdgeCurve::Ellipse(rim)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(sheet)));
        topo.pcurves_mut()
            .set(e, face, PCurve::new(pcurve, 0.0, std::f64::consts::TAU));
        let held = build_face_containment(&topo, face, tol).unwrap().bbox;
        assert!(held.max.y() >= 0.9, "{held:?}");
        let at = Point3::new(0.5, 0.8, 0.0);
        let found = ef_vertices(&mut topo, face, EdgeCurve::Line, at + z, Some(at - z));
        assert!(
            found.len() == 1 && (found[0] - at).length() < 1e-7,
            "{found:?}"
        );
    }

    /// An ellipse stored with its first semi-axis 1 along `x` shorter than
    /// its second, 3 along `y`, and its twin stored long axis first: 3
    /// along `y` and 1 along `-x`, the same curve a quarter turn on. Each
    /// meets a ball of radius 2 less a cap at the same points, in the plane
    /// `z = 0.3`, and a wall of radius 2 that spans 270 degrees at the same
    /// points, in the plane `z = 2`: four on the ball, three on the wall.
    #[test]
    fn an_ellipse_stored_short_axis_first_meets_surfaces_as_its_twin_does() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::mat::Mat4;
        use brepkit_math::vec::Vec3;
        let origin = Point3::new(0.0, 0.0, 0.0);
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let mut misread = Vec::new();
        for (what, height, want) in [("ball", 0.3, 4), ("wall", 2.0, 3)] {
            let centre = Point3::new(0.0, 0.0, height);
            let short_first = Ellipse3D::with_axes(centre, z, 1.0, 3.0, x, y).unwrap();
            let long_first = Ellipse3D::with_axes(centre, z, 3.0, 1.0, y, -x).unwrap();
            let mut sets = Vec::new();
            for el in [short_first, long_first] {
                let mut topo = Topology::new();
                let face = if what == "ball" {
                    ball_less_a_cap(&mut topo, origin, Mat4::identity())
                } else {
                    wall_patch(&mut topo)
                };
                let start = el.evaluate(0.0);
                let mut found = ef_vertices(&mut topo, face, EdgeCurve::Ellipse(el), start, None);
                found.sort_by(|p, q| p.x().total_cmp(&q.x()).then(p.y().total_cmp(&q.y())));
                sets.push(found);
            }
            let same = sets[0].len() == sets[1].len()
                && sets[0]
                    .iter()
                    .zip(&sets[1])
                    .all(|(p, q)| (*p - *q).length() < 1e-7);
            if sets[0].len() != want || !same {
                misread.push(format!("{what}: {sets:?}"));
            }
        }
        assert!(misread.is_empty(), "{misread:#?}");
    }

    /// Tubes of degree 3 and 5 round an octagon, upright and turned, at the
    /// origin and 1e6 to 1e11 from it in six directions, whose rows are a
    /// B-spline on uniform knots, not clamped. The last rows repeat the
    /// first moved so that the blend at each end of the domain, `(1, 4, 1)
    /// / 6` or `(1, 26, 66, 26, 1) / 120`, cancels the moves: each tube closes
    /// on itself exactly, with a crease along the seam, though its two sides
    /// are blends of other control points, rounded otherwise. Each face is
    /// the tube less a small patch, and its box holds the whole tube.
    #[test]
    fn tubes_closed_exactly_far_from_the_origin_are_boxed_whole() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::curves2d::{Circle2D, Curve2D};
        use brepkit_math::mat::Mat4;
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::{Point2, Vec3};
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::pcurve::PCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let turned = Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1) * Mat4::rotation_y(0.3);
        let d = Vec3::new(0.25, 0.125, -0.125);
        let mut misread = Vec::new();
        for (upright, degree, off, dir) in [true, false].into_iter().flat_map(|upright| {
            [3_usize, 5].into_iter().flat_map(move |degree| {
                [0.0, 1e6, 7e9, 1e10, 2.3e10, 1e11]
                    .into_iter()
                    .flat_map(move |off| (0..6_u32).map(move |dir| (upright, degree, off, dir)))
            })
        }) {
            let k = f64::from(dir);
            let shift = Vec3::new(
                off * 0.37f64.madd(k, 1.0),
                -off * 0.21f64.madd(k, 0.6),
                off * 0.11f64.madd(k, 0.3),
            );
            let n = 8 + degree;
            let rows: Vec<Vec<Point3>> = (0..n)
                .map(|row| {
                    let a = std::f64::consts::FRAC_PI_4 * (row % 8) as f64;
                    let moved = match (row.checked_sub(8), degree) {
                        (Some(0 | 2), 3) => d * -2.0,
                        (Some(1), 3) => d,
                        (Some(0 | 4), 5) => d * -26.0,
                        (Some(1 | 3), 5) => d,
                        _ => Vec3::new(0.0, 0.0, 0.0),
                    };
                    [0.0, 4.0]
                        .map(|h| {
                            let q = Point3::new(a.cos(), a.sin(), h);
                            let q = if upright { q } else { turned.mul_point(q) };
                            Point3::new(q.x() + shift.x(), q.y() + shift.y(), q.z() + shift.z())
                                + moved
                        })
                        .to_vec()
                })
                .collect();
            let knots = (0..=(n + degree)).map(|i| i as f64).collect();
            let tube = NurbsSurface::new(
                degree,
                1,
                knots,
                vec![0.0, 0.0, 1.0, 1.0],
                rows,
                vec![vec![1.0; 2]; n],
            )
            .unwrap();
            let (u0, u1) = tube.domain_u();
            let mut topo = Topology::new();
            let loop_uv = Circle2D::new(Point2::new(f64::midpoint(u0, u1), 0.5), 0.2).unwrap();
            let start = loop_uv.evaluate(0.0);
            let corner = tube.evaluate(start.x(), start.y());
            let v = topo.add_vertex(Vertex::new(corner, 1e-7));
            let round = Circle3D::new_with_ref(
                corner - Vec3::new(0.0, 0.0, 0.01),
                Vec3::new(1.0, 0.0, 0.0),
                0.01,
                Vec3::new(0.0, 0.0, 1.0),
            )
            .unwrap();
            let e = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(round)));
            let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, false)], true).unwrap());
            let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(tube.clone())));
            topo.pcurves_mut().set(
                e,
                face,
                PCurve::new(Curve2D::Circle(loop_uv), 0.0, std::f64::consts::TAU),
            );
            let held = build_face_containment(&topo, face, Tolerance::new())
                .unwrap()
                .bbox;
            let off_box = (0..=80_u32)
                .flat_map(|i| (0..=4_u32).map(move |j| (i, j)))
                .map(|(i, j)| {
                    tube.evaluate((u1 - u0).madd(f64::from(i) / 80.0, u0), f64::from(j) / 4.0)
                })
                .filter(|&p| !held.contains_point(p))
                .count();
            if off_box > 0 {
                misread.push(format!(
                    "degree {degree} at {off:e} in direction {dir}, upright {upright}: \
                     {off_box} points off {held:?}"
                ));
            }
        }
        assert!(
            misread.is_empty(),
            "{} misread: {misread:#?}",
            misread.len()
        );
    }

    /// A plane face in a turned pose, at the origin and 1e6, 1e8 and 1e10
    /// from it, bounded by half a circle of radius 2, or half an ellipse of
    /// semi-axes 2 and 1, and the chord across. Points on the arc and the
    /// chord, as their own evaluators give them, lie near an edge of the
    /// face: their distances carry the rounding of their coordinates' size.
    #[test]
    fn points_on_a_wire_far_from_the_origin_lie_near_it() {
        use brepkit_math::curves::{Circle3D, Ellipse3D};
        use brepkit_math::mat::Mat4;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let tol = Tolerance::new();
        let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(1.1) * Mat4::rotation_y(0.3);
        let mut misread = Vec::new();
        for off in [0.0, 1e6, 1e8, 1e10] {
            let shift = Vec3::new(1.3 * off, -2.1 * off, 0.57 * off);
            let at = |x: f64, y: f64| {
                let q = turn.mul_point(Point3::new(x, y, 0.0));
                Point3::new(q.x() + shift.x(), q.y() + shift.y(), q.z() + shift.z())
            };
            let normal = turned(turn, Vec3::new(0.0, 0.0, 1.0));
            let across = turned(turn, Vec3::new(1.0, 0.0, 0.0));
            let centre = at(0.0, 0.0);
            for what in ["circle", "ellipse"] {
                let curve = if what == "circle" {
                    EdgeCurve::Circle(Circle3D::new_with_ref(centre, normal, 2.0, across).unwrap())
                } else {
                    EdgeCurve::Ellipse(
                        Ellipse3D::new_with_ref(centre, normal, 2.0, 1.0, across).unwrap(),
                    )
                };
                let mut topo = Topology::new();
                let a = topo.add_vertex(Vertex::new(
                    curve.evaluate_with_endpoints(0.0, centre, centre),
                    1e-7,
                ));
                let b = topo.add_vertex(Vertex::new(
                    curve.evaluate_with_endpoints(std::f64::consts::PI, centre, centre),
                    1e-7,
                ));
                let arc = topo.add_edge(Edge::new(a, b, curve.clone()));
                let chord = topo.add_edge(Edge::new(b, a, EdgeCurve::Line));
                let wire = topo.add_wire(
                    Wire::new(
                        vec![OrientedEdge::new(arc, true), OrientedEdge::new(chord, true)],
                        true,
                    )
                    .unwrap(),
                );
                let d = normal.dot(Vec3::new(centre.x(), centre.y(), centre.z()));
                let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Plane { normal, d }));
                let (pa, pb) = (
                    topo.vertex(a).unwrap().point(),
                    topo.vertex(b).unwrap().point(),
                );
                let mut misses = Vec::new();
                for k in 1..40_u32 {
                    let t = std::f64::consts::PI * f64::from(k) / 40.0;
                    let on_arc = curve.evaluate_with_endpoints(t, pa, pb);
                    let on_chord = pa + (pb - pa) * (f64::from(k) / 40.0);
                    for (which, p) in [("arc", on_arc), ("chord", on_chord)] {
                        if near_an_edge(&topo, face, p, tol) != Some(true) {
                            misses.push((which, k));
                        }
                    }
                }
                if !misses.is_empty() {
                    misread.push(format!("{what} at {off:e}: {misses:?}"));
                }
            }
        }
        assert!(misread.is_empty(), "{misread:#?}");
    }
}
