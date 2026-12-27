//! Curve-specific edge splitting at 3D intersection points.

use brepkit_math::madd::Madd;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::face::FaceSurface;

use super::super::pcurve_compute::{
    compute_boundary_pcurve_on_surface, ellipse_u_after, evaluate_edge_at_t,
    project_point_on_surface, shorter_arc_delta,
};
use super::super::plane_frame::PlaneFrame;
use super::super::split_types::OrientedPCurveEdge;
use super::sampling::normalize_angle_in_span;

/// Split boundary edges at 3D points where section edges start/end.
///
/// Handles Line, Circle, and Ellipse edges. For curved edges, projects
/// split points onto the curve via `Circle3D::project` / `Ellipse3D::project`
/// and checks distance from the curve. Creates sub-arc edges with pcurves
/// computed via sampling.
pub(super) fn split_boundary_edges_at_3d_points(
    edges: Vec<OrientedPCurveEdge>,
    split_pts_3d: &[Point3],
    frame: Option<&PlaneFrame>,
    surface: &FaceSurface,
    tol: f64,
) -> Vec<OrientedPCurveEdge> {
    split_edges_at_3d_points(edges, split_pts_3d, &[], frame, surface, tol, false, false)
}

/// [`split_boundary_edges_at_3d_points`], a B-spline edge also split at
/// `paves`: the vertices of the pave images of the face's own B-spline
/// edges, found anywhere along them (not only beside one of the finder's
/// samples).
pub(super) fn split_boundary_edges_at_3d_points_and_paves(
    edges: Vec<OrientedPCurveEdge>,
    split_pts_3d: &[Point3],
    paves: &[Point3],
    frame: Option<&PlaneFrame>,
    surface: &FaceSurface,
    tol: f64,
) -> Vec<OrientedPCurveEdge> {
    split_edges_at_3d_points(
        edges,
        split_pts_3d,
        paves,
        frame,
        surface,
        tol,
        false,
        false,
    )
}

/// [`split_boundary_edges_at_3d_points`] for a ball face charted clear of its
/// poles: an arc of a circle split there reads its split's `u` on the copy
/// the arc reaches it on from its start.
pub(super) fn split_clear_ball_edges_at_3d_points(
    edges: Vec<OrientedPCurveEdge>,
    split_pts_3d: &[Point3],
    surface: &FaceSurface,
    tol: f64,
) -> Vec<OrientedPCurveEdge> {
    split_edges_at_3d_points(edges, split_pts_3d, &[], None, surface, tol, false, true)
}

/// [`split_boundary_edges_at_3d_points`] for a hole woven into a curved
/// face's arrangement, at the ends of the sections that reach it. Each edge
/// takes a point within the weld band of it, as the weave's contact test
/// does. A spline edge splits where projection onto the part of the spline
/// the edge runs on finds the point, and a circle or an ellipse at the
/// point's foot on it.
pub(super) fn split_hole_edges_at_3d_points(
    edges: Vec<OrientedPCurveEdge>,
    split_pts_3d: &[Point3],
    frame: Option<&PlaneFrame>,
    surface: &FaceSurface,
    tol: f64,
) -> Vec<OrientedPCurveEdge> {
    split_edges_at_3d_points(edges, split_pts_3d, &[], frame, surface, tol, true, false)
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn split_edges_at_3d_points(
    edges: Vec<OrientedPCurveEdge>,
    split_pts_3d: &[Point3],
    paves: &[Point3],
    frame: Option<&PlaneFrame>,
    surface: &FaceSurface,
    tol: f64,
    nurbs_by_projection: bool,
    clear_ball: bool,
) -> Vec<OrientedPCurveEdge> {
    let conic_band = if nurbs_by_projection {
        tol * 100.0
    } else {
        tol
    };
    let mut result = Vec::new();
    for edge in edges {
        let mut splits = match &edge.curve_3d {
            EdgeCurve::Circle(circle) => {
                find_splits_on_circle(circle, &edge, split_pts_3d, surface, tol, conic_band)
            }
            EdgeCurve::Ellipse(ellipse) => {
                find_splits_on_ellipse(ellipse, &edge, split_pts_3d, tol, conic_band)
            }
            // A marched-NURBS boundary edge (a plane×cone conic minted by an
            // earlier boolean) must split where a neighbouring face's
            // partition anchors on it — the chord-based line fallback rejects
            // on-curve points by the sagitta, leaving the shared edge whole on
            // one face and split on the other (cross-face desync).
            EdgeCurve::NurbsCurve(_) if nurbs_by_projection => {
                find_splits_on_nurbs_by_projection(&edge, split_pts_3d, tol).unwrap_or_else(|| {
                    find_splits_on_nurbs_section(&edge, split_pts_3d, tol, false)
                })
            }
            EdgeCurve::NurbsCurve(curve) => {
                // The paves come from the face's open edges of degree two,
                // and only such an edge takes their wide band. An edge of any
                // other kind keeps the narrow bands, so it splits where the
                // faces beside it split.
                let open_quadratic =
                    curve.degree() == 2 && (edge.start_3d - edge.end_3d).length() > tol;
                let paves = if open_quadratic { paves } else { &[] };
                let candidates: Vec<(Point3, bool)> = split_pts_3d
                    .iter()
                    .map(|&p| (p, false))
                    .chain(paves.iter().map(|&p| (p, true)))
                    .collect();
                nurbs_splits(&edge, &candidates, tol, false)
            }
            EdgeCurve::Line => find_splits_on_line(&edge, split_pts_3d, tol),
        };

        if splits.is_empty() {
            result.push(edge);
            continue;
        }
        // A closed plane rim split once would leave two complementary arcs
        // sharing both endpoints (with each other, and with a chord section
        // across the rim); pave both at their middles exactly as
        // `make_blocks` does for the edge images, so this face's pieces
        // match its neighbours' and the assembler's endpoint-keyed merge
        // never conflates the two arcs. Only a holed planar face re-splits a
        // raw closed rim here (its outer wire is not image-expanded); every
        // other face, the wall sharing the rim included, takes the images
        // and so already carries the `make_blocks` midpoint.
        if frame.is_some() && splits.len() == 1 && (edge.start_3d - edge.end_3d).length() < tol {
            use std::f64::consts::TAU;
            match &edge.curve_3d {
                EdgeCurve::Circle(c) => {
                    let a0 = c.project(edge.start_3d);
                    let a1 = c.project(splits[0].1);
                    let first = (a1 - a0).rem_euclid(TAU);
                    let second = TAU - first;
                    for m in [a0 + 0.5 * first, a1 + 0.5 * second] {
                        let delta = if edge.forward { m - a0 } else { a0 - m };
                        let t_mid = delta.rem_euclid(TAU) / TAU;
                        if t_mid > tol && t_mid < 1.0 - tol {
                            splits.push((t_mid, c.evaluate(m)));
                        }
                    }
                }
                // An ellipse split is placed along its own parameter span
                // (`find_splits_on_ellipse`), so its midpoints are too.
                EdgeCurve::Ellipse(e) => {
                    let (t0, t1) = edge
                        .curve_3d
                        .domain_with_endpoints(edge.start_3d, edge.end_3d);
                    let a0 = e.project(edge.start_3d);
                    let a1 = e.project(splits[0].1);
                    let first = (a1 - a0).rem_euclid(TAU);
                    let second = TAU - first;
                    for m in [a0 + 0.5 * first, a1 + 0.5 * second] {
                        let along = normalize_angle_in_span(m, t0, t1 - t0);
                        let t_mid = if edge.forward { along } else { 1.0 - along };
                        if t_mid > tol && t_mid < 1.0 - tol {
                            splits.push((t_mid, e.evaluate(m)));
                        }
                    }
                }
                EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => {}
            }
            splits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        }
        // Split two or more times, a closed plane rim keeps a piece between
        // every two consecutive splits, and the chord section between those
        // two points shares both its endpoints with that piece: the
        // endpoint-keyed edge merge then collapses the two (a keep box's
        // diagonal face cutting a pin's rim kept the removed half's rim in
        // place of the chord). A chord's endpoints bound two arcs, one
        // through the seam (already a vertex) and one through the seam's
        // antipode, which the periodic path always puts on the wall sharing
        // this rim (`split_face_2d_impl`); put the cap's split there too.
        if frame.is_some()
            && splits.len() >= 2
            && let EdgeCurve::Circle(c) = &edge.curve_3d
            && (edge.start_3d - edge.end_3d).length() < tol
        {
            let anti_t = 0.5;
            let anti = c.evaluate(c.project(edge.start_3d) + std::f64::consts::PI);
            let inside_piece = splits
                .windows(2)
                .any(|w| w[0].0 < anti_t && anti_t < w[1].0);
            if inside_piece && splits.iter().all(|(_, p)| (*p - anti).length() > tol) {
                splits.push((anti_t, anti));
                splits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            }
        }

        let circle_iso_v_rim = matches!(edge.curve_3d, EdgeCurve::Circle(_))
            && circle_edge_is_iso_v_rim(&edge, surface, tol);
        // A CLOSED rim on a cylinder/cone spans a whole period in the edge's own
        // unwrapped u (`start_u` -> `start_u ± 2π`, signed by the traversal). A
        // raw principal-value projection of each split point would drop the
        // pieces back into `[0, 2π)`, so the interior joints lose phase
        // coherence with the neighbouring boundary edges and the ring stops
        // reading as a monotone walk across the cut-open strip. Interpolate in
        // the edge's own span instead — the closed-edge counterpart of the
        // `circle_iso_v_rim` branch, which covers only OPEN rims.
        // The ring's own samples run the curve's sense in u (`end_uv`
        // follows the curve, not the traversal), which is opposite the
        // surface's u when the circle's normal opposes the axis (an
        // apex-up cone's rims, a mirrored cylinder's).
        // A closed ellipse rim on a cylinder or a cone (an oblique cut's
        // rim) winds the wall once like a circle; its points' `v` vary, so
        // a split's `u` is its projection's, on the copy the rim reaches
        // along its traversal. On a cone its `u` does not advance evenly
        // with its parameter (a steep cut runs most of the turn near the
        // apex end).
        let ellipse_rim = matches!(edge.curve_3d, EdgeCurve::Ellipse(_))
            && matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_));
        let closed_ring_dir = ((matches!(edge.curve_3d, EdgeCurve::Circle(_))
            && (matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_))
                || matches!(surface, FaceSurface::Torus(_)) && is_parallel_ring(&edge))
            || ellipse_rim)
            && (edge.start_3d - edge.end_3d).length() < tol)
            .then(|| {
                let native = if edge.end_uv.x() < edge.start_uv.x() {
                    -1.0_f64
                } else {
                    1.0
                };
                if edge.forward { native } else { -native }
            });
        // An open ellipse arc on a wall (where an earlier cut's wall met
        // this one) splits on the turn its run from its start reaches: a
        // projected split takes the principal copy, which can lie a turn
        // off the arc's own ends, and the face's outline then jumps there.
        let open_wall_ellipse = ellipse_rim && closed_ring_dir.is_none() && frame.is_none();
        let mut prev_uv = edge.start_uv;
        let mut prev_3d = edge.start_3d;
        // A woven hole keeps its new vertices and its pieces' pcurves on the
        // copy of the period its edge is laid out on: the weave then moves
        // the whole hole to the face's window by one shift.
        let periods = crate::builder::pcurve_compute::surface_periods(surface);
        let on_copy_of = |pcurve: brepkit_math::curves2d::Curve2D,
                          uv: brepkit_math::vec::Point2,
                          periods: (Option<f64>, Option<f64>)| {
            let (du, dv) = pcurve_shift_to(&pcurve, uv, periods);
            if du == 0.0 && dv == 0.0 {
                pcurve
            } else {
                shifted_pcurve(&pcurve, du, dv).unwrap_or(pcurve)
            }
        };
        for &(t, pt) in &splits {
            // Circle splits carry the exact on-curve foot; re-evaluating via
            // `evaluate_edge_at_t` would re-apply the CCW-span convention
            // that iso-v rim splits deliberately bypass. NURBS splits carry
            // the CANDIDATE point itself (validated within `tol` of the
            // curve): it is the neighbouring face's anchor, and adopting it
            // verbatim gives both faces the identical split vertex.
            let split_3d = if matches!(
                edge.curve_3d,
                EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_)
            ) {
                pt
            } else {
                evaluate_edge_at_t(&edge.curve_3d, edge.start_3d, edge.end_3d, t)
            };
            let split_uv = if let Some(f) = frame {
                f.project(split_3d)
            } else if let Some(dir) = closed_ring_dir {
                if ellipse_rim {
                    // The rim winds the axis once and crosses each ruling once
                    // (the axis pierces its plane inside it, and a convex loop
                    // turns one way about a point inside), so its `u` runs one
                    // way along the traversal and a split's advance from the
                    // start, read that way round, lies in (0, 2pi). Its
                    // parameter only says which end a split within rounding
                    // of the start's ruling is near.
                    use std::f64::consts::TAU;
                    let at = project_point_on_surface(split_3d, surface, &[], None);
                    let mut ahead = (dir * (at.x() - edge.start_uv.x())).rem_euclid(TAU);
                    if ahead < 1e-9 && t > 0.5 {
                        ahead += TAU;
                    } else if ahead > TAU - 1e-9 && t < 0.5 {
                        ahead -= TAU;
                    }
                    brepkit_math::vec::Point2::new(dir.madd(ahead, edge.start_uv.x()), at.y())
                } else {
                    brepkit_math::vec::Point2::new(
                        std::f64::consts::TAU.madd(dir * t, edge.start_uv.x()),
                        edge.start_uv.y(),
                    )
                }
            } else if circle_iso_v_rim {
                // Interpolate within the edge's own UV span: an iso-v rim's
                // pcurve is u-linear, and a raw principal-value projection
                // would break phase coherence with the neighbouring
                // boundary edges' unwrapped u.
                brepkit_math::vec::Point2::new(
                    (edge.end_uv.x() - edge.start_uv.x()).madd(t, edge.start_uv.x()),
                    edge.start_uv.y(),
                )
            } else if let (EdgeCurve::Circle(circle), FaceSurface::Torus(torus)) =
                (&edge.curve_3d, surface)
                && (edge.end_uv.x() - edge.start_uv.x()).abs() <= 1e-9
                && (edge.end_uv.y() - edge.start_uv.y()).abs() > 1e-9
            {
                // A meridian of a torus lies at one u: a split on a seam copy
                // keeps that copy's u (projected, a split on the far copy
                // would take the near copy's u, and its pieces would run
                // across the whole turn). Its stored ends may read v a turn
                // apart, so v is the start's and the angle run from there.
                let from = circle.project(edge.start_3d);
                let sense = if edge.forward { 1.0 } else { -1.0 };
                let run =
                    (sense * (circle.project(split_3d) - from)).rem_euclid(std::f64::consts::TAU);
                let up = brepkit_math::traits::ParametricSurface::partial_v(
                    torus,
                    edge.start_uv.x(),
                    edge.start_uv.y(),
                );
                brepkit_math::vec::Point2::new(
                    edge.start_uv.x(),
                    edge.start_uv.y() + run.copysign(sense * circle.tangent(from).dot(up)),
                )
            } else if let (EdgeCurve::Line, FaceSurface::Cylinder(_)) = (&edge.curve_3d, surface) {
                // A line on a cylinder is a ruling at one u: a split on a
                // seam copy keeps that copy's u, and only v runs along it.
                brepkit_math::vec::Point2::new(
                    edge.start_uv.x(),
                    (edge.end_uv.y() - edge.start_uv.y()).madd(t, edge.start_uv.y()),
                )
            } else if let (EdgeCurve::Line, FaceSurface::Cone(cone)) = (&edge.curve_3d, surface) {
                // A line on a cone is a ruling at one u: a split on a seam
                // copy keeps that copy's u (the apex end's own u is its
                // ruling's, or arbitrary), and only v runs along it.
                let u = if (edge.start_3d - cone.apex()).length() < tol {
                    edge.end_uv.x()
                } else {
                    edge.start_uv.x()
                };
                brepkit_math::vec::Point2::new(
                    u,
                    (edge.end_uv.y() - edge.start_uv.y()).madd(t, edge.start_uv.y()),
                )
            } else if matches!(
                (&edge.curve_3d, surface),
                (EdgeCurve::Line, FaceSurface::Cylinder(_))
            ) && (edge.end_uv.x() - edge.start_uv.x()).abs() <= 1e-9
            {
                // A ruling of a cylinder lies at one u, and so does a split
                // on it: projected, a split on the far copy of the seam would
                // take the near copy's u, and its two pieces would cut across
                // the whole face (a box's side through a hole's axis, its
                // section on the hole's seam).
                brepkit_math::vec::Point2::new(
                    edge.start_uv.x(),
                    (edge.end_uv.y() - edge.start_uv.y()).madd(t, edge.start_uv.y()),
                )
            } else {
                project_point_on_surface(split_3d, surface, &[], None)
            };
            // On the copy the edge runs on at the split. A spline's parameter
            // need not run evenly in u (its knots), so walk along it from the
            // edge's start. An ellipse's on a cone does not either (a steep
            // cut runs most of the turn near the apex end), but its u runs
            // one way, so the split's advance from the start reads the copy.
            // An arc's, a ring's and a ruling's parameter runs evenly in the
            // surface's, so the split's place in the edge's own unwrapped span
            // reads the copy, also on an arc over half a turn. A walk that
            // cannot finish falls back to that span. A closed rim's split is
            // on the rim's own turn already.
            let split_uv = if nurbs_by_projection && closed_ring_dir.is_none() {
                let along = brepkit_math::vec::Point2::new(
                    (edge.end_uv.x() - edge.start_uv.x()).madd(t, edge.start_uv.x()),
                    (edge.end_uv.y() - edge.start_uv.y()).madd(t, edge.start_uv.y()),
                );
                let near = match &edge.curve_3d {
                    EdgeCurve::NurbsCurve(_) => walked_uv(&edge, t, surface, periods),
                    EdgeCurve::Ellipse(ellipse) => {
                        ellipse_split_u(ellipse, &edge, (t, split_uv.x()), surface, tol)
                            .map(|u| brepkit_math::vec::Point2::new(u, split_uv.y()))
                    }
                    EdgeCurve::Line | EdgeCurve::Circle(_) => None,
                };
                on_copy_near(split_uv, near.unwrap_or(along), periods)
            } else if open_wall_ellipse
                && !nurbs_by_projection
                && let EdgeCurve::Ellipse(ellipse) = &edge.curve_3d
                && let Some(u) = ellipse_split_u(ellipse, &edge, (t, split_uv.x()), surface, tol)
            {
                on_copy_near(
                    split_uv,
                    brepkit_math::vec::Point2::new(u, split_uv.y()),
                    periods,
                )
            } else if let (EdgeCurve::Circle(circle), FaceSurface::Sphere(sphere)) =
                (&edge.curve_3d, surface)
                && clear_ball
                && closed_ring_dir.is_none()
                && let Some(run) =
                    ball_arc_u_run(circle, (edge.start_3d, edge.forward), split_3d, sphere, tol)
            {
                // Projected, the point took the principal copy, which can be
                // a turn off the arc's own run.
                on_copy_near(
                    split_uv,
                    brepkit_math::vec::Point2::new(edge.start_uv.x() + run, split_uv.y()),
                    periods,
                )
            } else {
                split_uv
            };
            let mut pcurve = boundary_piece_pcurve(&edge, prev_3d, split_3d, surface, frame);
            if nurbs_by_projection || clear_ball || open_wall_ellipse {
                pcurve = on_copy_of(pcurve, prev_uv, periods);
            }
            result.push(OrientedPCurveEdge {
                curve_3d: edge.curve_3d.clone(),
                pcurve,
                start_uv: prev_uv,
                end_uv: split_uv,
                start_3d: prev_3d,
                end_3d: split_3d,
                forward: edge.forward,
                source_edge_idx: None,
                pave_block_id: None,
            });
            prev_uv = split_uv;
            prev_3d = split_3d;
        }
        let mut pcurve = boundary_piece_pcurve(&edge, prev_3d, edge.end_3d, surface, frame);
        if nurbs_by_projection || clear_ball || open_wall_ellipse {
            pcurve = on_copy_of(pcurve, prev_uv, periods);
        }
        // The stored `end_uv` of a closed rim follows the CURVE's direction
        // (`sample_edge_to_uv` ignores orientation), so a reverse-traversed ring
        // would close a period on the wrong side of its own start.
        let tail_end_uv = match (closed_ring_dir, &edge.curve_3d, surface) {
            (Some(dir), _, _) => brepkit_math::vec::Point2::new(
                std::f64::consts::TAU.madd(dir, edge.start_uv.x()),
                edge.start_uv.y(),
            ),
            // A closed rim of a ball face runs back to its start, but its
            // stored end reads the circle's own sense, which a rim walked
            // against its circle turns the other way round: the run from
            // the last split to the start places it.
            (None, EdgeCurve::Circle(circle), FaceSurface::Sphere(sphere))
                if clear_ball && (edge.start_3d - edge.end_3d).length() < tol =>
            {
                ball_arc_u_run(circle, (prev_3d, edge.forward), edge.end_3d, sphere, tol)
                    .map_or(edge.end_uv, |run| {
                        brepkit_math::vec::Point2::new(prev_uv.x() + run, edge.end_uv.y())
                    })
            }
            _ => edge.end_uv,
        };
        result.push(OrientedPCurveEdge {
            curve_3d: edge.curve_3d.clone(),
            pcurve,
            start_uv: prev_uv,
            end_uv: tail_end_uv,
            start_3d: prev_3d,
            end_3d: edge.end_3d,
            forward: edge.forward,
            source_edge_idx: None,
            pave_block_id: None,
        });
    }
    result
}

/// The pcurve of the piece of boundary edge `edge` from `from` to `to`
/// (in traversal order): along the edge's own sense, so a piece of half a
/// turn or more traces itself rather than its complement.
pub(super) fn boundary_piece_pcurve(
    edge: &OrientedPCurveEdge,
    from: Point3,
    to: Point3,
    surface: &FaceSurface,
    frame: Option<&PlaneFrame>,
) -> brepkit_math::curves2d::Curve2D {
    let (stored_start, stored_end) = if edge.forward { (from, to) } else { (to, from) };
    compute_boundary_pcurve_on_surface(
        &edge.curve_3d,
        stored_start,
        stored_end,
        edge.forward,
        surface,
        &[],
        frame,
    )
}

/// Find split parameters on a line edge. Returns `(t, split_3d)` sorted by `t`.
pub(super) fn find_splits_on_line(
    edge: &OrientedPCurveEdge,
    split_pts_3d: &[Point3],
    tol: f64,
) -> Vec<(f64, Point3)> {
    let edge_dir = edge.end_3d - edge.start_3d;
    let edge_len_sq = edge_dir.dot(edge_dir);
    if edge_len_sq < tol * tol {
        return Vec::new();
    }
    let edge_len = edge_len_sq.sqrt();
    let mut splits = Vec::new();
    for &sp in split_pts_3d {
        crate::perf::bump_face_split_probe();
        let to_pt = sp - edge.start_3d;
        let t = to_pt.dot(edge_dir) / edge_len_sq;
        if t * edge_len <= tol || (1.0 - t) * edge_len <= tol {
            continue;
        }
        let closest = edge.start_3d + edge_dir * t;
        let dist = (sp - closest).length();
        // Weld-scale acceptance, not exact-tol: a plane-plane section
        // endpoint carries clip/trim rounding of a few tol — the kumiko
        // lattice chain ends measured 2.1e-7 and 2.3e-7 off their boundary
        // edges — and rejecting the anchor leaves the section chain a
        // pendant the arrangement rightly refuses, so the face under-splits
        // and the fuse aborts on an open growth shell. The split point uses
        // the foot on the line, so boundary pieces stay exact.
        if dist < tol * 100.0 {
            // Return the FOOT, not the raw candidate: the candidate may sit
            // anywhere in the weld band, and consumers thread the returned
            // point into wires (section T-junction splits use it verbatim).
            splits.push((t, closest));
        }
    }
    splits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    // Weld-scale 3D dedup: two candidates within the weld band are copies of
    // the SAME junction carrying different fit error (~1e-6); a parameter-only
    // exact-tol dedup keeps both and mints an untrackable micro boundary piece
    // between them.
    splits.dedup_by(|a, b| (a.1 - b.1).length() < tol * 100.0);
    splits
}

/// Find split parameters on a circle edge. Uses `Circle3D::project` for angular
/// projection, then normalizes into the edge's `[0, 1]` parameter range. A
/// point within `band` of the circle splits it at its foot.
///
/// Note: `domain_with_endpoints` for full circles (start approx end) returns the
/// full `(-pi, pi]` domain. For true arcs, it uses endpoint projection -- this
/// is correct for the boundary edges produced by `make_cylinder`/`make_cone`.
pub(super) fn find_splits_on_circle(
    circle: &brepkit_math::curves::Circle3D,
    edge: &OrientedPCurveEdge,
    split_pts_3d: &[Point3],
    surface: &FaceSurface,
    tol: f64,
    band: f64,
) -> Vec<(f64, Point3)> {
    let (t0, t1) = edge
        .curve_3d
        .domain_with_endpoints(edge.start_3d, edge.end_3d);
    let span = t1 - t0;
    if span.abs() < 1e-14 {
        return Vec::new();
    }
    // `domain_with_endpoints` always returns the CCW span between the stored
    // endpoints, but an OPEN boundary arc traversed clockwise covers the
    // COMPLEMENT arc — a rim quarter-arc walked CW reads as its 270°
    // complement, so an on-arc split point normalizes outside [0,1] and the
    // split is dropped (the section dangles, the pendant filter removes it,
    // and the rim never splits at section endpoints — the A1-corner
    // doubled-dovetail nub). Where the edge is an iso-v rim on a
    // cylinder/cone, its own UV span IS the true arc (u varies linearly at
    // constant v), so test containment and parameterize directly in the
    // edge's unwrapped u-range instead of guessing between the CCW span and
    // its complement. Everywhere else — plane-face arcs (whose UV image is
    // an arc, not a segment) and closed circles — keep the original CCW
    // convention untouched; the d-series lip fuses are calibrated to it.
    let is_iso_v_rim = circle_edge_is_iso_v_rim(edge, surface, tol);
    // A CLOSED circle has no span between its endpoints, so
    // `domain_with_endpoints` hands back the circle's intrinsic full domain,
    // anchored at the circle's own angular origin instead of at the edge's
    // start point. The consumer chains the pieces from `start_3d` in ascending
    // `t`, so whenever those two anchors differ (a cylinder seam away from the
    // origin) the start point itself reads as an interior split and the pieces
    // neither tile the ring nor stay disjoint — the wedge between the origin
    // and the seam comes out covered twice, once inside the leading piece and
    // again as a trailing forward/reverse pair. Anchor at the edge's start
    // angle, signed by the traversal direction, so `t` is monotone along the
    // walk (a periodic rim is traversed CW on the top cap, CCW on the bottom).
    //
    // Cylinder/cone rims consume these `t` values through the UV-span branch
    // in `split_boundary_edges_at_3d_points`; a closed rim on a plane (a
    // barrel's end annulus, whose seam vertex sits on the bracket plane that
    // sections it) has the same origin-vs-start mismatch and projects its
    // split UVs through the frame instead. Anchoring both at the start keeps
    // the seam from reading as an interior split (a zero-length piece the
    // arrangement then traces as its own loop). A whole circle on a torus
    // or a sphere projects its split UVs, so the parameter only orders the
    // splits, and from the origin a ring seamed elsewhere came out covered
    // twice.
    let closed_anchor = (matches!(
        surface,
        FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Plane { .. }
            | FaceSurface::Torus(_)
            | FaceSurface::Sphere(_)
    ) && (edge.start_3d - edge.end_3d).length() < tol)
        .then(|| circle.project(edge.start_3d));
    let u_span = edge.end_uv.x() - edge.start_uv.x();
    let reversed_on_nurbs =
        matches!(surface, FaceSurface::Nurbs(_)) && !edge.forward && closed_anchor.is_none();
    let reversed_span = reversed_on_nurbs
        .then(|| {
            reversed_arc_is_complement(circle, edge, surface, (t0, span)).then(|| {
                edge.curve_3d
                    .domain_with_endpoints(edge.end_3d, edge.start_3d)
            })
        })
        .flatten();
    let mut splits = Vec::new();
    for &sp in split_pts_3d {
        crate::perf::bump_face_split_probe();
        let angle = circle.project(sp);
        let closest = circle.evaluate(angle);
        if (sp - closest).length() > band {
            continue;
        }
        let t_norm = if let Some(base) = closed_anchor {
            let delta = if edge.forward {
                angle - base
            } else {
                base - angle
            };
            delta.rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU
        } else if is_iso_v_rim {
            // Unwrap the surface u of the split point into the edge's own
            // u-range (shift by whole turns toward the range midpoint), then
            // parameterize linearly along the traversal.
            let Some((u_raw, _)) = surface.project_point(closest) else {
                continue;
            };
            let mid = f64::midpoint(edge.start_uv.x(), edge.end_uv.x());
            let turns = ((mid - u_raw) / std::f64::consts::TAU).round();
            let u = std::f64::consts::TAU.madd(turns, u_raw);
            (u - edge.start_uv.x()) / u_span
        } else if !matches!(surface, FaceSurface::Nurbs(_)) && !edge.forward {
            // A reversed-traversal arc covers ccw(end→start); the
            // ccw(start→end) span below is its COMPLEMENT, so on-arc points
            // would normalize outside [0,1] and drop (a bay ring absorbed
            // into a plane's outer boundary is walked CW, so its section
            // crossings never split it), and a point on the complement
            // would split it (the half of a torus meridian walked back to
            // the seam split at the meridian's far end, a ball's rim walked
            // back to its pole split where a section crosses the rim's other
            // half, or a wall's rim piece split where a section ends on the
            // rest of the rim). Normalize in the
            // physical span and map back to traversal order. A NURBS face
            // keeps the start-to-end reading: the scooped fillet's clip to
            // its tapered envelope (`fillet_taper_clip_inmem.rs`) is exact
            // with it and falls back without it.
            let (p0, p1) = edge
                .curve_3d
                .domain_with_endpoints(edge.end_3d, edge.start_3d);
            let pspan = p1 - p0;
            if pspan.abs() < 1e-14 {
                continue;
            }
            1.0 - normalize_angle_in_span(angle, p0, pspan)
        } else if let Some((p0, p1)) = reversed_span {
            1.0 - normalize_angle_in_span(angle, p0, p1 - p0)
        } else {
            normalize_angle_in_span(angle, t0, span)
        };
        if t_norm <= tol || t_norm >= 1.0 - tol {
            continue;
        }
        splits.push((t_norm, closest));
    }
    splits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    splits.dedup_by(|a, b| (a.0 - b.0).abs() < tol);
    splits
}

/// Whether an open arc walked against its curve on a B-spline face covers
/// the circle's span from its walk's end to its start, not the span from
/// its start to its end that the reading on such a face takes by default.
///
/// That reading is the complement of the arc wherever the stored edge runs
/// counter-clockwise: a crease between two rounds' bands, a quarter turn
/// walked back on the second band, read as the other three quarters, and a
/// section ending on it never split it. The arc lies on the face, so the
/// reading whose middle stands off the surface, where the other's lies on
/// it, is the complement.
fn reversed_arc_is_complement(
    circle: &brepkit_math::curves::Circle3D,
    edge: &OrientedPCurveEdge,
    surface: &FaceSurface,
    (t0, span): (f64, f64),
) -> bool {
    let (p0, p1) = edge
        .curve_3d
        .domain_with_endpoints(edge.end_3d, edge.start_3d);
    let off = |angle: f64| {
        let p = circle.evaluate(angle);
        surface
            .project_point(p)
            .and_then(|(u, v)| surface.evaluate(u, v))
            .map_or(f64::INFINITY, |q| (q - p).length())
    };
    let (start_to_end, end_to_start) = (off(span.madd(0.5, t0)), off((p1 - p0).madd(0.5, p0)));
    end_to_start.is_finite()
        && start_to_end > 1e-3 * circle.radius()
        && start_to_end > 10.0 * end_to_start
}

/// Whether a closed circle on a torus is a parallel, a turn of `u` at one
/// tube angle `v`, and not a meridian, a turn of `v` at one `u`.
fn is_parallel_ring(edge: &OrientedPCurveEdge) -> bool {
    (edge.start_uv.y() - edge.end_uv.y()).abs() < 1e-9
        && ((edge.end_uv.x() - edge.start_uv.x()).abs() - std::f64::consts::TAU).abs() < 1e-6
}

/// True when a circle boundary edge is an open iso-v rim on a cylinder/cone —
/// the gate under which `find_splits_on_circle` parameterizes splits in the
/// edge's own UV span (and the split consumer must interpolate UV the same
/// way to stay phase-coherent). The rim's two vertices each stand off its
/// height by up to their tolerance: one where a ball touches the wall along
/// the rim is 1.5e-8 off it.
pub(super) fn circle_edge_is_iso_v_rim(
    edge: &OrientedPCurveEdge,
    surface: &FaceSurface,
    tol: f64,
) -> bool {
    let u_span = edge.end_uv.x() - edge.start_uv.x();
    (edge.start_3d - edge.end_3d).length() >= tol
        && matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_))
        && (edge.start_uv.y() - edge.end_uv.y()).abs() < 10.0 * tol
        && u_span.abs() > 1e-9
        && u_span.abs() < std::f64::consts::TAU - 1e-9
}

/// The span of `curve` that an edge from `start` to `end` traces, in the
/// order the edge runs. On a closed NURBS curve `domain_with_endpoints` reads
/// an edge run against the curve as the whole loop (its reversed projection
/// pair could be a sub-arc across the curve's seam); the edge's ends read the
/// other way round give its own span, reversed. A section that is a piece of
/// a closed intersection loop (a pin crossing a bore's mouth) has such a
/// reversed copy, and sampling the whole loop found the far piece's ends on
/// it.
fn traversal_domain(curve: &EdgeCurve, start: Point3, end: Point3) -> (f64, f64) {
    let span = curve.domain_with_endpoints(start, end);
    if let EdgeCurve::NurbsCurve(n) = curve
        && (start - end).length() > 1e-9
    {
        let whole = brepkit_math::traits::ParametricCurve::domain(n);
        let is_whole =
            |d: (f64, f64)| (d.0 - whole.0).abs() < 1e-12 && (d.1 - whole.1).abs() < 1e-12;
        if is_whole(span) {
            let back = curve.domain_with_endpoints(end, start);
            if !is_whole(back) && !is_whole((back.1, back.0)) {
                return (back.1, back.0);
            }
        }
    }
    span
}

/// Find split parameters on a marched-NURBS SECTION edge by sampled
/// point-to-curve projection.
///
/// The chord-based `find_splits_on_line` misses a junction point that lies on
/// the CURVE but off its chord (a plane×cone conic bulges millimetres past the
/// chord), so a section chain meeting the conic mid-span never splits it and
/// the weave breaks (the dovetail tongue-relief cone cap). Parameters use the
/// same normalized-[0,1]-over-`domain_with_endpoints` convention as
/// `evaluate_edge_at_t`'s NURBS arm, returned in order ALONG THE EDGE
/// (descending `t` when the stored curve runs `end_3d` → `start_3d`).
/// `pcurve` moved by `(du, dv)` in its surface's parameters. `None` when
/// the moved curve cannot be built.
pub(super) fn shifted_pcurve(
    pcurve: &brepkit_math::curves2d::Curve2D,
    du: f64,
    dv: f64,
) -> Option<brepkit_math::curves2d::Curve2D> {
    use brepkit_math::curves2d::{Circle2D, Curve2D, Ellipse2D, Line2D, NurbsCurve2D};
    use brepkit_math::vec::Vec2;
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    let by = Vec2::new(du, dv);
    match pcurve {
        Curve2D::Line(line) => {
            let origin = line.evaluate(0.0);
            Line2D::new(origin + by, line.evaluate(1.0) - origin)
                .ok()
                .map(Curve2D::Line)
        }
        Curve2D::Circle(circle) => {
            let centre = circle.evaluate(0.0) + (circle.evaluate(PI) - circle.evaluate(0.0)) * 0.5;
            Circle2D::new(centre + by, circle.circumference() / TAU)
                .ok()
                .map(Curve2D::Circle)
        }
        Curve2D::Ellipse(ellipse) => {
            let centre =
                ellipse.evaluate(0.0) + (ellipse.evaluate(PI) - ellipse.evaluate(0.0)) * 0.5;
            let (major, minor) = (
                ellipse.evaluate(0.0) - centre,
                ellipse.evaluate(FRAC_PI_2) - centre,
            );
            Ellipse2D::new(
                centre + by,
                major.length(),
                minor.length(),
                major.y().atan2(major.x()),
            )
            .ok()
            .map(Curve2D::Ellipse)
        }
        Curve2D::Nurbs(nurbs) => NurbsCurve2D::new(
            nurbs.degree(),
            nurbs.knots().to_vec(),
            nurbs.control_points().iter().map(|&p| p + by).collect(),
            nurbs.weights().to_vec(),
        )
        .ok()
        .map(Curve2D::Nurbs),
    }
}

/// The surface parameters of spline edge `edge` at fraction `t` of its
/// domain, on the copies of the periods the edge reaches them on along its
/// curve from its start UV. `None` on a surface with no period, for another
/// curve, and when the run cannot be proved: a value that is not finite, a
/// projection that fails, or a part of the spline within the tolerance of
/// the axis (or a torus's core), where the run has no value.
///
/// The run from the edge's start to the point is proved span by span from
/// the spline's control hulls ([`spline_run`]), so a spline that packs most
/// of a turn into a short run of its parameter cannot skip it, as a walk
/// that sampled each step's middle and end could.
///
/// [`spline_run`]: crate::builder::fill_images_faces::spline_run
fn walked_uv(
    edge: &OrientedPCurveEdge,
    t: f64,
    surface: &FaceSurface,
    periods: (Option<f64>, Option<f64>),
) -> Option<brepkit_math::vec::Point2> {
    use brepkit_math::vec::Point2;
    let finite = |p: Point2| p.x().is_finite() && p.y().is_finite();
    if periods.0.is_none() && periods.1.is_none() || !t.is_finite() || !finite(edge.start_uv) {
        return None;
    }
    let EdgeCurve::NurbsCurve(spline) = &edge.curve_3d else {
        return None;
    };
    let at =
        crate::builder::pcurve_compute::edge_point_at(&edge.curve_3d, edge.start_3d, edge.end_3d);
    // The fractions run from the domain's first end, which is the edge's
    // end when the domain runs against the edge.
    let from = if (at(1.0) - edge.start_3d).length() < (at(0.0) - edge.start_3d).length() {
        1.0
    } else {
        0.0
    };
    let (d0, d1) = edge
        .curve_3d
        .domain_with_endpoints(edge.start_3d, edge.end_3d);
    let param = |f: f64| (d1 - d0).madd(f, d0);
    let (du, dv) =
        crate::builder::fill_images_faces::spline_run(spline, (param(from), param(t)), surface)?;
    let (u, v) = surface.project_point(at(t))?;
    let near = Point2::new(edge.start_uv.x() + du, edge.start_uv.y() + dv);
    Some(on_copy_near(Point2::new(u, v), near, periods)).filter(|&p| finite(p))
}

/// The `u` of the point at fraction `t` of an ellipse edge on a cylinder or
/// a cone, `t` read as [`find_splits_on_ellipse`] reads it, on the turn the
/// edge reaches it along its traversal ([`ellipse_u_after`] from the edge's
/// start). `u` is the point's projected `u`.
fn ellipse_split_u(
    ellipse: &brepkit_math::curves::Ellipse3D,
    edge: &OrientedPCurveEdge,
    (t, u): (f64, f64),
    surface: &FaceSurface,
    tol: f64,
) -> Option<f64> {
    let (t0, t1) = ellipse_edge_span(edge, tol);
    let run = (t1 - t0) * t;
    let run = if edge.forward { run } else { -run };
    ellipse_u_after(ellipse, surface, (edge.start_uv.x(), u), run)
}

/// The run in `u` along an arc of `circle` from `from` to `to`, two points on
/// it, about `sphere`'s axis. The arc runs counter-clockwise about the
/// circle's normal when `forward`, and clockwise otherwise, as a boundary
/// edge that runs that way does.
///
/// Seen along the axis, the arc's points lie on a conic `A + B cos t +
/// C sin t` in each of the chart's `x` and `y`, so each is zero at no more
/// than two angles, found in closed form. Between two such angles the arc
/// keeps to one quarter of the plane about the axis and turns by the wrapped
/// difference of its ends' `u`, which is less than a quarter turn. `None`
/// when the arc comes within `tol` of the axis at one of those angles or at
/// an end: there `u` has no value.
fn ball_arc_u_run(
    circle: &brepkit_math::curves::Circle3D,
    (from, forward): (Point3, bool),
    to: Point3,
    sphere: &brepkit_math::surfaces::SphericalSurface,
    tol: f64,
) -> Option<f64> {
    use std::f64::consts::{PI, TAU};
    let (o, x, y) = (sphere.center(), sphere.x_axis(), sphere.y_axis());
    let r = circle.radius();
    let c = circle.center() - o;
    let (ua, va) = (circle.u_axis(), circle.v_axis());
    // Each chart axis's coordinate along the arc: `k0 + k1 cos t + k2 sin t`.
    let coeffs = |axis: brepkit_math::vec::Vec3| (c.dot(axis), r * ua.dot(axis), r * va.dot(axis));
    let (cx, cy) = (coeffs(x), coeffs(y));
    let at = |(k0, k1, k2): (f64, f64, f64), t: f64| {
        let (s, co) = t.sin_cos();
        k2.madd(s, k1.madd(co, k0))
    };
    let seen = |t: f64| (at(cx, t), at(cy, t));
    let from = circle.project(from);
    let dir = if forward { 1.0 } else { -1.0 };
    let sweep = dir * (dir * (circle.project(to) - from)).rem_euclid(TAU);
    let mut cuts: Vec<f64> = Vec::new();
    for (k, other) in [(cx, cy), (cy, cx)] {
        let amp = k.1.hypot(k.2);
        if amp <= 0.0 || k.0.abs() > amp {
            continue;
        }
        let phase = k.2.atan2(k.1);
        let half = (-k.0 / amp).clamp(-1.0, 1.0).acos();
        for root in [phase + half, phase - half] {
            let ahead = (dir * (root - from)).rem_euclid(TAU);
            if ahead > 0.0 && ahead < dir * sweep {
                if at(other, root).abs() <= tol {
                    return None;
                }
                cuts.push(ahead);
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    let angle = |t: f64| {
        let (px, py) = seen(t);
        (px.hypot(py) > tol).then(|| py.atan2(px))
    };
    let mut run = 0.0;
    let mut last = angle(from)?;
    for ahead in cuts.into_iter().chain(std::iter::once(dir * sweep)) {
        let next = angle(dir.madd(ahead, from))?;
        let step = (next - last + PI).rem_euclid(TAU) - PI;
        run += step;
        last = next;
    }
    Some(run)
}

/// `uv` moved by whole periods to the copy nearest `near`.
fn on_copy_near(
    uv: brepkit_math::vec::Point2,
    near: brepkit_math::vec::Point2,
    (u_period, v_period): (Option<f64>, Option<f64>),
) -> brepkit_math::vec::Point2 {
    let lift = |x: f64, to: f64, period: Option<f64>| match period {
        Some(p) => x + ((to - x) / p).round() * p,
        None => x,
    };
    brepkit_math::vec::Point2::new(
        lift(uv.x(), near.x(), u_period),
        lift(uv.y(), near.y(), v_period),
    )
}

/// The whole periods that bring `pcurve` onto the copy where `uv` lies:
/// of the copies a few periods either way, the one nearest `uv`. A line is
/// read at its start, which a piece's line pcurve takes from the piece's
/// start: every copy of a line along a period lies on the line itself.
fn pcurve_shift_to(
    pcurve: &brepkit_math::curves2d::Curve2D,
    uv: brepkit_math::vec::Point2,
    (u_period, v_period): (Option<f64>, Option<f64>),
) -> (f64, f64) {
    use brepkit_math::curves2d::Curve2D;
    let distance = |p: brepkit_math::vec::Point2| match pcurve {
        Curve2D::Line(line) => (line.evaluate(0.0) - p).length(),
        Curve2D::Circle(circle) => (circle.evaluate(circle.project(p)) - p).length(),
        Curve2D::Ellipse(ellipse) => (0..=64)
            .map(|k| (ellipse.evaluate(std::f64::consts::TAU * f64::from(k) / 64.0) - p).length())
            .fold(f64::INFINITY, f64::min),
        Curve2D::Nurbs(nurbs) => {
            let (t0, t1) = nurbs.domain();
            (0..=64)
                .map(|k| (nurbs.evaluate((t1 - t0).madd(f64::from(k) / 64.0, t0)) - p).length())
                .fold(f64::INFINITY, f64::min)
        }
    };
    let shifts = |period: Option<f64>| -> Vec<f64> {
        period.map_or_else(
            || vec![0.0],
            |p| (-3..=3).map(|k| f64::from(k) * p).collect(),
        )
    };
    let mut best = (0.0, 0.0, f64::INFINITY);
    for du in shifts(u_period) {
        for dv in shifts(v_period) {
            let d = distance(brepkit_math::vec::Point2::new(uv.x() - du, uv.y() - dv));
            if d < best.2 {
                best = (du, dv, d);
            }
        }
    }
    (best.0, best.1)
}

/// Split parameters on a spline edge by projection onto the part of the
/// spline the edge runs on, in the fractions of its domain that
/// [`find_splits_on_nurbs_section`] gives, and in the edge's order. `None`
/// when the edge is not a spline or its part cannot be cut out.
fn find_splits_on_nurbs_by_projection(
    edge: &OrientedPCurveEdge,
    split_pts_3d: &[Point3],
    tol: f64,
) -> Option<Vec<(f64, Point3)>> {
    use brepkit_math::nurbs::knot_ops::curve_split;
    use brepkit_math::nurbs::projection::project_point_to_curve;
    use brepkit_math::traits::ParametricCurve;
    let EdgeCurve::NurbsCurve(whole) = &edge.curve_3d else {
        return None;
    };
    let (dom0, dom1) = edge
        .curve_3d
        .domain_with_endpoints(edge.start_3d, edge.end_3d);
    let dom_span = dom1 - dom0;
    if dom_span.abs() <= f64::EPSILON {
        return None;
    }
    let (lo, hi) = (dom0.min(dom1), dom0.max(dom1));
    let (d0, d1) = ParametricCurve::domain(whole);
    let slack = 1e-9 * (d1 - d0);
    let mut span = whole.clone();
    if lo > d0 + slack {
        span = curve_split(&span, lo).ok()?.1;
    }
    if hi < d1 - slack {
        span = curve_split(&span, hi).ok()?.0;
    }
    // The weave's contact test reads a point within the weld band of the
    // edge as on it (a fitted curve's error), so the split takes the same
    // band. With positive weights the control polygon holds the part, so a
    // point farther than that from its box is off the edge.
    let band = tol * 100.0;
    let boxed = span.weights().iter().all(|&w| w.is_finite() && w > 0.0);
    let (mut bmin, mut bmax) = (span.control_points()[0], span.control_points()[0]);
    for p in span.control_points() {
        bmin = Point3::new(
            bmin.x().min(p.x()),
            bmin.y().min(p.y()),
            bmin.z().min(p.z()),
        );
        bmax = Point3::new(
            bmax.x().max(p.x()),
            bmax.y().max(p.y()),
            bmax.z().max(p.z()),
        );
    }
    let outside = |p: Point3| {
        p.x() < bmin.x() - band
            || p.y() < bmin.y() - band
            || p.z() < bmin.z() - band
            || p.x() > bmax.x() + band
            || p.y() > bmax.y() + band
            || p.z() > bmax.z() + band
    };
    let mut splits: Vec<(f64, Point3)> = Vec::new();
    for &sp in split_pts_3d {
        if boxed && outside(sp) {
            continue;
        }
        let Ok(hit) = project_point_to_curve(&span, sp, tol * 1e-3) else {
            continue;
        };
        if hit.distance > band {
            continue;
        }
        let t = (hit.parameter - dom0) / dom_span;
        if t <= tol || t >= 1.0 - tol {
            continue;
        }
        splits.push((t, sp));
    }
    splits.sort_by(|a, b| a.0.total_cmp(&b.0));
    splits.dedup_by(|a, b| (a.0 - b.0).abs() < tol);
    let first = edge
        .curve_3d
        .evaluate_with_endpoints(dom0, edge.start_3d, edge.end_3d);
    let last = edge
        .curve_3d
        .evaluate_with_endpoints(dom1, edge.start_3d, edge.end_3d);
    if (last - edge.start_3d).length() < (first - edge.start_3d).length() {
        splits.reverse();
    }
    Some(splits)
}

pub(super) fn find_splits_on_nurbs_section(
    edge: &OrientedPCurveEdge,
    split_pts_3d: &[Point3],
    tol: f64,
    junction_bands: bool,
) -> Vec<(f64, Point3)> {
    let candidates: Vec<(Point3, bool)> =
        split_pts_3d.iter().map(|&p| (p, junction_bands)).collect();
    nurbs_splits(edge, &candidates, tol, junction_bands)
}

/// The share of an open edge that a split at its own end must cut off. Less
/// is the vertex's own distance along the curve from the curve's end, and the
/// piece would start and end at that one vertex.
const OWN_END_SPAN: f64 = 1e-3;

/// [`find_splits_on_nurbs_section`] with the broad phase chosen per point:
/// `(point, true)` takes the sampling step, `(point, false)` the weld band.
fn nurbs_splits(
    edge: &OrientedPCurveEdge,
    candidates: &[(Point3, bool)],
    tol: f64,
    junction_bands: bool,
) -> Vec<(f64, Point3)> {
    let n_samples = 64usize;
    // Hoist the domain: `evaluate_edge_at_t` re-derives `domain_with_endpoints`
    // on EVERY call, and for a trimmed NURBS sub-span that is two iterative
    // point-to-curve projections per evaluation — this finder makes ~115
    // evaluations per candidate point, which turned each pad-fuse face split
    // into ~700ms (the lite magnet scenarios' timeout class). One domain
    // computation per edge, then direct parametric evaluation.
    let (dom0, dom1) = traversal_domain(&edge.curve_3d, edge.start_3d, edge.end_3d);
    let dom_span = dom1 - dom0;
    let eval_at = |t: f64| -> Point3 {
        edge.curve_3d
            .evaluate_with_endpoints(t.madd(dom_span, dom0), edge.start_3d, edge.end_3d)
    };
    let samples: Vec<Point3> = (0..=n_samples)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            eval_at(i as f64 / n_samples as f64)
        })
        .collect();
    // T-junction candidates are OTHER SECTIONS' ENDPOINTS: genuine on-curve
    // junctions whose nearest of 64 samples can sit half a sample step away,
    // and whose positions carry marched (~1e-6) rounding — so that caller
    // widens the broad phase to sampling resolution and the fine gate to the
    // weld scale. The boundary-split caller keeps the narrow bands for its
    // arbitrary candidates (the honeycomb pcut1 thin walls carry real
    // structure at the widened scale, foil-refuted twice), and takes the
    // sampling step only for the vertices its pave images carry, which lie
    // on the edge and which the faces sharing it are split at too.
    let max_gap = samples
        .windows(2)
        .map(|w| (w[1] - w[0]).length())
        .fold(0.0_f64, f64::max);
    let fine_band = if junction_bands { tol * 100.0 } else { tol };
    let mut splits: Vec<(f64, Point3)> = Vec::new();
    for &(sp, wide) in candidates {
        let broad_band = if wide {
            max_gap.max(tol * 100.0)
        } else {
            tol * 100.0
        };
        crate::perf::bump_face_split_probe();
        // A closed edge's own vertex splits nothing off it. Found by its
        // samples on a spline whose parameter runs unevenly, it can read at a
        // middle parameter, and mint a piece that ends where it starts and
        // reads as the whole loop. An open edge keeps the splits its own ends
        // read at middle parameters: on a section a micron long they do, and
        // its arrangement depends on the pieces.
        if (edge.start_3d - edge.end_3d).length() <= tol && (sp - edge.start_3d).length() <= tol {
            continue;
        }
        // Nearest sample, then ternary-refine the distance over the two
        // neighbouring segments.
        let (mut best_i, mut best_d) = (0usize, f64::MAX);
        for (i, s) in samples.iter().enumerate() {
            let d = (*s - sp).length();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        if best_d > broad_band {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        let (mut lo, mut hi) = (
            best_i.saturating_sub(1) as f64 / n_samples as f64,
            (best_i + 1).min(n_samples) as f64 / n_samples as f64,
        );
        for _ in 0..50 {
            let m1 = lo + (hi - lo) / 3.0;
            let m2 = hi - (hi - lo) / 3.0;
            if (eval_at(m1) - sp).length() < (eval_at(m2) - sp).length() {
                hi = m2;
            } else {
                lo = m1;
            }
        }
        let t = f64::midpoint(lo, hi);
        if (eval_at(t) - sp).length() > fine_band {
            continue;
        }
        if t <= tol || t >= 1.0 - tol {
            continue;
        }
        let own_end = (sp - edge.start_3d)
            .length()
            .min((sp - edge.end_3d).length())
            <= tol;
        if own_end && t.min(1.0 - t) < OWN_END_SPAN {
            continue;
        }
        splits.push((t, sp));
    }
    splits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    splits.dedup_by(|a, b| (a.0 - b.0).abs() < tol);
    // `t` runs over the natural knot domain, which for the REVERSE twin of a
    // section pair runs end→start relative to the edge. The piece-building
    // loop walks `start_3d` → `end_3d`, so hand it splits in EDGE order —
    // ascending-t pieces on a reversed twin overlap once there are ≥2 splits.
    if (samples[n_samples] - edge.start_3d).length() < (samples[0] - edge.start_3d).length() {
        splits.reverse();
    }
    splits
}

/// Find split parameters on an open CIRCLE SECTION edge, using the
/// SHORTER-arc convention that `evaluate_edge_at_t` uses.
///
/// Circle section arcs are ≤ π by construction (the FF closed-circle emitter
/// splits longer spans), and `split_face_2d` pushes each section as a
/// forward/reverse PAIR. `domain_with_endpoints` assumes CCW traversal, so for
/// the REVERSE twin it returns the LONG complement span (e.g. 315 deg for a
/// 45 deg corner arc) — under which a point on the circle but OUTSIDE the arc
/// normalizes to an interior `t`, and the split evaluator (shorter-arc) then
/// mints a phantom vertex on the true arc's interior, breaking partition
/// alignment between coincident caps. The shorter-arc parameterization here
/// matches the evaluator for both twins. Boundary-edge splitting keeps the
/// CCW-domain convention (`find_splits_on_circle`) — boundary arcs may
/// genuinely exceed π, as may ellipse sections (no π-split guarantee), so
/// both stay on the domain-based finders. A section of a half turn, which
/// either way reads to rounding, is read counter-clockwise from its stored
/// start for both twins ([`splits_on_section_conic`]).
pub(super) fn find_splits_on_section_arc(
    edge: &OrientedPCurveEdge,
    split_pts_3d: &[Point3],
    tol: f64,
) -> Vec<(f64, Point3)> {
    let EdgeCurve::Circle(circle) = &edge.curve_3d else {
        return Vec::new();
    };
    splits_on_section_conic(
        edge,
        &|p| circle.project(p),
        &|t| circle.evaluate(t),
        split_pts_3d,
        tol,
    )
}

/// The splits of a circle or ellipse section at the points of
/// `split_pts_3d` within `tol` of its curve and strictly inside it, as
/// fractions along it in the traversal's order. The arc is read from the
/// stored edge's start to its end the shorter way round, or
/// counter-clockwise, the stored way, where both ways are a half turn to
/// rounding: a section and its reverse twin read the one arc.
fn splits_on_section_conic(
    edge: &OrientedPCurveEdge,
    project: &dyn Fn(Point3) -> f64,
    evaluate: &dyn Fn(f64) -> Point3,
    split_pts_3d: &[Point3],
    tol: f64,
) -> Vec<(f64, Point3)> {
    use std::f64::consts::{PI, TAU};
    let (stored_start, stored_end) = if edge.forward {
        (edge.start_3d, edge.end_3d)
    } else {
        (edge.end_3d, edge.start_3d)
    };
    let a0 = project(stored_start);
    let raw = project(stored_end) - a0;
    let half_turn = (shorter_arc_delta(raw).abs() - PI).abs() <= 1e-9;
    let delta = if half_turn {
        raw.rem_euclid(TAU)
    } else {
        shorter_arc_delta(raw)
    };
    if delta.abs() < 1e-14 {
        return Vec::new();
    }
    let mut splits = Vec::new();
    for &sp in split_pts_3d {
        crate::perf::bump_face_split_probe();
        let angle = project(sp);
        let closest = evaluate(angle);
        if (sp - closest).length() > tol {
            continue;
        }
        let along = if half_turn {
            (angle - a0).rem_euclid(TAU) / delta
        } else {
            shorter_arc_delta(angle - a0) / delta
        };
        let t_norm = if edge.forward { along } else { 1.0 - along };
        if t_norm <= tol || t_norm >= 1.0 - tol {
            continue;
        }
        splits.push((t_norm, sp));
    }
    splits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    splits.dedup_by(|a, b| (a.0 - b.0).abs() < tol);
    splits
}

/// Find split parameters on an ELLIPSE SECTION edge — the ellipse twin of
/// [`find_splits_on_section_arc`].
///
/// Sections are pushed as forward/reverse pairs, and the CCW
/// `domain_with_endpoints` span for the reverse twin is the LONG complement.
/// A point on the ellipse but OUTSIDE the section's own arc — e.g. an
/// endpoint of ANOTHER window of the same multi-window ellipse (a socket
/// chamfer plane cutting a pad cylinder yields one closed ellipse with
/// several in-face windows) — then normalizes to an interior `t`, and the
/// shorter-arc split evaluator mints a phantom vertex inside the true arc.
/// Only the reverse twin is affected, so the pair desyncs: the wire builders
/// trace zero-area lens cells between the whole forward copy and the split
/// reverse pieces, the cells attach as degenerate out-and-back hole wires,
/// and the shell opens. The shorter-arc parameterization here matches
/// `evaluate_edge_at_t` for both twins; an ellipse section spanning > π is
/// already outside that evaluator's contract, so matching it is strictly
/// more consistent than the domain-based normalization.
pub(super) fn find_splits_on_section_ellipse(
    edge: &OrientedPCurveEdge,
    split_pts_3d: &[Point3],
    tol: f64,
) -> Vec<(f64, Point3)> {
    let EdgeCurve::Ellipse(ellipse) = &edge.curve_3d else {
        return Vec::new();
    };
    splits_on_section_conic(
        edge,
        &|p| ellipse.project(p),
        &|t| ellipse.evaluate(t),
        split_pts_3d,
        tol,
    )
}

/// The span of its ellipse that an ellipse edge runs on, counter-clockwise
/// from the stored edge's start.
///
/// An open arc spans its stored edge's counter-clockwise range; read in the
/// traversal's order, a reversed arc's span is its complement, and a point
/// on the ellipse just past the arc's end (a strut notch's arc ending a hair
/// short of the seam vertex) split it into a detour through there. A closed
/// ellipse runs its whole turn from its vertex, counter-clockwise as stored
/// and clockwise reversed (a mirrored rod's slanted top).
fn ellipse_edge_span(edge: &OrientedPCurveEdge, tol: f64) -> (f64, f64) {
    let closed = (edge.start_3d - edge.end_3d).length() < tol;
    let (stored_start, stored_end) = if edge.forward || closed {
        (edge.start_3d, edge.end_3d)
    } else {
        (edge.end_3d, edge.start_3d)
    };
    edge.curve_3d
        .domain_with_endpoints(stored_start, stored_end)
}

/// Find split parameters on an ellipse edge. A point within `band` of the
/// ellipse splits it: at the point itself within `tol`, and at its foot
/// farther off, so the pieces stay on the ellipse. A split's parameter is
/// its fraction of [`ellipse_edge_span`] in the traversal's order.
pub(super) fn find_splits_on_ellipse(
    ellipse: &brepkit_math::curves::Ellipse3D,
    edge: &OrientedPCurveEdge,
    split_pts_3d: &[Point3],
    tol: f64,
    band: f64,
) -> Vec<(f64, Point3)> {
    let (t0, t1) = ellipse_edge_span(edge, tol);
    let span = t1 - t0;
    if span.abs() < 1e-14 {
        return Vec::new();
    }
    let mut splits = Vec::new();
    for &sp in split_pts_3d {
        crate::perf::bump_face_split_probe();
        let angle = ellipse.project(sp);
        let closest = ellipse.evaluate(angle);
        let off = (sp - closest).length();
        if off > band {
            continue;
        }
        let along = normalize_angle_in_span(angle, t0, span);
        let t_norm = if edge.forward { along } else { 1.0 - along };
        if t_norm <= tol || t_norm >= 1.0 - tol {
            continue;
        }
        splits.push((t_norm, if off <= tol { sp } else { closest }));
    }
    splits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    splits.dedup_by(|a, b| (a.0 - b.0).abs() < tol);
    splits
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::nurbs::fitting::interpolate;
    use brepkit_math::vec::{Point2, Vec2, Vec3};

    fn parabola_section_edge(reversed: bool) -> OrientedPCurveEdge {
        let pts: Vec<Point3> = (0..=8)
            .map(|k| {
                let x = -2.0 + 4.0 * f64::from(k) / 8.0;
                Point3::new(x, x * x, 0.0)
            })
            .collect();
        let nurbs = interpolate(&pts, 3).unwrap();
        let (start_3d, end_3d) = if reversed {
            (pts[8], pts[0])
        } else {
            (pts[0], pts[8])
        };
        OrientedPCurveEdge {
            curve_3d: EdgeCurve::NurbsCurve(nurbs),
            pcurve: Curve2D::Line(Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap()),
            start_uv: Point2::new(0.0, 0.0),
            end_uv: Point2::new(1.0, 0.0),
            start_3d,
            end_3d,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        }
    }

    /// The junction-band discriminant: an on-curve point midway between the
    /// finder's 64 samples sits ~half a sample step from its nearest sample,
    /// so the narrow broad phase (boundary-split calibration, honeycomb
    /// foil) must reject it while the junction bands (T-splits at other
    /// sections' endpoints — the wedge-corner junction) must accept it. A
    /// pave vertex of the edge takes the sampling step on the boundary path
    /// too, with its exact fine gate.
    /// An open edge of `curve` from its start to its end, `t` its domain.
    fn spline_edge(curve: NurbsCurve) -> OrientedPCurveEdge {
        let knots = curve.knots();
        let (lo, hi) = (
            knots[curve.degree()],
            knots[knots.len() - 1 - curve.degree()],
        );
        let (start_3d, end_3d) = (curve.evaluate(lo), curve.evaluate(hi));
        OrientedPCurveEdge {
            curve_3d: EdgeCurve::NurbsCurve(curve),
            pcurve: Curve2D::Line(Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap()),
            start_uv: Point2::new(0.0, 0.0),
            end_uv: Point2::new(1.0, 0.0),
            start_3d,
            end_3d,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        }
    }

    /// Two points 4e-4 apart split an edge 5000 long in three, though they
    /// are less than 1e-7 of the edge apart. Two copies of one point split it once.
    #[test]
    fn two_points_close_together_on_a_long_edge_both_split_it() {
        let p = |x: f64| Point3::new(x, 0.0, 0.0);
        let line = |start_3d: Point3, end_3d: Point3| OrientedPCurveEdge {
            curve_3d: EdgeCurve::Line,
            pcurve: Curve2D::Line(Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap()),
            start_uv: Point2::new(start_3d.x(), 0.0),
            end_uv: Point2::new(end_3d.x(), 0.0),
            start_3d,
            end_3d,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        };
        let long = line(p(0.0), p(5000.0));
        for (gap, pieces) in [(4e-4, 2), (2e-6, 1)] {
            let splits = find_splits_on_line(&long, &[p(2000.0), p(2000.0 + gap)], 1e-7);
            assert_eq!(splits.len(), pieces, "points {gap} apart");
        }
    }

    /// A torus's meridian on the seam's far copy, split part way: the split
    /// stays at that copy's `u`, and its `v` is the start's and the angle run
    /// from there, also where the meridian runs half a turn or more.
    #[test]
    fn a_split_on_a_torus_meridian_lies_where_the_meridian_runs() {
        use std::f64::consts::{PI, TAU};
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let torus =
            brepkit_math::surfaces::ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 5.0, 2.0)
                .unwrap();
        let at = |v: f64| Point3::new(5.0 + 2.0 * v.cos(), 0.0, 2.0 * v.sin());
        let circle = brepkit_math::curves::Circle3D::new_with_ref(
            Point3::new(5.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0).cross(axis),
            2.0,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap();
        for (from, run) in [(-PI / 2.0, PI), (0.0, PI), (0.3, 4.0), (-0.4, 0.8)] {
            for forward in [true, false] {
                let (v0, v1) = if forward {
                    (from, from + run)
                } else {
                    (from + run, from)
                };
                let edge = OrientedPCurveEdge {
                    curve_3d: EdgeCurve::Circle(circle.clone()),
                    pcurve: Curve2D::Line(
                        Line2D::new(Point2::new(TAU, v0), Vec2::new(0.0, v1 - v0)).unwrap(),
                    ),
                    start_uv: Point2::new(TAU, v0),
                    end_uv: Point2::new(TAU, v1),
                    start_3d: at(v0),
                    end_3d: at(v1),
                    forward,
                    source_edge_idx: None,
                    pave_block_id: None,
                };
                let split = from + 0.4 * run;
                let pieces = split_boundary_edges_at_3d_points(
                    vec![edge],
                    &[at(split)],
                    None,
                    &FaceSurface::Torus(torus.clone()),
                    1e-7,
                );
                assert_eq!(pieces.len(), 2, "from {from} by {run}, {forward}");
                let got = pieces[0].end_uv;
                assert!(
                    (got - Point2::new(TAU, split)).length() < 1e-9,
                    "from {from} by {run}, {forward}: {got:?} for v {split}"
                );
            }
        }
    }

    /// A wall's rim whose two vertices read heights 1.5e-8 apart runs along a
    /// ruling's crossings all the same, and its split reads its run in `u`:
    /// read as no rim, its split points fell on the principal copy of `u`.
    #[test]
    fn a_rim_whose_ends_stand_a_hair_off_its_height_is_a_rim() {
        let wall = FaceSurface::Cylinder(
            brepkit_math::surfaces::CylindricalSurface::new(
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                0.9,
            )
            .unwrap(),
        );
        let rim = |off: f64| {
            let circle = brepkit_math::curves::Circle3D::new(
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                0.9,
            )
            .unwrap();
            let mut e = parabola_section_edge(false);
            e.start_uv = Point2::new(-4.7, off);
            e.end_uv = Point2::new(-2.8, 0.0);
            e.curve_3d = EdgeCurve::Circle(circle);
            circle_edge_is_iso_v_rim(&e, &wall, 1e-7)
        };
        assert!(rim(0.0) && rim(1.5e-8));
        assert!(!rim(1e-3));
    }

    /// A pave vertex between an edge's samples splits only an open edge of
    /// degree two, the edges the face's paves come from: a cubic and a
    /// closed quadratic rim through the same kind of point stay whole, as
    /// the faces beside them do.
    #[test]
    fn a_pave_vertex_between_samples_splits_only_an_open_quadratic() {
        let tol = 1e-7;
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let split = |edge: OrientedPCurveEdge, t: f64| {
            let p = evaluate_edge_at_t(&edge.curve_3d, edge.start_3d, edge.end_3d, t);
            assert!(find_splits_on_nurbs_section(&edge, &[p], tol, false).is_empty());
            split_boundary_edges_at_3d_points_and_paves(vec![edge], &[], &[p], None, &plane, tol)
                .len()
        };
        let quadratic = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(-2.0, 4.0, 0.0),
                Point3::new(0.0, -4.0, 0.0),
                Point3::new(2.0, 4.0, 0.0),
            ],
            vec![1.0; 3],
        )
        .unwrap();
        assert_eq!(split(spline_edge(quadratic), 0.507), 2);
        assert_eq!(split(parabola_section_edge(false), 0.507), 1);
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let ring = [
            (1.0, 0.0, 1.0),
            (1.0, 1.0, w),
            (0.0, 1.0, 1.0),
            (-1.0, 1.0, w),
            (-1.0, 0.0, 1.0),
            (-1.0, -1.0, w),
            (0.0, -1.0, 1.0),
            (1.0, -1.0, w),
            (1.0, 0.0, 1.0),
        ];
        let rim = NurbsCurve::new(
            2,
            vec![
                0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
            ],
            ring.iter()
                .map(|&(x, y, _)| Point3::new(10.0 * x, 10.0 * y, 0.0))
                .collect(),
            ring.iter().map(|&(_, _, w)| w).collect(),
        )
        .unwrap();
        assert_eq!(split(spline_edge(rim), 0.507), 1);
    }

    #[test]
    fn junction_bands_accept_on_curve_points_between_samples() {
        let edge = parabola_section_edge(false);
        let eval = |t: f64| evaluate_edge_at_t(&edge.curve_3d, edge.start_3d, edge.end_3d, t);
        let sp = eval(0.507);
        let tol = 1e-7;
        assert!(
            find_splits_on_nurbs_section(&edge, &[sp], tol, false).is_empty(),
            "narrow bands must reject a mid-segment candidate"
        );
        let splits = find_splits_on_nurbs_section(&edge, &[sp], tol, true);
        assert_eq!(splits.len(), 1, "junction bands must accept the junction");
        assert!((splits[0].1 - sp).length() < 1e-6);
        let splits = nurbs_splits(&edge, &[(sp, true)], tol, false);
        assert_eq!(
            splits.len(),
            1,
            "a pave vertex between samples splits the edge"
        );
        assert!((splits[0].1 - sp).length() < 1e-6);
    }

    /// A section's vertex a hair along it from its curve's end, where the ends
    /// still read as the whole curve, splits no piece off: that piece would
    /// start and end at one vertex and read as the whole section.
    #[test]
    fn a_sections_own_ends_split_nothing_off_it() {
        let points: Vec<Point3> = (0..=8)
            .map(|k| (f64::from(k) / 8.0, 0.0))
            .map(|(x, z)| Point3::new(x, 0.3 * x * x, z))
            .collect();
        let whole = spline_edge(interpolate(&points, 3).unwrap());
        let (first, last) = (whole.start_3d, whole.end_3d);
        for along in [2e-7, 4e-7, 6e-7] {
            let step = |from: Point3, t: f64| {
                let to = evaluate_edge_at_t(&whole.curve_3d, first, last, t);
                from + (to - from).normalize().unwrap() * along
            };
            let mut edge = whole.clone();
            (edge.start_3d, edge.end_3d) = (step(first, 1e-4), step(last, 1.0 - 1e-4));
            let own = [edge.start_3d, edge.end_3d];
            let splits = find_splits_on_nurbs_section(&edge, &own, 1e-7, true);
            assert!(splits.is_empty(), "{along} along it: {splits:?}");
        }
    }

    /// A split point's distance from the ends is a length: on a 166 mm
    /// edge, a point 12.8 microns short of the end splits it, and one within
    /// the tolerance of the end is the end itself.
    #[test]
    fn line_splits_read_their_distance_from_the_ends_as_a_length() {
        let (start_3d, end_3d) = (Point3::new(0.48, 0.0, 0.0), Point3::new(166.63, 0.0, 0.0));
        let edge = OrientedPCurveEdge {
            curve_3d: EdgeCurve::Line,
            pcurve: Curve2D::Line(Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap()),
            start_uv: Point2::new(0.0, 0.0),
            end_uv: Point2::new(166.15, 0.0),
            start_3d,
            end_3d,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        };
        let near = Point3::new(166.63 - 1.28e-5, 0.0, 0.0);
        let at = Point3::new(166.63 - 5e-8, 0.0, 0.0);
        let splits = find_splits_on_line(&edge, &[near, at], 1e-7);
        assert_eq!(splits.len(), 1, "{splits:?}");
        assert!((splits[0].1 - near).length() < 1e-9);
    }

    #[test]
    fn nurbs_section_splits_ordered_along_forward_edge() {
        let edge = parabola_section_edge(false);
        let eval = |t: f64| evaluate_edge_at_t(&edge.curve_3d, edge.start_3d, edge.end_3d, t);
        let (sp_a, sp_b) = (eval(0.3), eval(0.7));
        let splits = find_splits_on_nurbs_section(&edge, &[sp_b, sp_a], 1e-3, false);
        assert_eq!(splits.len(), 2);
        assert!((splits[0].1 - sp_a).length() < 1e-6);
        assert!((splits[1].1 - sp_b).length() < 1e-6);
    }

    fn ellipse_section_edge(
        ellipse: &brepkit_math::curves::Ellipse3D,
        a0: f64,
        a1: f64,
        forward: bool,
    ) -> OrientedPCurveEdge {
        let (s, e) = if forward {
            (ellipse.evaluate(a0), ellipse.evaluate(a1))
        } else {
            (ellipse.evaluate(a1), ellipse.evaluate(a0))
        };
        OrientedPCurveEdge {
            curve_3d: EdgeCurve::Ellipse(ellipse.clone()),
            pcurve: Curve2D::Line(Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap()),
            start_uv: Point2::new(0.0, 0.0),
            end_uv: Point2::new(1.0, 0.0),
            start_3d: s,
            end_3d: e,
            forward,
            source_edge_idx: None,
            pave_block_id: None,
        }
    }

    /// A multi-window ellipse (one closed cylinder×plane ellipse emitted as
    /// several in-face windows): a point from ANOTHER window lies on the
    /// ellipse but outside this section's own arc. The CCW-domain finder
    /// normalized it to an interior `t` on the REVERSE twin only (the long
    /// complement span), minting a phantom split that desynced the twins.
    #[test]
    fn ellipse_section_reverse_twin_ignores_other_window_points() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::vec::Vec3;

        let ellipse = Ellipse3D::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2.0,
            1.0,
        )
        .unwrap();
        let other_window_pt = ellipse.evaluate(3.0);
        let junction = ellipse.evaluate(0.6);

        for forward in [true, false] {
            let edge = ellipse_section_edge(&ellipse, 0.2, 1.0, forward);
            let phantom = find_splits_on_section_ellipse(&edge, &[other_window_pt], 1e-7);
            assert!(
                phantom.is_empty(),
                "other-window point must not split the {} twin",
                if forward { "forward" } else { "reverse" }
            );

            let real = find_splits_on_section_ellipse(&edge, &[junction], 1e-7);
            assert_eq!(real.len(), 1);
            let minted = evaluate_edge_at_t(&edge.curve_3d, edge.start_3d, edge.end_3d, real[0].0);
            assert!(
                (minted - junction).length() < 1e-9,
                "split evaluator must mint the junction point on both twins"
            );
        }

        // The boundary finder reads a reversed arc by its stored span too.
        let rev = ellipse_section_edge(&ellipse, 0.2, 1.0, false);
        let boundary = find_splits_on_ellipse(&ellipse, &rev, &[other_window_pt], 1e-7, 1e-7);
        assert!(
            boundary.is_empty(),
            "a point off a reversed boundary arc must not split it"
        );
    }

    /// A CLOSED rim on a cylinder, seamed at 3pi/2 (i.e. NOT at the circle's
    /// own angular origin), with split points bracketing that seam.
    fn closed_rim_edge(forward: bool) -> (FaceSurface, OrientedPCurveEdge, Vec<Point3>) {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        use std::f64::consts::TAU;

        let cyl =
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 5.0)
                .unwrap();
        let surface = FaceSurface::Cylinder(cyl);
        let circle = Circle3D::new_with_ref(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            5.0,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap();

        let seam_angle = 1.5 * std::f64::consts::PI;
        let seam = circle.evaluate(seam_angle);
        let (u_seam, _) = surface.project_point(seam).unwrap();
        // `sample_edge_to_uv` walks the CURVE, ignoring the traversal flag, so a
        // closed rim always reports its span as `u_seam -> u_seam + 2pi`.
        let edge = OrientedPCurveEdge {
            curve_3d: EdgeCurve::Circle(circle.clone()),
            pcurve: Curve2D::Line(
                Line2D::new(Point2::new(u_seam, 0.0), Vec2::new(1.0, 0.0)).unwrap(),
            ),
            start_uv: Point2::new(u_seam, 0.0),
            end_uv: Point2::new(u_seam + TAU, 0.0),
            start_3d: seam,
            end_3d: seam,
            forward,
            source_edge_idx: None,
            pave_block_id: None,
        };
        // Two splits straddling the seam, plus the seam-antipodal one the
        // periodic path always contributes.
        let splits = vec![
            circle.evaluate(seam_angle - 0.3),
            circle.evaluate(seam_angle + 0.3),
            circle.evaluate(seam_angle + std::f64::consts::PI),
        ];
        (surface, edge, splits)
    }

    /// Total angular sweep of a chain of rim pieces, measured in the traversal
    /// direction. A correct partition of a full ring sweeps exactly 2pi.
    fn chain_sweep(pieces: &[OrientedPCurveEdge], surface: &FaceSurface, forward: bool) -> f64 {
        use std::f64::consts::TAU;
        pieces
            .iter()
            .map(|p| {
                let (u0, _) = surface.project_point(p.start_3d).unwrap();
                let (u1, _) = surface.project_point(p.end_3d).unwrap();
                let d = if forward { u1 - u0 } else { u0 - u1 };
                d.rem_euclid(TAU)
            })
            .sum()
    }

    #[test]
    fn closed_rim_splits_tile_the_ring_exactly_once() {
        use std::f64::consts::TAU;
        let (surface, edge, splits) = closed_rim_edge(true);
        let start_u = edge.start_uv.x();
        let pieces = split_boundary_edges_at_3d_points(vec![edge], &splits, None, &surface, 1e-7);

        assert_eq!(pieces.len(), 4, "3 splits must yield 4 rim pieces");
        // The pieces must chain end-to-end and cover the ring exactly once.
        // Anchoring the split parameters at the circle's angular origin instead
        // of the edge's own start point double-covers the wedge between the two
        // anchors, which shows up here as a 4pi sweep.
        for w in pieces.windows(2) {
            assert!(
                (w[0].end_3d - w[1].start_3d).length() < 1e-9,
                "rim pieces must chain end-to-end"
            );
        }
        let sweep = chain_sweep(&pieces, &surface, true);
        assert!(
            (sweep - TAU).abs() < 1e-9,
            "rim pieces must sweep exactly 2pi, got {sweep}"
        );
        // Stored UV must walk one full period in the traversal direction with
        // shared joints — a raw principal-value projection would drop the
        // interior joints back into [0, 2pi) and break the monotone strip.
        assert!((pieces[0].start_uv.x() - start_u).abs() < 1e-9);
        assert!(
            (pieces[3].end_uv.x() - (start_u + TAU)).abs() < 1e-9,
            "forward rim must close a period ABOVE its start, got {}",
            pieces[3].end_uv.x()
        );
        for w in pieces.windows(2) {
            assert!((w[0].end_uv.x() - w[1].start_uv.x()).abs() < 1e-9);
            assert!(
                w[1].start_uv.x() > w[0].start_uv.x(),
                "forward rim UV must increase monotonically"
            );
        }
    }

    #[test]
    fn closed_rim_splits_tile_the_ring_on_a_reversed_traversal() {
        // The top rim of a cylinder is traversed CW (`forward = false`) while
        // its stored UV span still runs CCW, so the piece UVs must follow the
        // TRAVERSAL or the ring stops reading as a monotone walk across the
        // cut-open strip.
        use std::f64::consts::TAU;
        let (surface, edge, splits) = closed_rim_edge(false);
        let start_u = edge.start_uv.x();
        let pieces = split_boundary_edges_at_3d_points(vec![edge], &splits, None, &surface, 1e-7);

        assert_eq!(pieces.len(), 4, "3 splits must yield 4 rim pieces");
        let sweep = chain_sweep(&pieces, &surface, false);
        assert!(
            (sweep - TAU).abs() < 1e-9,
            "rim pieces must sweep exactly 2pi, got {sweep}"
        );
        // Stored UV walks one full period in the traversal direction, and each
        // joint is shared, so the strip is monotone decreasing.
        assert!((pieces[0].start_uv.x() - start_u).abs() < 1e-9);
        assert!(
            (pieces[3].end_uv.x() - (start_u - TAU)).abs() < 1e-9,
            "reversed rim must close a period BELOW its start, got {}",
            pieces[3].end_uv.x()
        );
        for w in pieces.windows(2) {
            assert!((w[0].end_uv.x() - w[1].start_uv.x()).abs() < 1e-9);
            assert!(
                w[1].start_uv.x() < w[0].start_uv.x(),
                "reversed rim UV must decrease monotonically"
            );
        }
    }

    use crate::builder::pcurve_compute::cone_ellipse_fixture::{
        assert_pcurve_follows, lifted_u, oblique_cone,
    };

    /// The ellipse of [`oblique_cone`] at slope `m` as a rim starting at its
    /// parameter 2. Also the `u` its point at parameter 4 reaches along the
    /// traversal.
    fn oblique_cone_rim(m: f64, forward: bool) -> (FaceSurface, OrientedPCurveEdge, Point3, f64) {
        use std::f64::consts::TAU;

        let (surface, ellipse) = oblique_cone(m);
        let walk = |from: f64, to: f64| lifted_u(&surface, &ellipse, from, to);
        // A closed rim's UVs run its curve's way round, whatever its
        // traversal.
        let (u_start, u_end) = walk(2.0, 2.0 + TAU);
        assert!(((u_end - u_start).abs() - TAU).abs() < 1e-9);
        let (_, v_start) = surface.project_point(ellipse.evaluate(2.0)).unwrap();
        let split_at = if forward { 4.0 } else { 4.0 - TAU };
        let (_, reached) = walk(2.0, split_at);
        let start = ellipse.evaluate(2.0);
        let edge = OrientedPCurveEdge {
            curve_3d: EdgeCurve::Ellipse(ellipse.clone()),
            pcurve: Curve2D::Line(
                Line2D::new(Point2::new(u_start, v_start), Vec2::new(1.0, 0.0)).unwrap(),
            ),
            start_uv: Point2::new(u_start, v_start),
            end_uv: Point2::new(u_end, v_start),
            start_3d: start,
            end_3d: start,
            forward,
            source_edge_idx: None,
            pave_block_id: None,
        };
        (surface, edge, ellipse.evaluate(4.0), reached)
    }

    /// The rim split at its parameter 4, run either way round, as an
    /// outline's edge and as a hole woven into a curved face, at slopes
    /// 0.96, 0.99 and 0.99999: the split takes the `u` the rim reaches along
    /// its traversal, and the two pieces run one turn from the start in that
    /// sense. A split read on the copy nearest an even advance with the
    /// parameter lands a turn off.
    #[test]
    fn an_oblique_cone_rim_splits_on_the_turn_it_runs() {
        use std::f64::consts::TAU;
        type Split = fn(
            Vec<OrientedPCurveEdge>,
            &[Point3],
            Option<&PlaneFrame>,
            &FaceSurface,
            f64,
        ) -> Vec<OrientedPCurveEdge>;
        let entries: [(&str, Split); 2] = [
            ("outline", split_boundary_edges_at_3d_points),
            ("hole", split_hole_edges_at_3d_points),
        ];
        for m in [0.96, 0.99, 0.99999] {
            for (entry, split_at) in entries {
                for forward in [true, false] {
                    let what = format!("slope {m}, {entry}, forward {forward}");
                    let (surface, edge, split, reached) = oblique_cone_rim(m, forward);
                    let (start_u, end_u) = (edge.start_uv.x(), edge.end_uv.x());
                    let native = (end_u - start_u).signum();
                    let sense = if forward { native } else { -native };
                    let pieces = split_at(vec![edge], &[split], None, &surface, 1e-7);
                    assert_eq!(pieces.len(), 2, "{what}: one split, two pieces");
                    let at = pieces[0].end_uv.x();
                    assert!(
                        (at - reached).abs() < 1e-9,
                        "{what}: the split at u {at}, the rim reaches it at {reached}"
                    );
                    assert!((pieces[1].start_uv.x() - at).abs() < 1e-12, "{what}");
                    assert!((pieces[0].start_uv.x() - start_u).abs() < 1e-12, "{what}");
                    assert!(
                        (pieces[1].end_uv.x() - sense.madd(TAU, start_u)).abs() < 1e-9,
                        "{what}: the rim closes at {}",
                        pieces[1].end_uv.x()
                    );
                    let ahead = sense * (at - start_u);
                    assert!(
                        ahead > 0.0 && ahead < TAU,
                        "{what}: the split lies {ahead} along the turn"
                    );
                }
            }
        }
    }

    /// An open arc of the ellipse of [`oblique_cone`], from its parameter 2
    /// to its parameter 8, nearly a whole turn, woven into the cone as a
    /// hole and split at seven points, run either way, at slopes 0.96, 0.99
    /// and 0.99999. Each split takes the `u` and `v` the arc reaches along
    /// its traversal (at slope 0.96, at parameters 3.7 and 4, its `u` stands
    /// more than half a turn off an even advance between the arc's ends; at
    /// slope 0.99999 nearly the whole turn of `u` lies within a hundredth of
    /// the parameter round the near vertex, at `pi`), and each piece's
    /// pcurve runs from the piece's start to its end, following the
    /// ellipse's `(u, v)` with `u` running one way
    /// ([`assert_pcurve_follows`]).
    #[test]
    fn an_oblique_cone_arc_splits_on_the_turn_it_runs() {
        let params = [2.6, 3.0, 3.4, 3.7, 4.0, 5.0, 7.0];
        for m in [0.96, 0.99, 0.99999] {
            let (surface, ellipse) = oblique_cone(m);
            let at = |a: f64| ellipse.evaluate(a);
            for forward in [true, false] {
                let what = format!("slope {m}, forward {forward}");
                let (first, last) = if forward { (2.0, 8.0) } else { (8.0, 2.0) };
                let (start_u, end_u) = lifted_u(&surface, &ellipse, first, last);
                let (_, start_v) = surface.project_point(at(first)).unwrap();
                let (_, end_v) = surface.project_point(at(last)).unwrap();
                let (start_uv, end_uv) = (Point2::new(start_u, start_v), Point2::new(end_u, end_v));
                let edge = OrientedPCurveEdge {
                    curve_3d: EdgeCurve::Ellipse(ellipse.clone()),
                    pcurve: Curve2D::Line(Line2D::new(start_uv, end_uv - start_uv).unwrap()),
                    start_uv,
                    end_uv,
                    start_3d: at(first),
                    end_3d: at(last),
                    forward,
                    source_edge_idx: None,
                    pave_block_id: None,
                };
                let splits: Vec<Point3> = params.iter().map(|&a| at(a)).collect();
                let pieces =
                    split_hole_edges_at_3d_points(vec![edge], &splits, None, &surface, 1e-7);
                assert_eq!(pieces.len(), params.len() + 1, "{what}");
                let mut order = params.to_vec();
                if !forward {
                    order.reverse();
                }
                for (piece, &a) in pieces.iter().zip(&order) {
                    let (_, u) = lifted_u(&surface, &ellipse, first, a);
                    let (_, v) = surface.project_point(at(a)).unwrap();
                    assert!(
                        (piece.end_3d - at(a)).length() < 1e-9 * (1.0 + v.abs()),
                        "{what}: the split at {a} is out of order"
                    );
                    assert!(
                        (piece.end_uv.x() - u).abs() < 1e-9
                            && (piece.end_uv.y() - v).abs() < 1e-9 * (1.0 + v.abs()),
                        "{what}: the split at {a} takes {:?}, the arc reaches it at ({u}, {v})",
                        piece.end_uv
                    );
                }
                for w in pieces.windows(2) {
                    assert!((w[1].start_uv - w[0].end_uv).length() < 1e-12, "{what}");
                }
                let mut runs = vec![first];
                runs.extend(order.iter().copied());
                runs.push(last);
                for (k, piece) in pieces.iter().enumerate() {
                    let ends = (piece.pcurve.evaluate(0.0), piece.pcurve.evaluate(1.0));
                    let size = 1.0 + piece.start_uv.y().abs().max(piece.end_uv.y().abs());
                    assert!(
                        (ends.0 - piece.start_uv).length() < 1e-6 * size
                            && (ends.1 - piece.end_uv).length() < 1e-6 * size,
                        "{what}: the pcurve of {:?} -> {:?} runs {ends:?}",
                        piece.start_uv,
                        piece.end_uv
                    );
                    assert_pcurve_follows(
                        &piece.pcurve,
                        &surface,
                        &ellipse,
                        (runs[k], runs[k + 1]),
                        &format!("{what}, piece {k}"),
                    );
                }
                assert!((pieces[0].start_uv - start_uv).length() < 1e-12, "{what}");
                assert!(
                    (pieces[params.len()].end_uv - end_uv).length() < 1e-12,
                    "{what}"
                );
            }
        }
    }

    /// A closed rim whose circle turns against the cylinder's u (its normal
    /// opposes the axis, as on a mirrored cylinder), seamed at its own
    /// parameter 3pi/2: its samples run from `u_seam` down to `u_seam - 2pi`.
    fn closed_rim_edge_against_u(forward: bool) -> (FaceSurface, OrientedPCurveEdge, Vec<Point3>) {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::Vec3;
        use std::f64::consts::TAU;

        let cyl =
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 5.0)
                .unwrap();
        let surface = FaceSurface::Cylinder(cyl);
        let circle = Circle3D::new_with_ref(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            5.0,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap();
        let seam_angle = 1.5 * std::f64::consts::PI;
        let seam = circle.evaluate(seam_angle);
        let (u_seam, _) = surface.project_point(seam).unwrap();
        let edge = OrientedPCurveEdge {
            curve_3d: EdgeCurve::Circle(circle.clone()),
            pcurve: Curve2D::Line(
                Line2D::new(Point2::new(u_seam, 0.0), Vec2::new(-1.0, 0.0)).unwrap(),
            ),
            start_uv: Point2::new(u_seam, 0.0),
            end_uv: Point2::new(u_seam - TAU, 0.0),
            start_3d: seam,
            end_3d: seam,
            forward,
            source_edge_idx: None,
            pave_block_id: None,
        };
        let splits = vec![
            circle.evaluate(seam_angle - 0.3),
            circle.evaluate(seam_angle + 0.3),
            circle.evaluate(seam_angle + std::f64::consts::PI),
        ];
        (surface, edge, splits)
    }

    #[test]
    fn a_rim_turning_against_u_splits_where_its_points_project() {
        use std::f64::consts::TAU;
        for forward in [true, false] {
            let (surface, edge, splits) = closed_rim_edge_against_u(forward);
            let start_u = edge.start_uv.x();
            let pieces =
                split_boundary_edges_at_3d_points(vec![edge], &splits, None, &surface, 1e-7);
            assert_eq!(pieces.len(), 4, "3 splits must yield 4 rim pieces");
            // Forward, the rim runs down u; reversed, up.
            let sign: f64 = if forward { -1.0 } else { 1.0 };
            assert!(
                (pieces[3].end_uv.x() - sign.madd(TAU, start_u)).abs() < 1e-9,
                "forward {forward}: the rim closes at {}",
                pieces[3].end_uv.x()
            );
            for piece in &pieces {
                // Each joint's stored u is where its point projects, a whole
                // number of periods away.
                let (u, _) = surface.project_point(piece.end_3d).unwrap();
                let turns = (piece.end_uv.x() - u) / TAU;
                assert!(
                    (turns - turns.round()).abs() < 1e-9,
                    "forward {forward}: a joint at u {} projects to {u}",
                    piece.end_uv.x()
                );
            }
        }
    }

    #[test]
    fn nurbs_section_splits_ordered_along_reversed_twin() {
        // The reverse twin stores the SAME curve but swapped endpoints, so
        // ascending natural-domain `t` runs end→start, while the edge's own
        // fraction runs start→end; the splits must come back ordered from
        // `start_3d` (nearest first) or the piece-building loop emits
        // overlapping pieces.
        let edge = parabola_section_edge(true);
        let eval = |t: f64| evaluate_edge_at_t(&edge.curve_3d, edge.start_3d, edge.end_3d, t);
        assert!((eval(0.0) - edge.start_3d).length() < 1e-9);
        let (sp_a, sp_b) = (eval(0.3), eval(0.7));
        let splits = find_splits_on_nurbs_section(&edge, &[sp_b, sp_a], 1e-3, false);
        assert_eq!(splits.len(), 2);
        assert!((splits[0].1 - sp_a).length() < 1e-6);
        assert!((splits[1].1 - sp_b).length() < 1e-6);
        let d0 = (splits[0].1 - edge.start_3d).length();
        let d1 = (splits[1].1 - edge.start_3d).length();
        assert!(d0 < d1, "splits must walk start_3d → end_3d");
    }

    #[test]
    fn line_split_accepts_weld_band_probe_and_returns_the_foot() {
        // A probe 5 tol off the line must still anchor (section endpoints
        // carry a few tol of clip rounding), and the returned point must be
        // the exact foot on the line so wires stay on-edge.
        let tol = 1e-7;
        let edge = OrientedPCurveEdge {
            curve_3d: EdgeCurve::Line,
            pcurve: Curve2D::Line(Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap()),
            start_uv: Point2::new(0.0, 0.0),
            end_uv: Point2::new(10.0, 0.0),
            start_3d: Point3::new(0.0, 0.0, 0.0),
            end_3d: Point3::new(10.0, 0.0, 0.0),
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        };
        let probe = Point3::new(4.0, 5.0 * tol, 0.0);
        let splits = find_splits_on_line(&edge, &[probe], tol);
        assert_eq!(splits.len(), 1, "weld-band probe must anchor");
        let (t, foot) = splits[0];
        assert!((t - 0.4).abs() < 1e-9);
        assert!(
            foot.y().abs() < 1e-15,
            "returned point must be the foot on the line, got y={}",
            foot.y()
        );
        // Beyond the weld band: rejected.
        let far = Point3::new(4.0, 200.0 * tol, 0.0);
        assert!(find_splits_on_line(&edge, &[far], tol).is_empty());
    }

    /// A closed planar ellipse split once, away from its vertex, comes out
    /// in four pieces, so neither half shares both endpoints with the other
    /// or with a chord across the rim.
    #[test]
    fn closed_planar_ellipse_split_once_is_paved_at_both_halves() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::vec::Vec3;

        let normal = Vec3::new(0.0, 0.0, 1.0);
        let ellipse = Ellipse3D::new(Point3::new(0.0, 0.0, 0.0), normal, 4.0, 2.0).unwrap();
        let vertex = ellipse.evaluate(0.7);
        let opposite = ellipse.evaluate(0.7 + std::f64::consts::PI);
        let surface = FaceSurface::Plane { normal, d: 0.0 };
        let frame = PlaneFrame::from_plane_face(normal, &[vertex, opposite]);
        let edge = OrientedPCurveEdge {
            curve_3d: EdgeCurve::Ellipse(ellipse.clone()),
            pcurve: Curve2D::Line(Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap()),
            start_uv: frame.project(vertex),
            end_uv: frame.project(vertex),
            start_3d: vertex,
            end_3d: vertex,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        };
        let pieces = split_boundary_edges_at_3d_points(
            vec![edge],
            &[opposite],
            Some(&frame),
            &surface,
            1e-7,
        );
        assert_eq!(pieces.len(), 4);
        for (i, a) in pieces.iter().enumerate() {
            assert!(
                (a.start_3d - a.end_3d).length() > 1e-6,
                "piece {i} is degenerate"
            );
            for b in &pieces[i + 1..] {
                let same = (a.start_3d - b.start_3d).length() < 1e-9
                    && (a.end_3d - b.end_3d).length() < 1e-9
                    || (a.start_3d - b.end_3d).length() < 1e-9
                        && (a.end_3d - b.start_3d).length() < 1e-9;
                assert!(!same, "two pieces share both endpoints");
            }
            for p in [a.start_3d, a.end_3d] {
                assert!((ellipse.evaluate(ellipse.project(p)) - p).length() < 1e-9);
            }
        }
    }

    /// A whole circle of radius 25 round the z axis (a torus's outer
    /// equator, a sphere's equator) seamed away from its circle's own zero
    /// angle and split three times tiles the ring once, walked either way:
    /// the split parameters run from the edge's start, not from the
    /// circle's origin.
    #[test]
    fn a_closed_ring_split_from_its_seam_tiles_the_ring_once() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::{SphericalSurface, ToroidalSurface};
        use brepkit_math::vec::Vec3;
        use std::f64::consts::{PI, TAU};

        let origin = Point3::new(0.0, 0.0, 0.0);
        for surface in [
            FaceSurface::Torus(ToroidalSurface::new(origin, 20.0, 5.0).unwrap()),
            FaceSurface::Sphere(SphericalSurface::new(origin, 25.0).unwrap()),
        ] {
            let circle = Circle3D::new_with_ref(
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                25.0,
                Vec3::new(1.0, 0.0, 0.0),
            )
            .unwrap();
            let seam_angle = 1.5 * PI;
            let seam = circle.evaluate(seam_angle);
            let splits = vec![
                circle.evaluate(seam_angle - 0.3),
                circle.evaluate(seam_angle + 0.3),
                circle.evaluate(seam_angle + PI),
            ];
            for forward in [true, false] {
                let edge = OrientedPCurveEdge {
                    curve_3d: EdgeCurve::Circle(circle.clone()),
                    pcurve: Curve2D::Line(
                        Line2D::new(Point2::new(seam_angle, 0.0), Vec2::new(1.0, 0.0)).unwrap(),
                    ),
                    start_uv: Point2::new(seam_angle, 0.0),
                    end_uv: Point2::new(seam_angle + TAU, 0.0),
                    start_3d: seam,
                    end_3d: seam,
                    forward,
                    source_edge_idx: None,
                    pave_block_id: None,
                };
                let pieces =
                    split_boundary_edges_at_3d_points(vec![edge], &splits, None, &surface, 1e-7);
                assert_eq!(
                    pieces.len(),
                    4,
                    "forward {forward}: {} pieces",
                    pieces.len()
                );
                for w in pieces.windows(2) {
                    assert!(
                        (w[0].end_3d - w[1].start_3d).length() < 1e-9,
                        "forward {forward}: pieces do not chain"
                    );
                }
                let sweep = chain_sweep(&pieces, &surface, forward);
                assert!(
                    (sweep - TAU).abs() < 1e-9,
                    "{} forward {forward}: the pieces sweep {sweep}",
                    surface.type_tag()
                );
            }
        }
    }

    /// A quarter of a torus meridian walked against its circle, from the
    /// tube's top down to its outer equator, splits at a point on that
    /// quarter and at none on the other three.
    #[test]
    fn a_reversed_meridian_splits_only_on_its_own_arc() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_math::vec::Vec3;
        use std::f64::consts::FRAC_PI_2;

        let surface = FaceSurface::Torus(
            ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 20.0, 5.0).unwrap(),
        );
        // Counterclockwise about -y the circle turns from +x up to +z, so
        // the stored arc from the equator to the top is the quarter.
        let circle =
            Circle3D::new(Point3::new(20.0, 0.0, 0.0), Vec3::new(0.0, -1.0, 0.0), 5.0).unwrap();
        let (top, equator) = (Point3::new(20.0, 0.0, 5.0), Point3::new(25.0, 0.0, 0.0));
        let edge = OrientedPCurveEdge {
            curve_3d: EdgeCurve::Circle(circle),
            pcurve: Curve2D::Line(
                Line2D::new(Point2::new(0.0, FRAC_PI_2), Vec2::new(0.0, -1.0)).unwrap(),
            ),
            start_uv: Point2::new(0.0, FRAC_PI_2),
            end_uv: Point2::new(0.0, 0.0),
            start_3d: top,
            end_3d: equator,
            forward: false,
            source_edge_idx: None,
            pave_block_id: None,
        };
        let inner_equator = Point3::new(15.0, 0.0, 0.0);
        let pieces = split_boundary_edges_at_3d_points(
            vec![edge.clone()],
            &[inner_equator],
            None,
            &surface,
            1e-7,
        );
        assert_eq!(pieces.len(), 1, "split at a point off the quarter");

        let half = std::f64::consts::FRAC_1_SQRT_2 * 5.0;
        let between = Point3::new(20.0 + half, 0.0, half);
        let pieces =
            split_boundary_edges_at_3d_points(vec![edge], &[between], None, &surface, 1e-7);
        assert_eq!(pieces.len(), 2, "the quarter is not split where it runs");
        assert!((pieces[0].start_3d - top).length() < 1e-9);
        assert!((pieces[0].end_3d - between).length() < 1e-9);
        assert!((pieces[1].start_3d - between).length() < 1e-9);
        assert!((pieces[1].end_3d - equator).length() < 1e-9);
    }

    /// A latitude rim of a ball face charted clear of its poles, its circle
    /// turning with `u` or against it, walked either way round and split at
    /// two points: the pieces run one turn of `u` from the start the way the
    /// walk runs, the last back to the start, and each piece's pcurve lies
    /// on the copy its start lies on. The rim's stored end reads its circle's
    /// own sense, a turn the other way for a rim walked against it.
    #[test]
    fn a_ball_rim_split_runs_one_turn_the_way_it_is_walked() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::SphericalSurface;
        use brepkit_math::vec::Vec3;
        use std::f64::consts::TAU;

        let surface =
            FaceSurface::Sphere(SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 1.0).unwrap());
        let (height, rho) = (0.3_f64, (1.0_f64 - 0.09).sqrt());
        let at = |a: f64| Point3::new(rho * a.cos(), rho * a.sin(), height);
        let uv = |p: Point3| {
            let (u, v) = surface.project_point(p).unwrap();
            Point2::new(u, v)
        };
        let periods = crate::builder::pcurve_compute::surface_periods(&surface);
        for sense in [1.0_f64, -1.0] {
            let circle = Circle3D::new(
                Point3::new(0.0, 0.0, height),
                Vec3::new(0.0, 0.0, sense),
                rho,
            )
            .unwrap();
            for forward in [true, false] {
                let what = format!("circle sense {sense}, forward {forward}");
                let start = at(1.0);
                let start_uv = uv(start);
                let edge = OrientedPCurveEdge {
                    curve_3d: EdgeCurve::Circle(circle.clone()),
                    pcurve: Curve2D::Line(Line2D::new(start_uv, Vec2::new(sense, 0.0)).unwrap()),
                    start_uv,
                    end_uv: Point2::new(TAU.madd(sense, start_uv.x()), start_uv.y()),
                    start_3d: start,
                    end_3d: start,
                    forward,
                    source_edge_idx: None,
                    pave_block_id: None,
                };
                let pieces = split_clear_ball_edges_at_3d_points(
                    vec![edge],
                    &[at(2.5), at(4.0)],
                    &surface,
                    1e-7,
                );
                assert_eq!(pieces.len(), 3, "{what}");
                let walk = if forward { sense } else { -sense };
                for w in pieces.windows(2) {
                    assert!((w[0].end_uv - w[1].start_uv).length() < 1e-12, "{what}");
                }
                for p in &pieces {
                    let step = p.end_uv.x() - p.start_uv.x();
                    assert!(step * walk > 0.0 && step.abs() < TAU, "{what}: step {step}");
                    assert_eq!(
                        pcurve_shift_to(&p.pcurve, p.start_uv, periods),
                        (0.0, 0.0),
                        "{what}"
                    );
                }
                let last = pieces[2].end_uv.x();
                assert!(
                    (last - TAU.madd(walk, start_uv.x())).abs() < 1e-9,
                    "{what}: the rim closes at u {last}"
                );
            }
        }
    }
}

#[cfg(test)]
mod hole_copy_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::surfaces::CylindricalSurface;
    use brepkit_math::vec::{Point2, Vec3};

    /// The end of `pcurve` nearest `uv`, read in the curve's own terms.
    fn nearest_end(pcurve: &Curve2D, uv: Point2) -> Point2 {
        match pcurve {
            Curve2D::Line(line) => line.evaluate(line.project(uv)),
            Curve2D::Nurbs(n) => {
                let k = n.knots();
                let (a, b) = (n.evaluate(k[0]), n.evaluate(k[k.len() - 1]));
                if (a - uv).length() <= (b - uv).length() {
                    a
                } else {
                    b
                }
            }
            Curve2D::Circle(c) => c.evaluate(c.project(uv)),
            Curve2D::Ellipse(e) => (0..=360)
                .map(|k| e.evaluate(f64::from(k).to_radians()))
                .min_by(|p, q| (*p - uv).length().total_cmp(&(*q - uv).length()))
                .unwrap(),
        }
    }

    /// A woven hole's spline edge and a section's end 5e-7 off it, the error
    /// of a fitted curve: the weave's contact test takes the end as on the
    /// edge, and the split makes the junction there.
    #[test]
    fn a_hole_spline_splits_at_a_section_end_its_fit_error_off_it() {
        let cyl =
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap();
        let surface = FaceSurface::Cylinder(cyl);
        let angle = 0.2_f64;
        let (a, b) = (
            Point3::new(angle.cos(), angle.sin(), 0.0),
            Point3::new(angle.cos(), angle.sin(), 2.0),
        );
        let uv = |p: Point3| {
            let (u, v) = surface.project_point(p).unwrap();
            Point2::new(u, v)
        };
        let ruling =
            NurbsCurve::new(1, vec![0.0, 0.0, 1.0, 1.0], vec![a, b], vec![1.0, 1.0]).unwrap();
        let edge = OrientedPCurveEdge {
            curve_3d: EdgeCurve::NurbsCurve(ruling),
            pcurve: Curve2D::Line(Line2D::new(uv(a), uv(b) - uv(a)).unwrap()),
            start_uv: uv(a),
            end_uv: uv(b),
            start_3d: a,
            end_3d: b,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        };
        let off = Point3::new(angle.cos() * (1.0 + 5e-7), angle.sin() * (1.0 + 5e-7), 1.0);
        let pieces = split_hole_edges_at_3d_points(vec![edge], &[off], None, &surface, 1e-7);
        assert_eq!(
            pieces.len(),
            2,
            "the spline did not split at the section's end"
        );
        assert!((pieces[0].end_3d - off).length() < 1e-12);
    }

    /// A hole edge on a unit cylinder along `curve` from `a` to `b`, and a
    /// point on it at `mid` moved `off` out from the axis.
    fn hole_conic(
        curve: EdgeCurve,
        a: Point3,
        b: Point3,
        mid: Point3,
        off: f64,
    ) -> (OrientedPCurveEdge, Point3, FaceSurface) {
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap(),
        );
        let uv = |p: Point3| {
            let (u, v) = surface.project_point(p).unwrap();
            Point2::new(u, v)
        };
        let edge = OrientedPCurveEdge {
            curve_3d: curve,
            pcurve: Curve2D::Line(Line2D::new(uv(a), uv(b) - uv(a)).unwrap()),
            start_uv: uv(a),
            end_uv: uv(b),
            start_3d: a,
            end_3d: b,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        };
        let out = Vec3::new(mid.x(), mid.y(), 0.0).normalize().unwrap();
        (edge, mid + out * off, surface)
    }

    /// A woven hole's arc and ellipse, each with a section's end 5e-7 off
    /// it: the weave's contact test takes the end as on the edge, and the
    /// split makes the junction at the end's foot on the edge. An end 2e-5
    /// off, past the weld band, splits neither. The boundary splitter keeps
    /// its own band, `tol`.
    #[test]
    fn a_hole_conic_splits_at_a_section_end_its_fit_error_off_it() {
        use brepkit_math::curves::{Circle3D, Ellipse3D};
        let tol = 1e-7;
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
        let tilt = 0.4_f64;
        let ellipse = Ellipse3D::new_with_ref(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(-tilt.sin(), 0.0, tilt.cos()),
            1.0 / tilt.cos(),
            1.0,
            Vec3::new(tilt.cos(), 0.0, tilt.sin()),
        )
        .unwrap();
        let off_curve = |curve: &EdgeCurve, p: Point3| match curve {
            EdgeCurve::Circle(c) => (c.evaluate(c.project(p)) - p).length(),
            EdgeCurve::Ellipse(e) => (e.evaluate(e.project(p)) - p).length(),
            EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => f64::INFINITY,
        };
        let cases = [
            (
                EdgeCurve::Circle(circle.clone()),
                [0.2, 0.7, 1.2].map(|t| circle.evaluate(t)),
            ),
            (
                EdgeCurve::Ellipse(ellipse.clone()),
                [0.2, 0.7, 1.2].map(|t| ellipse.evaluate(t)),
            ),
        ];
        for (curve, [a, mid, b]) in cases {
            let label = curve.type_tag();
            let (edge, end, surface) = hole_conic(curve.clone(), a, b, mid, 5e-7);
            let pieces = split_hole_edges_at_3d_points(vec![edge], &[end], None, &surface, tol);
            assert_eq!(
                pieces.len(),
                2,
                "{label}: the hole did not split at the end"
            );
            let joint = pieces[0].end_3d;
            assert!(
                off_curve(&curve, joint) < 1e-12,
                "{label}: the joint is off the edge"
            );
            assert!(
                (joint - end).length() < 1e-6,
                "{label}: the joint is not at the end"
            );
            assert!((pieces[1].start_3d - joint).length() < 1e-15);

            let (edge, end, surface) = hole_conic(curve.clone(), a, b, mid, 5e-7);
            let pieces = split_boundary_edges_at_3d_points(vec![edge], &[end], None, &surface, tol);
            assert_eq!(pieces.len(), 1, "{label}: the boundary split took the end");

            let (edge, end, surface) = hole_conic(curve, a, b, mid, 2e-5);
            let pieces = split_hole_edges_at_3d_points(vec![edge], &[end], None, &surface, tol);
            assert_eq!(
                pieces.len(),
                1,
                "{label}: an end past the weld band split the hole"
            );
        }
    }

    /// A spline rim on a unit cylinder at z = 3 over u = 0 to 5, through
    /// poles at every half unit of u, whose first four fifths in u lie on
    /// the first tenth of its knots; with its poles.
    fn uneven_rim(surface: &FaceSurface) -> (OrientedPCurveEdge, Vec<Point3>) {
        let z = 3.0;
        let poles: Vec<Point3> = (0..=10)
            .map(|k| surface.evaluate(0.5 * f64::from(k), z).unwrap())
            .collect();
        let mut knots = vec![0.0, 0.0];
        knots.extend((1..=8).map(|k| 0.0125 * f64::from(k)));
        knots.extend([0.55, 1.0, 1.0]);
        let rim = NurbsCurve::new(1, knots, poles.clone(), vec![1.0; poles.len()]).unwrap();
        let edge = OrientedPCurveEdge {
            curve_3d: EdgeCurve::NurbsCurve(rim),
            pcurve: Curve2D::Line(
                Line2D::new(
                    Point2::new(0.0, z),
                    Point2::new(5.0, z) - Point2::new(0.0, z),
                )
                .unwrap(),
            ),
            start_uv: Point2::new(0.0, z),
            end_uv: Point2::new(5.0, z),
            start_3d: poles[0],
            end_3d: poles[10],
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        };
        (edge, poles)
    }

    fn unit_cylinder() -> FaceSurface {
        FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap(),
        )
    }

    /// A woven hole's spline rim with uneven knots ([`uneven_rim`]): a split
    /// at u = 3.9 sits at a tenth of the way by parameter, and still takes
    /// the copy of the period the rim runs on there.
    #[test]
    fn a_hole_spline_with_uneven_knots_splits_on_its_own_copy() {
        let surface = unit_cylinder();
        let (edge, poles) = uneven_rim(&surface);
        let split = poles[7] + (poles[8] - poles[7]) * 0.8;
        let pieces = split_hole_edges_at_3d_points(vec![edge], &[split], None, &surface, 1e-7);
        assert_eq!(pieces.len(), 2);
        let u = pieces[0].end_uv.x();
        assert!((u - 3.9).abs() < 0.05, "the split took u = {u}");
        assert!((pieces[1].start_uv.x() - u).abs() < 1e-12);
    }

    /// The walk along a spline returns for a fraction or a start UV that is
    /// not finite, and gives no copy; for a finite fraction it gives one.
    #[test]
    fn the_walk_along_a_spline_returns_on_values_that_are_not_finite() {
        let surface = unit_cylinder();
        let periods = crate::builder::pcurve_compute::surface_periods(&surface);
        let (edge, _) = uneven_rim(&surface);
        for t in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(walked_uv(&edge, t, &surface, periods).is_none(), "t = {t}");
        }
        let mut lost = edge.clone();
        lost.start_uv = Point2::new(f64::NAN, 3.0);
        assert!(walked_uv(&lost, 0.05, &surface, periods).is_none());
        let walked = walked_uv(&edge, 0.1, &surface, periods).unwrap();
        assert!(
            (walked.x() - 4.0).abs() < 1e-9,
            "the walk took u = {}",
            walked.x()
        );
    }

    /// An arc of the unit cylinder's ring at z = 3 from u = 0 to u = 6 as a
    /// rational quadratic spline that packs its first 5.6 radians, four
    /// pieces, into the first thousandth of its knots, each way along it.
    /// Its `u` at any fraction past a thousandth lies past 5.6 on its own
    /// turn. A walk that checked only each step's middle and end saw a step
    /// back of 0.68, under an eighth of a turn, across those pieces, and
    /// read the arc a turn short there.
    #[test]
    fn the_walk_along_a_spline_cannot_skip_a_turn_packed_into_one_step() {
        use std::f64::consts::TAU;
        let surface = unit_cylinder();
        let periods = crate::builder::pcurve_compute::surface_periods(&surface);
        let z = 3.0;
        // The point at `u` on the ring of radius `r` about the axis at z.
        let axis_point = Point3::new(0.0, 0.0, z);
        let at = |u: f64, r: f64| axis_point + (surface.evaluate(u, z).unwrap() - axis_point) * r;
        let ends = [0.0, 1.4, 2.8, 4.2, 5.6, 6.0];
        let (mut poles, mut weights) = (vec![at(0.0, 1.0)], vec![1.0]);
        for w in ends.windows(2) {
            let half = 0.5 * (w[1] - w[0]);
            poles.extend([at(w[0] + half, 1.0 / half.cos()), at(w[1], 1.0)]);
            weights.extend([half.cos(), 1.0]);
        }
        let mut knots = vec![0.0; 3];
        for k in 1..=4 {
            let knot = 0.00025 * f64::from(k);
            knots.extend([knot, knot]);
        }
        knots.extend([1.0; 3]);
        let arc = NurbsCurve::new(2, knots, poles.clone(), weights).unwrap();
        let (first, last) = (poles[0], poles[poles.len() - 1]);
        let edge = |forward: bool| {
            let (start_3d, end_3d, start_uv, end_uv) = if forward {
                (first, last, Point2::new(0.0, z), Point2::new(6.0, z))
            } else {
                (last, first, Point2::new(6.0, z), Point2::new(0.0, z))
            };
            OrientedPCurveEdge {
                curve_3d: EdgeCurve::NurbsCurve(arc.clone()),
                pcurve: Curve2D::Line(Line2D::new(start_uv, end_uv - start_uv).unwrap()),
                start_uv,
                end_uv,
                start_3d,
                end_3d,
                forward,
                source_edge_idx: None,
                pave_block_id: None,
            }
        };
        for forward in [true, false] {
            for t in [0.05, 0.5, 0.95] {
                let walked = walked_uv(&edge(forward), t, &surface, periods).unwrap();
                let param = if forward { t } else { 1.0 - t };
                let (want, _) = surface.project_point(arc.evaluate(param)).unwrap();
                let want = want.rem_euclid(TAU);
                assert!(
                    want > 5.6 && (walked.x() - want).abs() < 1e-9,
                    "forward {forward}, t {t}: the walk took u = {}, the arc is at {want}",
                    walked.x()
                );
                assert!((walked.y() - z).abs() < 1e-9);
            }
        }
    }

    /// A woven hole's rim arc on a cylinder that runs from u = 0 to u = 5,
    /// more than half a turn, split at four fifths of the way: the split
    /// stays at u = 4, inside the arc's own span, and both pieces run on in
    /// u as the arc does.
    #[test]
    fn a_hole_arc_over_half_a_turn_splits_inside_its_own_span() {
        use brepkit_math::curves::Circle3D;
        let cyl =
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap();
        let surface = FaceSurface::Cylinder(cyl);
        let z = 3.0;
        let on = |u: f64| surface.evaluate(u, z).unwrap();
        let (a, b) = (on(0.0), on(5.0));
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, z), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
        let (ta, tb) = (circle.project(a), circle.project(b));
        let rim = EdgeCurve::Circle(circle);
        assert!((tb - ta).rem_euclid(std::f64::consts::TAU) > std::f64::consts::PI);
        let edge = OrientedPCurveEdge {
            curve_3d: rim,
            pcurve: Curve2D::Line(
                Line2D::new(
                    Point2::new(0.0, z),
                    Point2::new(5.0, z) - Point2::new(0.0, z),
                )
                .unwrap(),
            ),
            start_uv: Point2::new(0.0, z),
            end_uv: Point2::new(5.0, z),
            start_3d: a,
            end_3d: b,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        };
        let pieces = split_hole_edges_at_3d_points(vec![edge], &[on(4.0)], None, &surface, 1e-7);
        assert_eq!(pieces.len(), 2);
        let us: Vec<f64> = pieces
            .iter()
            .flat_map(|p| [p.start_uv.x(), p.end_uv.x()])
            .collect();
        assert!(
            us.windows(2).all(|w| w[1] >= w[0] - 1e-9) && (us[1] - 4.0).abs() < 1e-9,
            "{us:?}"
        );
    }

    /// A woven hole's spline edge, a ruling of a cylinder laid out on the
    /// copy of the period at u = 6.5, split where a section meets it: the
    /// new vertex and both pieces' pcurves stay on that copy.
    #[test]
    fn a_hole_edge_on_a_later_copy_of_the_period_splits_on_that_copy() {
        let cyl =
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap();
        let surface = FaceSurface::Cylinder(cyl);
        let angle = 0.2_f64;
        let (a, b) = (
            Point3::new(angle.cos(), angle.sin(), 0.0),
            Point3::new(angle.cos(), angle.sin(), 2.0),
        );
        // The ruling laid out a period past the surface's own u for it.
        let lift = |p: Point3| {
            let (u, v) = surface.project_point(p).unwrap();
            Point2::new(u + std::f64::consts::TAU, v)
        };
        let (ua, ub) = (lift(a), lift(b));
        let u = ua.x();
        let ruling =
            NurbsCurve::new(1, vec![0.0, 0.0, 1.0, 1.0], vec![a, b], vec![1.0, 1.0]).unwrap();
        let edge = OrientedPCurveEdge {
            curve_3d: EdgeCurve::NurbsCurve(ruling),
            pcurve: Curve2D::Line(Line2D::new(ua, ub - ua).unwrap()),
            start_uv: ua,
            end_uv: ub,
            start_3d: a,
            end_3d: b,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        };
        let middle = Point3::new(angle.cos(), angle.sin(), 1.0);
        let pieces = split_hole_edges_at_3d_points(vec![edge], &[middle], None, &surface, 1e-7);
        assert_eq!(pieces.len(), 2);
        for piece in &pieces {
            for uv in [piece.start_uv, piece.end_uv] {
                assert!(
                    (uv.x() - u).abs() < 1e-9,
                    "{:?} -> {:?}",
                    piece.start_uv,
                    piece.end_uv
                );
                assert!(
                    (nearest_end(&piece.pcurve, uv) - uv).length() < 1e-6,
                    "the pcurve of {:?} -> {:?} is off its ends",
                    piece.start_uv,
                    piece.end_uv
                );
            }
        }
    }
}

/// A point where two section edges meet inside both, with its witness: a
/// point of each curve, `apart` from each other, on either side of it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Meeting {
    /// The midpoint of the witness points.
    pub(super) at: Point3,
    /// How far apart the witness points lie.
    pub(super) apart: f64,
}

/// A pair of sections whose meetings [`section_meeting_points`] could not
/// settle within its budget.
#[derive(Debug)]
pub(super) struct UnsettledMeeting;

/// What [`read_section_meetings`] does at a pair it cannot read: a
/// B-spline, two lines, an arc over half a turn or of no length, a conic no
/// form on unit axes reads, a line of no length or square to the arc's
/// plane, or a pair proved not in one plane within a quarter of `tol`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OnUnread {
    /// Go on to the next pair: a face's own sections leave such a pair to
    /// their ends.
    Skip,
    /// End the reading there: its meetings are not known.
    Stop,
}

/// The meetings the finder proves among a face's sections, and the pair it
/// stopped at, by the indices of its two sections.
#[derive(Debug)]
pub(super) struct SectionReading {
    /// The meetings proved.
    pub(super) meetings: Vec<Meeting>,
    /// The pair not read that a reading with [`OnUnread::Stop`] ended at.
    pub(super) unread: Option<(usize, usize)>,
}

/// The distance from a circle or ellipse arc to a second curve, as a wave in
/// the arc's parameter `t`, read about the parameter `mid` with `s = t - mid`:
/// `c0 + c1 (cos s - 1) + d1 sin s + c2 (cos 2s - 1) + d2 sin 2s`. Read so,
/// each term is no larger than the arc's own reach from its middle point,
/// though the arc's centre lies far off. Its derivatives are bounded by its
/// amplitudes, which bounds it over any span from its value and slope at the
/// span's middle.
#[derive(Clone, Copy)]
struct Wave {
    /// The parameter the wave is read about.
    mid: f64,
    /// How far from `mid` it is read, at most.
    half: f64,
    c0: f64,
    c1: f64,
    d1: f64,
    c2: f64,
    d2: f64,
    /// Bounds on the error of the coefficients, as read in the value, the
    /// slope and the bend over the span.
    err: [f64; 3],
}

impl Wave {
    /// The wave of coefficients `[c0, c1, d1, c2, d2]` within `errors` of
    /// their own, read about `mid` up to `half` from it: the value's error
    /// is each coefficient's times its term's size there at most.
    fn new(mid: f64, half: f64, [c0, c1, d1, c2, d2]: [f64; 5], errors: [f64; 5]) -> Self {
        let [e0, e1, f1, e2, f2] = errors;
        let (first, second) = Self::reach(half);
        let err = [
            f2.madd(
                second.1,
                e2.madd(second.0, f1.madd(first.1, e1.madd(first.0, e0))),
            ),
            2.0f64.madd(e2 + f2, e1 + f1),
            4.0f64.madd(e2 + f2, e1 + f1),
        ];
        Self {
            mid,
            half,
            c0,
            c1,
            d1,
            c2,
            d2,
            err,
        }
    }

    /// The square of the length of `wm + wu (cos s - 1) + wv sin s`, each
    /// part within the bound that comes with it, read about `mid` up to
    /// `half` from it.
    fn square(
        mid: f64,
        half: f64,
        (wm, em): ((f64, f64), f64),
        (wu, eu): ((f64, f64), f64),
        (wv, ev): ((f64, f64), f64),
    ) -> Self {
        let dot = |a: (f64, f64), b: (f64, f64)| a.0.madd(b.0, a.1 * b.1);
        let (lm, lu, lv) = (wm.0.hypot(wm.1), wu.0.hypot(wu.1), wv.0.hypot(wv.1));
        // How far the product of two parts can stray, from theirs.
        let apart = |la: f64, ea: f64, lb: f64, eb: f64| la.madd(eb, lb.madd(ea, ea * eb));
        let e = f64::EPSILON;
        let (uu, vv, mu, mv, uv) = (
            apart(lu, eu, lu, eu),
            apart(lv, ev, lv, ev),
            apart(lm, em, lu, eu),
            apart(lm, em, lv, ev),
            apart(lu, eu, lv, ev),
        );
        Self::new(
            mid,
            half,
            [
                dot(wm, wm),
                2.0 * (dot(wm, wu) - dot(wu, wu)),
                2.0 * (dot(wm, wv) - dot(wu, wv)),
                0.5 * (dot(wu, wu) - dot(wv, wv)),
                dot(wu, wv),
            ],
            [
                (4.0 * e).madd(lm * lm, apart(lm, em, lm, em)),
                (8.0 * e).madd(lu.madd(lu, lm * lu), 2.0 * (mu + uu)),
                (8.0 * e).madd(lv.madd(lm, lu * lv), 2.0 * (mv + uv)),
                (4.0 * e).madd(lu.madd(lu, lv * lv), 0.5 * (uu + vv)),
                (4.0 * e).madd(lu * lv, uv),
            ],
        )
    }

    /// How large `|cos s - 1|` and `|sin s|`, and `|cos 2s - 1|` and
    /// `|sin 2s|`, grow within `half` of the middle.
    fn reach(half: f64) -> ((f64, f64), (f64, f64)) {
        let h = half.abs();
        (
            ((0.5 * h * h).min(2.0), h.min(1.0)),
            ((2.0 * h * h).min(2.0), (2.0 * h).min(1.0)),
        )
    }

    /// The wave and its first two derivatives at `t`.
    fn at(&self, t: f64) -> [f64; 3] {
        let s = t - self.mid;
        let (s1, c1) = s.sin_cos();
        let (s2, c2) = (2.0 * s).sin_cos();
        let half = (0.5 * s).sin();
        // `cos s - 1` and `cos 2s - 1`, read without the loss near nothing.
        let (m1, m2) = (-2.0 * half * half, -2.0 * s1 * s1);
        let g = self.d2.madd(
            s2,
            self.c2
                .madd(m2, self.d1.madd(s1, self.c1.madd(m1, self.c0))),
        );
        let g1 = (2.0 * self.d2).madd(
            c2,
            (-2.0 * self.c2).madd(s2, self.d1.madd(c1, -self.c1 * s1)),
        );
        let g2 = (-4.0 * self.d2).madd(
            s2,
            (-4.0 * self.c2).madd(c2, (-self.d1).madd(s1, -self.c1 * c1)),
        );
        [g, g1, g2]
    }

    /// Bounds on the size of the second and third derivatives anywhere.
    fn bounds(&self) -> (f64, f64) {
        let (a1, a2) = (self.c1.hypot(self.d1), self.c2.hypot(self.d2));
        (4.0f64.madd(a2, a1), 8.0f64.madd(a2, a1))
    }

    /// A bound on the error of the value, slope and bend as read: their
    /// rounding, and the coefficients' own error.
    fn rounding(&self) -> [f64; 3] {
        let (a1, a2) = (self.c1.hypot(self.d1), self.c2.hypot(self.d2));
        let (first, second) = Self::reach(self.half);
        let e = 32.0 * f64::EPSILON;
        [
            e.madd(
                a2.madd(
                    second.0 + second.1,
                    a1.madd(first.0 + first.1, self.c0.abs()),
                ),
                self.err[0],
            ),
            e.madd(2.0f64.madd(a2, a1), self.err[1]),
            e.madd(4.0f64.madd(a2, a1), self.err[2]),
        ]
    }
}

/// A band of wave values, low end first.
type Band = (f64, f64);

/// An arc in another conic's frame about its middle: the point there and
/// the two parts of the step from it, as `p + u (cos s - 1) + v sin s`.
type Parts = ((f64, f64), (f64, f64), (f64, f64));

/// An arc read in the frame of a circle or ellipse, where that conic is the
/// unit circle.
struct Frame {
    /// The conic's semi-axes, the longer first.
    sizes: (f64, f64),
    /// The arc in the frame.
    parts: Parts,
    /// A bound on the error of the arc's points as read in the frame.
    err: f64,
}

/// Where the points of another curve near a span of an arc lie against
/// that curve's section.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    /// All beyond the section: the span is clear of it.
    Beyond,
    /// Some within it and some beyond, by enough that halving the span
    /// may tell them apart.
    Across,
    /// Within it, or too close to tell.
    Within,
}

/// What a span of an arc must reach to come near another section.
enum Near {
    /// A segment from its start along `d`, the arc's middle point at `w`
    /// from its start within `e_w`, and the arc moving at most `reach` per
    /// unit of its parameter.
    Line {
        w: Vec3,
        e_w: f64,
        d: Vec3,
        reach: f64,
    },
    /// An arc of a circle or ellipse over its parameters from the first by
    /// the second.
    Conic { span: (f64, f64) },
}

/// How a stretch of the arc stands to the other curve.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reach {
    /// Proved farther than the tolerance.
    Out,
    /// Proved within the tolerance.
    Meet,
    /// Neither, the wave moving up (`true`) or down along it.
    Unsure(bool),
}

/// The runs of parameters in `(t0, t1)` where `wave` is proved within the
/// tolerance of the other curve, as `(start, end, best)` with `best` a
/// parameter of the run where the wave lies nearest `target`. Each run is
/// one junction, as the two curves stay within the tolerance across it.
///
/// `bands(m, h)` gives two bands that hold over the span `m - h` to `m + h`:
/// a wave value in the first is within the tolerance, one off the second is
/// farther. Each span read is proved off the second band, inside the first,
/// moving one way, or turning once, from the wave's value and slope at its
/// middle and the bounds on its bend and the bend's rate. A stretch the
/// bands do not settle must lead, one way, from a run to a stretch proved
/// farther or to the span's end, or lie between two runs. `None` where one
/// does not, or the budget runs out first: the curves may come within the
/// tolerance there unseen.
#[allow(clippy::too_many_lines)]
fn wave_runs(
    wave: &Wave,
    (t0, t1): (f64, f64),
    target: f64,
    bands: &dyn Fn(f64, f64) -> (Band, Band),
    place: &dyn Fn(f64, f64) -> Place,
) -> Option<Vec<(f64, f64, f64)>> {
    /// Intervals one pair may read before it is left unsettled.
    const BUDGET: usize = 4096;
    let (m2, m3) = wave.bounds();
    let [e0, e1, e2] = wave.rounding();
    let value = |t: f64| wave.at(t)[0];
    let slope = |t: f64| wave.at(t)[1];
    // A parameter in `(a, b)` where `f` crosses `level`, given the signs of
    // `f - level` at the ends differ.
    let cross = |f: &dyn Fn(f64) -> f64, (mut a, mut b): (f64, f64), level: f64| {
        let below_at_a = f(a) < level;
        for _ in 0..200 {
            let m = 0.5 * (a + b);
            if m <= a || m >= b {
                break;
            }
            if (f(m) < level) == below_at_a {
                a = m;
            } else {
                b = m;
            }
        }
        0.5 * (a + b)
    };
    // Spans with their bands, each lying in the first band throughout
    // (`true`) or moving one way (`false`).
    let mut pieces: Vec<(f64, f64, bool, Band, Band)> = Vec::new();
    let mut stack = vec![(t0, t1)];
    let mut read = 0;
    while let Some((a, b)) = stack.pop() {
        read += 1;
        if read > BUDGET {
            return None;
        }
        let (m, h) = (0.5 * (a + b), 0.5 * (b - a));
        let place = place(m, h);
        if place == Place::Beyond {
            continue;
        }
        let [g, g1, g2] = wave.at(m);
        let (meet, clear) = bands(m, h);
        let spread = (0.5 * m2 * h).madd(h, g1.abs().madd(h, e0));
        if g + spread < clear.0 || g - spread > clear.1 {
            continue;
        }
        if place == Place::Across && m > a && m < b {
            stack.extend([(m, b), (a, m)]);
            continue;
        }
        if g - spread >= meet.0 && g + spread <= meet.1 {
            pieces.push((a, b, true, meet, clear));
            continue;
        }
        if g1.abs() > m2.madd(h, e1) {
            pieces.push((a, b, false, meet, clear));
            continue;
        }
        if g2.abs() > m3.madd(h, e2) {
            // The slope moves one way, so it is nothing at one place at most.
            let (sa, sb) = (slope(a), slope(b));
            if (sa < 0.0) == (sb < 0.0) {
                pieces.push((a, b, false, meet, clear));
            } else {
                let c = cross(&slope, (a, b), 0.0);
                pieces.extend([(a, c, false, meet, clear), (c, b, false, meet, clear)]);
            }
            continue;
        }
        // Split, the far half first so the near one is read next.
        stack.extend([(m, b), (a, m)]);
    }
    pieces.sort_by(|x, y| x.0.total_cmp(&y.0));
    // Each piece cut where the wave crosses an end of either band, as
    // stretches with how they stand, gaps between pieces proved farther.
    let mut stretches: Vec<(f64, f64, Reach)> = Vec::new();
    let mut push = |x0: f64, x1: f64, reach: Reach| match stretches.last_mut() {
        Some(last) if last.2 == reach && last.1.to_bits() == x0.to_bits() => last.1 = x1,
        _ => stretches.push((x0, x1, reach)),
    };
    let mut reached = t0;
    for &(a, b, inside, meet, clear) in &pieces {
        if a > reached {
            push(reached, a, Reach::Out);
        }
        reached = b;
        if inside {
            push(a, b, Reach::Meet);
            continue;
        }
        let (ga, gb) = (value(a), value(b));
        let mut cuts = vec![a, b];
        for level in [clear.0, meet.0, meet.1, clear.1] {
            if (ga - level) * (gb - level) < 0.0 {
                cuts.push(cross(&value, (a, b), level));
            }
        }
        cuts.sort_by(f64::total_cmp);
        for w in cuts.windows(2) {
            let (x0, x1) = (w[0], w[1]);
            if x1 <= x0 {
                continue;
            }
            let g = value(0.5 * (x0 + x1));
            let reach = if (meet.0..=meet.1).contains(&g) {
                Reach::Meet
            } else if (clear.0..=clear.1).contains(&g) {
                Reach::Unsure(gb > ga)
            } else {
                Reach::Out
            };
            push(x0, x1, reach);
        }
    }
    if reached < t1 {
        push(reached, t1, Reach::Out);
    }
    // A parameter of `(a, b)` near which the wave comes nearest the target:
    // where it crosses it, else where its slope is nothing, else the nearer
    // end.
    let nearest = |(a, b): (f64, f64)| {
        let (ga, gb) = (value(a) - target, value(b) - target);
        if ga * gb < 0.0 {
            cross(&value, (a, b), target)
        } else if slope(a) * slope(b) < 0.0 {
            cross(&slope, (a, b), 0.0)
        } else if ga.abs() <= gb.abs() {
            a
        } else {
            b
        }
    };
    let nearer = |x: f64, y: f64| {
        if (value(x) - target).abs() <= (value(y) - target).abs() {
            x
        } else {
            y
        }
    };
    // Whether the wave is proved within the tolerance over `(x0, x1)`,
    // where it moves one way, by halving it until each half's own band
    // holds it. A point the band about it alone does not hold ends the
    // search.
    let mut left = BUDGET.saturating_sub(read);
    let mut held = |x0: f64, x1: f64| -> bool {
        let at = |x: f64| {
            let (meet, _) = bands(x, 0.0);
            (meet.0..=meet.1).contains(&value(x))
        };
        if !(at(x0) && at(x1)) {
            return false;
        }
        let mut stack = vec![(x0, x1)];
        while let Some((x, y)) = stack.pop() {
            if left == 0 {
                return false;
            }
            left -= 1;
            let (m, h) = (0.5 * (x + y), 0.5 * (y - x));
            let (meet, _) = bands(m, h);
            let (gx, gy) = (value(x), value(y));
            if gx.min(gy) >= meet.0 && gx.max(gy) <= meet.1 {
                continue;
            }
            if !(m > x && m < y && at(m)) {
                return false;
            }
            stack.extend([(m, y), (x, m)]);
        }
        true
    };
    // From a run the wave moves off the target: a stretch after a run that
    // moves up does so where the wave lies above the target, one before a
    // run where it lies below.
    let away = |&(x0, x1, reach): &(f64, f64, Reach), after_run: bool| {
        let Reach::Unsure(up) = reach else {
            return false;
        };
        let off_above = value(0.5 * (x0 + x1)) > target;
        up == (off_above == after_run)
    };
    let mut runs: Vec<(f64, f64, f64)> = Vec::new();
    let mut k = 0;
    while let Some(&(x0, x1, reach)) = stretches.get(k) {
        match reach {
            Reach::Out => k += 1,
            Reach::Meet => {
                let best = nearest((x0, x1));
                match runs.last_mut() {
                    Some(run) if run.1.to_bits() == x0.to_bits() => {
                        run.1 = x1;
                        run.2 = nearer(run.2, best);
                    }
                    _ => runs.push((x0, x1, best)),
                }
                k += 1;
            }
            Reach::Unsure(_) => {
                let end = stretches[k..]
                    .iter()
                    .position(|s| !matches!(s.2, Reach::Unsure(_)))
                    .map_or(stretches.len(), |n| k + n);
                let group = &stretches[k..end];
                let run_before = k > 0 && stretches[k - 1].2 == Reach::Meet;
                let run_after = stretches.get(end).is_some_and(|s| s.2 == Reach::Meet);
                let settled = match (run_before, run_after, group) {
                    // Between two runs: one run across where the bands about
                    // each part hold it, else two where the wave turns once
                    // between them.
                    (true, true, _) => {
                        if group.iter().all(|&(g0, g1, _)| held(g0, g1)) {
                            if let (Some(run), Some(last)) = (runs.last_mut(), group.last()) {
                                run.1 = last.1;
                            }
                            true
                        } else {
                            matches!(group, [off, back] if away(off, true) && away(back, false))
                        }
                    }
                    (true, false, [off]) => away(off, true),
                    (false, true, [back]) => away(back, false),
                    _ => false,
                };
                if !settled {
                    return None;
                }
                k = end;
            }
        }
    }
    Some(runs)
}

/// A bound on how far apart the whole circles or ellipses `a` and `b`, each
/// on unit axes square to each other, lie: each point of one within it of
/// the other. `None` for another curve.
///
/// A circle is read as the ellipse of two equal semi-axes on its axes. With
/// `b`'s axes taken with signs `su`, `sv`, its point at each parameter lies
/// within `|c_a - c_b| + sqrt(|a_b su U_b - a_a U_a|^2 + |b_b sv V_b - b_a
/// V_a|^2)` of `a`'s at the same parameter. Each conic also lies within half
/// the gap between its semi-axes of the circle of their mean on its axes,
/// and two circles within the gap of their centres and radii and the radius
/// times the turn between their planes of each other, however their axes
/// turn. The least bound stands, grown by its rounding.
pub(super) fn conics_apart(a: &EdgeCurve, b: &EdgeCurve) -> Option<f64> {
    let form = |e: &EdgeCurve| match e {
        EdgeCurve::Circle(c) => Some((
            c.center(),
            c.normal(),
            c.radius(),
            c.radius(),
            c.u_axis(),
            c.v_axis(),
        )),
        EdgeCurve::Ellipse(el) => Some((
            el.center(),
            el.normal(),
            el.semi_major(),
            el.semi_minor(),
            el.u_axis(),
            el.v_axis(),
        )),
        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => None,
    };
    let ((ca, na, aa, ba, ua, va), (cb, nb, ab, bb, ub, vb)) = (form(a)?, form(b)?);
    let centres = (ca - cb).length();
    let mut matched = f64::INFINITY;
    for (su, sv) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
        let major = ub * (su * ab) - ua * aa;
        let minor = vb * (sv * bb) - va * ba;
        matched = matched.min(centres + major.length().hypot(minor.length()));
    }
    let (ra, rb) = (0.5 * (aa + ba), 0.5 * (ab + bb));
    let nb = if na.dot(nb) < 0.0 { -nb } else { nb };
    let round = ra.madd((na - nb).length(), centres + (ra - rb).abs())
        + 0.5 * ((aa - ba).abs() + (ab - bb).abs());
    let bound = (16.0 * f64::EPSILON).madd(aa + ba + ab + bb + centres, matched.min(round));
    (!bound.is_nan()).then_some(bound)
}

/// A section's curve and its ends, in the curve's own direction.
#[derive(Clone, Copy)]
pub(super) struct SectionSpan<'a> {
    /// The section's curve.
    pub(super) curve: &'a EdgeCurve,
    /// Where the section starts along its curve.
    pub(super) start: Point3,
    /// Where it ends.
    pub(super) end: Point3,
}

/// The sections among `edges`, one for each forward and reverse pair.
pub(super) fn section_spans(edges: &[OrientedPCurveEdge]) -> Vec<SectionSpan<'_>> {
    let mut seen = std::collections::HashSet::new();
    edges
        .iter()
        .filter(|e| e.source_edge_idx.is_none_or(|i| seen.insert(i)))
        .map(|e| {
            let (start, end) = if e.forward {
                (e.start_3d, e.end_3d)
            } else {
                (e.end_3d, e.start_3d)
            };
            SectionSpan {
                curve: &e.curve_3d,
                start,
                end,
            }
        })
        .collect()
}

/// A number as the sum of two, the second within half a unit of the first's
/// last place: twice the precision of one.
#[derive(Clone, Copy)]
struct Dd(f64, f64);

impl Dd {
    /// `a + b` as it is.
    fn sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let back = s - a;
        Self(s, (a - (s - back)) + (b - back))
    }

    /// `a b` as it is.
    fn product(a: f64, b: f64) -> Self {
        let split = |x: f64| {
            let c = 134_217_729.0 * x;
            let hi = c - (c - x);
            (hi, x - hi)
        };
        let p = a * b;
        let ((ah, al), (bh, bl)) = (split(a), split(b));
        Self(p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
    }

    fn of(a: f64) -> Self {
        Self(a, 0.0)
    }

    fn normal(hi: f64, lo: f64) -> Self {
        let s = hi + lo;
        Self(s, lo - (s - hi))
    }

    fn add(self, o: Self) -> Self {
        let s = Self::sum(self.0, o.0);
        Self::normal(s.0, s.1 + self.1 + o.1)
    }

    fn sub(self, o: Self) -> Self {
        self.add(Self(-o.0, -o.1))
    }

    fn mul(self, o: Self) -> Self {
        let p = Self::product(self.0, o.0);
        Self::normal(p.0, p.1 + (self.0 * o.1 + self.1 * o.0))
    }

    fn div(self, o: Self) -> Self {
        let q1 = self.0 / o.0;
        let r = self.sub(o.mul(Self::of(q1)));
        let q2 = r.0 / o.0;
        let r = r.sub(o.mul(Self::of(q2)));
        Self::normal(q1, q2).add(Self::of(r.0 / o.0))
    }
}

/// A point or a step in twice the precision of one.
type Dd3 = [Dd; 3];

fn dd_sub(a: &Dd3, b: &Dd3) -> Dd3 {
    [a[0].sub(b[0]), a[1].sub(b[1]), a[2].sub(b[2])]
}

fn dd_dot(a: &Dd3, b: &Dd3) -> Dd {
    a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]))
}

/// A circle or ellipse as `c + a u cos t + b v sin t`; `None` for another
/// curve.
fn conic_form(curve: &EdgeCurve) -> Option<(Point3, f64, Vec3, f64, Vec3)> {
    match curve {
        EdgeCurve::Circle(c) => Some((c.center(), c.radius(), c.u_axis(), c.radius(), c.v_axis())),
        EdgeCurve::Ellipse(el) => Some((
            el.center(),
            el.semi_major(),
            el.u_axis(),
            el.semi_minor(),
            el.v_axis(),
        )),
        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => None,
    }
}

/// The point of the conic `c + a u cos t + b v sin t` near the parameter
/// `t`, in twice the precision of one, and the parameter it lies at, read
/// through `tau`: the tangent of half the parameter (or of half its gap to
/// a half turn) moved by `step` units of `tau`'s size, so each point lies
/// on the conic to that precision however far off its centre lies.
fn conic_point_near((c, a, u, b, v): (Point3, f64, Vec3, f64, Vec3), t: f64, step: i32) -> Dd3 {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    let t = (t + PI).rem_euclid(TAU) - PI;
    let (flip, half) = if t.abs() <= FRAC_PI_2 {
        (false, 0.5 * t)
    } else {
        (true, 0.5 * (t - PI.copysign(t)))
    };
    let tau = half.tan();
    let tau = (4.0 * f64::EPSILON * f64::from(step)).madd(tau.abs().max(1.0), tau);
    let one = Dd::of(1.0);
    let square = Dd::product(tau, tau);
    let den = one.add(square);
    let (x, y) = (one.sub(square).div(den), Dd::of(2.0 * tau).div(den));
    let (x, y) = if flip {
        (Dd(-x.0, -x.1), Dd(-y.0, -y.1))
    } else {
        (x, y)
    };
    let part = |ci: f64, ui: f64, vi: f64| {
        Dd::of(ci)
            .add(Dd::product(a, ui).mul(x))
            .add(Dd::product(b, vi).mul(y))
    };
    [
        part(c.x(), u.x(), v.x()),
        part(c.y(), u.y(), v.y()),
        part(c.z(), u.z(), v.z()),
    ]
}

/// A bound on how far `p` lies from the conic `form`, read near its
/// parameter `t`: the distance, in twice the precision of one, to the
/// chords between points of the conic a few units of rounding apart about
/// `t`, plus how far the conic strays from those chords.
fn off_conic(form: (Point3, f64, Vec3, f64, Vec3), p: Point3, t: f64) -> f64 {
    const STEPS: i32 = 8;
    let (_, a, _, b, _) = form;
    let at = [Dd::of(p.x()), Dd::of(p.y()), Dd::of(p.z())];
    let points: Vec<Dd3> = (-STEPS..=STEPS)
        .map(|k| conic_point_near(form, t, k))
        .collect();
    let mut near = f64::INFINITY;
    for w in points.windows(2) {
        let (d, off) = (dd_sub(&w[1], &w[0]), dd_sub(&at, &w[0]));
        let (dd, wd) = (dd_dot(&d, &d), dd_dot(&off, &d));
        let along = if wd.0 <= 0.0 || dd.0 <= 0.0 {
            Dd::of(0.0)
        } else if wd.0 >= dd.0 {
            Dd::of(1.0)
        } else {
            wd.div(dd)
        };
        let foot = [
            off[0].sub(d[0].mul(along)),
            off[1].sub(d[1].mul(along)),
            off[2].sub(d[2].mul(along)),
        ];
        let gap = dd_dot(&foot, &foot);
        near = near.min((gap.0 + gap.1).max(0.0).sqrt());
    }
    // Neighbouring points lie at most `8 EPS` apart in the parameter, where
    // the conic strays from their chord by at most its larger semi-axis
    // times the square of that.
    let size = a.max(b);
    let stray = size * (64.0 * f64::EPSILON * f64::EPSILON);
    let rounding = 64.0
        * f64::EPSILON
        * f64::EPSILON
        * (size + (form.0 - Point3::new(0.0, 0.0, 0.0)).length());
    near.madd(1.0 + 4.0 * f64::EPSILON, stray + rounding)
}

/// How far an arc of a circle or ellipse section lies from the segment
/// between its ends, at most, where that is within a quarter of `tol`.
///
/// An arc `c + A cos t + B sin t` over the sweep `f` about the middle `m`
/// strays from the chord of its true ends by `(cos s - cos(f / 2)) |A x B|
/// / |T|` at `m + s`, `T` its tangent at `m`: at most `2 sin^2(f / 4) |A x
/// B| / |T|`. It is a graph over that chord, so each point of either lies
/// that near the other, while `|R . T| tan(f / 2) < |T|^2` for `R` its
/// radius at `m` (read here with room to half of that). The segment between the section's ends lies within the
/// larger end's distance from the conic ([`off_conic`]) of the chord of the
/// true ends. `None` for another curve, or an arc too curved.
fn chord_bound(e: &SectionSpan<'_>, tol: f64) -> Option<f64> {
    let form = conic_form(e.curve)?;
    let (_, a, u, b, v) = form;
    let (t0, t1) = e.curve.domain_with_endpoints(e.start, e.end);
    let sweep = t1 - t0;
    if !(sweep > 0.0 && sweep < 1e-2) {
        return None;
    }
    let mid = 0.5f64.madd(sweep, t0);
    let (sm, cm) = mid.sin_cos();
    let (au, bv) = (u * a, v * b);
    let (tangent, radius) = (bv * cm - au * sm, au * cm + bv * sm);
    let size = tangent.length();
    // The true ends lie a few units of rounding off the read ones.
    let sweep = (64.0 * f64::EPSILON).madd(t0.abs() + t1.abs(), sweep);
    let lean = radius.dot(tangent).abs() * (0.5 * sweep).tan();
    if lean.is_nan() || lean >= 0.5 * size * size {
        return None;
    }
    let q = (0.25 * sweep).sin();
    let sag = (2.0 * q * q) * (a * b * u.cross(v).length()) / size * (1.0 + 1e-9);
    if sag.is_nan() || sag > 0.25 * tol {
        return None;
    }
    let ends = off_conic(form, e.start, t0).max(off_conic(form, e.end, t1));
    let bound = sag + ends;
    (bound <= 0.25 * tol).then_some(bound)
}

/// Where the segments of two sections come within `tol`, each within the
/// bound that comes with it of the section it stands for: the points within
/// `tol` of both form one stretch, as the distance along one segment from
/// the other is convex, so the nearest point stands for it. `None` where
/// they are farther apart, [`UnsettledMeeting`] where the bounds cannot tell.
///
/// The distance is searched in thirds along the first segment, which a
/// convex function allows, and read from points of both, so the nearest
/// found is an upper bound; the true least lies no lower than it less the
/// rounding and the first segment's length times the last third.
pub(super) fn segments_meet(
    (first, chord_a): (&SectionSpan<'_>, f64),
    (second, chord_b): (&SectionSpan<'_>, f64),
    tol: f64,
) -> Result<Option<Meeting>, UnsettledMeeting> {
    // Read from the first segment's start, as steps of stored coordinates,
    // each within a rounding of its own size: the coordinates themselves
    // may be far larger than the gap between the segments.
    let p0 = first.start;
    let (d1, w0, d2) = (
        first.end - first.start,
        second.start - first.start,
        second.end - second.start,
    );
    let near = |s: f64| {
        let x = d1 * s;
        let l = if d2.dot(d2) > 0.0 {
            ((x - w0).dot(d2) / d2.dot(d2)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let f = w0 + d2 * l;
        ((x - f).length(), x, f)
    };
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..200 {
        if hi - lo <= 4.0 * f64::EPSILON {
            break;
        }
        let (m1, m2) = ((hi - lo).madd(1.0 / 3.0, lo), (lo - hi).madd(1.0 / 3.0, hi));
        if near(m1).0 > near(m2).0 {
            lo = m1;
        } else {
            hi = m2;
        }
    }
    let (d, x, f) = near(0.5 * (lo + hi));
    let rounding = 16.0 * f64::EPSILON * (w0.length() + d1.length() + d2.length());
    let bounds = chord_a + chord_b;
    let least = d - 2.0 * rounding - d1.length() * (hi - lo);
    if least > tol + bounds {
        return Ok(None);
    }
    // The witness points lie off their place by the rounding of adding the
    // start back.
    let at = p0 + (x + (f - x) * 0.5);
    let placed = 2.0 * f64::EPSILON * ((p0 - Point3::new(0.0, 0.0, 0.0)).length() + x.length());
    let apart = d + rounding + bounds + placed;
    if apart > tol || apart.is_nan() {
        return Err(UnsettledMeeting);
    }
    Ok(Some(Meeting { at, apart }))
}

/// The point of a circle or ellipse near the parameter `t`, to twice the
/// precision of one before it is rounded, however far off its centre lies.
#[cfg(test)]
pub(super) fn conic_point(curve: &EdgeCurve, t: f64) -> Option<Point3> {
    let p = conic_point_near(conic_form(curve)?, t, 0);
    Some(Point3::new(
        p[0].0 + p[0].1,
        p[1].0 + p[1].1,
        p[2].0 + p[2].1,
    ))
}

/// Points where two section edges of a plane face meet inside both: where
/// they touch (a circle and an ellipse tangent at one point) or cross. At a
/// pair it cannot read, `on_unread` says whether it goes on or ends there,
/// naming the pair. No pair is kept otherwise.
///
/// For each pair, one curve, a circle or ellipse arc, is read along its
/// parameter, and its distance from the other curve, a line, a circle or an
/// ellipse, becomes a wave there ([`Wave`]): the signed distance from a line,
/// or the squared distance from the other conic's centre in that conic's
/// own frame, where it is the unit circle. The wave's derivatives bound it
/// over each span, so every span is proved within `tol` of the other curve,
/// or farther, or moves one way, or has one turn ([`wave_runs`]). The wave is
/// read about the arc's middle parameter, so an arc of a conic whose centre
/// lies far off reads to its own size. A span whose near points on the other
/// curve lie beyond the other section is clear of it, though the other
/// curve passes near. Against an ellipse, the bands that settle a span come
/// from how steeply its frame's radius climbs about the span, so a stretch
/// between two crossings near the end of a long axis reads as farther. Each
/// run proved within `tol`
/// gives one meeting at its nearest point, with the two curves' points
/// there as its witness, so long as the other curve's point lies on its
/// section and no end of a section or earlier meeting within `tol` of both
/// curves stands for it already.
///
/// An arc of a circle or ellipse flat to within a quarter of `tol` is read
/// as the segment between its ends, within the bound [`chord_bound`] gives,
/// so a centre far off never enters: against a line or another such arc,
/// the two segments' nearest points settle it ([`segments_meet`]).
///
/// Lines, circles and ellipses take part, and no B-spline, at least one of
/// each pair curved or read as a chord, and an arc only over at most half a
/// turn, which
/// every reading of it covers alike. Two conics proved within `tol` of each other along their
/// whole length ([`conics_apart`]) are one curve: their arcs overlap or lie
/// apart, and their ends stand for where they meet. A conic no form on unit
/// axes reads, a line of no length, and a pair proved not in one plane
/// within a quarter of `tol` are not read ([`OnUnread`]): a face holds such
/// a section by its pcurve, the shadow of its curve on the face's plane,
/// and leaves it to its ends. A pair the wave cannot
/// settle within its budget, whose distance it cannot settle near `tol`,
/// whose plane the rounding hides, or that the gap between the curves and
/// their unit forms leaves no room to read, is [`UnsettledMeeting`].
#[allow(clippy::too_many_lines)]
pub(super) fn read_section_meetings(
    sections: &[SectionSpan<'_>],
    tol: f64,
    on_unread: OnUnread,
) -> Result<SectionReading, UnsettledMeeting> {
    use crate::builder::pcurve_compute::{unit_conic, unit_conic_arc_gap};
    use std::f64::consts::{PI, TAU};
    /// The section's start and end, and its curve's parameter at the start
    /// with the sweep to the end; `None` for a B-spline or an arc over half
    /// a turn.
    fn span(e: &SectionSpan<'_>) -> Option<(Point3, Point3, f64, f64)> {
        let (s, t) = (e.start, e.end);
        match e.curve {
            EdgeCurve::Line => Some((s, t, 0.0, 1.0)),
            EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
                let (t0, t1) = e.curve.domain_with_endpoints(s, t);
                (t1 - t0 <= PI && (s - t).length() > 0.0).then_some((s, t, t0, t1 - t0))
            }
            EdgeCurve::NurbsCurve(_) => None,
        }
    }
    /// A box about the whole curve of `e`, grown by `tol`.
    fn reach(e: &SectionSpan<'_>, tol: f64) -> brepkit_math::aabb::Aabb3 {
        let curve = match e.curve {
            EdgeCurve::Circle(c) => c.aabb(),
            EdgeCurve::Ellipse(el) => el.aabb(),
            EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => {
                brepkit_math::aabb::Aabb3::from_points([e.start, e.end])
            }
        };
        curve.expanded(tol)
    }
    let curved =
        |e: &SectionSpan<'_>| matches!(e.curve, EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_));
    // Whether point `p` lies within `tol` of edge `e`'s section, by the
    // splitter's own reading: its foot on the curve within `tol`, inside the
    // span (an end counts). A flat arc read as its chord, within `chord` of
    // it, holds a point within `tol - chord` of the chord.
    let on_section = |e: &SectionSpan<'_>, chord: f64, p: Point3| -> bool {
        let Some((s, t, t0, sweep)) = span(e) else {
            return false;
        };
        match e.curve {
            EdgeCurve::Line => {
                let (d, w) = (t - s, p - s);
                let along = (w.dot(d) / d.dot(d)).clamp(0.0, 1.0);
                (w - d * along).length() <= tol - chord
            }
            EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
                if (p - s).length() <= tol || (p - t).length() <= tol {
                    return true;
                }
                let (u, foot) = match e.curve {
                    EdgeCurve::Circle(c) => {
                        let u = c.project(p);
                        (u, c.evaluate(u))
                    }
                    EdgeCurve::Ellipse(el) => {
                        let u = el.project(p);
                        (u, el.evaluate(u))
                    }
                    EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => return false,
                };
                // Away from the ends, which the lengths above decide however
                // coarse a parameter is there, the foot's own parameter lies
                // strictly inside the span.
                let along = (u - t0).rem_euclid(TAU);
                (foot - p).length() <= tol && along > 0.0 && along < sweep
            }
            EdgeCurve::NurbsCurve(_) => false,
        }
    };
    // Each section as read: an arc of a circle or ellipse flat to within a
    // quarter of `tol` as the segment between its ends, with the bound on
    // how far the two lie apart ([`chord_bound`]), so a centre far off never
    // enters; any other as it is.
    let line = EdgeCurve::Line;
    let chords: Vec<Option<f64>> = sections.iter().map(|e| chord_bound(e, tol)).collect();
    let unique: Vec<SectionSpan<'_>> = sections
        .iter()
        .zip(&chords)
        .map(|(e, chord)| match chord {
            Some(_) => SectionSpan { curve: &line, ..*e },
            None => *e,
        })
        .collect();
    let chord = |k: usize| chords[k].unwrap_or(0.0);
    let boxes: Vec<_> = unique
        .iter()
        .enumerate()
        .map(|(k, e)| reach(e, tol + chord(k)))
        .collect();
    let ends: Vec<Point3> = unique.iter().flat_map(|e| [e.start, e.end]).collect();
    let mut found: Vec<Meeting> = Vec::new();
    let stop = on_unread == OnUnread::Stop;
    // A B-spline section stays out of the finder: the pairs are read among
    // the other sections alone, and a reading that stops ends at the first
    // pair a B-spline is in.
    let spline = |k: usize| matches!(unique[k].curve, EdgeCurve::NurbsCurve(_));
    if stop
        && unique.len() >= 2
        && let Some(k) = (0..unique.len()).find(|&k| spline(k))
    {
        return Ok(SectionReading {
            meetings: found,
            unread: Some(if k == 0 { (0, 1) } else { (0, k) }),
        });
    }
    let read: Vec<usize> = (0..unique.len()).filter(|&k| !spline(k)).collect();
    let mut unread: Option<(usize, usize)> = None;
    'pairs: for (at, &i) in read.iter().enumerate() {
        let first = &unique[i];
        for &j in &read[at + 1..] {
            let second = &unique[j];
            if !boxes[i].intersects(boxes[j]) {
                continue;
            }
            if !(curved(first) || curved(second)) {
                // Two lines meet only at their ends; a flat arc read as its
                // chord is proved against the other segment.
                if chords[i].is_none() && chords[j].is_none() {
                    if stop {
                        unread = Some((i, j));
                        break 'pairs;
                    }
                    continue;
                }
                let Some(meeting) = segments_meet((first, chord(i)), (second, chord(j)), tol)?
                else {
                    continue;
                };
                let both =
                    |k: Point3| on_section(first, chord(i), k) && on_section(second, chord(j), k);
                // The points within `tol` of both segments form one stretch,
                // so a kept point within `tol` of both stands for it.
                if both(meeting.at)
                    && !ends.iter().any(|&k| both(k))
                    && !found.iter().any(|m| both(m.at))
                {
                    found.push(meeting);
                }
                continue;
            }
            // Read along a circle or ellipse; measure from a line, else from
            // a circle, else from the second ellipse.
            let ((a, _), (b, chord_b)) = if !curved(second)
                || matches!(
                    (first.curve, second.curve),
                    (EdgeCurve::Ellipse(_), EdgeCurve::Circle(_))
                ) {
                ((first, chord(i)), (second, chord(j)))
            } else {
                ((second, chord(j)), (first, chord(i)))
            };
            let eps = f64::EPSILON;
            let (Some((_, _, a0, a_sweep)), Some((sb, tb, b0, b_sweep))) = (span(a), span(b))
            else {
                if stop {
                    unread = Some((i, j));
                    break 'pairs;
                }
                continue;
            };
            let (Some((unit_a, gap_a)), Some((unit_b, gap_b))) =
                (unit_conic(a.curve), unit_conic(b.curve))
            else {
                if stop {
                    unread = Some((i, j));
                    break 'pairs;
                }
                continue;
            };
            let slack = gap_a + unit_conic_arc_gap(gap_b) + chord_b;
            if conics_apart(&unit_a, &unit_b).is_some_and(|d| d + gap_a + gap_b <= tol) {
                continue;
            }
            // The arc as `centre + cu cos t + cv sin t`, and its plane.
            let (centre, cu, cv) = match &*unit_a {
                EdgeCurve::Circle(c) => {
                    (c.center(), c.u_axis() * c.radius(), c.v_axis() * c.radius())
                }
                EdgeCurve::Ellipse(el) => (
                    el.center(),
                    el.u_axis() * el.semi_major(),
                    el.v_axis() * el.semi_minor(),
                ),
                EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => {
                    if stop {
                        unread = Some((i, j));
                        break 'pairs;
                    }
                    continue;
                }
            };
            let Ok(normal) = cu.cross(cv).normalize() else {
                if stop {
                    unread = Some((i, j));
                    break 'pairs;
                }
                continue;
            };
            // The arc about its middle, `t = mid + s`: `centre + uu + uu (cos
            // s - 1) + vv sin s`. `cos mid` and `sin mid` are each within a
            // unit of rounding and each product and sum is rounded once, so
            // `uu` and `vv` lie within `e_u` and `e_v` of their own, though
            // `cu` and `cv` are long.
            let (mid, half) = (0.5f64.madd(a_sweep, a0), 0.5 * a_sweep);
            let (sm, cm) = mid.sin_cos();
            let (lu, lv) = (cu.length(), cv.length());
            let (uu, vv) = (cu * cm + cv * sm, cv * cm - cu * sm);
            let (e_u, e_v) = (
                3.0 * eps * lu.madd(cm.abs(), lv * sm.abs()),
                3.0 * eps * lv.madd(cm.abs(), lu * sm.abs()),
            );
            let (first, _) = Wave::reach(half);
            // The arc's offset from `anchor` at its middle, within the bound
            // that comes with it.
            let offset = |anchor: Point3| {
                let w = (centre - anchor) + uu;
                (w, eps.madd((centre - anchor).length() + w.length(), e_u))
            };
            let origin = Point3::new(0.0, 0.0, 0.0);
            let (pm, e_pm) = offset(origin);
            // The arc's point at `t`, within the bound that comes with it.
            let point = |t: f64| {
                let s = t - mid;
                let (s1, h) = (s.sin(), (0.5 * s).sin());
                let m1 = -2.0 * h * h;
                let p = origin + pm + uu * m1 + vv * s1;
                let e = (2.0 * eps).madd(
                    uu.length().madd(m1.abs(), vv.length() * s1.abs()),
                    e_u.madd(m1.abs(), e_v.madd(s1.abs(), e_pm)),
                );
                (p, e)
            };
            // How far the arc lies off the plane through `c` square to `n`
            // at most, and so by how much its distance from a curve in that
            // plane falls short of the whole distance, with the bound on its
            // error.
            let height = |n: Vec3, c: Point3| {
                let (w, e_w) = offset(c);
                let h = uu
                    .dot(n)
                    .abs()
                    .madd(first.0, vv.dot(n).abs().madd(first.1, w.dot(n).abs()));
                let size = uu
                    .length()
                    .madd(first.0, vv.length().madd(first.1, w.length()));
                let e = (4.0 * eps).madd(size, e_u.madd(first.0, e_v.madd(first.1, e_w)));
                (h, e)
            };
            // Readings within the first band of `bands` are within `tol` of
            // the other curve; readings off the second are farther. The
            // reading's root is one plus or less the scaled distance, where
            // the wave is squared. `near` holds what `place` needs to tell
            // where the other curve's points near a span of the arc lie
            // against the other section.
            let (wave, target, (off_plane, off_err, lean), squared, frame, near) = match &*unit_b {
                EdgeCurve::Line => {
                    let d = tb - sb;
                    // A line of no length is no section of this face to
                    // meet.
                    let Ok(along) = d.normalize() else {
                        if stop {
                            unread = Some((i, j));
                            break 'pairs;
                        }
                        continue;
                    };
                    let Ok(across) = normal.cross(along).normalize() else {
                        if stop {
                            unread = Some((i, j));
                            break 'pairs;
                        }
                        continue;
                    };
                    let (w, e_w) = offset(sb);
                    // The line's ends off the arc's plane through its
                    // middle point, over the cosine of the line's slope
                    // to it: how far the foot on the line lies off it.
                    let lean = along
                        .dot(normal)
                        .madd(-along.dot(normal), 1.0)
                        .max(0.0)
                        .sqrt();
                    let ends = w.dot(normal).abs().max((d - w).dot(normal).abs());
                    let e_ends = (8.0 * eps).madd(w.length() + d.length(), e_w);
                    let wave = Wave::new(
                        mid,
                        half,
                        [w.dot(across), uu.dot(across), vv.dot(across), 0.0, 0.0],
                        [
                            (8.0 * eps).madd(w.length(), e_w),
                            (8.0 * eps).madd(uu.length(), e_u),
                            (8.0 * eps).madd(vv.length(), e_v),
                            0.0,
                            0.0,
                        ],
                    );
                    let near = Near::Line {
                        w,
                        e_w,
                        d,
                        reach: lu + lv,
                    };
                    (wave, 0.0, (ends, e_ends, lean), false, None, near)
                }
                EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
                    let (cb, nb, ea, eb, ub, vb) = match &*unit_b {
                        EdgeCurve::Circle(c) => (
                            c.center(),
                            c.normal(),
                            c.radius(),
                            c.radius(),
                            c.u_axis(),
                            c.v_axis(),
                        ),
                        EdgeCurve::Ellipse(el) => (
                            el.center(),
                            el.normal(),
                            el.semi_major(),
                            el.semi_minor(),
                            el.u_axis(),
                            el.v_axis(),
                        ),
                        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => {
                            if stop {
                                unread = Some((i, j));
                                break 'pairs;
                            }
                            continue;
                        }
                    };
                    // The arc in the other conic's frame, where that
                    // conic is the unit circle, each part within the
                    // bound that comes with it.
                    let local = |w: Vec3, e: f64| {
                        (
                            (w.dot(ub) / ea, w.dot(vb) / eb),
                            (4.0 * eps).madd(w.length(), e) / eb,
                        )
                    };
                    let (w, e_w) = offset(cb);
                    let ((m0, e_m0), (mu, e_mu), (mv, e_mv)) =
                        (local(w, e_w), local(uu, e_u), local(vv, e_v));
                    let wave = Wave::square(mid, half, (m0, e_m0), (mu, e_mu), (mv, e_mv));
                    let frame = Frame {
                        sizes: (ea, eb),
                        parts: (m0, mu, mv),
                        err: e_mv.madd(first.1, e_mu.madd(first.0, e_m0)),
                    };
                    let (h, e) = height(nb, cb);
                    let near = Near::Conic {
                        span: (b0, b_sweep),
                    };
                    (wave, 1.0, (h, e, 1.0), true, Some(frame), near)
                }
                EdgeCurve::NurbsCurve(_) => {
                    if stop {
                        unread = Some((i, j));
                        break 'pairs;
                    }
                    continue;
                }
            };
            let [e0, ..] = wave.rounding();
            let (meet_d, clear_d) = (tol - slack - (off_plane + off_err) / lean, tol + slack);
            let (near_size, far_size) = match &*unit_b {
                EdgeCurve::Circle(c) => (c.radius(), c.radius()),
                EdgeCurve::Ellipse(el) => (el.semi_major(), el.semi_minor()),
                EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => (1.0, 1.0),
            };
            let band = |d: f64, grow: f64| {
                if squared {
                    ((1.0 - d) * (1.0 - d) - grow, (1.0 + d) * (1.0 + d) + grow)
                } else {
                    (-d - grow, d + grow)
                }
            };
            // The arc's point at `t` in the other conic's frame.
            let framed = |t: f64, (m0, mu, mv): Parts| {
                let s = t - mid;
                let (s1, h) = (s.sin(), (0.5 * s).sin());
                let m1 = -2.0 * h * h;
                (
                    mv.0.madd(s1, mu.0.madd(m1, m0.0)),
                    mv.1.madd(s1, mu.1.madd(m1, m0.1)),
                )
            };
            // How far the span `m - h` to `m + h` of the arc, and all points
            // within `tol` of it, can lie from its point at `m` in the other
            // conic's frame.
            let room = |f: &Frame, h: f64| {
                let (mu, mv) = (f.parts.1, f.parts.2);
                h.madd(
                    mu.0.hypot(mu.1) + mv.0.hypot(mv.1),
                    2.0f64.madd(tol / f.sizes.1, f.err),
                )
            };
            // Over a span, the radius of an ellipse's frame climbs at least
            // `g_min` and at most `g_max` per unit of distance about each of
            // its points: at `sqrt(cos^2 f / a^2 + sin^2 f / b^2)` at frame
            // angle `f`, read over the span's points and all points within
            // `tol` of them. A reading within `meet_d g_min` of the radius 1
            // then lies within `meet_d`, as the climb to it is that steep
            // all the way; one beyond `clear_d g_max` lies farther than
            // `clear_d`.
            let bands = |m: f64, h: f64| -> (Band, Band) {
                let Some(f) = &frame else {
                    return (band(meet_d / near_size, -e0), band(clear_d / far_size, e0));
                };
                let (ea, eb) = f.sizes;
                let (x, y) = framed(m, f.parts);
                let r = room(f, h);
                let at = x.hypot(y);
                let (lo, hi) = (
                    ((y.abs() - r) / (at + r)).clamp(0.0, 1.0),
                    if at > r {
                        ((y.abs() + r) / (at - r)).min(1.0)
                    } else {
                        1.0
                    },
                );
                let climb =
                    |s: f64| (s * s).madd(-1.0, 1.0).max(0.0) / (ea * ea) + (s * s) / (eb * eb);
                let (g_min, g_max) = (
                    climb(lo).sqrt() * (1.0 - 8.0 * eps),
                    climb(hi).sqrt() * (1.0 + 8.0 * eps),
                );
                (
                    band(meet_d * g_min.max(1.0 / ea), -e0),
                    band(clear_d * g_max.min(1.0 / eb), e0),
                )
            };
            // Where the points of the other curve within `tol` of the span
            // `m - h` to `m + h` of the arc lie against the other section:
            // such points lie within the span's reach of the arc's point at
            // `m`, so their place along the other curve lies within that
            // reach of that point's. A span that reaches past an end of the
            // section by more than `tol` of its own length is worth halving.
            let place = |m: f64, h: f64| -> Place {
                let (off, room, own, lo, hi) = match (&near, &frame) {
                    (Near::Line { w, e_w, d, reach }, _) => {
                        let s = m - mid;
                        let (s1, hs) = (s.sin(), (0.5 * s).sin());
                        let at = *w + uu * (-2.0 * hs * hs) + vv * s1;
                        let (along, size) = (at.dot(*d) / d.dot(*d), d.length());
                        let own = h * reach;
                        let room = own + 2.0f64.madd(tol, e_w + e_u + e_v);
                        (along, room / size, own > tol, 0.0, 1.0)
                    }
                    (
                        Near::Conic {
                            span: (b0, b_sweep),
                        },
                        Some(f),
                    ) => {
                        let (x, y) = framed(m, f.parts);
                        let (r, at) = (room(f, h), x.hypot(y));
                        if at.is_nan() || at <= r {
                            return Place::Within;
                        }
                        let (mu, mv) = (f.parts.1, f.parts.2);
                        let own = h * (mu.0.hypot(mu.1) + mv.0.hypot(mv.1)) * f.sizes.1;
                        let from_middle =
                            (y.atan2(x) - 0.5f64.madd(*b_sweep, *b0) + PI).rem_euclid(TAU) - PI;
                        let half_span = 0.5 * b_sweep;
                        (
                            from_middle,
                            (r / at).asin() + 1e-9,
                            own > tol,
                            -half_span,
                            half_span,
                        )
                    }
                    (Near::Conic { .. }, None) => return Place::Within,
                };
                if off + room < lo || off - room > hi {
                    Place::Beyond
                } else if own && (off - room < lo || off + room > hi) {
                    Place::Across
                } else {
                    Place::Within
                }
            };
            // A whole arc whose near points lie beyond the other section is
            // clear of it, in one plane or not.
            if place(mid, half) == Place::Beyond {
                continue;
            }
            // A pair proved not in one plane within a quarter of `tol` is
            // left to its ends; one whose plane the rounding hides, or that
            // the slack between the curves and their forms leaves no room
            // to read, cannot be read.
            let quarter = 0.25 * tol * lean;
            if off_plane.is_nan() || off_plane - off_err > quarter {
                if stop {
                    unread = Some((i, j));
                    break 'pairs;
                }
                continue;
            }
            if off_plane + off_err > quarter
                || !(meet_d / near_size > 0.0 && clear_d / far_size < 0.5)
            {
                return Err(UnsettledMeeting);
            }
            let runs = wave_runs(&wave, (a0, a0 + a_sweep), target, &bands, &place)
                .ok_or(UnsettledMeeting)?;
            for (run_start, run_end, t) in runs {
                // The witness: the arc's point and its foot on the other
                // curve.
                let (p, e_p) = point(t);
                let q = match &*unit_b {
                    EdgeCurve::Line => {
                        let d = tb - sb;
                        sb + d * ((p - sb).dot(d) / d.dot(d))
                    }
                    EdgeCurve::Circle(circle) => {
                        let n = circle.normal();
                        let w = p - circle.center();
                        let Ok(out) = (w - n * w.dot(n)).normalize() else {
                            return Err(UnsettledMeeting);
                        };
                        circle.center() + out * circle.radius()
                    }
                    EdgeCurve::Ellipse(el) => {
                        let w = p - el.center();
                        let (x, y) = (
                            w.dot(el.u_axis()) / el.semi_major(),
                            w.dot(el.v_axis()) / el.semi_minor(),
                        );
                        let r = x.hypot(y);
                        let radial = el.center()
                            + el.u_axis() * (el.semi_major() * x / r)
                            + el.v_axis() * (el.semi_minor() * y / r);
                        let foot = el.evaluate(el.project(p));
                        if (foot - p).length() < (radial - p).length() {
                            foot
                        } else {
                            radial
                        }
                    }
                    EdgeCurve::NurbsCurve(_) => continue,
                };
                // The foot is a point of the other curve to within the
                // rounding of its place.
                let e_q = match &*unit_b {
                    EdgeCurve::Circle(c) => (c.center() - origin).length() + c.radius(),
                    EdgeCurve::Ellipse(el) => {
                        (el.center() - origin).length() + el.semi_major().max(el.semi_minor())
                    }
                    EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => {
                        (sb - origin).length() + (tb - sb).length()
                    }
                } * (8.0 * eps);
                let apart = (p - q).length() + slack + e_p + e_q;
                if apart.is_nan() || apart > tol {
                    return Err(UnsettledMeeting);
                }
                let at = p + (q - p) * 0.5;
                // A meeting on the other curve beyond its section is no
                // meeting of the two sections.
                if !(on_section(a, 0.0, at) && on_section(b, chord_b, at)) {
                    continue;
                }
                // A kept point stands for this junction where it lies within
                // `tol` of both sections and on the arc within this run: its
                // foot's parameter strictly inside the run, or the point
                // within `tol` of one of the run's ends by length, which
                // decides there however coarse a parameter is.
                let (from, to) = (point(run_start).0, point(run_end).0);
                let in_run = |k: Point3| {
                    if (k - from).length() <= tol || (k - to).length() <= tol {
                        return true;
                    }
                    let near = match &*unit_a {
                        EdgeCurve::Circle(circle) => circle.project(k),
                        EdgeCurve::Ellipse(el) => el.project(k),
                        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => return false,
                    };
                    let along = (near - run_start).rem_euclid(TAU);
                    along > 0.0 && along < run_end - run_start
                };
                let stands_for =
                    |k: Point3| on_section(a, 0.0, k) && on_section(b, chord_b, k) && in_run(k);
                if ends.iter().any(|&k| stands_for(k)) || found.iter().any(|m| stands_for(m.at)) {
                    continue;
                }
                found.push(Meeting { at, apart });
            }
        }
    }
    Ok(SectionReading {
        meetings: found,
        unread,
    })
}

/// The meetings [`read_section_meetings`] proves among `sections`, without
/// the pairs it leaves out, which a face's own sections leave to their ends.
pub(super) fn section_meeting_points(
    sections: &[SectionSpan<'_>],
    tol: f64,
) -> Result<Vec<Meeting>, UnsettledMeeting> {
    read_section_meetings(sections, tol, OnUnread::Skip).map(|reading| reading.meetings)
}
