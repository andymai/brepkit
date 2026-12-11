//! Phase VE: Vertex-on-edge interference detection.
//!
//! For each (vertex, edge) pair across solids, checks if the vertex
//! lies on the edge. If so, adds an extra pave to the edge's pave block.

use brepkit_math::aabb::Aabb3;
use brepkit_math::nurbs::projection::project_point_to_curve;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::VertexId;

use super::phase_ff::trim_nurbs_to_span;
use crate::ds::{GfaArena, Interference, Pave};
use crate::error::AlgoError;

/// Samples used to bound a B-spline edge whose Bezier poles cannot be read.
const N_AABB_SAMPLES: usize = 16;

/// Compute a conservative AABB for an edge, expanded by `margin`.
fn edge_aabb(topo: &Topology, eid: EdgeId, margin: f64) -> Result<Option<Aabb3>, AlgoError> {
    let edge = topo.edge(eid)?;
    let start_pos = topo.vertex(edge.start())?.point();
    let end_pos = topo.vertex(edge.end())?.point();
    let span =
        super::phase_ee::proven_span_box(edge.curve(), start_pos, end_pos).unwrap_or_else(|| {
            super::helpers::edge_span_box(edge.curve(), start_pos, end_pos, N_AABB_SAMPLES)
        });
    Ok(Some(span.expanded(margin)))
}

/// Detect vertices lying on edges between the two solids.
///
/// Checks vertices of A against edges of B, and vertices of B against
/// edges of A. When a vertex lies on an edge (within tolerance), an
/// extra pave is inserted into the edge's pave block for later splitting.
///
/// # Errors
///
/// Returns [`AlgoError`] if any topology lookup fails.
pub fn perform(
    topo: &Topology,
    solid_a: SolidId,
    solid_b: SolidId,
    tol: Tolerance,
    arena: &mut GfaArena,
) -> Result<(), AlgoError> {
    // AABB pre-filter: skip if solids are disjoint
    let bbox_a = crate::classifier::compute_solid_bbox(topo, solid_a)?;
    let bbox_b = crate::classifier::compute_solid_bbox(topo, solid_b)?;
    if !bbox_a
        .expanded(tol.linear)
        .intersects(bbox_b.expanded(tol.linear))
    {
        log::debug!("VE: solids are disjoint, skipping");
        return Ok(());
    }

    let verts_a = brepkit_topology::explorer::solid_vertices(topo, solid_a)?;
    let verts_b = brepkit_topology::explorer::solid_vertices(topo, solid_b)?;
    let edges_a = brepkit_topology::explorer::solid_edges(topo, solid_a)?;
    let edges_b = brepkit_topology::explorer::solid_edges(topo, solid_b)?;

    check_vertex_edge_pairs(topo, &verts_a, &edges_b, tol, arena)?;
    check_vertex_edge_pairs(topo, &verts_b, &edges_a, tol, arena)?;

    Ok(())
}

/// Check each vertex against each edge and record VE interferences.
#[allow(clippy::too_many_lines)]
pub(super) fn check_vertex_edge_pairs(
    topo: &Topology,
    vertices: &[VertexId],
    edges: &[EdgeId],
    tol: Tolerance,
    arena: &mut GfaArena,
) -> Result<(), AlgoError> {
    // Broad-phase: bound each edge once. A vertex lying on an edge is within
    // the edge's AABB, so vertices outside it are rejected before the costly
    // closest-point projection.
    // Margin covers both the global linear tolerance and per-vertex tolerance,
    // which is added to `tol.linear` in the fine test below.
    let mut edge_boxes: Vec<Option<Aabb3>> = Vec::with_capacity(edges.len());
    for &eid in edges {
        edge_boxes.push(edge_aabb(topo, eid, tol.linear)?);
    }

    for &vid in vertices {
        let resolved_vid = arena.resolve_vertex(vid);
        let vertex = topo.vertex(resolved_vid)?;
        let pos = vertex.point();
        let vtol = vertex.tolerance();

        for (edge_idx, &eid) in edges.iter().enumerate() {
            // Broad-phase reject: the vertex cannot lie on an edge whose
            // (tolerance-expanded by vtol) AABB does not contain it.
            if let Some(ebox) = &edge_boxes[edge_idx]
                && !ebox.expanded(vtol).contains_point(pos)
            {
                continue;
            }

            let edge = topo.edge(eid)?;

            // Skip if vertex is already an endpoint of this edge
            let start_v = arena.resolve_vertex(edge.start());
            let end_v = arena.resolve_vertex(edge.end());
            if resolved_vid == start_v || resolved_vid == end_v {
                continue;
            }

            let start_pos = topo.vertex(edge.start())?.point();
            let end_pos = topo.vertex(edge.end())?.point();
            let (t0, t1) = edge.curve().domain_with_endpoints(start_pos, end_pos);

            let param = project_point_on_edge(topo, eid, pos)?;

            if param < t0.min(t1) - 1e-10 || param > t0.max(t1) + 1e-10 {
                continue;
            }

            let edge_pt = edge
                .curve()
                .evaluate_with_endpoints(param, start_pos, end_pos);
            let dist = (pos - edge_pt).length();

            let combined_tol = vtol + tol.linear;
            if dist <= combined_tol {
                let pave = Pave::new(resolved_vid, param);
                if let Some(pb_ids) = arena.edge_pave_blocks.get(&eid) {
                    let pb_ids_copy: Vec<_> = pb_ids.clone();
                    for pb_id in pb_ids_copy {
                        if super::helpers::block_spans_interior(topo, arena, pb_id, param) {
                            arena.add_extra_pave(topo, pb_id, pave);
                        }
                    }
                }

                arena.interference.ve.push(Interference::VE {
                    vertex: resolved_vid,
                    edge: eid,
                    parameter: param,
                });

                log::debug!(
                    "VE: vertex {resolved_vid:?} on edge {eid:?} at t={param:.6} (dist={dist:.2e})",
                );
            }
        }
    }

    Ok(())
}

/// Project a point onto an edge, returning the closest parameter in the
/// edge's own span.
pub(super) fn project_point_on_edge(
    topo: &Topology,
    edge_id: EdgeId,
    point: Point3,
) -> Result<f64, AlgoError> {
    let edge = topo.edge(edge_id)?;
    let start_pos = topo.vertex(edge.start())?.point();
    let end_pos = topo.vertex(edge.end())?.point();
    let curve = edge.curve();
    let (t0, t1) = curve.domain_with_endpoints(start_pos, end_pos);
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    let round_from_start = |t: f64| t0 + (t - t0).rem_euclid(std::f64::consts::TAU);
    let foot = match curve {
        EdgeCurve::Line => {
            let along = end_pos - start_pos;
            let len_sq = along.length_squared();
            return Ok(if len_sq > 0.0 {
                ((point - start_pos).dot(along) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            });
        }
        EdgeCurve::Circle(c) => round_from_start(c.project(point)),
        EdgeCurve::Ellipse(e) => round_from_start(e.project(point)),
        EdgeCurve::NurbsCurve(n) => {
            let whole = project_point_to_curve(n, point, 1e-12)?.parameter;
            if (lo..=hi).contains(&whole) {
                whole
            } else {
                // The edge is a piece of its curve, and the curve's other
                // part passes nearer the point.
                trim_nurbs_to_span(n, lo, hi)
                    .and_then(|piece| project_point_to_curve(&piece, point, 1e-12).ok())
                    .map_or(whole, |found| found.parameter)
            }
        }
    };
    if (lo..=hi).contains(&foot) {
        return Ok(foot);
    }
    let off =
        |t: f64| (point - curve.evaluate_with_endpoints(t, start_pos, end_pos)).length_squared();
    Ok(if off(lo) <= off(hi) { lo } else { hi })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use brepkit_math::curves::{Circle3D, Ellipse3D};
    use brepkit_math::madd::Madd;
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::nurbs::fitting::interpolate;
    use brepkit_math::vec::Vec3;
    use brepkit_topology::edge::Edge;
    use brepkit_topology::vertex::Vertex;

    /// A point of an edge reads as the edge's on every kind of curve: on a
    /// short arc far from the origin, on ellipses thinner than the spacing of
    /// any samples, and on a spline whose speed changes ten million times
    /// over. Read by the least distance alone, the parameter stopped 1e-4
    /// short on a curved edge, and the point read as off it.
    #[test]
    fn a_point_of_an_edge_projects_onto_itself() {
        let origin = Point3::new(0.0, 0.0, 0.0);
        let z = Vec3::new(0.0, 0.0, 1.0);
        let circle = EdgeCurve::Circle(Circle3D::new(origin, z, 0.9).unwrap());
        let ellipse = EdgeCurve::Ellipse(Ellipse3D::new(origin, z, 3.0, 0.5).unwrap());
        let points: Vec<Point3> = (0..=8)
            .map(|k| {
                let x = -2.0 + 0.5 * f64::from(k);
                Point3::new(x, x * x, 0.3 * x)
            })
            .collect();
        let spline = EdgeCurve::NurbsCurve(interpolate(&points, 3).unwrap());
        let spline_at = |t: f64| spline.evaluate_with_endpoints(t, origin, origin);
        let poles = [
            origin,
            Point3::new(1e-4, 0.0, 0.0),
            Point3::new(2e-4, 0.0, 0.0),
            Point3::new(1000.0, 1.0, 0.0),
        ];
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let uneven =
            EdgeCurve::NurbsCurve(NurbsCurve::new(3, knots, poles.to_vec(), vec![1.0; 4]).unwrap());
        let far = EdgeCurve::Circle(Circle3D::new(Point3::new(1e6, 1e6, 0.0), z, 1.0).unwrap());
        let thinnest = EdgeCurve::Ellipse(Ellipse3D::new(origin, z, 1000.0, 1e-3).unwrap());
        let thin = EdgeCurve::Ellipse(Ellipse3D::new(origin, z, 1.0, 1e-3).unwrap());
        let on = |curve: &EdgeCurve, t: f64| curve.evaluate_with_endpoints(t, origin, origin);
        let mut checked = 0;
        for (curve, from, to) in [
            (EdgeCurve::Line, origin, Point3::new(3.0, 4.0, 5.0)),
            (
                circle.clone(),
                circle.evaluate_with_endpoints(0.4, origin, origin),
                circle.evaluate_with_endpoints(3.1, origin, origin),
            ),
            (
                circle.clone(),
                circle.evaluate_with_endpoints(1.0, origin, origin),
                circle.evaluate_with_endpoints(1.0, origin, origin),
            ),
            (
                ellipse.clone(),
                ellipse.evaluate_with_endpoints(0.2, origin, origin),
                ellipse.evaluate_with_endpoints(2.6, origin, origin),
            ),
            (spline.clone(), points[0], points[8]),
            (spline.clone(), spline_at(0.2), spline_at(0.7)),
            (spline.clone(), spline_at(0.7), spline_at(0.2)),
            (uneven, poles[0], poles[3]),
            (far.clone(), on(&far, 0.0), on(&far, 1e-4)),
            (thinnest.clone(), on(&thinnest, 0.0), on(&thinnest, 0.0)),
            (thin.clone(), on(&thin, 0.01), on(&thin, 0.01)),
        ] {
            let mut topo = Topology::new();
            let a = topo.add_vertex(Vertex::new(from, 1e-7));
            let b = if (from - to).length() < 1e-12 {
                a
            } else {
                topo.add_vertex(Vertex::new(to, 1e-7))
            };
            let edge = topo.add_edge(Edge::new(a, b, curve.clone()));
            let (t0, t1) = curve.domain_with_endpoints(from, to);
            for k in 1..1000 {
                let t = (t1 - t0).madd(f64::from(k) / 1000.0, t0);
                let p = curve.evaluate_with_endpoints(t, from, to);
                if (p - from).length() < 1e-6 || (p - to).length() < 1e-6 {
                    continue;
                }
                let read = project_point_on_edge(&topo, edge, p).unwrap();
                let q = curve.evaluate_with_endpoints(read, from, to);
                assert!((p - q).length() < 1e-9, "{curve:?} at {t}: read {read}");
                let v = topo.add_vertex(Vertex::new(p, 1e-7));
                let mut arena = GfaArena::new();
                check_vertex_edge_pairs(&topo, &[v], &[edge], Tolerance::new(), &mut arena)
                    .unwrap();
                assert_eq!(arena.interference.ve.len(), 1, "{curve:?} at {t}");
                checked += 1;
            }
        }
        assert!(checked > 9000, "{checked}");
    }
}
