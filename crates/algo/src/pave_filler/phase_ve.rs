//! Phase VE: Vertex-on-edge interference detection.
//!
//! For each (vertex, edge) pair across solids, checks if the vertex
//! lies on the edge. If so, adds an extra pave to the edge's pave block.

use brepkit_math::aabb::Aabb3;
use brepkit_math::madd::Madd;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::VertexId;

use crate::ds::{GfaArena, Interference, Pave};
use crate::error::AlgoError;

/// Samples used to bound a curved edge's AABB for the broad-phase reject.
const N_AABB_SAMPLES: usize = 16;

/// Compute a conservative AABB for an edge, expanded by `margin`.
fn edge_aabb(topo: &Topology, eid: EdgeId, margin: f64) -> Result<Option<Aabb3>, AlgoError> {
    let edge = topo.edge(eid)?;
    let start_pos = topo.vertex(edge.start())?.point();
    let end_pos = topo.vertex(edge.end())?.point();
    Ok(Some(
        super::helpers::edge_span_box(edge.curve(), start_pos, end_pos, N_AABB_SAMPLES)
            .expanded(margin),
    ))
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
///
/// The nearest of 32 samples starts Gauss-Newton on the point's distance,
/// which lands within rounding of the foot of a point on the curve. Closing
/// in on the least distance itself stops well short of the linear tolerance:
/// beside the foot the distance is flat.
fn project_point_on_edge(
    topo: &Topology,
    edge_id: EdgeId,
    point: Point3,
) -> Result<f64, AlgoError> {
    const N_SAMPLES: u32 = 32;
    let edge = topo.edge(edge_id)?;
    let start_pos = topo.vertex(edge.start())?.point();
    let end_pos = topo.vertex(edge.end())?.point();
    let curve = edge.curve();
    if matches!(curve, EdgeCurve::Line) {
        let along = end_pos - start_pos;
        let len_sq = along.length_squared();
        return Ok(if len_sq > 0.0 {
            ((point - start_pos).dot(along) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        });
    }
    let (t0, t1) = curve.domain_with_endpoints(start_pos, end_pos);
    let at = |t: f64| curve.evaluate_with_endpoints(t, start_pos, end_pos);
    let off = |t: f64| (point - at(t)).length_squared();

    let step = (t1 - t0) / f64::from(N_SAMPLES);
    let mut best_t = t0;
    let mut best = f64::MAX;
    for i in 0..=N_SAMPLES {
        let t = f64::from(i).madd(step, t0);
        let d = off(t);
        if d < best {
            best = d;
            best_t = t;
        }
    }

    let (lo, hi) = (t0.min(t1), t0.max(t1));
    let window = ((best_t - step.abs()).max(lo), (best_t + step.abs()).min(hi));
    let h = 1e-6 * step.abs();
    let mut t = best_t;
    for _ in 0..8 {
        let (a, b) = ((t - h).max(window.0), (t + h).min(window.1));
        let slope = at(b) - at(a);
        let len_sq = slope.length_squared();
        if len_sq <= 0.0 {
            break;
        }
        let next = (t + (point - at(t)).dot(slope) * (b - a) / len_sq).clamp(window.0, window.1);
        let moved = (next - t).abs();
        t = next;
        if moved <= 1e-15 * (hi - lo) {
            break;
        }
    }
    Ok(if off(t) <= best { t } else { best_t })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use brepkit_math::curves::{Circle3D, Ellipse3D};
    use brepkit_math::nurbs::fitting::interpolate;
    use brepkit_math::vec::Vec3;
    use brepkit_topology::edge::Edge;
    use brepkit_topology::vertex::Vertex;

    /// A point of an edge reads as the edge's, at its own parameter, on every
    /// kind of curve. Read by the least distance alone, the parameter stopped
    /// 1e-4 short on a curved edge, and the point read as off it.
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
            (spline, points[0], points[8]),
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
            for k in 1..20 {
                let t = (t1 - t0).madd(f64::from(k) / 20.0, t0);
                let p = curve.evaluate_with_endpoints(t, from, to);
                let read = project_point_on_edge(&topo, edge, p).unwrap();
                let q = curve.evaluate_with_endpoints(read, from, to);
                assert!((p - q).length() < 1e-12, "{curve:?} at {t}: read {read}");
                let v = topo.add_vertex(Vertex::new(p, 1e-7));
                let mut arena = GfaArena::new();
                check_vertex_edge_pairs(&topo, &[v], &[edge], Tolerance::new(), &mut arena)
                    .unwrap();
                assert_eq!(arena.interference.ve.len(), 1, "{curve:?} at {t}");
                checked += 1;
            }
        }
        assert_eq!(checked, 95);
    }
}
