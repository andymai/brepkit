//! Wire loop construction from trimmed intersection edges.
//!
//! After earlier phases compute intersection curves between adjacent offset
//! faces and create preliminary edges, this phase trims those edges to their
//! mutual intersections and assembles them into closed wire loops for each
//! offset face.

use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

use brepkit_math::curves::Circle3D;
use brepkit_math::surfaces::ToroidalSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

use crate::data::{OffsetData, OffsetStatus, find_or_create_vertex};
use crate::error::OffsetError;

/// Build closed wire loops for each offset face from the trimmed
/// intersection curves and split edges.
///
/// For each non-excluded offset face, collects intersection edges that
/// touch the face, computes their pairwise intersections to find corner
/// vertices, creates trimmed edges between those corners, and assembles
/// them into closed wire loops.
///
/// # Errors
///
/// Returns [`OffsetError`] if a wire loop cannot be closed or topology
/// lookups fail.
pub fn build_wire_loops(topo: &mut Topology, data: &mut OffsetData) -> Result<(), OffsetError> {
    let active_faces: Vec<FaceId> = data
        .offset_faces
        .iter()
        .filter(|(_, of)| of.status == OffsetStatus::Done)
        .map(|(&fid, _)| fid)
        .collect();

    for face_id in active_faces {
        let wires = build_loops_for_face(topo, data, face_id)?;
        if !wires.is_empty() {
            data.face_wires.insert(face_id, wires);
        }
    }

    Ok(())
}

/// A line segment in 3D representing an intersection edge's geometry.
struct LineSeg {
    /// Start point of the intersection line.
    p0: Point3,
    /// End point of the intersection line.
    p1: Point3,
}

/// Build wire loops for a single face.
///
/// A whole torus and a torus band are built on their own. For any other face,
/// tries three strategies in order:
/// 1. **Circle/seam pattern** — if the face has Circle edges (closed curves),
///    build wires using circle + seam topology (cylinder/cone lateral faces,
///    or single-circle cap faces).
/// 2. **Direct chain** — if intersection edges already share vertices and
///    form closed loops, chain them directly (sphere polygon faces).
/// 3. **Line intersection** — find corners via pairwise line-line intersection,
///    create trimmed edges, walk loops (box faces).
#[allow(clippy::too_many_lines)]
fn build_loops_for_face(
    topo: &mut Topology,
    data: &OffsetData,
    face_id: FaceId,
) -> Result<Vec<WireId>, OffsetError> {
    let mut face_edges: Vec<EdgeId> = Vec::new();
    for intersection in &data.intersections {
        if intersection.face_a != face_id && intersection.face_b != face_id {
            continue;
        }
        face_edges.extend_from_slice(&intersection.new_edges);
    }

    if let Some(boundary) = data.boundary_edges.get(&face_id) {
        face_edges.extend_from_slice(boundary);
    }

    // A torus that meets no other face is whole: its wire is the fundamental
    // polygon, which the strategies below can't build. A band between two
    // closed rims (a round's, about a cylinder's rim) needs a seam on the
    // tube. A torus patch with open edges flows through the normal strategies.
    if let Some(off) = data.offset_faces.get(&face_id)
        && let FaceSurface::Torus(torus) = &off.surface
    {
        let tol = data.options.tolerance.linear;
        let meets_another = data.boundary_edges.contains_key(&face_id)
            || data
                .intersections
                .iter()
                .any(|meeting| meeting.face_a == face_id || meeting.face_b == face_id);
        if !meets_another {
            return build_torus_wire(topo, torus, tol);
        }
        let has_open_edge = face_edges
            .iter()
            .any(|&eid| topo.edge(eid).is_ok_and(|e| e.start() != e.end()));
        if !has_open_edge {
            let wire = build_torus_band_wire(topo, torus, face_id, &face_edges, tol)?;
            return Ok(vec![wire]);
        }
    }

    if face_edges.is_empty() {
        return Ok(Vec::new());
    }

    let flat = matches!(topo.face(face_id)?.surface(), FaceSurface::Plane { .. });
    if let Some(wires) = try_circle_seam_wire(topo, &face_edges, flat)? {
        return Ok(wires);
    }

    if let Some(wires) = try_direct_chain(topo, &face_edges)? {
        return Ok(wires);
    }

    build_loops_via_line_intersection(topo, data, face_id)
}

/// Build wires from closed Circle edges, where a face has no other edge.
///
/// - **One circle, or a plane's circles** (a `flat` disc, with its holes):
///   one wire each.
/// - **Two circles** (cylinder/cone lateral): create a seam Line edge
///   connecting their vertices, then build
///   wire = [circle_a, seam_fwd, circle_b against it, seam_rev].
fn try_circle_seam_wire(
    topo: &mut Topology,
    edges: &[EdgeId],
    flat: bool,
) -> Result<Option<Vec<WireId>>, OffsetError> {
    let mut circles: Vec<(EdgeId, Vec3)> = Vec::with_capacity(edges.len());
    for &eid in edges {
        let edge = topo.edge(eid)?;
        match edge.curve() {
            EdgeCurve::Circle(circle) if edge.start() == edge.end() => {
                circles.push((eid, circle.normal()));
            }
            EdgeCurve::Circle(_)
            | EdgeCurve::Line
            | EdgeCurve::Ellipse(_)
            | EdgeCurve::NurbsCurve(_) => return Ok(None),
        }
    }

    if flat || circles.len() == 1 {
        let mut wires = Vec::with_capacity(circles.len());
        for (circle, _) in circles {
            let wire = Wire::new(vec![OrientedEdge::new(circle, true)], true)?;
            wires.push(topo.add_wire(wire));
        }
        return Ok(Some(wires));
    }

    let &[(a, normal_a), (b, normal_b)] = circles.as_slice() else {
        return Ok(None);
    };
    let va = topo.edge(a)?.start();
    let vb = topo.edge(b)?.start();
    if va == vb {
        // Degenerate: same vertex — shouldn't happen, but handle gracefully.
        return Ok(None);
    }
    let seam = topo.add_edge(Edge::new(va, vb, EdgeCurve::Line));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(a, true),
            OrientedEdge::new(seam, true),
            OrientedEdge::new(b, normal_a.dot(normal_b) < 0.0),
            OrientedEdge::new(seam, false),
        ],
        true,
    )?;
    Ok(Some(vec![topo.add_wire(wire)]))
}

/// Build the fundamental-polygon wire for a torus face: 1 seam vertex, two
/// degenerate seam edges, wire `a -> b -> a^-1 -> b^-1` (mirrors `make_torus`).
fn build_torus_wire(
    topo: &mut Topology,
    tor: &ToroidalSurface,
    tol: f64,
) -> Result<Vec<WireId>, OffsetError> {
    let seam = tor.evaluate(0.0, 0.0);
    let v0 = topo.add_vertex(Vertex::new(seam, tol));
    let ea = topo.add_edge(Edge::new(v0, v0, EdgeCurve::Line));
    let eb = topo.add_edge(Edge::new(v0, v0, EdgeCurve::Line));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(ea, true),
            OrientedEdge::new(eb, true),
            OrientedEdge::new(ea, false),
            OrientedEdge::new(eb, false),
        ],
        true,
    )?;
    Ok(vec![topo.add_wire(wire)])
}

/// Build the wire of a torus band between two closed `rims` round the axis,
/// joined by a seam along the tube. The seam runs over the side of the tube
/// where the `source` face has its own.
fn build_torus_band_wire(
    topo: &mut Topology,
    torus: &ToroidalSurface,
    source: FaceId,
    rims: &[EdgeId],
    tol: f64,
) -> Result<WireId, OffsetError> {
    let refused = |reason: &str| OffsetError::AssemblyFailed {
        reason: format!("the offset of the torus face {source:?}: {reason}"),
    };
    let &[rim_a, rim_b] = rims else {
        return Err(refused("its edges are not two rims"));
    };
    let axis = torus.z_axis();
    let rim = |eid: EdgeId| -> Result<(VertexId, Point3, bool), OffsetError> {
        let edge = topo.edge(eid)?;
        let EdgeCurve::Circle(circle) = edge.curve() else {
            return Err(refused("a rim is not a circle"));
        };
        if circle.normal().cross(axis).length() > 1e-4 {
            return Err(refused("a rim does not run round the axis"));
        }
        let at = topo.vertex(edge.start())?.point();
        Ok((edge.start(), at, circle.normal().dot(axis) > 0.0))
    };
    let (a, b) = (rim(rim_a)?, rim(rim_b)?);
    let (u, v_a) = torus.project_point(a.1);
    let (_, v_b) = torus.project_point(b.1);
    if (torus.evaluate(u, v_a) - a.1).length() > tol
        || (torus.evaluate(u, v_b) - b.1).length() > tol
    {
        return Err(refused(
            "its rims do not lie on it with their vertices in line",
        ));
    }

    let Some(middle) = seam_middle(topo, source)? else {
        return Err(refused("it has no seam to tell the band's side"));
    };
    let from_a = |v: f64| (v - v_a).rem_euclid(TAU);
    let (low, high) = if from_a(torus.project_point(middle).1) < from_a(v_b) {
        ((rim_a, a), (rim_b, b))
    } else {
        ((rim_b, b), (rim_a, a))
    };

    let (sin, cos) = u.sin_cos();
    let outward = torus.x_axis() * cos + torus.y_axis() * sin;
    let tube = Circle3D::new(
        torus.center() + outward * torus.major_radius(),
        outward.cross(axis),
        torus.minor_radius(),
    )?;
    let ((low_rim, (low_vertex, _, low_turns_on)), (high_rim, (high_vertex, _, high_turns_on))) =
        (low, high);
    let seam = topo.add_edge(Edge::new(low_vertex, high_vertex, EdgeCurve::Circle(tube)));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(low_rim, low_turns_on),
            OrientedEdge::new(seam, true),
            OrientedEdge::new(high_rim, !high_turns_on),
            OrientedEdge::new(seam, false),
        ],
        true,
    )?;
    Ok(topo.add_wire(wire))
}

/// The middle of the open edge a face's outer wire runs both ways, or `None`
/// where it has none.
fn seam_middle(topo: &Topology, face: FaceId) -> Result<Option<Point3>, OffsetError> {
    let mut seen = HashSet::new();
    for oriented in topo.wire(topo.face(face)?.outer_wire())?.edges() {
        let edge = topo.edge(oriented.edge())?;
        if seen.insert(oriented.edge()) || edge.start() == edge.end() {
            continue;
        }
        let (start, end) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
        let middle = f64::midpoint(t0, t1);
        return Ok(Some(
            edge.curve().evaluate_with_endpoints(middle, start, end),
        ));
    }
    Ok(None)
}

/// Try to chain edges into closed loops using vertex adjacency.
///
/// Works when edges already share vertices (e.g., projected polygon edges
/// for sphere faces). Returns `None` if edges can't form closed loops.
fn try_direct_chain(
    topo: &mut Topology,
    edges: &[EdgeId],
) -> Result<Option<Vec<WireId>>, OffsetError> {
    let edge_info: Vec<(EdgeId, VertexId, VertexId)> = edges
        .iter()
        .map(|&eid| {
            let edge = topo.edge(eid)?;
            Ok((eid, edge.start(), edge.end()))
        })
        .collect::<Result<Vec<_>, OffsetError>>()?;

    let mut adjacency: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for (list_idx, &(_, start, end)) in edge_info.iter().enumerate() {
        if start == end {
            continue;
        }
        adjacency
            .entry(start.index())
            .or_default()
            .push((end.index(), list_idx));
        adjacency
            .entry(end.index())
            .or_default()
            .push((start.index(), list_idx));
    }

    // Every vertex must have exactly 2 incident edges for simple closed loops.
    for neighbors in adjacency.values() {
        if neighbors.len() != 2 {
            return Ok(None);
        }
    }

    if adjacency.is_empty() {
        return Ok(None);
    }

    let mut visited: HashSet<usize> = HashSet::new();
    let mut all_loops: Vec<Vec<OrientedEdge>> = Vec::new();

    for &(_, start, end) in &edge_info {
        if start == end {
            continue;
        }
        let start_idx = edge_info
            .iter()
            .enumerate()
            .find(|(i, (_, s, e))| *s == start && *e == end && !visited.contains(i))
            .map(|(i, _)| i)
            .unwrap_or(usize::MAX);
        if start_idx == usize::MAX {
            continue;
        }

        let start_vertex = start.index();
        let mut current = start_vertex;
        let mut loop_edges: Vec<OrientedEdge> = Vec::new();

        loop {
            let neighbors = match adjacency.get(&current) {
                Some(n) => n,
                None => return Ok(None),
            };

            let next = neighbors.iter().find(|(_, idx)| !visited.contains(idx));
            let Some(&(next_vertex, list_idx)) = next else {
                return Ok(None);
            };

            visited.insert(list_idx);

            let (eid, si, _) = edge_info[list_idx];
            let is_forward = si.index() == current;
            loop_edges.push(OrientedEdge::new(eid, is_forward));

            current = next_vertex;
            if current == start_vertex {
                break;
            }
        }

        all_loops.push(loop_edges);
    }

    // All non-closed edges must be consumed.
    let non_closed = edge_info.iter().filter(|(_, s, e)| s != e).count();
    if visited.len() != non_closed {
        return Ok(None);
    }

    let mut wire_ids = Vec::new();
    for loop_edges in all_loops {
        let wire = Wire::new(loop_edges, true)?;
        wire_ids.push(topo.add_wire(wire));
    }

    if wire_ids.is_empty() {
        Ok(None)
    } else {
        Ok(Some(wire_ids))
    }
}

/// Build wire loops using the original line-intersection approach.
///
/// Collects intersection line segments, finds corners via pairwise
/// line-line intersection, creates trimmed edges, and walks loops.
#[allow(clippy::too_many_lines)]
fn build_loops_via_line_intersection(
    topo: &mut Topology,
    data: &OffsetData,
    face_id: FaceId,
) -> Result<Vec<WireId>, OffsetError> {
    let mut line_segs: Vec<LineSeg> = Vec::new();

    for intersection in &data.intersections {
        if intersection.face_a != face_id && intersection.face_b != face_id {
            continue;
        }
        for &eid in &intersection.new_edges {
            let edge = topo.edge(eid)?;
            let p0 = topo.vertex(edge.start())?.point();
            let p1 = topo.vertex(edge.end())?.point();
            line_segs.push(LineSeg { p0, p1 });
        }
    }

    if let Some(boundary) = data.boundary_edges.get(&face_id)
        && let Some(offset_face) = data.offset_faces.get(&face_id)
    {
        for &eid in boundary {
            let edge = topo.edge(eid)?;
            let orig_p0 = topo.vertex(edge.start())?.point();
            let orig_p1 = topo.vertex(edge.end())?.point();
            let (p0, p1) = project_boundary_edge(orig_p0, orig_p1, &offset_face.surface);
            line_segs.push(LineSeg { p0, p1 });
        }
    }

    if line_segs.is_empty() {
        return Ok(Vec::new());
    }

    let tol = data.options.tolerance.linear;
    let mut corner_cache: Vec<(Point3, VertexId)> = Vec::new();
    let mut corners_on_line: Vec<Vec<(VertexId, f64)>> = vec![Vec::new(); line_segs.len()];

    for i in 0..line_segs.len() {
        for j in (i + 1)..line_segs.len() {
            if let Some((pt, ti, tj)) = line_line_closest_point(&line_segs[i], &line_segs[j], tol) {
                let vid = find_or_create_vertex(topo, &mut corner_cache, pt, tol);
                corners_on_line[i].push((vid, ti));
                corners_on_line[j].push((vid, tj));
            }
        }
    }

    let mut trimmed_edges: Vec<EdgeId> = Vec::new();
    for corners in &mut corners_on_line {
        if corners.len() < 2 {
            continue;
        }
        corners.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        for pair in corners.windows(2) {
            let v_start = pair[0].0;
            let v_end = pair[1].0;
            if v_start == v_end {
                continue;
            }
            let eid = topo.add_edge(Edge::new(v_start, v_end, EdgeCurve::Line));
            trimmed_edges.push(eid);
        }
    }

    if trimmed_edges.is_empty() {
        return Ok(Vec::new());
    }

    let edge_info: Vec<(EdgeId, usize, usize)> = trimmed_edges
        .iter()
        .map(|&eid| {
            let edge = topo.edge(eid)?;
            Ok((eid, edge.start().index(), edge.end().index()))
        })
        .collect::<Result<Vec<_>, OffsetError>>()?;

    let mut adjacency: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for (list_idx, &(_, si, ei)) in edge_info.iter().enumerate() {
        adjacency.entry(si).or_default().push((ei, list_idx));
        adjacency.entry(ei).or_default().push((si, list_idx));
    }

    let mut visited: HashSet<usize> = HashSet::new();
    let mut all_loops: Vec<Vec<OrientedEdge>> = Vec::new();

    for (start_idx, &(_, start_si, _)) in edge_info.iter().enumerate() {
        if visited.contains(&start_idx) {
            continue;
        }

        let start_vertex = start_si;
        let mut current = start_vertex;
        let mut loop_edges: Vec<OrientedEdge> = Vec::new();

        loop {
            let neighbors = adjacency
                .get(&current)
                .ok_or_else(|| OffsetError::AssemblyFailed {
                    reason: format!("wire loop walk: vertex index {current} not in adjacency"),
                })?;

            let next = neighbors.iter().find(|(_, idx)| !visited.contains(idx));
            let Some(&(next_vertex, list_idx)) = next else {
                return Err(OffsetError::AssemblyFailed {
                    reason: format!(
                        "wire loop walk: no unvisited edge from vertex {current} \
                         ({} visited, {} in loop)",
                        visited.len(),
                        loop_edges.len()
                    ),
                });
            };

            visited.insert(list_idx);

            let (eid, si, _ei) = edge_info[list_idx];
            let is_forward = si == current;
            loop_edges.push(OrientedEdge::new(eid, is_forward));

            current = next_vertex;
            if current == start_vertex {
                break;
            }
        }

        all_loops.push(loop_edges);
    }

    let mut wire_ids = Vec::with_capacity(all_loops.len());
    for loop_edges in all_loops {
        let wire = Wire::new(loop_edges, true)?;
        wire_ids.push(topo.add_wire(wire));
    }

    Ok(wire_ids)
}

/// Compute the closest-approach point of two infinite lines, each defined
/// by a `LineSeg`'s endpoints.
///
/// Returns `Some((point, t_a, t_b))` if the lines are not parallel and their
/// closest-approach distance is below a threshold. `t_a` and `t_b` are
/// parameters along each line (`0.0` = `p0`, `1.0` = `p1`).
fn line_line_closest_point(a: &LineSeg, b: &LineSeg, tol: f64) -> Option<(Point3, f64, f64)> {
    let da = pt_sub(a.p1, a.p0);
    let db = pt_sub(b.p1, b.p0);
    let w0 = pt_sub(a.p0, b.p0);

    let aa = dot3(da, da);
    let bb = dot3(db, db);
    let ab = dot3(da, db);
    let aw = dot3(da, w0);
    let bw = dot3(db, w0);

    let denom = aa * bb - ab * ab;

    // Parallel lines — cross product denominator is near-zero.
    if denom.abs() < 1e-20 {
        return None;
    }

    let t = (ab * bw - bb * aw) / denom;
    let s = (aa * bw - ab * aw) / denom;

    let pa = Point3::new(
        a.p0.x() + t * da.0,
        a.p0.y() + t * da.1,
        a.p0.z() + t * da.2,
    );
    let pb = Point3::new(
        b.p0.x() + s * db.0,
        b.p0.y() + s * db.1,
        b.p0.z() + s * db.2,
    );

    let dx = pa.x() - pb.x();
    let dy = pa.y() - pb.y();
    let dz = pa.z() - pb.z();
    let dist_sq = dx * dx + dy * dy + dz * dz;

    if dist_sq > tol * tol {
        return None;
    }

    // When lines truly intersect (coplanar), `pa` and `pb` are the same
    // point up to floating-point rounding.  Use `pa` directly — computing
    // the point on line `a` from its own origin avoids mixing two
    // independent rounding chains (one per line).  This gives exact
    // corners for planar offset faces where all intersection lines are
    // coplanar by construction.
    Some((pa, t, s))
}

/// Subtract two points, returning a direction tuple.
fn pt_sub(a: Point3, b: Point3) -> (f64, f64, f64) {
    (a.x() - b.x(), a.y() - b.y(), a.z() - b.z())
}

/// Dot product of two 3-tuples.
fn dot3(a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
    a.0 * b.0 + a.1 * b.1 + a.2 * b.2
}

/// Project a boundary edge's endpoints onto an offset surface.
///
/// For planar surfaces, this projects the point onto the plane (translates
/// along the normal). For other surfaces, it returns the original points
/// (approximation — proper projection requires parametric solvers).
fn project_boundary_edge(
    p0: Point3,
    p1: Point3,
    surface: &brepkit_topology::face::FaceSurface,
) -> (Point3, Point3) {
    match surface {
        brepkit_topology::face::FaceSurface::Plane { normal, d } => {
            // Project each point onto the plane: p' = p + (d - n·p) * n
            let project = |p: Point3| -> Point3 {
                let n_dot_p = normal.x() * p.x() + normal.y() * p.y() + normal.z() * p.z();
                let dist = d - n_dot_p;
                Point3::new(
                    p.x() + dist * normal.x(),
                    p.y() + dist * normal.y(),
                    p.z() + dist * normal.z(),
                )
            };
            (project(p0), project(p1))
        }
        FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_)
        | FaceSurface::Nurbs(_) => {
            // Non-planar: return original positions as approximation.
            (p0, p1)
        }
    }
}

// Uses crate::data::find_or_create_vertex (shared helper).

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use std::f64::consts::PI;

    use super::*;
    use brepkit_topology::Topology;
    use brepkit_topology::solid::SolidId;

    use crate::data::{OffsetData, OffsetOptions};

    fn run_phases_1_to_7(topo: &mut Topology, solid: SolidId, distance: f64) -> OffsetData {
        let mut data = OffsetData::new(distance, OffsetOptions::default(), vec![]);
        crate::analyse::analyse_edges(topo, solid, &mut data).unwrap();
        crate::offset::build_offset_faces(topo, solid, &mut data).unwrap();
        crate::inter3d::intersect_faces_3d(topo, solid, &mut data).unwrap();
        crate::inter2d::intersect_pcurves_2d(topo, solid, &mut data).unwrap();
        build_wire_loops(topo, &mut data).unwrap();
        data
    }

    #[test]
    fn box_each_face_has_one_wire() {
        let mut topo = Topology::new();
        let solid = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
        let data = run_phases_1_to_7(&mut topo, solid, 0.5);
        assert_eq!(data.face_wires.len(), 6, "each face should have wire loops");
        for wires in data.face_wires.values() {
            assert_eq!(
                wires.len(),
                1,
                "each box face should have exactly 1 wire loop"
            );
        }
    }

    #[test]
    fn box_wires_have_4_edges() {
        let mut topo = Topology::new();
        let solid = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
        let data = run_phases_1_to_7(&mut topo, solid, 0.5);
        for (&face_id, wires) in &data.face_wires {
            for &wire_id in wires {
                let wire = topo.wire(wire_id).unwrap();
                assert_eq!(
                    wire.edges().len(),
                    4,
                    "box face {face_id:?} wire should have 4 edges, got {}",
                    wire.edges().len()
                );
            }
        }
    }

    #[test]
    fn box_wires_are_closed() {
        let mut topo = Topology::new();
        let solid = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
        let data = run_phases_1_to_7(&mut topo, solid, 0.5);
        for wires in data.face_wires.values() {
            for &wire_id in wires {
                let wire = topo.wire(wire_id).unwrap();
                assert!(wire.is_closed(), "wire should be closed");
            }
        }
    }

    #[test]
    fn box_wire_edges_chain_correctly() {
        let mut topo = Topology::new();
        let solid = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
        let data = run_phases_1_to_7(&mut topo, solid, 0.5);
        for wires in data.face_wires.values() {
            for &wire_id in wires {
                let wire = topo.wire(wire_id).unwrap();
                let edges = wire.edges();
                for i in 0..edges.len() {
                    let curr = &edges[i];
                    let next = &edges[(i + 1) % edges.len()];
                    let curr_edge = topo.edge(curr.edge()).unwrap();
                    let next_edge = topo.edge(next.edge()).unwrap();
                    let curr_end = curr.oriented_end(curr_edge);
                    let next_start = next.oriented_start(next_edge);
                    assert_eq!(curr_end, next_start, "wire edge chain broken at index {i}");
                }
            }
        }
    }

    #[test]
    fn cylinder_each_face_has_one_wire() {
        let mut topo = Topology::new();
        let solid = brepkit_operations::primitives::make_cylinder(&mut topo, 2.0, 5.0).unwrap();
        let data = run_phases_1_to_7(&mut topo, solid, 0.5);
        assert_eq!(
            data.face_wires.len(),
            3,
            "cylinder has 3 faces, each should get a wire loop"
        );
    }

    /// A post of radius 5 with its rim rounded by 1 (the outside of a tube
    /// whose centres run at 4), or standing on a disc with its foot rounded
    /// by 1 (the inside of one whose centres run at 6), turned about its axis
    /// and tilted.
    fn rounded_post(topo: &mut Topology, foot: bool, turn: f64) -> SolidId {
        use brepkit_math::mat::Mat4;
        use brepkit_operations::blend_ops::fillet_v2;
        use brepkit_operations::boolean::{BooleanOp, boolean};
        use brepkit_operations::primitives::make_cylinder;
        use brepkit_operations::transform::transform_solid;

        let mut solid = make_cylinder(topo, 5.0, 10.0).unwrap();
        if foot {
            let disc = make_cylinder(topo, 12.0, 3.0).unwrap();
            transform_solid(topo, solid, &Mat4::translation(0.0, 0.0, 1.0)).unwrap();
            solid = boolean(topo, BooleanOp::Fuse, solid, disc).unwrap();
        }
        let height = if foot { 3.0 } else { 10.0 };
        let rim: Vec<EdgeId> = brepkit_topology::explorer::solid_edges(topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&eid| {
                let edge = topo.edge(eid).unwrap();
                let at = topo.vertex(edge.start()).unwrap().point();
                matches!(edge.curve(), EdgeCurve::Circle(_))
                    && (at.z() - height).abs() < 1e-9
                    && (at.x().hypot(at.y()) - 5.0).abs() < 1e-9
            })
            .collect();
        assert_eq!(rim.len(), 1);
        let rounded = fillet_v2(topo, solid, &rim, 1.0).unwrap();
        assert!(rounded.failed.is_empty(), "{:?}", rounded.failed);
        let place = Mat4::translation(3.0, -2.0, 1.0)
            * Mat4::rotation_x(0.4 * turn)
            * Mat4::rotation_z(turn);
        transform_solid(topo, rounded.solid, &place).unwrap();
        rounded.solid
    }

    /// A quarter of a tube of radius `r` about centres at `big` has the area
    /// `2 pi r (big pi/2 + r)` on its outside and `2 pi r (big pi/2 - r)` on
    /// its inside. The offset faces out of the tube there and into it here.
    #[test]
    fn a_rounded_rim_offsets_to_a_band_of_its_tube() {
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

        for (foot, big, side) in [(false, 4.0, 1.0), (true, 6.0, -1.0)] {
            for distance in [0.5, -0.3] {
                for turn in [0.0, 0.7, 2.5] {
                    let what = format!("foot {foot}, by {distance}, turned {turn}");
                    let mut topo = Topology::new();
                    let solid = rounded_post(&mut topo, foot, turn);
                    let data = run_phases_1_to_7(&mut topo, solid, distance);
                    let offset = crate::assemble::assemble_solid(&mut topo, &data).unwrap();
                    let faces = brepkit_topology::explorer::solid_faces(&topo, offset).unwrap();
                    assert_eq!(faces.len(), if foot { 6 } else { 4 }, "{what}");

                    // Between the square and the quarter disc of the tube's
                    // section, turned about the axis.
                    let (r, post) = (1.0 + side * distance, 5.0 + distance);
                    let filled = FRAC_PI_4 * r * r * (big + side * 4.0 * r / (3.0 * PI));
                    let corner = TAU * (r * r * (post - side * r / 2.0) - filled);
                    let volume = if foot {
                        let disc = PI * (12.0 + distance).powi(2) * (3.0 + 2.0 * distance);
                        disc + PI * post * post * 8.0 + corner
                    } else {
                        PI * post * post * (10.0 + 2.0 * distance) - corner
                    };
                    assert_closed(&topo, offset, volume, &what);

                    let mut bands = 0;
                    for face in faces {
                        let wire = topo.wire(topo.face(face).unwrap().outer_wire()).unwrap();
                        match topo.face(face).unwrap().surface() {
                            FaceSurface::Torus(torus) => {
                                bands += 1;
                                assert!((torus.minor_radius() - r).abs() < 1e-9, "{what}");
                                assert_eq!(topo.face(face).unwrap().is_reversed(), foot, "{what}");
                                let area = TAU * r * (big * FRAC_PI_2 + side * r);
                                let got = brepkit_operations::measure::face_area(&topo, face, 1e-4)
                                    .unwrap();
                                assert!((got - area).abs() < 1e-4, "{what}: {got}, not {area}");
                            }
                            FaceSurface::Cylinder(cylinder) => {
                                let seam = wire.edges()[1].edge();
                                let seam = topo.edge(seam).unwrap();
                                let [from, to] = [seam.start(), seam.end()]
                                    .map(|v| topo.vertex(v).unwrap().point());
                                let across = (to - from).cross(cylinder.axis()).length();
                                assert!(across < 1e-4, "{what}: a seam {across} aslant");
                            }
                            FaceSurface::Plane { .. } => {}
                            FaceSurface::Cone(_)
                            | FaceSurface::Sphere(_)
                            | FaceSurface::Nurbs(_) => {
                                unreachable!("{what}: the post has no face of this kind")
                            }
                        }
                    }
                    assert_eq!(bands, 1, "{what}");
                }
            }
        }
    }

    /// The rims of a rounded post have their vertices at different angles, as
    /// where an imported wall's seam runs aslant. The offset walls take a
    /// seam that lies on them all the same.
    #[test]
    fn rims_with_their_vertices_apart_are_joined_along_the_wall() {
        for foot in [false, true] {
            for (nth, by) in [(0, 0.5), (1, 2.0), (2, -3.0)] {
                let what = format!("foot {foot}, rim {nth} turned by {by}");
                let mut topo = Topology::new();
                let solid = rounded_post(&mut topo, foot, 0.0);
                let rims: Vec<EdgeId> = brepkit_topology::explorer::solid_edges(&topo, solid)
                    .unwrap()
                    .into_iter()
                    .filter(|&eid| {
                        let edge = topo.edge(eid).unwrap();
                        edge.start() == edge.end()
                    })
                    .collect();
                let rim = topo.edge(rims[nth]).unwrap();
                let EdgeCurve::Circle(circle) = rim.curve() else {
                    unreachable!("{what}: a rim is a circle")
                };
                let at = circle.project(topo.vertex(rim.start()).unwrap().point());
                let turned = Vertex::new(circle.evaluate(at + by), 1e-7);
                let turned = topo.add_vertex(turned);
                let rim = topo.edge_mut(rims[nth]).unwrap();
                rim.set_start(turned);
                rim.set_end(turned);

                let data = run_phases_1_to_7(&mut topo, solid, 0.5);
                let mut walls = 0;
                for (face, wires) in &data.face_wires {
                    let surface = &data.offset_faces[face].surface;
                    if matches!(surface, FaceSurface::Plane { .. }) {
                        continue;
                    }
                    walls += 1;
                    for oriented in topo.wire(wires[0]).unwrap().edges() {
                        let edge = topo.edge(oriented.edge()).unwrap();
                        let [from, to] =
                            [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
                        let (t0, t1) = edge.curve().domain_with_endpoints(from, to);
                        for k in 0..=8 {
                            let t = t0 + (t1 - t0) * f64::from(k) / 8.0;
                            let at = edge.curve().evaluate_with_endpoints(t, from, to);
                            let (u, v) = surface.project_point(at).unwrap();
                            let off = (surface.evaluate(u, v).unwrap() - at).length();
                            assert!(off < 1e-9, "{what}: an edge {off} off its wall");
                        }
                    }
                }
                assert_eq!(walls, if foot { 3 } else { 2 }, "{what}");
            }
        }
    }

    #[test]
    fn a_torus_face_whose_rim_stays_behind_is_refused() {
        let mut topo = Topology::new();
        let solid = rounded_post(&mut topo, false, 0.0);
        let wall = brepkit_topology::explorer::solid_faces(&topo, solid)
            .unwrap()
            .into_iter()
            .find(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Cylinder(_)))
            .unwrap();
        for distance in [-0.3, -1e-4, 1e-4, -1e-6, 1e-6] {
            let mut data = OffsetData::new(distance, OffsetOptions::default(), vec![wall]);
            crate::analyse::analyse_edges(&topo, solid, &mut data).unwrap();
            crate::offset::build_offset_faces(&topo, solid, &mut data).unwrap();
            crate::inter3d::intersect_faces_3d(&topo, solid, &mut data).unwrap();
            crate::inter2d::intersect_pcurves_2d(&mut topo, solid, &mut data).unwrap();
            let refused = build_wire_loops(&mut topo, &mut data);
            assert!(
                matches!(refused, Err(OffsetError::AssemblyFailed { .. })),
                "by {distance}: {refused:?}"
            );
        }
    }

    #[test]
    fn sphere_each_face_has_one_wire() {
        let mut topo = Topology::new();
        let solid = brepkit_operations::primitives::make_sphere(&mut topo, 3.0, 16).unwrap();
        let data = run_phases_1_to_7(&mut topo, solid, 0.5);
        assert_eq!(
            data.face_wires.len(),
            2,
            "sphere has 2 faces, each should get a wire loop"
        );
    }

    /// The faces of an offset look out of it and run the edges they share in
    /// opposite ways, the wall of a bore as well.
    #[test]
    fn an_offsets_shell_is_closed_and_faces_outward() {
        use brepkit_math::mat::Mat4;
        use brepkit_operations::boolean::{BooleanOp, boolean};
        use brepkit_operations::primitives::{make_box, make_cylinder, make_sphere};
        use brepkit_operations::transform::transform_solid;

        const BY: f64 = 0.3;
        let assert_offset = |topo: &mut Topology, solid: SolidId, volume: f64, what: &str| {
            let data = run_phases_1_to_7(topo, solid, BY);
            let offset = crate::assemble::assemble_solid(topo, &data).unwrap();
            assert_closed(topo, offset, volume, what);
        };
        let topo = &mut Topology::new();
        let solid = make_box(topo, 4.0, 5.0, 6.0).unwrap();
        assert_offset(topo, solid, 4.6 * 5.6 * 6.6, "a box");
        let solid = make_sphere(topo, 3.0, 16).unwrap();
        assert_offset(topo, solid, 4.0 / 3.0 * PI * 3.3_f64.powi(3), "a ball");
        for bores in [vec![], vec![(0.0, 2.0)], vec![(-5.0, 2.0), (5.0, 1.0)]] {
            let mut solid = make_cylinder(topo, 10.0, 5.0).unwrap();
            let mut section = (10.0 + BY).powi(2);
            for &(x, radius) in &bores {
                let bore = make_cylinder(topo, radius, 5.0).unwrap();
                transform_solid(topo, bore, &Mat4::translation(x, 0.0, 0.0)).unwrap();
                solid = boolean(topo, BooleanOp::Cut, solid, bore).unwrap();
                section -= (radius - BY).powi(2);
            }
            let volume = PI * section * (5.0 + 2.0 * BY);
            assert_offset(topo, solid, volume, &format!("a disc bored {bores:?}"));
        }
    }

    /// `solid` is valid and its mesh closed, and both hold `volume`.
    fn assert_closed(topo: &Topology, solid: SolidId, volume: f64, what: &str) {
        use brepkit_operations::tessellate::{is_watertight, tessellate_solid};

        let report = brepkit_operations::validate::validate_solid(topo, solid).unwrap();
        assert!(report.is_valid(), "{what}: {:?}", report.issues);
        let mesh = tessellate_solid(topo, solid, 1e-3).unwrap();
        assert!(is_watertight(&mesh), "{what}: its mesh is open");
        let origin = Point3::new(0.0, 0.0, 0.0);
        let held: f64 = mesh
            .indices
            .chunks_exact(3)
            .map(|corner| {
                let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[corner[k] as usize] - origin);
                a.dot(b.cross(c)) / 6.0
            })
            .sum();
        assert!(
            (held - volume).abs() < 1e-3 * volume,
            "{what}: {held}, not {volume}"
        );
        let got = brepkit_operations::measure::solid_volume(topo, solid, 1e-3).unwrap();
        assert!(
            (got - volume).abs() < 1e-3 * volume,
            "{what}: {got}, not {volume}"
        );
    }
}
