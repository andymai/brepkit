//! Shape query utilities.

use std::collections::{HashMap, HashSet};

use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;

use crate::OperationsError;

/// Filter edges to only those shared by two planar faces in a solid.
///
/// Given a solid and a set of edge IDs, returns only the edges
/// where both adjacent faces have a planar surface.
///
/// # Errors
///
/// Returns `OperationsError::Topology` if any entity ID is invalid.
pub fn filter_planar_edges(
    topo: &Topology,
    solid_id: SolidId,
    edge_ids: &[EdgeId],
) -> Result<Vec<EdgeId>, OperationsError> {
    let solid_data = topo.solid(solid_id)?;
    let shell = topo.shell(solid_data.outer_shell())?;

    let mut edge_faces: HashMap<usize, Vec<FaceId>> = HashMap::new();
    for &fid in shell.faces() {
        let face = topo.face(fid)?;
        let wire = topo.wire(face.outer_wire())?;
        for oe in wire.edges() {
            edge_faces.entry(oe.edge().index()).or_default().push(fid);
        }
    }

    let mut result = Vec::new();
    for &eid in edge_ids {
        if let Some(adj_faces) = edge_faces.get(&eid.index()) {
            let all_planar = adj_faces.iter().all(|&fid| {
                topo.face(fid)
                    .map(|f| matches!(f.surface(), FaceSurface::Plane { .. }))
                    .unwrap_or(false)
            });
            if all_planar {
                result.push(eid);
            }
        }
    }
    Ok(result)
}

/// Filter edges to only those the blend engine can fillet: manifold edges
/// (shared by exactly two distinct faces) that meet at a real (non-tangent)
/// angle.
///
/// Edges bordering a curved neighbour — including a previous fillet's NURBS
/// blend face — ARE filletable: the corrected [`brepkit_blend::fillet_builder::FilletBuilder`]
/// solves the true ball-tangent contacts against analytic and NURBS surfaces.
/// The cases that genuinely have no fillet are **tangent / G1** edges (the two
/// faces meet smoothly, e.g. a fillet face's contact line with its planar
/// neighbour) and degenerate folds; those are excluded here so callers never
/// feed them to the engine.
///
/// Production dispatch additionally validates complete edge accounting and
/// the assembled solid before publication.
///
/// # Errors
///
/// Returns `OperationsError::Topology` if any entity ID is invalid.
pub fn filter_filletable_edges(
    topo: &Topology,
    solid_id: SolidId,
    edge_ids: &[EdgeId],
) -> Result<Vec<EdgeId>, OperationsError> {
    let solid_data = topo.solid(solid_id)?;
    let shell = topo.shell(solid_data.outer_shell())?;

    // Map each edge to its set of *distinct* adjacent faces, walking both outer
    // and inner (hole-boundary) wires — the same adjacency the fillet engine
    // sees. The set dedups a seam edge that a single face's wire lists twice.
    let mut edge_faces: HashMap<usize, HashSet<FaceId>> = HashMap::new();
    for &fid in shell.faces() {
        let face = topo.face(fid)?;
        let mut wires = vec![face.outer_wire()];
        wires.extend(face.inner_wires().iter().copied());
        for wid in wires {
            for oe in topo.wire(wid)?.edges() {
                edge_faces.entry(oe.edge().index()).or_default().insert(fid);
            }
        }
    }

    let mut result = Vec::new();
    for &eid in edge_ids {
        let Some(adj_faces) = edge_faces.get(&eid.index()) else {
            continue;
        };
        if adj_faces.len() != 2 {
            continue;
        }
        if edge_is_tangent(topo, eid, adj_faces)? {
            continue;
        }
        result.push(eid);
    }
    Ok(result)
}

/// Whether the two faces of `eid` meet tangentially (G1) — their effective
/// outward normals are (anti)parallel at the edge midpoint, so there is no
/// real dihedral to round. Returns `true` for the degenerate cases the fillet
/// engine cannot blend.
fn edge_is_tangent(
    topo: &Topology,
    eid: EdgeId,
    faces: &HashSet<FaceId>,
) -> Result<bool, OperationsError> {
    let mut it = faces.iter().copied();
    let (Some(f1), Some(f2)) = (it.next(), it.next()) else {
        return Ok(true);
    };
    let edge = topo.edge(eid)?;
    let a = topo.vertex(edge.start())?.point();
    let b = topo.vertex(edge.end())?.point();
    let mid = middle_of_edge(edge.curve(), a, b);

    let normal = |fid: FaceId| outward_normal_near(topo, fid, mid);

    match (normal(f1), normal(f2)) {
        (Some(n1), Some(n2)) => {
            let cos = n1.dot(n2).clamp(-1.0, 1.0);
            // Tangent within ~5°: |angle| < 5° (cos > 0.9962) or > 175°.
            Ok(cos.abs() > 0.9962)
        }
        // Can't determine a normal — don't exclude; the engine + manifold guard
        // will decide.
        _ => Ok(false),
    }
}

/// The point halfway in parameter along the edge from `a` to `b` on `curve`.
///
/// An edge that runs on over the start of its closed spline has no one range
/// of parameters, and [`EdgeCurve::domain_with_endpoints`] gives the whole
/// curve for it, whose middle can lie off the edge.
fn middle_of_edge(curve: &EdgeCurve, a: Point3, b: Point3) -> Point3 {
    const ON_CURVE: f64 = 1e-5;
    let (t0, t1) = curve.domain_with_endpoints(a, b);
    let at = |t: f64| curve.evaluate_with_endpoints(t, a, b);
    if let EdgeCurve::NurbsCurve(spline) = curve {
        let (d0, d1) = spline.domain();
        let closed = (spline.evaluate(d1) - spline.evaluate(d0)).length() < ON_CURVE;
        let off_ends = (at(t0) - a).length().max((at(t1) - b).length()) > ON_CURVE;
        let foot = |p: Point3| {
            let foot = brepkit_math::nurbs::projection::project_point_to_curve(spline, p, 1e-9);
            foot.ok().map(|foot| foot.parameter)
        };
        if closed
            && off_ends
            && (b - a).length() > ON_CURVE
            && let (Some(from), Some(to)) = (foot(a), foot(b))
        {
            let half = 0.5 * (to - from).rem_euclid(d1 - d0);
            return spline.evaluate(d0 + (from + half - d0).rem_euclid(d1 - d0));
        }
    }
    at(f64::midpoint(t0, t1))
}

/// Whether the two faces of an edge run on smoothly into the two faces of
/// another edge at `vertex`, where both pairs are split (a face cut into
/// pieces along an edge leaving the vertex, as a rim in quarters on a wall
/// in quarters): each face of the one pair meets a face of the other with
/// normals within `angle` there.
fn faces_run_on(
    topo: &Topology,
    faces: &HashSet<FaceId>,
    others: &HashSet<FaceId>,
    vertex: brepkit_topology::vertex::VertexId,
    angle: f64,
) -> Result<bool, OperationsError> {
    let at = topo.vertex(vertex)?.point();
    let normal = |fid: FaceId| -> Option<brepkit_math::vec::Vec3> {
        let face = topo.face(fid).ok()?;
        let n = match face.surface() {
            FaceSurface::Plane { normal, .. } => *normal,
            other => {
                let (u, v) = other.project_point(at)?;
                other.normal(u, v)
            }
        };
        let n = if face.is_reversed() { -n } else { n };
        n.normalize().ok()
    };
    let smooth = |f: FaceId, g: FaceId| match (normal(f), normal(g)) {
        (Some(n), Some(m)) => n.dot(m) >= angle.cos(),
        _ => false,
    };
    let (Some(&f1), Some(&f2)) = (faces.iter().next(), faces.iter().nth(1)) else {
        return Ok(false);
    };
    let (Some(&g1), Some(&g2)) = (others.iter().next(), others.iter().nth(1)) else {
        return Ok(false);
    };
    Ok((smooth(f1, g1) && smooth(f2, g2)) || (smooth(f1, g2) && smooth(f2, g1)))
}

/// Whether an edge of two faces is convex (`true`) or concave (`false`);
/// `None` where its faces are tangent along it, it cannot be read, or the
/// faces are wound against each other, as an old file's can be: read from
/// the one face it is then convex, from the other concave.
fn edge_bend(topo: &Topology, edge: EdgeId, faces: &HashSet<FaceId>) -> Option<bool> {
    use crate::feature_recognition::{ConcavityType, classify_concavity, compute_dihedral_angle};
    let &[a, b] = faces.iter().copied().collect::<Vec<_>>().as_slice() else {
        return None;
    };
    let read_from = |first: FaceId, second: FaceId| -> Option<bool> {
        let face = topo.face(first).ok()?;
        let forward = std::iter::once(face.outer_wire())
            .chain(face.inner_wires().iter().copied())
            .filter_map(|wire| topo.wire(wire).ok())
            .flat_map(brepkit_topology::wire::Wire::edges)
            .find(|oe| oe.edge() == edge)?
            .is_forward();
        let angle = compute_dihedral_angle(topo, first, second, edge, forward).ok()?;
        match classify_concavity(angle) {
            ConcavityType::Convex => Some(true),
            ConcavityType::Concave => Some(false),
            ConcavityType::Tangent => None,
        }
    };
    read_from(a, b).filter(|&convex| read_from(b, a) == Some(convex))
}

/// The edges a round of `edges` runs along: each picked edge, and every
/// edge that runs on from one tangent to it, as some kernels round a picked
/// edge along its whole smooth chain.
///
/// An edge runs on from a chain edge at their shared vertex when it leaves
/// that vertex the opposite way, within `angle` radians, shares a face with
/// it (or has two faces running on smoothly, within `angle`, from its two:
/// faces split at the vertex), has two faces meeting at a crease (not a
/// smooth edge, which has no round) that bends the same way (a ball in the
/// air beside a convex edge does not roll on into a concave one), and is the
/// only such edge there. The result keeps the picks in their order, followed
/// by the edges added.
///
/// # Errors
///
/// Returns `OperationsError::Topology` if any entity ID is invalid.
pub fn tangent_chain(
    topo: &Topology,
    solid_id: SolidId,
    edges: &[EdgeId],
    angle: f64,
) -> Result<Vec<EdgeId>, OperationsError> {
    use brepkit_math::vec::Vec3;
    use brepkit_topology::vertex::VertexId;

    let mut edge_faces: HashMap<EdgeId, HashSet<FaceId>> = HashMap::new();
    for fid in brepkit_topology::explorer::solid_faces(topo, solid_id)? {
        let face = topo.face(fid)?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wid)?.edges() {
                edge_faces.entry(oe.edge()).or_default().insert(fid);
            }
        }
    }
    let mut vertex_edges: HashMap<VertexId, Vec<EdgeId>> = HashMap::new();
    for &edge_id in edge_faces.keys() {
        let edge = topo.edge(edge_id)?;
        for v in [edge.start(), edge.end()] {
            let at = vertex_edges.entry(v).or_default();
            if !at.contains(&edge_id) {
                at.push(edge_id);
            }
        }
    }
    // The way an edge leaves each of its ends: its curve's tangent there,
    // turned to point along the edge (whatever its curve's
    // parameterisation), as a short step along it shows.
    let leaving = |edge_id: EdgeId| -> Result<[(VertexId, Vec3); 2], OperationsError> {
        let edge = topo.edge(edge_id)?;
        let (a, b) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
        let step = 1e-3 * (t1 - t0);
        let at = |t: f64, inward: Vec3| {
            let tangent = edge.curve().tangent_with_endpoints(t, a, b);
            let tangent = tangent.normalize().unwrap_or(inward);
            if tangent.dot(inward) < 0.0 {
                -tangent
            } else {
                tangent
            }
        };
        Ok([
            (
                edge.start(),
                at(
                    t0,
                    edge.curve().evaluate_with_endpoints(t0 + step, a, b) - a,
                ),
            ),
            (
                edge.end(),
                at(
                    t1,
                    edge.curve().evaluate_with_endpoints(t1 - step, a, b) - b,
                ),
            ),
        ])
    };
    let opposite = -angle.cos();
    let mut chain: Vec<EdgeId> = edges.to_vec();
    let mut queue: Vec<EdgeId> = edges.to_vec();
    while let Some(edge_id) = queue.pop() {
        let Some(faces) = edge_faces.get(&edge_id) else {
            continue;
        };
        let faces = faces.clone();
        let bend = edge_bend(topo, edge_id, &faces);
        for (vertex, out) in leaving(edge_id)? {
            let mut runs_on = Vec::new();
            for &other in vertex_edges.get(&vertex).map_or(&[][..], Vec::as_slice) {
                if other == edge_id {
                    continue;
                }
                let Some(other_faces) = edge_faces.get(&other) else {
                    continue;
                };
                if other_faces.len() != 2
                    || (other_faces.is_disjoint(&faces)
                        && !faces_run_on(topo, &faces, other_faces, vertex, angle)?)
                {
                    continue;
                }
                let tangent = leaving(other)?
                    .iter()
                    .any(|&(v, dir)| v == vertex && dir.dot(out) <= opposite);
                let turns_over = match (bend, edge_bend(topo, other, other_faces)) {
                    (Some(here), Some(there)) => here != there,
                    _ => false,
                };
                if tangent && !turns_over && !edge_is_tangent(topo, other, other_faces)? {
                    runs_on.push(other);
                }
            }
            if let [next] = runs_on.as_slice()
                && !chain.contains(next)
            {
                chain.push(*next);
                queue.push(*next);
            }
        }
    }
    Ok(chain)
}

/// The outward normal of a face at the point of its surface nearest `near`.
fn outward_normal_near(
    topo: &Topology,
    fid: FaceId,
    near: brepkit_math::vec::Point3,
) -> Option<brepkit_math::vec::Vec3> {
    let face = topo.face(fid).ok()?;
    let n = match face.surface() {
        FaceSurface::Plane { normal, .. } => *normal,
        other => {
            let (u, v) = other.project_point(near)?;
            other.normal(u, v)
        }
    };
    let n = if face.is_reversed() { -n } else { n };
    n.normalize().ok()
}

/// The edges of `edge_ids` between two surfaces that are tangent along them,
/// as at the line where a round runs out on its wall.
///
/// A fillet has no angle to round there. An edge inside one surface is not
/// among them (see [`edges_in_one_surface`]).
///
/// # Errors
///
/// Returns `OperationsError::Topology` if any entity ID is invalid.
pub fn smooth_edges(
    topo: &Topology,
    solid_id: SolidId,
    edge_ids: &[EdgeId],
) -> Result<Vec<EdgeId>, OperationsError> {
    let inside = edges_in_one_surface(topo, solid_id, edge_ids)?;
    let uses = brepkit_topology::explorer::edge_to_face_map(topo, solid_id)?;
    Ok(edge_ids
        .iter()
        .copied()
        .filter(|edge| {
            !inside.contains(&edge.index())
                && matches!(
                    uses.get(&edge.index()).map(std::ops::Deref::deref),
                    Some(&[f1, f2])
                        if brepkit_blend::fillet_plan::faces_tangent_along_edge(topo, *edge, f1, f2)
                )
        })
        .collect())
}

/// The edges of `edge_ids` that lie inside one surface of the solid, so that
/// they have no angle to round or bevel.
///
/// Such an edge is the seam of one face: the face uses it one time in each
/// direction. Or it is the edge between two faces that are parts of one
/// surface with the material on one side, such as the two halves of a
/// cylinder wall that a boolean or an imported file keeps as two faces.
///
/// The solid's faces are read one time for the whole of `edge_ids`.
///
/// # Errors
///
/// Returns `OperationsError::Topology` if any entity ID is invalid.
pub fn edges_in_one_surface(
    topo: &Topology,
    solid_id: SolidId,
    edge_ids: &[EdgeId],
) -> Result<HashSet<usize>, OperationsError> {
    let wanted: HashSet<usize> = edge_ids.iter().map(|e| e.index()).collect();
    let mut uses: HashMap<usize, Vec<(FaceId, bool)>> = HashMap::new();
    for fid in brepkit_topology::explorer::solid_faces(topo, solid_id)? {
        let face = topo.face(fid)?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wid)?.edges() {
                if wanted.contains(&oe.edge().index()) {
                    uses.entry(oe.edge().index())
                        .or_default()
                        .push((fid, oe.is_forward()));
                }
            }
        }
    }

    let mut inside = HashSet::new();
    for &edge_id in edge_ids {
        let Some(&[(f1, forward1), (f2, forward2)]) = uses.get(&edge_id.index()).map(Vec::as_slice)
        else {
            continue;
        };
        let one_surface = if f1 == f2 {
            forward1 != forward2
        } else if same_surface(topo.face(f1)?.surface(), topo.face(f2)?.surface()) {
            // Points of the edge on its curve: the middle of an arc's chord
            // can be on the axis of its surface, which has no normal. Three
            // points, since a corner along a knot can open along the edge.
            let edge = topo.edge(edge_id)?;
            let a = topo.vertex(edge.start())?.point();
            let b = topo.vertex(edge.end())?.point();
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            let surface = topo.face(f1)?.surface();
            [0.25, 0.5, 0.75].iter().all(|&s| {
                let at = edge
                    .curve()
                    .evaluate_with_endpoints(t0 + s * (t1 - t0), a, b);
                let smooth = match surface {
                    FaceSurface::Nurbs(surface) => smooth_across(surface, at),
                    _ => true,
                };
                smooth
                    && match (
                        outward_normal_near(topo, f1, at),
                        outward_normal_near(topo, f2, at),
                    ) {
                        (Some(n1), Some(n2)) => n1.dot(n2) > 0.9962,
                        _ => false,
                    }
            })
        } else {
            false
        };
        if one_surface {
            inside.insert(edge_id.index());
        }
    }
    Ok(inside)
}

/// Whether one edge lies inside one surface of the solid: see
/// [`edges_in_one_surface`], which reads the solid one time for many edges.
///
/// # Errors
///
/// Returns `OperationsError::Topology` if any entity ID is invalid.
pub fn edge_lies_in_one_surface(
    topo: &Topology,
    solid_id: SolidId,
    edge_id: EdgeId,
) -> Result<bool, OperationsError> {
    Ok(!edges_in_one_surface(topo, solid_id, &[edge_id])?.is_empty())
}

/// Whether two faces' surfaces are one surface: equal analytic surfaces
/// within the standard tolerances (an angle is read as an angle), or B-spline surfaces with the same
/// degrees, knots, control points and weights.
fn same_surface(a: &FaceSurface, b: &FaceSurface) -> bool {
    let tol = brepkit_math::tolerance::Tolerance::new();
    // The healer reads two planes as one within a wide tolerance, which a
    // shallow crease also passes.
    if let (FaceSurface::Plane { normal: na, d: da }, FaceSurface::Plane { normal: nb, d: db }) =
        (a, b)
    {
        // The cross product reads the angle itself: `1 - |dot|` reads half
        // its square, which a crease of 1e-6 rad passes.
        let dot = na.dot(*nb);
        return na.cross(*nb).length() <= tol.angular
            && (da - db * dot.signum()).abs() < tol.linear;
    }
    // The healer reads an angle between two axes from `1 - |dot|` too, so
    // each analytic pair has its compare here.
    let along =
        |p: brepkit_math::vec::Vec3, q: brepkit_math::vec::Vec3| p.cross(q).length() <= tol.angular;
    let (a, b) = match (a, b) {
        (FaceSurface::Nurbs(a), FaceSurface::Nurbs(b)) => (a, b),
        (FaceSurface::Cylinder(a), FaceSurface::Cylinder(b)) => {
            return (a.radius() - b.radius()).abs() < tol.linear
                && along(a.axis(), b.axis())
                && (b.origin() - a.origin()).cross(a.axis()).length() < tol.linear;
        }
        (FaceSurface::Cone(a), FaceSurface::Cone(b)) => {
            return (a.half_angle() - b.half_angle()).abs() <= tol.angular
                && along(a.axis(), b.axis())
                && a.axis().dot(b.axis()) > 0.0
                && (b.apex() - a.apex()).length() < tol.linear;
        }
        (FaceSurface::Sphere(a), FaceSurface::Sphere(b)) => {
            return (a.radius() - b.radius()).abs() < tol.linear
                && (b.center() - a.center()).length() < tol.linear;
        }
        (FaceSurface::Torus(a), FaceSurface::Torus(b)) => {
            return (a.major_radius() - b.major_radius()).abs() < tol.linear
                && (a.minor_radius() - b.minor_radius()).abs() < tol.linear
                && along(a.z_axis(), b.z_axis())
                && (b.center() - a.center()).length() < tol.linear;
        }
        (
            FaceSurface::Plane { .. }
            | FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_)
            | FaceSurface::Nurbs(_),
            _,
        ) => return false,
    };
    // Parts of one surface hold copies of it. The compare is relative, since
    // a weight has no length scale.
    let same_values = |x: &[f64], y: &[f64]| {
        x.len() == y.len()
            && x.iter()
                .zip(y)
                .all(|(&p, &q)| (p - q).abs() <= 1e-12 * p.abs().max(q.abs()))
    };
    let same_rows = |x: &[Vec<f64>], y: &[Vec<f64>]| {
        x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same_values(p, q))
    };
    let same_points = a.control_points().len() == b.control_points().len()
        && a.control_points()
            .iter()
            .zip(b.control_points())
            .all(|(p, q)| {
                p.len() == q.len()
                    && p.iter()
                        .zip(q)
                        .all(|(&s, &t)| (s - t).length() <= tol.linear)
            });
    // Parts of one surface hold copies of its knots, bit for bit. A knot
    // has no scale to compare against: a small move of one changes the
    // surface.
    let same_knots = |x: &[f64], y: &[f64]| {
        x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
    };
    a.degree_u() == b.degree_u()
        && a.degree_v() == b.degree_v()
        && same_knots(a.knots_u(), b.knots_u())
        && same_knots(a.knots_v(), b.knots_v())
        && same_points
        && same_rows(a.weights(), b.weights())
}

/// Whether a B-spline surface has one normal on each side of `point`.
///
/// A surface whose inner knot occurs as many times as its degree can have a
/// corner along that knot, and two faces on its two sides then meet at a
/// real angle on one surface. A rational circle has such knots and no
/// corner. So where `point` is on such a knot line, the test compares the
/// normals of the two spans that meet there, each at its end of the knot.
fn smooth_across(
    surface: &brepkit_math::nurbs::surface::NurbsSurface,
    point: brepkit_math::vec::Point3,
) -> bool {
    // On the knot line: within ten times the length tolerance of it.
    const ON_THE_LINE: f64 = 1e-6;
    // One normal: within the rounding of a normal's three coordinates.
    const ONE_NORMAL: f64 = 1e-9;

    let knots_u = crease_knots(surface.knots_u(), surface.degree_u());
    let knots_v = crease_knots(surface.knots_v(), surface.degree_v());
    if knots_u.is_empty() && knots_v.is_empty() {
        return true;
    }
    let Some((u, v)) = FaceSurface::Nurbs(surface.clone()).project_point(point) else {
        return false;
    };
    let along_u = knots_u.iter().map(|&k| ((k, v), (k.next_down(), v)));
    let along_v = knots_v.iter().map(|&k| ((u, k), (u, k.next_down())));
    for (after, before) in along_u.chain(along_v) {
        if (surface.evaluate(after.0, after.1) - point).length() > ON_THE_LINE {
            continue;
        }
        let (Ok(n_after), Ok(n_before)) = (
            surface.normal(after.0, after.1),
            surface.normal(before.0, before.1),
        ) else {
            return false;
        };
        if n_after.cross(n_before).length() > ONE_NORMAL || n_after.dot(n_before) < 0.0 {
            return false;
        }
    }
    true
}

/// The inner knots at which a B-spline of this degree can have a corner:
/// each one occurs as many times as the degree, or more.
fn crease_knots(knots: &[f64], degree: usize) -> Vec<f64> {
    let (Some(first), Some(last)) = (knots.first(), knots.last()) else {
        return Vec::new();
    };
    let mut found: Vec<f64> = Vec::new();
    let mut run = 0;
    let mut previous = f64::NAN;
    for knot in knots {
        if knot.to_bits() == previous.to_bits() {
            run += 1;
        } else {
            run = 1;
            previous = *knot;
        }
        let inner = knot.to_bits() != first.to_bits() && knot.to_bits() != last.to_bits();
        if inner && run == degree.max(1) {
            found.push(*knot);
        }
    }
    found
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, deprecated)]

    use brepkit_topology::explorer::solid_edges;

    use super::*;

    /// A stadium plate: two lines and two half circles in the plane z = 0,
    /// extruded to `height`.
    fn stadium(topo: &mut Topology, height: f64) -> SolidId {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::vec::{Point3, Vec3};
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let (length, radius) = (6.0, 2.0);
        let z = Vec3::new(0.0, 0.0, 1.0);
        let corners = [
            (0.0, -radius),
            (length, -radius),
            (length, radius),
            (0.0, radius),
        ]
        .map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)));
        let arc =
            |x: f64| EdgeCurve::Circle(Circle3D::new(Point3::new(x, 0.0, 0.0), z, radius).unwrap());
        let edges = [
            Edge::new(corners[0], corners[1], EdgeCurve::Line),
            Edge::new(corners[1], corners[2], arc(length)),
            Edge::new(corners[2], corners[3], EdgeCurve::Line),
            Edge::new(corners[3], corners[0], arc(0.0)),
        ]
        .map(|edge| OrientedEdge::new(topo.add_edge(edge), true));
        let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
        let face = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane { normal: z, d: 0.0 },
        ));
        crate::extrude::extrude(topo, face, z, height).unwrap()
    }

    /// A picked top line of a stadium plate runs on round the whole top
    /// outline, tangent at each join; the vertical edges, where a flat side
    /// meets a round end smoothly, are left out, and so is the bottom.
    #[test]
    fn tangent_chain_runs_round_a_stadium_outline() {
        let height = 1.0;
        let mut topo = Topology::new();
        let solid = stadium(&mut topo, height);

        let at_height = |edge: EdgeId, h: f64| {
            let edge = topo.edge(edge).unwrap();
            [edge.start(), edge.end()]
                .iter()
                .all(|&v| (topo.vertex(v).unwrap().point().z() - h).abs() < 1e-9)
        };
        let all = solid_edges(&topo, solid).unwrap();
        let top_line = all
            .iter()
            .copied()
            .find(|&e| {
                at_height(e, height) && matches!(topo.edge(e).unwrap().curve(), EdgeCurve::Line)
            })
            .unwrap();
        let chain = tangent_chain(&topo, solid, &[top_line], 1e-3).unwrap();
        assert_eq!(chain[0], top_line, "the pick comes first");
        let mut top: Vec<EdgeId> = all
            .iter()
            .copied()
            .filter(|&e| at_height(e, height))
            .collect();
        let mut got = chain;
        top.sort_unstable_by_key(|e| e.index());
        got.sort_unstable_by_key(|e| e.index());
        assert_eq!(got, top, "the whole top outline, and nothing else");

        // A box's edge meets its neighbours square: it stays alone.
        let boxed = crate::primitives::make_box(&mut topo, 1.0, 2.0, 3.0).unwrap();
        let edge = solid_edges(&topo, boxed).unwrap()[0];
        assert_eq!(
            tangent_chain(&topo, boxed, &[edge], 1e-3).unwrap(),
            vec![edge]
        );
    }

    /// A box imprinted across its length: the top front edge is in two
    /// pieces, and both its faces are split where they meet, so the pieces
    /// share no face. A picked piece still runs on to the other (its faces
    /// carry on smoothly from the pick's), and to nothing else.
    #[test]
    fn tangent_chain_runs_on_over_split_faces() {
        use brepkit_math::vec::Point3;

        let mut topo = Topology::new();
        let boxed = crate::primitives::make_box(&mut topo, 4.0, 1.0, 1.0).unwrap();
        let wall = brepkit_topology::builder::make_planar_face(
            &mut topo,
            &[
                Point3::new(2.0, -1.0, -1.0),
                Point3::new(2.0, 2.0, -1.0),
                Point3::new(2.0, 2.0, 2.0),
                Point3::new(2.0, -1.0, 2.0),
            ],
            1e-7,
        )
        .unwrap();
        let solid = crate::imprint::imprint_faces(
            &mut topo,
            boxed,
            &[crate::imprint::ImprintTool::Face(wall)],
        )
        .unwrap();
        // The top front edge's pieces: y = 0 and z = 1 at both ends.
        let along = |e: EdgeId| {
            let edge = topo.edge(e).unwrap();
            [edge.start(), edge.end()].iter().all(|&v| {
                let p = topo.vertex(v).unwrap().point();
                p.y().abs() < 1e-9 && (p.z() - 1.0).abs() < 1e-9
            })
        };
        let mut pieces: Vec<EdgeId> = solid_edges(&topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&e| along(e))
            .collect();
        assert_eq!(pieces.len(), 2, "the imprint cuts the edge in two");
        let chain = tangent_chain(&topo, solid, &pieces[..1], 1e-3).unwrap();
        let mut got = chain;
        got.sort_unstable_by_key(|e| e.index());
        pieces.sort_unstable_by_key(|e| e.index());
        assert_eq!(got, pieces, "both pieces, and nothing else");
    }

    /// The plate's round walls flagged the wrong way round, as an old file's
    /// are read: a rim edge there has no bend that both of its faces agree
    /// on, and the chain runs on round the outline from each of its edges.
    #[test]
    fn tangent_chain_runs_on_past_faces_wound_against_each_other() {
        let height = 1.0;
        let mut topo = Topology::new();
        let solid = stadium(&mut topo, height);
        for face in brepkit_topology::explorer::solid_faces(&topo, solid).unwrap() {
            let face = topo.face_mut(face).unwrap();
            if matches!(face.surface(), FaceSurface::Cylinder(_)) {
                face.set_reversed(!face.is_reversed());
            }
        }
        assert_chain_runs_round_the_top(&topo, solid, height);
    }

    /// The chain from each edge of a plate's top outline is that outline.
    fn assert_chain_runs_round_the_top(topo: &Topology, solid: SolidId, height: f64) {
        let mut top: Vec<EdgeId> = solid_edges(topo, solid)
            .unwrap()
            .into_iter()
            .filter(|&e| {
                let edge = topo.edge(e).unwrap();
                [edge.start(), edge.end()]
                    .iter()
                    .all(|&v| (topo.vertex(v).unwrap().point().z() - height).abs() < 1e-9)
            })
            .collect();
        top.sort_unstable_by_key(|e| e.index());
        assert_eq!(top.len(), 4);
        for &pick in &top {
            let mut chain = tangent_chain(topo, solid, &[pick], 1e-3).unwrap();
            chain.sort_unstable_by_key(|e| e.index());
            assert_eq!(chain, top, "from {pick:?}");
        }
    }

    /// The plate's rounds on B-spline curves that run from their edges' ends
    /// to their starts, as a boolean stores a section that it uses backward:
    /// their edges are as convex as the lines, and the chain runs on.
    #[test]
    fn tangent_chain_runs_on_along_edges_stored_against_their_curves() {
        use brepkit_topology::edge::EdgeCurve;

        let height = 1.0;
        let mut topo = Topology::new();
        let solid = stadium(&mut topo, height);
        for id in solid_edges(&topo, solid).unwrap() {
            let edge = topo.edge(id).unwrap();
            let EdgeCurve::Circle(circle) = edge.curve() else {
                continue;
            };
            let (start, end) = (
                topo.vertex(edge.start()).unwrap().point(),
                topo.vertex(edge.end()).unwrap().point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
            let spline =
                brepkit_geometry::convert::curve_to_nurbs::circle_to_nurbs(circle, t0, t1).unwrap();
            let against = EdgeCurve::NurbsCurve(spline).reversed().unwrap();
            let (from, to) = against.domain_with_endpoints(start, end);
            assert!(to < from, "the edge runs down its curve's domain");
            topo.edge_mut(id).unwrap().set_curve(against);
        }
        assert_chain_runs_round_the_top(&topo, solid, height);
    }

    /// A straight line that is a convex edge along half of a part and a
    /// concave one along the other half, its faces on the same two planes
    /// facing the same ways: a round of either half stays on it. Read in the
    /// part's place, turned and mirrored.
    #[test]
    fn tangent_chain_stops_where_a_convex_edge_turns_concave() {
        use crate::boolean::{BooleanOp, boolean};
        use brepkit_math::mat::Mat4;
        use brepkit_math::vec::{Point3, Vec3};

        let block = |topo: &mut Topology, lo: [f64; 3], hi: [f64; 3]| {
            let solid =
                crate::primitives::make_box(topo, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
                    .unwrap();
            let to = Mat4::translation(lo[0], lo[1], lo[2]);
            crate::transform::transform_solid(topo, solid, &to).unwrap();
            solid
        };
        for (turn, mirrored) in [(0.0, false), (0.7, false), (0.0, true), (0.7, true)] {
            let mut topo = Topology::new();
            let mut part = block(&mut topo, [0.0, -2.0, -2.0], [4.0, 2.0, 2.0]);
            for (lo, hi) in [
                ([-1.0, -3.0, -3.0], [2.0, 0.0, 3.0]),
                ([-1.0, -3.0, 0.0], [2.0, 3.0, 3.0]),
                ([2.0, -3.0, 0.0], [5.0, 0.0, 3.0]),
            ] {
                let tool = block(&mut topo, lo, hi);
                part = boolean(&mut topo, BooleanOp::Cut, part, tool).unwrap();
            }
            let volume = crate::measure::solid_volume(&topo, part, 1e-3).unwrap();
            assert!((volume - 32.0).abs() < 1e-9, "{volume}");
            if mirrored {
                let across = Vec3::new(1.0, 0.0, 0.0);
                part = crate::mirror::mirror(&mut topo, part, Point3::new(0.0, 0.0, 0.0), across)
                    .unwrap();
            }
            crate::transform::transform_solid(&mut topo, part, &Mat4::rotation_x(turn)).unwrap();
            // The line is the x axis, which the turn leaves where it is.
            let halves: Vec<EdgeId> = solid_edges(&topo, part)
                .unwrap()
                .into_iter()
                .filter(|&e| {
                    let edge = topo.edge(e).unwrap();
                    [edge.start(), edge.end()].iter().all(|&v| {
                        let p = topo.vertex(v).unwrap().point();
                        p.y().hypot(p.z()) < 1e-9
                    })
                })
                .collect();
            assert_eq!(halves.len(), 2, "turned {turn}, mirrored {mirrored}");
            for half in halves {
                assert_eq!(
                    tangent_chain(&topo, part, &[half], 1e-3).unwrap(),
                    vec![half],
                    "turned {turn}, mirrored {mirrored}"
                );
            }
        }
    }

    #[test]
    fn a_box_edge_and_a_cylinders_rim_lie_in_two_surfaces() {
        let mut topo = Topology::new();
        let cube = crate::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        for edge in solid_edges(&topo, cube).unwrap() {
            assert!(!edge_lies_in_one_surface(&topo, cube, edge).unwrap());
        }
        let rod = crate::primitives::make_cylinder(&mut topo, 3.0, 10.0).unwrap();
        let inside: Vec<bool> = solid_edges(&topo, rod)
            .unwrap()
            .into_iter()
            .map(|edge| edge_lies_in_one_surface(&topo, rod, edge).unwrap())
            .collect();
        assert_eq!(
            inside.iter().filter(|&&seam| seam).count(),
            1,
            "the wall's seam is the one edge inside a surface: {inside:?}"
        );
        assert_eq!(inside.len(), 3);
    }

    #[test]
    fn the_line_between_two_halves_of_a_wall_lies_in_one_surface() {
        use crate::boolean::{BooleanOp, BooleanOptions, boolean_with_options};
        use brepkit_math::mat::Mat4;

        // A rod cut by a box that takes the side of the wall away from the
        // seam: without a merge of faces, the wall stays in two faces.
        let mut topo = Topology::new();
        let rod = crate::primitives::make_cylinder(&mut topo, 3.0, 10.0).unwrap();
        let tool = crate::primitives::make_box(&mut topo, 4.0, 2.0, 12.0).unwrap();
        crate::transform::transform_solid(&mut topo, tool, &Mat4::translation(-5.0, -1.0, -1.0))
            .unwrap();
        let opts = BooleanOptions {
            mesh_fallback: false,
            unify_faces: false,
            ..BooleanOptions::default()
        };
        let cut = boolean_with_options(&mut topo, BooleanOp::Cut, rod, tool, opts).unwrap();

        let walls = brepkit_topology::explorer::solid_faces(&topo, cut)
            .unwrap()
            .into_iter()
            .filter(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Cylinder(_)))
            .count();
        assert_eq!(walls, 2, "the wall is in two faces");
        let inside: Vec<EdgeId> = solid_edges(&topo, cut)
            .unwrap()
            .into_iter()
            .filter(|&edge| edge_lies_in_one_surface(&topo, cut, edge).unwrap())
            .collect();
        assert_eq!(inside.len(), 1, "one line between the two halves");
        let line = topo.edge(inside[0]).unwrap();
        for end in [line.start(), line.end()] {
            let p = topo.vertex(end).unwrap().point();
            assert!((p.x() - 3.0).abs() < 1e-9 && p.y().abs() < 1e-9, "{p:?}");
        }
        assert!(
            filter_filletable_edges(&topo, cut, &inside)
                .unwrap()
                .is_empty(),
            "the line has no angle to round"
        );
    }

    #[test]
    fn a_rounds_contact_line_lies_in_two_surfaces() {
        let mut topo = Topology::new();
        let cube = crate::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        let edges = solid_edges(&topo, cube).unwrap();
        let rounded = crate::blend_ops::fillet_v2(&mut topo, cube, &[edges[0]], 1.0)
            .unwrap()
            .solid;
        let all = solid_edges(&topo, rounded).unwrap();
        let sharp: HashSet<usize> = filter_filletable_edges(&topo, rounded, &all)
            .unwrap()
            .iter()
            .map(|e| e.index())
            .collect();
        let tangent: Vec<EdgeId> = all
            .iter()
            .copied()
            .filter(|e| !sharp.contains(&e.index()))
            .collect();
        assert_eq!(tangent.len(), 2, "the round's two contact lines");
        for edge in tangent {
            assert!(!edge_lies_in_one_surface(&topo, rounded, edge).unwrap());
        }
    }

    #[test]
    fn two_planes_at_a_shallow_crease_are_two_surfaces() {
        use brepkit_math::vec::Vec3;

        let flat = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 2.0,
        };
        let tilted = FaceSurface::Plane {
            normal: Vec3::new(0.01_f64.sin(), 0.0, 0.01_f64.cos()),
            d: 2.0,
        };
        let turned_over = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, -1.0),
            d: -2.0,
        };
        let shifted = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 2.0 + 1e-4,
        };
        assert!(same_surface(&flat, &flat));
        assert!(same_surface(&flat, &turned_over));
        assert!(!same_surface(&flat, &tilted));
        let barely_tilted = FaceSurface::Plane {
            normal: Vec3::new(1e-6_f64.sin(), 0.0, 1e-6_f64.cos()),
            d: 2.0,
        };
        assert!(!same_surface(&flat, &barely_tilted));
        assert!(!same_surface(&flat, &shifted));
    }

    #[test]
    fn an_edge_that_one_face_uses_one_time_is_no_seam() {
        // A cylinder's wall alone: each rim is used one time, by one face.
        let mut topo = Topology::new();
        let rod = crate::primitives::make_cylinder(&mut topo, 3.0, 10.0).unwrap();
        let wall = brepkit_topology::explorer::solid_faces(&topo, rod)
            .unwrap()
            .into_iter()
            .find(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Cylinder(_)))
            .unwrap();
        let shell = topo.add_shell(brepkit_topology::shell::Shell::new(vec![wall]).unwrap());
        let open = topo.add_solid(brepkit_topology::solid::Solid::new(shell, vec![]));
        let edges = brepkit_topology::explorer::face_edges(&topo, wall).unwrap();
        let inside = edges_in_one_surface(&topo, open, &edges).unwrap();
        assert_eq!(inside.len(), 1, "the seam only, and no rim: {inside:?}");
    }

    #[test]
    fn a_balls_equator_lies_in_one_surface() {
        let mut topo = Topology::new();
        let ball = crate::primitives::make_sphere(&mut topo, 3.0, 16).unwrap();
        let all = solid_edges(&topo, ball).unwrap();
        let inside = edges_in_one_surface(&topo, ball, &all).unwrap();
        assert_eq!(all.len(), 1, "the equator is one circle");
        assert_eq!(inside.len(), 1, "the equator is between the two halves");
    }

    #[test]
    fn two_cylinders_at_a_shallow_tilt_are_two_surfaces() {
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::{Point3, Vec3};

        let wall = |axis: Vec3, radius: f64| {
            FaceSurface::Cylinder(
                CylindricalSurface::new(Point3::new(1.0, 2.0, 3.0), axis, radius).unwrap(),
            )
        };
        let upright = wall(Vec3::new(0.0, 0.0, 1.0), 3.0);
        assert!(same_surface(&upright, &wall(Vec3::new(0.0, 0.0, 1.0), 3.0)));
        assert!(same_surface(
            &upright,
            &wall(Vec3::new(0.0, 0.0, -1.0), 3.0)
        ));
        assert!(!same_surface(
            &upright,
            &wall(Vec3::new(1e-6_f64.sin(), 0.0, 1e-6_f64.cos()), 3.0)
        ));
        assert!(!same_surface(
            &upright,
            &wall(Vec3::new(0.0, 0.0, 1.0), 3.0 + 1e-4)
        ));
    }

    #[test]
    fn two_spline_surfaces_with_other_weights_are_two_surfaces() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Point3;

        let patch = |w: f64| {
            let points = vec![
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 1.0, 0.0)],
                vec![Point3::new(1.0, 0.0, 0.0), Point3::new(1.0, 1.0, 1.0)],
            ];
            let weights = vec![vec![1e-8, 1e-8], vec![1e-8, w]];
            let knots = vec![0.0, 0.0, 1.0, 1.0];
            FaceSurface::Nurbs(
                NurbsSurface::new(1, 1, knots.clone(), knots, points, weights).unwrap(),
            )
        };
        assert!(same_surface(&patch(1e-8), &patch(1e-8)));
        assert!(!same_surface(&patch(1e-8), &patch(3e-8)));
    }

    #[test]
    fn two_spline_surfaces_with_other_knots_or_a_corner_knot_are_two_surfaces() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Point3;

        // Degree 2 by 1, four rows of control points, one inner knot in u.
        let strip = |inner: f64, offset: f64| {
            let points = (0..4)
                .map(|i| {
                    let x = f64::from(i);
                    vec![Point3::new(x, 0.0, x * x), Point3::new(x, 1.0, x * x)]
                })
                .collect();
            let knots_u: Vec<f64> = [0.0, 0.0, 0.0, inner, 2.0, 2.0, 2.0]
                .iter()
                .map(|k| k + offset)
                .collect();
            FaceSurface::Nurbs(
                NurbsSurface::new(
                    2,
                    1,
                    knots_u,
                    vec![0.0, 0.0, 1.0, 1.0],
                    points,
                    vec![vec![1.0; 2]; 4],
                )
                .unwrap(),
            )
        };
        assert!(same_surface(&strip(1.0, 0.0), &strip(1.0, 0.0)));
        assert!(!same_surface(&strip(1.0, 1e12), &strip(0.5, 1e12)));

        // A rational cylinder has doubled inner knots and no corner.
        let wall = brepkit_math::surfaces::CylindricalSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            brepkit_math::vec::Vec3::new(0.0, 0.0, 1.0),
            3.0,
        )
        .unwrap();
        let rational = wall.to_nurbs(0.0, 10.0).unwrap();
        assert_eq!(
            crease_knots(rational.knots_u(), rational.degree_u()),
            vec![0.25, 0.5, 0.75]
        );
        let on_a_knot = rational.evaluate(0.25, 0.5);
        assert!(smooth_across(&rational, on_a_knot));

        // A sheet of degree 1 in three panels: flat, then up at `angle`,
        // then flat. Its middle panel has the width `narrow` in u.
        let fold = |angle: f64, narrow: f64, offset: f64| {
            let (rise, run) = angle.sin_cos();
            let xz = [(0.0, 0.0), (1.0, 0.0), (1.0 + run, rise), (2.0 + run, rise)];
            let knots_u: Vec<f64> = [0.0, 0.0, 1.0, 1.0 + narrow, 2.0, 2.0]
                .iter()
                .map(|k| k + offset)
                .collect();
            NurbsSurface::new(
                1,
                1,
                knots_u,
                vec![0.0, 0.0, 1.0, 1.0],
                xz.iter()
                    .map(|&(x, z)| vec![Point3::new(x, 0.0, z), Point3::new(x, 1.0, z)])
                    .collect(),
                vec![vec![1.0; 2]; 4],
            )
            .unwrap()
        };
        let quarter = std::f64::consts::FRAC_PI_2;
        let first_fold = Point3::new(1.0, 0.5, 0.0);
        let second_fold = Point3::new(1.0, 0.5, 1.0);
        let in_a_panel = Point3::new(0.5, 0.5, 0.0);
        for (angle, narrow, offset) in [
            (quarter, 0.5, 0.0),
            (quarter, 1e-7, 0.0),
            (quarter, 0.5, 1e12),
            (1e-4, 0.5, 0.0),
        ] {
            let sheet = fold(angle, narrow, offset);
            assert!(
                !smooth_across(&sheet, first_fold),
                "{angle} {narrow} {offset}"
            );
            assert!(
                smooth_across(&sheet, in_a_panel),
                "{angle} {narrow} {offset}"
            );
            if (angle - quarter).abs() < 1e-12 {
                assert!(
                    !smooth_across(&sheet, second_fold),
                    "{angle} {narrow} {offset}"
                );
            }
        }

        assert!(crease_knots(&[0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0], 2).is_empty());
        assert_eq!(
            crease_knots(&[0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0], 2),
            vec![1.0]
        );
        assert_eq!(crease_knots(&[0.0, 0.0, 1.0, 2.0, 2.0], 1), vec![1.0]);
    }

    /// A ball of radius 5 cut flat at z = 3, its rim in two half circles as
    /// files write it. Each half has its ends across the ball's axis from
    /// each other, and the two faces meet along it at 53 degrees.
    #[test]
    fn the_half_circles_round_a_cut_ball_are_filletable() {
        use crate::boolean::{BooleanOp, boolean};
        use brepkit_math::mat::Mat4;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let mut topo = Topology::new();
        let ball = crate::primitives::make_sphere(&mut topo, 5.0, 32).unwrap();
        let block = crate::primitives::make_box(&mut topo, 12.0, 12.0, 12.0).unwrap();
        crate::transform::transform_solid(&mut topo, block, &Mat4::translation(-6.0, -6.0, 3.0))
            .unwrap();
        let cut = boolean(&mut topo, BooleanOp::Cut, ball, block).unwrap();
        let rim = solid_edges(&topo, cut)
            .unwrap()
            .into_iter()
            .find(|&e| topo.edge(e).unwrap().is_closed())
            .unwrap();
        let edge = topo.edge(rim).unwrap().clone();
        let EdgeCurve::Circle(circle) = edge.curve() else {
            unreachable!("a flat cuts a ball in a circle")
        };
        let from = topo.vertex(edge.start()).unwrap().point();
        let across = circle.evaluate(circle.project(from) + std::f64::consts::PI);
        let far = topo.add_vertex(Vertex::new(across, 1e-7));
        let halves = [(edge.start(), far), (far, edge.start())]
            .map(|(a, b)| topo.add_edge(Edge::new(a, b, edge.curve().clone())));
        for f in brepkit_topology::explorer::solid_faces(&topo, cut).unwrap() {
            let face = topo.face(f).unwrap();
            let (outer, holes) = (face.outer_wire(), face.inner_wires().to_vec());
            let mut in_halves = |wire| {
                let mut run = Vec::new();
                for oe in topo.wire(wire).unwrap().edges() {
                    let forward = oe.is_forward();
                    if oe.edge() != rim {
                        run.push(*oe);
                    } else if forward {
                        run.extend(halves.map(|half| OrientedEdge::new(half, forward)));
                    } else {
                        run.extend([halves[1], halves[0]].map(|h| OrientedEdge::new(h, forward)));
                    }
                }
                topo.add_wire(Wire::new(run, true).unwrap())
            };
            let outer = in_halves(outer);
            let holes = holes.into_iter().map(in_halves).collect();
            let face = topo.face_mut(f).unwrap();
            face.set_outer_wire(outer);
            *face.inner_wires_mut() = holes;
        }
        let report = crate::validate::validate_solid(&topo, cut).unwrap();
        assert!(report.is_valid(), "{:?}", report.issues);
        assert_eq!(
            filter_filletable_edges(&topo, cut, &halves).unwrap(),
            halves
        );
    }

    /// A flat disc in a wall that leans over from upright to flat round the
    /// disc's rim, which is one closed spline in two edges: the one over the
    /// spline's start, and the one over its middle. Only the edge whose own
    /// middle lies where the wall is upright has an angle to round.
    #[test]
    fn an_edge_over_the_start_of_its_closed_spline_is_read_on_itself() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::shell::Shell;
        use brepkit_topology::solid::Solid;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

        for upright_at_the_start in [true, false] {
            let up = Vec3::new(0.0, 0.0, 1.0);
            let quarters = [
                0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
            ];
            let (mut rim, mut weights, mut wall) = (Vec::new(), Vec::new(), Vec::new());
            for k in 0..9_u32 {
                let (sin, cos) = (f64::from(k) * FRAC_PI_4).sin_cos();
                let out = Vec3::new(cos, sin, 0.0);
                let corner = k % 2 == 1;
                let far = if corner { 5.0 / FRAC_1_SQRT_2 } else { 5.0 };
                let p = Point3::new(0.0, 0.0, 0.0) + out * far;
                let flat = 0.5
                    * if upright_at_the_start {
                        1.0 - cos
                    } else {
                        1.0 + cos
                    };
                rim.push(p);
                weights.push(if corner { FRAC_1_SQRT_2 } else { 1.0 });
                wall.push(vec![p, p + out * flat + up * (1.0 - flat)]);
            }
            let spline = NurbsCurve::new(2, quarters.to_vec(), rim, weights.clone()).unwrap();
            let rows = weights.iter().map(|&w| vec![w; 2]).collect();
            let across = vec![0.0, 0.0, 1.0, 1.0];
            let leaning = NurbsSurface::new(2, 1, quarters.to_vec(), across, wall, rows).unwrap();

            let mut topo = Topology::new();
            let ends = [0.9, 0.1].map(|t| topo.add_vertex(Vertex::new(spline.evaluate(t), 1e-7)));
            let edges = [(ends[0], ends[1]), (ends[1], ends[0])].map(|(from, to)| {
                topo.add_edge(Edge::new(from, to, EdgeCurve::NurbsCurve(spline.clone())))
            });
            let disc = FaceSurface::Plane { normal: up, d: 0.0 };
            let runs = [
                (disc, edges.map(|e| OrientedEdge::new(e, true))),
                (
                    FaceSurface::Nurbs(leaning),
                    [edges[1], edges[0]].map(|e| OrientedEdge::new(e, false)),
                ),
            ];
            let faces = runs.map(|(surface, run)| {
                let wire = topo.add_wire(Wire::new(run.to_vec(), true).unwrap());
                topo.add_face(Face::new(wire, vec![], surface))
            });
            let shell = topo.add_shell(Shell::new(faces.to_vec()).unwrap());
            let solid = topo.add_solid(Solid::new(shell, vec![]));
            let sharp = if upright_at_the_start {
                edges[0]
            } else {
                edges[1]
            };
            assert_eq!(
                filter_filletable_edges(&topo, solid, &edges).unwrap(),
                vec![sharp],
                "upright at the spline's start: {upright_at_the_start}"
            );
        }
    }

    /// A box with one upright edge and the rim over it rounded: the ball
    /// rolls round the corner on a torus, and none of the arcs the torus
    /// touches its neighbours along has an angle to round.
    #[test]
    fn the_arcs_round_a_rounded_corner_are_tangent() {
        let mut topo = Topology::new();
        let cube = crate::primitives::make_box(&mut topo, 20.0, 20.0, 10.0).unwrap();
        let corner = |topo: &Topology, solid: SolidId, lie: fn(f64, f64, f64) -> bool| {
            solid_edges(topo, solid)
                .unwrap()
                .into_iter()
                .filter(|&e| {
                    let edge = topo.edge(e).unwrap();
                    [edge.start(), edge.end()].iter().all(|&v| {
                        let p = topo.vertex(v).unwrap().point();
                        lie(p.x(), p.y(), p.z())
                    })
                })
                .collect::<Vec<EdgeId>>()
        };
        let upright = corner(&topo, cube, |x, y, _| x.abs() < 1e-9 && y.abs() < 1e-9);
        let post = crate::blend_ops::fillet_v2(&mut topo, cube, &upright, 5.0)
            .unwrap()
            .solid;
        let rim = corner(&topo, post, |x, y, z| {
            z > 10.0 - 1e-9 && x < 5.0 + 1e-9 && y < 5.0 + 1e-9
        });
        assert_eq!(rim.len(), 1, "the arc over the round");
        let chain = tangent_chain(&topo, post, &rim, 1e-3).unwrap();
        let rounded = crate::blend_ops::fillet_v2(&mut topo, post, &chain, 1.0)
            .unwrap()
            .solid;

        let mut arcs: Vec<EdgeId> = Vec::new();
        for f in brepkit_topology::explorer::solid_faces(&topo, rounded).unwrap() {
            let face = topo.face(f).unwrap();
            if matches!(face.surface(), FaceSurface::Torus(_)) {
                let wire = topo.wire(face.outer_wire()).unwrap();
                arcs.extend(
                    wire.edges()
                        .iter()
                        .map(brepkit_topology::OrientedEdge::edge),
                );
            }
        }
        assert_eq!(arcs.len(), 4, "one torus corner");
        let sharp = filter_filletable_edges(&topo, rounded, &arcs).unwrap();
        assert!(sharp.is_empty(), "read as sharp: {sharp:?}");
    }

    #[test]
    fn filletable_edges_all_planar_box() {
        let mut topo = Topology::new();
        let cube = crate::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        let edges = solid_edges(&topo, cube).unwrap();
        let filletable = filter_filletable_edges(&topo, cube, &edges).unwrap();
        assert_eq!(
            filletable.len(),
            edges.len(),
            "every box edge is plane↔plane and filletable"
        );
        assert_eq!(edges.len(), 12);
    }

    #[test]
    fn filletable_edges_keep_nontangent_blend_edges_drop_tangent() {
        // A single rolling-ball fillet makes a watertight solid with a NURBS
        // blend face. Its NURBS-blend-border edges split into tangent/G1 contact
        // lines (degenerate → excluded) and real-angle end-caps (→ kept).
        let mut topo = Topology::new();
        let cube = crate::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
        let edges = solid_edges(&topo, cube).unwrap();
        let filleted =
            crate::fillet::fillet_rolling_ball(&mut topo, cube, &[edges[0]], 1.0).unwrap();
        let r_edges = solid_edges(&topo, filleted).unwrap();
        let filletable: HashSet<usize> = filter_filletable_edges(&topo, filleted, &r_edges)
            .unwrap()
            .iter()
            .map(|e| e.index())
            .collect();

        let sh = topo
            .shell(topo.solid(filleted).unwrap().outer_shell())
            .unwrap();
        // The blend face, whatever surface type it carries. A straight box
        // edge blends to an exact cylinder; only curved neighbours give NURBS.
        let blend_faces: HashSet<usize> = sh
            .faces()
            .iter()
            .filter(|&&f| !topo.face(f).unwrap().surface().is_planar())
            .map(|f| f.index())
            .collect();
        assert!(
            !blend_faces.is_empty(),
            "first fillet must create a blend face"
        );

        let mut ef: HashMap<usize, HashSet<FaceId>> = HashMap::new();
        for &fid in sh.faces() {
            for oe in topo
                .wire(topo.face(fid).unwrap().outer_wire())
                .unwrap()
                .edges()
            {
                ef.entry(oe.edge().index()).or_default().insert(fid);
            }
        }

        let (mut saw_kept, mut saw_dropped_tangent) = (false, false);
        for &e in &r_edges {
            let Some(fs) = ef.get(&e.index()) else {
                continue;
            };
            if fs.len() != 2 || !fs.iter().any(|f| blend_faces.contains(&f.index())) {
                continue;
            }
            if edge_is_tangent(&topo, e, fs).unwrap() {
                assert!(
                    !filletable.contains(&e.index()),
                    "tangent blend-contact edge {} must be excluded",
                    e.index()
                );
                saw_dropped_tangent = true;
            } else {
                assert!(
                    filletable.contains(&e.index()),
                    "non-tangent blend-adjacent edge {} must stay filletable",
                    e.index()
                );
                saw_kept = true;
            }
        }
        assert!(saw_kept, "expected a kept non-tangent NURBS-blend edge");
        assert!(
            saw_dropped_tangent,
            "expected an excluded tangent contact edge"
        );
    }
}
