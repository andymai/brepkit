//! 3D intersection of adjacent offset faces.

use brepkit_math::analytic_intersection::{
    AnalyticSurface, intersect_analytic_analytic, intersect_plane_analytic,
};
use brepkit_math::madd::Madd;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;

use crate::data::{FaceIntersection, OffsetData};
use crate::error::OffsetError;

/// Intersect pairs of adjacent offset faces in 3D to find new edge curves.
///
/// For each manifold edge shared by two offset faces, compute the 3D
/// intersection curve of their offset surfaces and store sampled points
/// in [`OffsetData::intersections`].
///
/// # Errors
///
/// Returns [`OffsetError::IntersectionFailed`] if a face pair cannot be intersected.
#[allow(clippy::too_many_lines)]
pub fn intersect_faces_3d(
    topo: &Topology,
    solid: SolidId,
    data: &mut OffsetData,
) -> Result<(), OffsetError> {
    let edge_face_map = brepkit_topology::explorer::edge_to_face_map(topo, solid)?;

    for (&edge_idx, face_ids) in &edge_face_map {
        // Only process manifold edges (shared by exactly 2 faces).
        if face_ids.len() != 2 {
            continue;
        }

        let face_a = face_ids[0];
        let face_b = face_ids[1];

        // Skip seam edges (same face on both sides). These are
        // reconstructed by the loops phase from circle edge vertices.
        if face_a == face_b {
            continue;
        }

        let (Some(off_a), Some(off_b)) = (
            data.offset_faces.get(&face_a),
            data.offset_faces.get(&face_b),
        ) else {
            continue;
        };

        // For edges between excluded and non-excluded faces, record the
        // boundary edge for the non-excluded face's wire builder.
        let a_excluded = data.excluded_faces.contains(&face_a);
        let b_excluded = data.excluded_faces.contains(&face_b);
        if a_excluded || b_excluded {
            if a_excluded && !b_excluded {
                let edge_id =
                    topo.edge_id_from_index(edge_idx)
                        .ok_or_else(|| OffsetError::InvalidInput {
                            reason: format!("edge index {edge_idx} not found"),
                        })?;
                data.boundary_edges.entry(face_b).or_default().push(edge_id);
            } else if b_excluded && !a_excluded {
                let edge_id =
                    topo.edge_id_from_index(edge_idx)
                        .ok_or_else(|| OffsetError::InvalidInput {
                            reason: format!("edge index {edge_idx} not found"),
                        })?;
                data.boundary_edges.entry(face_a).or_default().push(edge_id);
            }
            continue;
        }

        let edge_id =
            topo.edge_id_from_index(edge_idx)
                .ok_or_else(|| OffsetError::InvalidInput {
                    reason: format!("edge index {edge_idx} not found in arena"),
                })?;

        let surf_a = &off_a.surface;
        let surf_b = &off_b.surface;

        let curve_points = intersect_surface_pair(
            topo,
            edge_id,
            face_a,
            face_b,
            surf_a,
            surf_b,
            data.options.tolerance,
            data.distance,
        )?;

        data.intersections.push(FaceIntersection {
            original_edge: edge_id,
            face_a,
            face_b,
            curve_points,
            new_edges: Vec::new(),
        });
    }

    Ok(())
}

/// Grid resolution for analytic-analytic intersection marching.
const ANALYTIC_GRID_RES: usize = 32;

/// Dispatch intersection based on surface types.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn intersect_surface_pair(
    topo: &Topology,
    edge_id: brepkit_topology::edge::EdgeId,
    face_a: FaceId,
    face_b: FaceId,
    surf_a: &FaceSurface,
    surf_b: &FaceSurface,
    tol: brepkit_math::tolerance::Tolerance,
    offset_distance: f64,
) -> Result<Vec<Point3>, OffsetError> {
    // Same-domain surfaces (e.g., sphere hemispheres with same center/radius):
    // project the specific edge's endpoints onto the offset surface.
    if surfaces_same_domain(surf_a, surf_b, tol) {
        return project_edge_onto_surface(topo, edge_id, surf_a);
    }

    // Plane-Plane: exact line intersection.
    if let (FaceSurface::Plane { normal: n1, d: d1 }, FaceSurface::Plane { normal: n2, d: d2 }) =
        (surf_a, surf_b)
    {
        return intersect_plane_plane(topo, face_a, face_b, *n1, *d1, *n2, *d2, offset_distance);
    }

    // Plane-Analytic or Analytic-Plane.
    if let Some(pts) = try_plane_analytic(face_a, face_b, surf_a, surf_b)? {
        return Ok(pts);
    }
    if let Some(pts) = try_plane_analytic(face_b, face_a, surf_b, surf_a)? {
        return Ok(pts);
    }

    // Analytic-Analytic.
    if let (Some(a), Some(b)) = (to_analytic(surf_a), to_analytic(surf_b)) {
        let curves = intersect_analytic_analytic(a, b, ANALYTIC_GRID_RES).map_err(|e| {
            OffsetError::IntersectionFailed {
                face_a,
                face_b,
                reason: format!("analytic-analytic intersection: {e}"),
            }
        })?;
        return Ok(extract_points(&curves));
    }

    // NURBS fallback not yet implemented.
    Err(OffsetError::IntersectionFailed {
        face_a,
        face_b,
        reason: "NURBS surface intersection not yet implemented".to_string(),
    })
}

/// Try Plane-Analytic intersection. Returns Some if surf_a is a Plane
/// and surf_b is an analytic (non-plane, non-NURBS) surface.
fn try_plane_analytic(
    face_a: FaceId,
    face_b: FaceId,
    surf_a: &FaceSurface,
    surf_b: &FaceSurface,
) -> Result<Option<Vec<Point3>>, OffsetError> {
    let FaceSurface::Plane { normal, d } = surf_a else {
        return Ok(None);
    };
    let Some(analytic) = to_analytic(surf_b) else {
        return Ok(None);
    };
    let curves = intersect_plane_analytic(analytic, *normal, *d).map_err(|e| {
        OffsetError::IntersectionFailed {
            face_a,
            face_b,
            reason: format!("plane-analytic intersection: {e}"),
        }
    })?;
    Ok(Some(extract_points(&curves)))
}

/// Convert a `FaceSurface` to an `AnalyticSurface` if applicable.
fn to_analytic(surf: &FaceSurface) -> Option<AnalyticSurface<'_>> {
    match surf {
        FaceSurface::Cylinder(c) => Some(AnalyticSurface::Cylinder(c)),
        FaceSurface::Cone(c) => Some(AnalyticSurface::Cone(c)),
        FaceSurface::Sphere(s) => Some(AnalyticSurface::Sphere(s)),
        FaceSurface::Torus(t) => Some(AnalyticSurface::Torus(t)),
        FaceSurface::Plane { .. } | FaceSurface::Nurbs(_) => None,
    }
}

/// Extract 3D points from intersection curve results.
fn extract_points(curves: &[brepkit_math::nurbs::intersection::IntersectionCurve]) -> Vec<Point3> {
    curves
        .iter()
        .flat_map(|c| c.points.iter().map(|p| p.point))
        .collect()
}

/// Intersect two planes and return exact endpoints of the intersection line
/// within the bounding region of the two faces.
///
/// Given planes `n1 · x = d1` and `n2 · x = d2`, the intersection line
/// direction is `dir = n1 × n2`. A point on the line is found by solving the
/// 2-equation system with one coordinate fixed to 0 (choosing the axis where
/// `dir` has the largest component for numerical stability).
///
/// For planar faces the intersection is an exact line, so we compute exact
/// endpoints from the face vertex projections with an offset-distance margin
/// (the offset shifts geometry by exactly this amount). This avoids the
/// imprecise percentage-based margin used for non-planar surfaces.
#[allow(clippy::similar_names, clippy::too_many_arguments)]
fn intersect_plane_plane(
    topo: &Topology,
    face_a: FaceId,
    face_b: FaceId,
    n1: Vec3,
    d1: f64,
    n2: Vec3,
    d2: f64,
    offset_distance: f64,
) -> Result<Vec<Point3>, OffsetError> {
    let dir = n1.cross(n2);
    let dir_len = dir.length();

    // Parallel or near-parallel planes — no intersection.
    if dir_len < 1e-10 {
        return Ok(Vec::new());
    }

    let dir_norm = Vec3::new(dir.x() / dir_len, dir.y() / dir_len, dir.z() / dir_len);

    // Find a point on the intersection line by setting the coordinate
    // corresponding to the largest component of `dir` to zero and solving
    // the remaining 2×2 system.
    let origin = find_point_on_line(n1, d1, n2, d2, &dir);

    // Compute exact endpoints by projecting face vertices onto the line.
    // For planar intersections the downstream wire builder clips edges at
    // exact line-line intersection corners, so the endpoints just need to
    // cover the full offset extent.  We use the offset-plane distance as
    // margin — this is the exact geometric shift applied to each face.
    let (t_min, t_max) =
        face_vertex_range_exact(topo, face_a, face_b, &origin, &dir_norm, offset_distance)?;

    // Two endpoints are sufficient for a line — no sampling needed.
    let p_start = Point3::new(
        origin.x() + t_min * dir_norm.x(),
        origin.y() + t_min * dir_norm.y(),
        origin.z() + t_min * dir_norm.z(),
    );
    let p_end = Point3::new(
        origin.x() + t_max * dir_norm.x(),
        origin.y() + t_max * dir_norm.y(),
        origin.z() + t_max * dir_norm.z(),
    );

    Ok(vec![p_start, p_end])
}

/// Find a point on the intersection of two planes by solving a 2×2 system.
///
/// We set the coordinate where `dir = n1 × n2` is largest to zero and solve
/// the remaining two equations.
fn find_point_on_line(n1: Vec3, d1: f64, n2: Vec3, d2: f64, dir: &Vec3) -> Point3 {
    let ax = dir.x().abs();
    let ay = dir.y().abs();
    let az = dir.z().abs();

    // Choose the axis with the largest |dir| component — set it to 0,
    // solve for the other two.
    if az >= ax && az >= ay {
        let det = n1.x() * n2.y() - n1.y() * n2.x();
        let x = (d1 * n2.y() - d2 * n1.y()) / det;
        let y = (n1.x() * d2 - n2.x() * d1) / det;
        Point3::new(x, y, 0.0)
    } else if ay >= ax {
        let det = n1.x() * n2.z() - n1.z() * n2.x();
        let x = (d1 * n2.z() - d2 * n1.z()) / det;
        let z = (n1.x() * d2 - n2.x() * d1) / det;
        Point3::new(x, 0.0, z)
    } else {
        let det = n1.y() * n2.z() - n1.z() * n2.y();
        let y = (d1 * n2.z() - d2 * n1.z()) / det;
        let z = (n1.y() * d2 - n2.y() * d1) / det;
        Point3::new(0.0, y, z)
    }
}

/// Compute the exact parameter range along a plane-plane intersection line.
///
/// Projects all vertices of both faces onto the line to get the base range,
/// then extends each end by `|offset_distance|`.  The offset shifts each
/// face plane by exactly `offset_distance` along its normal, so the
/// offset-solid corner at each edge endpoint moves by at most
/// `|offset_distance|` along the intersection line direction.  This gives
/// an exact geometric margin — no percentage-based approximation needed.
fn face_vertex_range_exact(
    topo: &Topology,
    face_a: FaceId,
    face_b: FaceId,
    origin: &Point3,
    dir: &Vec3,
    offset_distance: f64,
) -> Result<(f64, f64), OffsetError> {
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;

    for &face_id in &[face_a, face_b] {
        let face = topo.face(face_id)?;
        let wire = topo.wire(face.outer_wire())?;
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge())?;
            let p = topo.vertex(edge.start())?.point();
            let t = project_onto_line(origin, dir, &p);
            if t < t_min {
                t_min = t;
            }
            if t > t_max {
                t_max = t;
            }
        }
    }

    // Each face is offset by `offset_distance` along its normal.  The
    // bounding plane at each edge endpoint (a third face not involved in
    // this intersection) shifts the corner by at most `|offset_distance|`
    // along the intersection line.  Use this as the exact margin.
    let margin = offset_distance.abs();
    Ok((t_min - margin, t_max + margin))
}

/// Project a point onto a line defined by `origin + t * dir`, returning `t`.
fn project_onto_line(origin: &Point3, dir: &Vec3, point: &Point3) -> f64 {
    let dx = point.x() - origin.x();
    let dy = point.y() - origin.y();
    let dz = point.z() - origin.z();
    dx * dir.x() + dy * dir.y() + dz * dir.z()
}

/// Check if two surfaces represent the same geometric domain.
fn surfaces_same_domain(
    a: &FaceSurface,
    b: &FaceSurface,
    tol: brepkit_math::tolerance::Tolerance,
) -> bool {
    match (a, b) {
        (FaceSurface::Plane { normal: na, d: da }, FaceSurface::Plane { normal: nb, d: db }) => {
            let dot = na.dot(*nb);
            if dot > 1.0 - tol.angular {
                (da - db).abs() < tol.linear
            } else if dot < -1.0 + tol.angular {
                (da + db).abs() < tol.linear
            } else {
                false
            }
        }
        (FaceSurface::Cylinder(ca), FaceSurface::Cylinder(cb)) => {
            (ca.radius() - cb.radius()).abs() < tol.linear
                && ca.axis().dot(cb.axis()).abs() > 1.0 - tol.angular
                && (ca.origin() - cb.origin()).length() < tol.linear
        }
        (FaceSurface::Sphere(sa), FaceSurface::Sphere(sb)) => {
            (sa.radius() - sb.radius()).abs() < tol.linear
                && (sa.center() - sb.center()).length() < tol.linear
        }
        (
            FaceSurface::Plane { .. }
            | FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_)
            | FaceSurface::Nurbs(_),
            _,
        ) => false,
    }
}

/// Project a specific edge's endpoints onto the offset surface.
fn project_edge_onto_surface(
    topo: &Topology,
    edge_id: brepkit_topology::edge::EdgeId,
    surface: &FaceSurface,
) -> Result<Vec<Point3>, OffsetError> {
    // A closed curved edge (a ball's equator) has one vertex: points along
    // it give the loop it offsets to.
    const CLOSED_SAMPLES: u32 = 32;
    let edge = topo.edge(edge_id)?;
    let p0 = topo.vertex(edge.start())?.point();
    let p1 = topo.vertex(edge.end())?.point();
    if edge.start() == edge.end() && !matches!(edge.curve(), EdgeCurve::Line) {
        let (t0, t1) = edge.curve().domain_with_endpoints(p0, p1);
        return Ok((0..=CLOSED_SAMPLES)
            .map(|k| {
                let t = (t1 - t0).madd(f64::from(k) / f64::from(CLOSED_SAMPLES), t0);
                project_point_onto_surface(edge.curve().evaluate_with_endpoints(t, p0, p1), surface)
            })
            .collect());
    }
    let proj0 = project_point_onto_surface(p0, surface);
    let proj1 = project_point_onto_surface(p1, surface);
    Ok(vec![proj0, proj1])
}

/// Project a point onto a surface (radially for sphere/cylinder, normally for
/// the others).
fn project_point_onto_surface(p: Point3, surface: &FaceSurface) -> Point3 {
    match surface {
        FaceSurface::Sphere(sph) => {
            let c = sph.center();
            let dx = p.x() - c.x();
            let dy = p.y() - c.y();
            let dz = p.z() - c.z();
            let dist = (dx.madd(dx, dy.madd(dy, dz * dz))).sqrt();
            if dist < 1e-15 {
                return p;
            }
            let scale = sph.radius() / dist;
            Point3::new(c.x() + dx * scale, c.y() + dy * scale, c.z() + dz * scale)
        }
        FaceSurface::Cylinder(cyl) => {
            let o = cyl.origin();
            let ax = cyl.axis();
            let dp = Vec3::new(p.x() - o.x(), p.y() - o.y(), p.z() - o.z());
            let along = dp.dot(ax);
            let radial = Vec3::new(
                dp.x() - along * ax.x(),
                dp.y() - along * ax.y(),
                dp.z() - along * ax.z(),
            );
            let rad_len = radial.length();
            if rad_len < 1e-15 {
                return p;
            }
            let scale = cyl.radius() / rad_len;
            Point3::new(
                o.x() + along * ax.x() + scale * radial.x(),
                o.y() + along * ax.y() + scale * radial.y(),
                o.z() + along * ax.z() + scale * radial.z(),
            )
        }
        FaceSurface::Plane { normal, d } => {
            let n_dot_p = normal.x() * p.x() + normal.y() * p.y() + normal.z() * p.z();
            let dist = d - n_dot_p;
            Point3::new(
                p.x() + dist * normal.x(),
                p.y() + dist * normal.y(),
                p.z() + dist * normal.z(),
            )
        }
        // A cone reads a point at its own height, off its nearest point but
        // on that point's ruling, along which the normal holds.
        FaceSurface::Cone(cone) => {
            let (u, v) = cone.project_point(p);
            let normal = cone.normal(u, v);
            p - normal * (p - cone.evaluate(u, v)).dot(normal)
        }
        FaceSurface::Torus(_) | FaceSurface::Nurbs(_) => surface
            .project_point(p)
            .and_then(|(u, v)| surface.evaluate(u, v))
            .unwrap_or(p),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::data::{OffsetData, OffsetOptions};
    use brepkit_topology::Topology;

    fn run_phases_1_2_3(topo: &Topology, solid: SolidId, distance: f64) -> OffsetData {
        let mut data = OffsetData::new(distance, OffsetOptions::default(), vec![]);
        crate::analyse::analyse_edges(topo, solid, &mut data).unwrap();
        crate::offset::build_offset_faces(topo, solid, &mut data).unwrap();
        intersect_faces_3d(topo, solid, &mut data).unwrap();
        data
    }

    #[test]
    fn box_offset_produces_12_intersections() {
        let mut topo = Topology::new();
        let solid = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
        let data = run_phases_1_2_3(&topo, solid, 0.5);
        assert_eq!(
            data.intersections.len(),
            12,
            "box offset should produce 12 face-face intersections (one per edge)"
        );
    }

    #[test]
    fn box_intersection_curves_are_nonempty() {
        let mut topo = Topology::new();
        let solid = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
        let data = run_phases_1_2_3(&topo, solid, 0.5);
        for fi in &data.intersections {
            assert!(
                !fi.curve_points.is_empty(),
                "intersection for edge {:?} should have points",
                fi.original_edge
            );
        }
    }

    /// A point off a cone and a point off a torus project to the surface's
    /// nearest points, straight along its normals there.
    #[test]
    fn a_point_projects_onto_a_cone_and_a_torus() {
        use brepkit_math::surfaces::{ConicalSurface, ToroidalSurface};
        let origin = Point3::new(0.0, 0.0, 0.0);
        let up = Vec3::new(0.0, 0.0, 1.0);
        let cone = ConicalSurface::new(origin, up, std::f64::consts::FRAC_PI_4).unwrap();
        let torus = ToroidalSurface::new(origin, 5.0, 1.0).unwrap();
        for (surface, from, onto) in [
            (
                FaceSurface::Cone(cone),
                Point3::new(3.0, 0.0, 1.0),
                Point3::new(2.0, 0.0, 2.0),
            ),
            (
                FaceSurface::Torus(torus),
                Point3::new(0.0, 5.0, 3.0),
                Point3::new(0.0, 5.0, 1.0),
            ),
        ] {
            let at = project_point_onto_surface(from, &surface);
            assert!((at - onto).length() < 1e-12, "{at:?}, not {onto:?}");
        }
    }

    /// A ball of radius 3 offset by 0.5: its equator, one closed edge,
    /// projects to points spread round the offset ball's equator. Through
    /// the 2D phase they make one closed circle of radius 3.5 about the
    /// centre, and each hemisphere's offset face is bounded by one wire of
    /// that circle alone.
    #[test]
    fn sphere_same_surface_produces_projected_points() {
        let mut topo = Topology::new();
        let solid = brepkit_operations::primitives::make_sphere(&mut topo, 3.0, 16).unwrap();
        let mut data = run_phases_1_2_3(&topo, solid, 0.5);
        assert_eq!(data.intersections.len(), 1, "one equator");
        let points = &data.intersections[0].curve_points;
        assert!(points.len() >= 8, "{points:?}");
        let mut widest = 0.0_f64;
        for p in points {
            assert!((p.x().hypot(p.y()) - 3.5).abs() < 1e-9, "{p:?}");
            assert!(p.z().abs() < 1e-9, "{p:?}");
            widest = widest.max((*p - points[0]).length());
        }
        assert!((widest - 7.0).abs() < 1e-6, "the points span {widest}");

        crate::inter2d::intersect_pcurves_2d(&mut topo, solid, &mut data).unwrap();
        let new_edges = data.intersections[0].new_edges.clone();
        assert_eq!(new_edges.len(), 1, "{new_edges:?}");
        let edge = topo.edge(new_edges[0]).unwrap();
        assert_eq!(edge.start(), edge.end(), "a closed edge");
        let EdgeCurve::Circle(circle) = edge.curve() else {
            unreachable!("the equator offsets to {:?}", edge.curve());
        };
        assert!((circle.radius() - 3.5).abs() < 1e-9, "{circle:?}");
        assert!(
            (circle.center() - Point3::new(0.0, 0.0, 0.0)).length() < 1e-9,
            "{circle:?}"
        );
        assert!(circle.normal().z().abs() > 1.0 - 1e-12, "{circle:?}");

        crate::loops::build_wire_loops(&mut topo, &mut data).unwrap();
        assert_eq!(data.face_wires.len(), 2, "{:?}", data.face_wires);
        for wires in data.face_wires.values() {
            assert_eq!(wires.len(), 1, "{wires:?}");
            let edges = topo.wire(wires[0]).unwrap().edges().to_vec();
            assert_eq!(edges.len(), 1, "{edges:?}");
            assert_eq!(edges[0].edge(), new_edges[0]);
        }
    }
}
