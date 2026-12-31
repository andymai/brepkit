//! Point-in-solid classification (ray casting + winding numbers).
//!
//! The primary entry point is [`classify_point`], which uses analytic ray
//! casting with UV boundary containment to determine whether a 3D point
//! lies inside, outside, or on the boundary of a B-Rep solid.

pub(crate) mod boundary;
mod nurbs_region;
pub mod ray_surface;
pub(crate) mod winding;

use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;

use crate::CheckError;
use crate::distance::analytic;

pub use boundary::{face_contains, face_contains_each};
pub use nurbs_region::NurbsFaceRegion;

/// Result of classifying a point relative to a solid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointClassification {
    /// The point is inside the solid.
    Inside,
    /// The point is outside the solid.
    Outside,
    /// The point is on the boundary (within tolerance).
    OnBoundary,
}

/// Options controlling the classification algorithm.
#[derive(Debug, Clone)]
pub struct ClassifyOptions {
    /// Distance threshold for "on boundary" detection.
    pub tolerance: f64,
    /// Maximum recovery attempts when ray hits face boundary.
    pub max_recovery_attempts: usize,
}

impl Default for ClassifyOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-6,
            max_recovery_attempts: 10,
        }
    }
}

/// Classify a point relative to a solid using analytic ray casting.
///
/// Uses three irrational ray directions for majority-vote consensus.
/// If the first two agree, the third is skipped. If all three disagree
/// (very rare — indicates grazing rays), perturbed recovery directions
/// are tried.
///
/// # Errors
///
/// Returns an error if the solid or its faces contain invalid topology references.
pub fn classify_point(
    topo: &Topology,
    solid: SolidId,
    point: Point3,
    options: &ClassifyOptions,
) -> Result<PointClassification, CheckError> {
    SolidClassifier::new(topo, solid)?.classify(point, options)
}

/// [`classify_point`] for many points against one solid: the solid's face
/// bounds and their BVH are built once, and the topology stays borrowed so
/// they cannot go stale.
pub struct SolidClassifier<'a> {
    topo: &'a Topology,
    faces: FaceBvh,
}

impl<'a> SolidClassifier<'a> {
    /// Collect `solid`'s faces, every shell's, with their bounds.
    ///
    /// # Errors
    ///
    /// Returns an error if the solid or its faces contain invalid topology
    /// references.
    pub fn new(topo: &'a Topology, solid: SolidId) -> Result<Self, CheckError> {
        Ok(Self {
            topo,
            faces: FaceBvh::of(topo, solid)?,
        })
    }

    /// Collect `faces`, which together bound a closed region (one piece of
    /// a solid's shell), with their bounds.
    ///
    /// # Errors
    ///
    /// Returns an error if a face contains invalid topology references.
    pub fn of_faces(topo: &'a Topology, faces: &[FaceId]) -> Result<Self, CheckError> {
        Ok(Self {
            topo,
            faces: FaceBvh::of_faces(topo, faces.to_vec())?,
        })
    }

    /// Classify `point` as [`classify_point`] does.
    ///
    /// # Errors
    ///
    /// Returns an error if a face contains invalid topology references.
    pub fn classify(
        &self,
        point: Point3,
        options: &ClassifyOptions,
    ) -> Result<PointClassification, CheckError> {
        classify_in(self.topo, &self.faces, point, options)
    }

    /// How many times the ray from `origin` along `direction` crosses the
    /// solid's faces ahead of `origin`. The count can be wrong where the ray
    /// grazes a NURBS face, touching it or running in it, which
    /// [`classify_point`] answers by casting other rays.
    ///
    /// # Errors
    ///
    /// Returns an error if a face contains invalid topology references.
    pub fn ray_crossings(&self, origin: Point3, direction: Vec3) -> Result<u32, CheckError> {
        Ok(count_ray_crossings(self.topo, &self.faces, origin, direction)?.0)
    }
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn classify_in(
    topo: &Topology,
    faces: &FaceBvh,
    point: Point3,
    options: &ClassifyOptions,
) -> Result<PointClassification, CheckError> {
    if is_on_boundary(topo, faces, point, options.tolerance)? {
        return Ok(PointClassification::OnBoundary);
    }

    // Three irrational ray directions for majority-vote consensus.
    // If the first two agree, the third breaks no tie and we exit early.
    let base_dirs = [
        Vec3::new(
            0.573_576_436_351_046,
            0.740_535_693_464_567_5,
            0.350_889_803_483_932_2,
        ),
        Vec3::new(
            -0.350_889_803_483_932_2,
            0.573_576_436_351_046,
            0.740_535_693_464_567_5,
        ),
        Vec3::new(
            0.740_535_693_464_567_5,
            -0.350_889_803_483_932_2,
            0.573_576_436_351_046,
        ),
    ];

    // A ray that grazes a face may miscount its crossings there: it votes
    // only when no ray that crosses cleanly does. `[inside, outside]`.
    let mut sure = [0u32; 2];
    let mut doubtful = [0u32; 2];
    let mut cast = |dir: Vec3, sure: &mut [u32; 2]| -> Result<(), CheckError> {
        let (crossings, unsure) = count_ray_crossings(topo, faces, point, dir)?;
        let slot = usize::from(crossings % 2 == 0);
        if unsure {
            doubtful[slot] += 1;
        } else {
            sure[slot] += 1;
        }
        Ok(())
    };

    for &dir in &base_dirs {
        cast(dir, &mut sure)?;
        // Early exit: if 2 rays agree, that's the answer.
        if sure[0] >= 2 {
            return Ok(PointClassification::Inside);
        }
        if sure[1] >= 2 {
            return Ok(PointClassification::Outside);
        }
    }

    // No two rays that crossed cleanly agreed: the three disagreed, or one
    // grazed a face. Try perturbed directions as recovery.
    for attempt in 0..options.max_recovery_attempts {
        // Generate a pseudo-random direction from attempt index using golden ratio.
        let seed = (attempt as f64 + 1.0) * 0.618_033_988_749_895;
        let theta = seed * std::f64::consts::TAU;
        let phi = (seed * std::f64::consts::E).fract() * std::f64::consts::PI;
        let dir = Vec3::new(phi.sin() * theta.cos(), phi.sin() * theta.sin(), phi.cos());

        cast(dir, &mut sure)?;
        let remaining = options.max_recovery_attempts as u32 - attempt as u32;
        if sure[0] > sure[1] + remaining {
            return Ok(PointClassification::Inside);
        }
        if sure[1] > sure[0] + remaining {
            return Ok(PointClassification::Outside);
        }
    }

    // Majority vote from all attempts, from the grazing rays only when
    // every ray grazed.
    let [inside_votes, outside_votes] = if sure == [0, 0] { doubtful } else { sure };
    if inside_votes > outside_votes {
        Ok(PointClassification::Inside)
    } else {
        Ok(PointClassification::Outside)
    }
}

/// Whether `point` lies within `tolerance` of any face, measured to the
/// face as trimmed.
fn is_on_boundary(
    topo: &Topology,
    faces: &FaceBvh,
    point: Point3,
    tolerance: f64,
) -> Result<bool, CheckError> {
    for (i, (&fid, aabb)) in faces.faces.iter().zip(&faces.aabbs).enumerate() {
        // A face whose box is farther than the tolerance cannot hold the
        // point; the trimmed distance below is costly.
        if aabb.distance_squared_to_point(point) > tolerance * tolerance {
            continue;
        }
        // Nor can a face whose untrimmed surface is that far.
        let to_surface = match topo.face(fid)?.surface() {
            FaceSurface::Plane { normal, d } => analytic::point_to_plane(point, *normal, *d).0,
            FaceSurface::Cylinder(cyl) => analytic::point_to_cylinder(point, cyl).0,
            FaceSurface::Cone(cone) => analytic::point_to_cone(point, cone).0,
            FaceSurface::Sphere(sph) => analytic::point_to_sphere(point, sph).0,
            FaceSurface::Torus(tor) => analytic::point_to_torus(point, tor).0,
            // A B-spline surface's sub-patch boxes bound it from below.
            FaceSurface::Nurbs(n) => {
                if n.span_index()
                    .is_some_and(|ix| ix.clear_of(n, point, tolerance))
                {
                    tolerance
                } else {
                    0.0
                }
            }
        };
        if to_surface >= tolerance {
            continue;
        }
        if let Some((dist, _)) = point_to_face(topo, faces, i, point)?
            && dist < tolerance
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// [`crate::distance::point_to_face`] for the `i`-th face, a NURBS face's
/// region built once and kept in its cache.
fn point_to_face(
    topo: &Topology,
    faces: &FaceBvh,
    i: usize,
    point: Point3,
) -> Result<Option<(f64, Point3)>, CheckError> {
    let fid = faces.faces[i];
    if let FaceSurface::Nurbs(nurbs) = topo.face(fid)?.surface() {
        let region = faces.caches[i]
            .nurbs_region
            .get_or_init(|| NurbsFaceRegion::of(topo, fid, nurbs).ok());
        if let Some(region) = region {
            return crate::distance::point_to_nurbs_face(topo, point, fid, nurbs, |q| {
                Ok(region.contains(nurbs, q))
            });
        }
    }
    crate::distance::point_to_face(topo, point, fid)
}

/// Classify a point relative to a solid using generalized winding numbers.
///
/// More robust than ray casting for imperfect geometry (small gaps,
/// T-junctions). Sums the signed solid angles of triangulated faces and
/// classifies based on the resulting winding number.
///
/// # Errors
///
/// Returns an error if the solid or its faces contain invalid topology references.
pub fn classify_point_winding(
    topo: &Topology,
    solid: SolidId,
    point: Point3,
    options: &ClassifyOptions,
) -> Result<PointClassification, CheckError> {
    let faces = FaceBvh::of(topo, solid)?;
    if is_on_boundary(topo, &faces, point, options.tolerance)? {
        return Ok(PointClassification::OnBoundary);
    }

    let w = winding::winding_number(topo, solid, point)?;
    if w > 0.5 {
        Ok(PointClassification::Inside)
    } else {
        Ok(PointClassification::Outside)
    }
}

/// Robust classification combining winding numbers and ray casting.
///
/// Uses winding numbers first, falling back to ray casting when the
/// winding number is ambiguous (between 0.4 and 0.6). This provides the
/// best accuracy for both clean and imperfect geometry.
///
/// # Errors
///
/// Returns an error if the solid or its faces contain invalid topology references.
pub fn classify_point_robust(
    topo: &Topology,
    solid: SolidId,
    point: Point3,
    options: &ClassifyOptions,
) -> Result<PointClassification, CheckError> {
    let faces = FaceBvh::of(topo, solid)?;
    if is_on_boundary(topo, &faces, point, options.tolerance)? {
        return Ok(PointClassification::OnBoundary);
    }

    let w = winding::winding_number(topo, solid, point)?;
    if w > 0.6 {
        return Ok(PointClassification::Inside);
    }
    if w < 0.4 {
        return Ok(PointClassification::Outside);
    }
    classify_point(topo, solid, point, options)
}

/// The solid's faces in a BVH over their bounding boxes, built once per
/// point so each ray only tests the faces whose box it meets, with what
/// each plane, sphere or NURBS face builds for its crossings kept once built.
struct FaceBvh {
    faces: Vec<FaceId>,
    aabbs: Vec<brepkit_math::aabb::Aabb3>,
    bvh: brepkit_math::bvh::Bvh,
    caches: Vec<boundary::FaceRayCache>,
}

impl FaceBvh {
    /// Every shell's faces: a cavity's faces bound the solid too, and ray
    /// parity across them puts a point inside a cavity outside the solid.
    fn of(topo: &Topology, solid: SolidId) -> Result<Self, CheckError> {
        Self::of_faces(topo, brepkit_topology::explorer::solid_faces(topo, solid)?)
    }

    fn of_faces(topo: &Topology, faces: Vec<FaceId>) -> Result<Self, CheckError> {
        let aabbs = faces
            .iter()
            .map(|&fid| crate::util::face_aabb(topo, fid))
            .collect::<Result<Vec<_>, _>>()?;
        let indexed: Vec<_> = aabbs.iter().copied().enumerate().collect();
        let bvh = brepkit_math::bvh::Bvh::build(&indexed);
        let caches = faces
            .iter()
            .map(|_| boundary::FaceRayCache::default())
            .collect();
        Ok(Self {
            faces,
            aabbs,
            bvh,
            caches,
        })
    }
}

/// Count a ray's crossings with the solid's faces, and whether it grazed
/// one so that the count may be wrong.
fn count_ray_crossings(
    topo: &Topology,
    faces: &FaceBvh,
    origin: Point3,
    direction: Vec3,
) -> Result<(u32, bool), CheckError> {
    let mut crossings = 0u32;
    let mut unsure = false;
    for face_idx in faces.bvh.query_ray(origin, direction) {
        crossings += boundary::count_face_ray_crossings(
            topo,
            faces.faces[face_idx],
            origin,
            direction,
            &faces.caches[face_idx],
            &mut unsure,
        )?;
    }
    Ok((crossings, unsure))
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::winding;
    use super::*;
    use brepkit_topology::test_utils::make_unit_cube_manifold;

    #[test]
    fn point_inside_box() {
        let mut topo = Topology::new();
        let solid = make_unit_cube_manifold(&mut topo);
        let center = Point3::new(0.5, 0.5, 0.5);
        let opts = ClassifyOptions::default();

        let result = classify_point(&topo, solid, center, &opts).unwrap();
        assert_eq!(result, PointClassification::Inside);
    }

    #[test]
    fn point_outside_box() {
        let mut topo = Topology::new();
        let solid = make_unit_cube_manifold(&mut topo);
        let far = Point3::new(5.0, 5.0, 5.0);
        let opts = ClassifyOptions::default();

        let result = classify_point(&topo, solid, far, &opts).unwrap();
        assert_eq!(result, PointClassification::Outside);
    }

    #[test]
    fn point_on_boundary_box() {
        let mut topo = Topology::new();
        let solid = make_unit_cube_manifold(&mut topo);
        // Center of the top face (z=1).
        let on_face = Point3::new(0.5, 0.5, 1.0);
        let opts = ClassifyOptions::default();

        let result = classify_point(&topo, solid, on_face, &opts).unwrap();
        assert_eq!(result, PointClassification::OnBoundary);
    }

    #[test]
    fn point_near_edge_outside() {
        let mut topo = Topology::new();
        let solid = make_unit_cube_manifold(&mut topo);
        // Just outside the box along the x-axis.
        let outside = Point3::new(1.001, 0.5, 0.5);
        let opts = ClassifyOptions::default();

        let result = classify_point(&topo, solid, outside, &opts).unwrap();
        assert_eq!(result, PointClassification::Outside);
    }

    #[test]
    fn point_at_corner_boundary() {
        let mut topo = Topology::new();
        let solid = make_unit_cube_manifold(&mut topo);
        // Very close to a vertex of the box.
        let near_corner = Point3::new(0.0, 0.0, 0.0);
        let opts = ClassifyOptions::default();

        let result = classify_point(&topo, solid, near_corner, &opts).unwrap();
        assert_eq!(result, PointClassification::OnBoundary);
    }

    #[test]
    fn winding_inside_box() {
        let mut topo = Topology::new();
        let solid = make_unit_cube_manifold(&mut topo);
        let center = Point3::new(0.5, 0.5, 0.5);

        let w = winding::winding_number(&topo, solid, center).unwrap();
        assert!(
            w > 0.5,
            "winding number for interior point should be > 0.5, got {w}"
        );
    }

    #[test]
    fn winding_outside_box() {
        let mut topo = Topology::new();
        let solid = make_unit_cube_manifold(&mut topo);
        let far = Point3::new(5.0, 5.0, 5.0);

        let w = winding::winding_number(&topo, solid, far).unwrap();
        assert!(
            w < 0.5,
            "winding number for exterior point should be < 0.5, got {w}"
        );
    }

    #[test]
    fn classify_winding_matches_ray() {
        let mut topo = Topology::new();
        let solid = make_unit_cube_manifold(&mut topo);
        let center = Point3::new(0.5, 0.5, 0.5);
        let opts = ClassifyOptions::default();

        let ray_result = classify_point(&topo, solid, center, &opts).unwrap();
        let winding_result = classify_point_winding(&topo, solid, center, &opts).unwrap();
        assert_eq!(ray_result, winding_result);
    }

    #[test]
    fn point_negative_quadrant_outside() {
        let mut topo = Topology::new();
        let solid = make_unit_cube_manifold(&mut topo);
        let neg = Point3::new(-1.0, -1.0, -1.0);
        let opts = ClassifyOptions::default();

        let result = classify_point(&topo, solid, neg, &opts).unwrap();
        assert_eq!(result, PointClassification::Outside);
    }

    /// Build the 3-face solid a partial-turn circle revolve produces: one
    /// trimmed torus band (u in `[0, angle]`, full tube wrap; wire = two
    /// closed rim circles + a doubled seam arc, only 2 distinct vertices)
    /// plus two planar disc caps each bounded by a single closed circle.
    fn make_partial_torus_band(topo: &mut Topology, big_r: f64, rho: f64, angle: f64) -> SolidId {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::shell::Shell;
        use brepkit_topology::solid::Solid;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let (sin_a, cos_a) = angle.sin_cos();
        let v1 = topo.add_vertex(Vertex::new(Point3::new(big_r, 0.0, -rho), 1e-7));
        let v2 = topo.add_vertex(Vertex::new(
            Point3::new(big_r * cos_a, big_r * sin_a, -rho),
            1e-7,
        ));

        let rim1 =
            Circle3D::new(Point3::new(big_r, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), rho).unwrap();
        let rim2 = Circle3D::new(
            Point3::new(big_r * cos_a, big_r * sin_a, 0.0),
            Vec3::new(-sin_a, cos_a, 0.0),
            rho,
        )
        .unwrap();
        let seam =
            Circle3D::new(Point3::new(0.0, 0.0, -rho), Vec3::new(0.0, 0.0, 1.0), big_r).unwrap();

        let e_rim1 = topo.add_edge(Edge::new(v1, v1, EdgeCurve::Circle(rim1)));
        let e_rim2 = topo.add_edge(Edge::new(v2, v2, EdgeCurve::Circle(rim2)));
        let e_seam = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Circle(seam)));

        let band_wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(e_rim1, true),
                    OrientedEdge::new(e_seam, true),
                    OrientedEdge::new(e_rim2, false),
                    OrientedEdge::new(e_seam, false),
                ],
                true,
            )
            .unwrap(),
        );
        let torus = ToroidalSurface::with_axis(
            Point3::new(0.0, 0.0, 0.0),
            big_r,
            rho,
            Vec3::new(0.0, 0.0, 1.0),
        )
        .unwrap();
        let band = topo.add_face(Face::new(band_wire, vec![], FaceSurface::Torus(torus)));

        let cap1_wire =
            topo.add_wire(Wire::new(vec![OrientedEdge::new(e_rim1, false)], true).unwrap());
        let cap1 = topo.add_face(Face::new(
            cap1_wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 1.0, 0.0),
                d: 0.0,
            },
        ));
        let cap2_wire =
            topo.add_wire(Wire::new(vec![OrientedEdge::new(e_rim2, true)], true).unwrap());
        let cap2 = topo.add_face(Face::new(
            cap2_wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(-sin_a, cos_a, 0.0),
                d: 0.0,
            },
        ));

        let shell = topo.add_shell(Shell::new(vec![band, cap1, cap2]).unwrap());
        topo.add_solid(Solid::new(shell, vec![]))
    }

    /// Regression: interior points of a partial-turn torus band read Outside.
    /// Two stacked roots: the local Ferrari ray-torus quartic missed real
    /// roots and emitted off-surface spurious ones, and `face_aabb` collapsed
    /// each cap disc (single closed-circle wire, one vertex) to a point AABB,
    /// so the BVH prefilter never offered the caps and their crossings were
    /// dropped from the parity count.
    #[test]
    fn partial_torus_band_interior_points() {
        let (big_r, rho, angle) = (6.0_f64, 2.0_f64, 2.0 * std::f64::consts::PI / 3.0);
        let mut topo = Topology::new();
        let solid = make_partial_torus_band(&mut topo, big_r, rho, angle);
        let opts = ClassifyOptions::default();

        let mid = angle / 2.0;
        let inside = [
            Point3::new(big_r * mid.cos(), big_r * mid.sin(), 0.0),
            Point3::new(big_r * mid.cos(), big_r * mid.sin(), 1.0),
            Point3::new(big_r * mid.cos(), big_r * mid.sin(), -1.0),
            Point3::new(big_r * 0.05f64.cos(), big_r * 0.05f64.sin(), 0.0),
            Point3::new(
                big_r * (angle - 0.05).cos(),
                big_r * (angle - 0.05).sin(),
                0.0,
            ),
            Point3::new((big_r - 1.5) * mid.cos(), (big_r - 1.5) * mid.sin(), 0.0),
            Point3::new((big_r + 1.5) * mid.cos(), (big_r + 1.5) * mid.sin(), 0.0),
        ];
        for p in inside {
            let result = classify_point(&topo, solid, p, &opts).unwrap();
            assert_eq!(result, PointClassification::Inside, "probe {p:?}");
        }

        let outside = [
            Point3::new(big_r * mid.cos(), big_r * mid.sin(), 2.5),
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(-big_r, 0.0, 0.0),
            Point3::new(
                big_r * (angle + 0.1).cos(),
                big_r * (angle + 0.1).sin(),
                0.0,
            ),
            Point3::new(big_r * (-0.1f64).cos(), big_r * (-0.1f64).sin(), 0.0),
        ];
        for p in outside {
            let result = classify_point(&topo, solid, p, &opts).unwrap();
            assert_eq!(result, PointClassification::Outside, "probe {p:?}");
        }
    }

    /// A cap disc bounded by a single closed circle edge must get a full-disc
    /// AABB, not a point box at its lone seam vertex (the collapsed box
    /// starved the classifier's BVH prefilter).
    #[test]
    fn face_aabb_covers_closed_circle_boundary() {
        let (big_r, rho, angle) = (6.0_f64, 2.0_f64, 2.0 * std::f64::consts::PI / 3.0);
        let mut topo = Topology::new();
        let solid = make_partial_torus_band(&mut topo, big_r, rho, angle);
        let shell = topo
            .shell(topo.solid(solid).unwrap().outer_shell())
            .unwrap();

        // Face index 1 is the y=0 cap: disc center (6,0,0) radius 2 in the
        // xz-plane, so the AABB must span x in [4,8] and z in [-2,2].
        let cap = shell.faces()[1];
        let aabb = crate::util::face_aabb(&topo, cap).unwrap();
        assert!(
            aabb.min.x() < 4.0 + 1e-9 && aabb.max.x() > 8.0 - 1e-9,
            "cap AABB x-span collapsed: {aabb:?}"
        );
        assert!(
            aabb.min.z() < -2.0 + 1e-9 && aabb.max.z() > 2.0 - 1e-9,
            "cap AABB z-span collapsed: {aabb:?}"
        );
    }
}
