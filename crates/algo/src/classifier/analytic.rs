//! Analytic O(1) point-in-solid classification (canonical implementation).
//!
//! For convex solids composed entirely of analytic surfaces (plane,
//! cylinder, cone, sphere), a point can be classified by testing
//! the signed distance to each face constraint. Originally ported from
//! `operations/boolean/classify.rs`.
//!
//! NOTE: `operations/boolean/classify.rs` contains a duplicate of this
//! logic. Bug fixes should be applied here first; the operations copy
//! will be deleted during the GFA step 5 switchover.

use brepkit_math::madd::Madd;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;

use crate::builder::FaceClass;

// ---------------------------------------------------------------------------
// Analytic classifier enum
// ---------------------------------------------------------------------------

/// Analytic classifier for simple convex solids.
///
/// Instead of ray-casting against tessellated triangles, uses exact
/// geometric predicates to classify points inside/outside a solid.
pub enum AnalyticClassifier {
    /// Point-in-sphere: `|p - center| <= radius`.
    Sphere {
        /// Sphere center.
        center: Point3,
        /// Sphere radius.
        radius: f64,
    },
    /// Point-in-cylinder: radial distance from axis <= radius AND axial
    /// position within [z_min, z_max].
    Cylinder {
        /// Cylinder axis origin.
        origin: Point3,
        /// Cylinder axis direction (unit).
        axis: Vec3,
        /// Cylinder radius.
        radius: f64,
        /// Minimum axial position.
        z_min: f64,
        /// Maximum axial position.
        z_max: f64,
    },
    /// Point-in-cone-frustum: radial distance from axis <= interpolated radius
    /// AND axial position within [z_min, z_max].
    Cone {
        /// Cone apex (axis origin).
        origin: Point3,
        /// Cone axis direction (unit).
        axis: Vec3,
        /// Minimum axial position.
        z_min: f64,
        /// Maximum axial position.
        z_max: f64,
        /// Radius at `z_min`.
        r_at_z_min: f64,
        /// Radius at `z_max`.
        r_at_z_max: f64,
    },
    /// Point-in-torus: distance from `center`'s major circle (radius
    /// `major_radius` around `axis`) is less than `minor_radius`.
    Torus {
        /// Torus center.
        center: Point3,
        /// Torus axis direction (unit; perpendicular to the ring plane).
        axis: Vec3,
        /// Major radius (axis-to-tube-center distance).
        major_radius: f64,
        /// Minor radius (tube cross-section radius).
        minor_radius: f64,
    },
    /// Point-in-box: axis-aligned bounding box test.
    Box {
        /// Box minimum corner.
        min: Point3,
        /// Box maximum corner.
        max: Point3,
    },
    /// Point-in-convex-polyhedron: half-plane test against each face.
    ConvexPolyhedron {
        /// Outward-pointing normals and signed distances.
        planes: Vec<(Vec3, f64)>,
    },
    /// General convex analytic solid: intersection of half-planes, cylinders,
    /// and cone frustums.
    ConvexAnalytic {
        /// Half-plane constraints: `normal . p < d` means inside.
        planes: Vec<(Vec3, f64)>,
        /// Cylinder constraints: `(origin, axis, radius, z_min, z_max)`.
        cylinders: Vec<(Point3, Vec3, f64, f64, f64)>,
        /// Cone frustum constraints: `(origin, axis, z_min, z_max, r_min, r_max)`.
        cones: Vec<(Point3, Vec3, f64, f64, f64, f64)>,
    },
    /// Composite classifier for shelled/hollow solids.
    Composite {
        /// Outer boundary classifier.
        outer: std::boxed::Box<Self>,
        /// Inner cavity classifier.
        inner: std::boxed::Box<Self>,
    },
}

impl AnalyticClassifier {
    /// Classify a point as Inside, Outside, or On (within tolerance of the
    /// boundary). A sphere, cylinder, cone, torus or convex polyhedron gives
    /// `None` within tolerance of its boundary, as does a composite of one:
    /// the caller must decide such a point another way.
    #[must_use]
    pub fn classify(&self, centroid: Point3, tol: Tolerance) -> Option<FaceClass> {
        match self {
            Self::Sphere { center, radius } => {
                let dx = centroid.x() - center.x();
                let dy = centroid.y() - center.y();
                let dz = centroid.z() - center.z();
                let dist_sq = dx.madd(dx, dy.madd(dy, dz * dz));
                if dist_sq < (radius - tol.linear) * (radius - tol.linear) {
                    Some(FaceClass::Inside)
                } else if dist_sq > (radius + tol.linear) * (radius + tol.linear) {
                    Some(FaceClass::Outside)
                } else {
                    None
                }
            }
            Self::Cylinder {
                origin,
                axis,
                radius,
                z_min,
                z_max,
            } => {
                let diff = centroid - *origin;
                let axial = diff.dot(*axis);
                if axial < *z_min - tol.linear || axial > *z_max + tol.linear {
                    return Some(FaceClass::Outside);
                }
                let projected = *axis * axial;
                let radial_vec = diff - projected;
                let radial_dist_sq = radial_vec.x() * radial_vec.x()
                    + radial_vec.y() * radial_vec.y()
                    + radial_vec.z() * radial_vec.z();
                if radial_dist_sq < (radius - tol.linear) * (radius - tol.linear)
                    && axial > *z_min + tol.linear
                    && axial < *z_max - tol.linear
                {
                    Some(FaceClass::Inside)
                } else if radial_dist_sq > (radius + tol.linear) * (radius + tol.linear) {
                    Some(FaceClass::Outside)
                } else {
                    None
                }
            }
            Self::Cone {
                origin,
                axis,
                z_min,
                z_max,
                r_at_z_min,
                r_at_z_max,
            } => {
                let diff = centroid - *origin;
                let axial = diff.dot(*axis);
                if axial < *z_min - tol.linear || axial > *z_max + tol.linear {
                    return Some(FaceClass::Outside);
                }
                let projected = *axis * axial;
                let radial_vec = diff - projected;
                let radial_dist_sq = radial_vec.x() * radial_vec.x()
                    + radial_vec.y() * radial_vec.y()
                    + radial_vec.z() * radial_vec.z();
                let dz = z_max - z_min;
                let t = if dz.abs() > tol.linear {
                    (axial - z_min) / dz
                } else {
                    0.5
                };
                let expected_r = r_at_z_min + t * (r_at_z_max - r_at_z_min);
                if radial_dist_sq < (expected_r - tol.linear).max(0.0).powi(2)
                    && axial > *z_min + tol.linear
                    && axial < *z_max - tol.linear
                {
                    Some(FaceClass::Inside)
                } else if radial_dist_sq > (expected_r + tol.linear) * (expected_r + tol.linear) {
                    Some(FaceClass::Outside)
                } else {
                    None
                }
            }
            Self::Torus {
                center,
                axis,
                major_radius,
                minor_radius,
            } => {
                let diff = centroid - *center;
                let axial = diff.dot(*axis);
                let radial_vec = diff - *axis * axial;
                let rho = radial_vec.length();
                let dr = rho - *major_radius;
                let tube_dist_sq = dr.madd(dr, axial * axial);
                let r_in = *minor_radius - tol.linear;
                let r_out = *minor_radius + tol.linear;
                if tube_dist_sq < r_in.max(0.0) * r_in.max(0.0) {
                    Some(FaceClass::Inside)
                } else if tube_dist_sq > r_out * r_out {
                    Some(FaceClass::Outside)
                } else {
                    None
                }
            }
            Self::Box { min, max } => {
                let tl = tol.linear;
                if centroid.x() > min.x() + tl
                    && centroid.x() < max.x() - tl
                    && centroid.y() > min.y() + tl
                    && centroid.y() < max.y() - tl
                    && centroid.z() > min.z() + tl
                    && centroid.z() < max.z() - tl
                {
                    Some(FaceClass::Inside)
                } else if centroid.x() < min.x() - tl
                    || centroid.x() > max.x() + tl
                    || centroid.y() < min.y() - tl
                    || centroid.y() > max.y() + tl
                    || centroid.z() < min.z() - tl
                    || centroid.z() > max.z() + tl
                {
                    Some(FaceClass::Outside)
                } else {
                    // Within the tolerance band of a face: on the boundary.
                    // A ray cast from here is a coin toss, and the builder
                    // can re-sample a sub-face whose sample landed on a face.
                    Some(FaceClass::On)
                }
            }
            Self::ConvexPolyhedron { planes } => {
                let tl = tol.linear;
                let mut max_signed_dist = f64::NEG_INFINITY;
                for &(normal, d) in planes {
                    let cv = Vec3::new(centroid.x(), centroid.y(), centroid.z());
                    let signed_dist = normal.dot(cv) - d;
                    max_signed_dist = max_signed_dist.max(signed_dist);
                }
                if max_signed_dist < -tl {
                    Some(FaceClass::Inside)
                } else if max_signed_dist > tl {
                    Some(FaceClass::Outside)
                } else {
                    None
                }
            }
            Self::ConvexAnalytic {
                planes,
                cylinders,
                cones,
            } => Some(classify_convex_analytic(
                centroid, tol, planes, cylinders, cones,
            )),
            Self::Composite { outer, inner } => match outer.classify(centroid, tol)? {
                FaceClass::Outside => Some(FaceClass::Outside),
                // A point of the outer model's boundary within the cavity is
                // at the mouth of a pocket, in the open.
                within @ (FaceClass::Inside | FaceClass::On) => {
                    match inner.classify(centroid, tol)? {
                        FaceClass::Inside => Some(FaceClass::Outside),
                        FaceClass::Outside => Some(within),
                        FaceClass::On => Some(FaceClass::On),
                        FaceClass::CoplanarSame
                        | FaceClass::CoplanarOpposite
                        | FaceClass::Unknown => None,
                    }
                }
                FaceClass::CoplanarSame | FaceClass::CoplanarOpposite | FaceClass::Unknown => None,
            },
        }
    }
}

/// Classify against combined plane + cylinder + cone constraints.
fn classify_convex_analytic(
    centroid: Point3,
    tol: Tolerance,
    planes: &[(Vec3, f64)],
    cylinders: &[(Point3, Vec3, f64, f64, f64)],
    cones: &[(Point3, Vec3, f64, f64, f64, f64)],
) -> FaceClass {
    let tl = tol.linear;
    let cv = Vec3::new(centroid.x(), centroid.y(), centroid.z());

    let mut max_plane_dist = f64::NEG_INFINITY;
    for &(normal, d) in planes {
        let signed_dist = normal.dot(cv) - d;
        max_plane_dist = max_plane_dist.max(signed_dist);
    }

    let mut max_cyl_excess = f64::NEG_INFINITY;
    for &(origin, axis, radius, z_min, z_max) in cylinders {
        let diff = centroid - origin;
        let diff_v = Vec3::new(diff.x(), diff.y(), diff.z());
        let axial = diff_v.dot(axis);
        if axial < z_min - tl || axial > z_max + tl {
            return FaceClass::Outside;
        }
        let projected = axis * axial;
        let radial_vec = diff_v - projected;
        let radial_dist = radial_vec.length();
        max_cyl_excess = max_cyl_excess.max(radial_dist - radius);
    }

    let mut max_cone_excess = f64::NEG_INFINITY;
    for &(origin, axis, z_min, z_max, r_min, r_max) in cones {
        let diff = centroid - origin;
        let diff_v = Vec3::new(diff.x(), diff.y(), diff.z());
        let axial = diff_v.dot(axis);
        if axial < z_min - tl || axial > z_max + tl {
            return FaceClass::Outside;
        }
        let dz = z_max - z_min;
        let t = if dz.abs() > tol.linear {
            (axial - z_min) / dz
        } else {
            0.5
        };
        let expected_r = r_min + t * (r_max - r_min);
        let projected = axis * axial;
        let radial_vec = diff_v - projected;
        let radial_dist = radial_vec.length();
        max_cone_excess = max_cone_excess.max(radial_dist - expected_r);
    }

    let max_excess = max_plane_dist.max(max_cyl_excess).max(max_cone_excess);
    if max_excess < -tl {
        FaceClass::Inside
    } else if max_excess > tl {
        FaceClass::Outside
    } else {
        FaceClass::On
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Try to classify a point using analytic geometry.
///
/// Returns `Some(FaceClass)` if the solid is a convex analytic solid
/// and the point can be classified without tessellation. Returns `None`
/// if the solid is not suitable for analytic classification.
#[must_use]
pub fn classify_analytic(topo: &Topology, solid: SolidId, point: Point3) -> Option<FaceClass> {
    let classifier = try_build_analytic_classifier(topo, solid)?;
    let tol = Tolerance::new();
    classifier.classify(point, tol)
}

// ---------------------------------------------------------------------------
// Analytic classifier construction
// ---------------------------------------------------------------------------

/// Try to build an analytic classifier for a solid.
///
/// Returns `Some` when the solid is a simple convex analytic shape
/// that supports O(1) point-in-solid tests. Falls back to `None` for
/// complex or non-analytic solids.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn try_build_analytic_classifier(
    topo: &Topology,
    solid: SolidId,
) -> Option<AnalyticClassifier> {
    let s = topo.solid(solid).ok()?;
    // Every classifier here reads the outer shell alone, so a cavity would
    // read as solid material.
    if !s.inner_shells().is_empty() {
        return None;
    }
    let shell = topo.shell(s.outer_shell()).ok()?;
    let tol = Tolerance::new();

    if shell.faces().len() > 50 {
        return None;
    }

    // Detect shelled/hollow solids via reversed faces.
    let has_reversed = shell
        .faces()
        .iter()
        .any(|&fid| topo.face(fid).ok().is_some_and(Face::is_reversed));
    if has_reversed {
        return try_build_composite_classifier(topo, solid);
    }

    let mut sphere_info: Option<(Point3, f64)> = None;
    let mut cylinder_info: Option<(Point3, Vec3, f64)> = None;
    let mut cone_info: Option<(Point3, Vec3, f64)> = None;
    let mut torus_info: Option<(Point3, Vec3, f64, f64)> = None;
    let mut has_planar = false;
    let mut has_sphere = false;
    let mut has_cylinder = false;
    let mut has_cone = false;
    let mut has_torus = false;

    for &fid in shell.faces() {
        let face = topo.face(fid).ok()?;
        match face.surface() {
            FaceSurface::Sphere(sph) => {
                has_sphere = true;
                if let Some((c, r)) = sphere_info {
                    let dc = (c - sph.center()).length();
                    if dc > tol.linear || (r - sph.radius()).abs() > tol.linear {
                        return None;
                    }
                } else {
                    sphere_info = Some((sph.center(), sph.radius()));
                }
            }
            FaceSurface::Cylinder(cyl) => {
                has_cylinder = true;
                if let Some((o, a, r)) = cylinder_info {
                    let do_ = (o - cyl.origin()).length();
                    let da = 1.0 - a.dot(cyl.axis()).abs();
                    if do_ > tol.linear || da > tol.angular || (r - cyl.radius()).abs() > tol.linear
                    {
                        return None;
                    }
                } else {
                    cylinder_info = Some((cyl.origin(), cyl.axis(), cyl.radius()));
                }
            }
            FaceSurface::Cone(con) => {
                has_cone = true;
                if let Some((a, ax, ha)) = cone_info {
                    let da = (a - con.apex()).length();
                    let dax = 1.0 - ax.dot(con.axis()).abs();
                    if da > tol.linear
                        || dax > tol.angular
                        || (ha - con.half_angle()).abs() > tol.angular
                    {
                        return None;
                    }
                } else {
                    cone_info = Some((con.apex(), con.axis(), con.half_angle()));
                }
            }
            FaceSurface::Plane { .. } => {
                has_planar = true;
            }
            FaceSurface::Torus(t) => {
                has_torus = true;
                if let Some((c, a, ma, mi)) = torus_info {
                    let dc = (c - t.center()).length();
                    let da = 1.0 - a.dot(t.z_axis()).abs();
                    if dc > tol.linear
                        || da > tol.angular
                        || (ma - t.major_radius()).abs() > tol.linear
                        || (mi - t.minor_radius()).abs() > tol.linear
                    {
                        return None;
                    }
                } else {
                    torus_info = Some((t.center(), t.z_axis(), t.major_radius(), t.minor_radius()));
                }
            }
            FaceSurface::Nurbs(_) => return None,
        }
    }

    // Pure torus (single-face full doughnut).
    if has_torus && !has_planar && !has_sphere && !has_cylinder && !has_cone {
        let (center, axis, major_radius, minor_radius) = torus_info?;
        return Some(AnalyticClassifier::Torus {
            center,
            axis,
            major_radius,
            minor_radius,
        });
    }
    if has_torus {
        // Torus combined with other surfaces — not yet supported.
        return None;
    }

    // Pure planar solid — try axis-aligned box or convex polyhedron.
    if has_planar && !has_sphere && !has_cylinder && !has_cone {
        return try_build_planar_classifier(topo, solid, shell.faces(), &tol);
    }

    // Pure sphere.
    if has_sphere && !has_planar && !has_cylinder && !has_cone {
        let (center, radius) = sphere_info?;
        return Some(AnalyticClassifier::Sphere { center, radius });
    }

    // Cylinder + plane caps. A cone among them narrows the solid inside the
    // pipe the cylinder model reads (a shaft's taper to a smaller end disc).
    if has_cylinder
        && has_planar
        && !has_sphere
        && !has_cone
        && let Some(c) = try_build_cylinder_classifier(topo, shell.faces(), cylinder_info?, &tol)
    {
        return Some(c);
    }

    // Cone + plane caps.
    if has_cone
        && has_planar
        && !has_sphere
        && !has_cylinder
        && let Some(c) = try_build_cone_classifier(topo, shell.faces(), cone_info?, &tol)
    {
        return Some(c);
    }

    // Mixed plane+cone/cylinder: try ConvexAnalytic.
    if has_planar && (has_cone || has_cylinder) && !has_sphere {
        return try_build_convex_analytic(topo, solid);
    }

    None
}

// ---------------------------------------------------------------------------
// Sub-builders
// ---------------------------------------------------------------------------

/// Try to build a classifier for an all-planar solid.
#[allow(clippy::too_many_lines)]
fn try_build_planar_classifier(
    topo: &Topology,
    solid: SolidId,
    faces: &[brepkit_topology::face::FaceId],
    tol: &Tolerance,
) -> Option<AnalyticClassifier> {
    // Try axis-aligned box (exactly 6 faces).
    if faces.len() == 6
        && let Some(c) = try_build_box_classifier(topo, faces, tol)
    {
        return Some(c);
    }

    // Try convex polyhedron.
    let mut planes = Vec::with_capacity(faces.len());
    for &fid in faces {
        let face = topo.face(fid).ok()?;
        if let FaceSurface::Plane { normal, d } = face.surface() {
            let (n, dv) = if face.is_reversed() {
                (-*normal, -*d)
            } else {
                (*normal, *d)
            };
            planes.push((n, dv));
        } else {
            return None;
        }
    }

    // Convexity check: every vertex must be on the interior side of every plane.
    let mut all_verts: Vec<Vec3> = Vec::new();
    for &fid in faces {
        let face = topo.face(fid).ok()?;
        let wire = topo.wire(face.outer_wire()).ok()?;
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge()).ok()?;
            let v = topo.vertex(edge.start()).ok()?;
            let pv = Vec3::new(v.point().x(), v.point().y(), v.point().z());
            all_verts.push(pv);
        }
    }
    let convex_tol = tol.linear * 10.0;
    let is_convex = planes
        .iter()
        .all(|&(n, d)| all_verts.iter().all(|&v| n.dot(v) <= d + convex_tol));
    if is_convex {
        return Some(AnalyticClassifier::ConvexPolyhedron { planes });
    }

    // Non-convex all-planar solid — try composite.
    try_build_composite_classifier(topo, solid)
}

/// The coordinate axis (0, 1, 2) that a plane's normal runs along, if any.
fn axis_along(normal: Vec3, tol: &Tolerance) -> Option<usize> {
    let n = [normal.x().abs(), normal.y().abs(), normal.z().abs()];
    (0..3).find(|&k| {
        n[k] > 1.0 - tol.angular && n[(k + 1) % 3] < tol.angular && n[(k + 2) % 3] < tol.angular
    })
}

/// Try to build an axis-aligned box classifier from 6 plane faces.
fn try_build_box_classifier(
    topo: &Topology,
    faces: &[brepkit_topology::face::FaceId],
    tol: &Tolerance,
) -> Option<AnalyticClassifier> {
    let mut planes: Vec<(Vec3, f64)> = Vec::with_capacity(6);
    for &fid in faces {
        let face = topo.face(fid).ok()?;
        let FaceSurface::Plane { normal, d } = face.surface() else {
            return None;
        };
        axis_along(*normal, tol)?;
        planes.push((*normal, *d));
    }
    if planes.len() != 6 {
        return None;
    }

    let mut x_vals = Vec::new();
    let mut y_vals = Vec::new();
    let mut z_vals = Vec::new();
    for &(normal, d) in &planes {
        if normal.x().abs() > 0.5 {
            x_vals.push(d / normal.x());
        } else if normal.y().abs() > 0.5 {
            y_vals.push(d / normal.y());
        } else {
            z_vals.push(d / normal.z());
        }
    }
    if x_vals.len() != 2 || y_vals.len() != 2 || z_vals.len() != 2 {
        return None;
    }
    let sort =
        |v: &mut Vec<f64>| v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    sort(&mut x_vals);
    sort(&mut y_vals);
    sort(&mut z_vals);
    Some(AnalyticClassifier::Box {
        min: Point3::new(x_vals[0], y_vals[0], z_vals[0]),
        max: Point3::new(x_vals[1], y_vals[1], z_vals[1]),
    })
}

/// How far the ends of the outer-wire edges of `faces` lie from the axis
/// through `origin`, at most. `None` where a face cannot be read.
fn outer_reach(
    topo: &Topology,
    faces: &[brepkit_topology::face::FaceId],
    origin: Point3,
    axis: Vec3,
) -> Option<f64> {
    let mut reach = 0.0_f64;
    for &fid in faces {
        let wire = topo.wire(topo.face(fid).ok()?.outer_wire()).ok()?;
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge()).ok()?;
            for vid in [edge.start(), edge.end()] {
                let diff = topo.vertex(vid).ok()?.point() - origin;
                reach = reach.max((diff - axis * diff.dot(axis)).length());
            }
        }
    }
    Some(reach)
}

/// Whether every planar face is a cap square to `axis`: over `reach` from the
/// axis, it keeps one height within `linear`. A normal stored off unit length
/// makes no cap, as its tilt reads scaled by that length.
fn planes_square_to_axis(
    topo: &Topology,
    faces: &[brepkit_topology::face::FaceId],
    axis: Vec3,
    reach: f64,
    linear: f64,
) -> bool {
    faces.iter().all(|&fid| {
        topo.face(fid).is_ok_and(|face| match face.surface() {
            FaceSurface::Plane { normal, .. } => {
                normal.dot(axis).abs() >= 1.0 - 1e-9
                    && normal.cross(axis).length() * reach <= linear
            }
            FaceSurface::Nurbs(_)
            | FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_) => true,
        })
    })
}

/// Try to build a cylinder classifier from cylinder + plane caps.
fn try_build_cylinder_classifier(
    topo: &Topology,
    faces: &[brepkit_topology::face::FaceId],
    (origin, axis, radius): (Point3, Vec3, f64),
    tol: &Tolerance,
) -> Option<AnalyticClassifier> {
    // Pipe-validity guard. A `Cylinder` classifier models an infinite pipe of
    // the given radius: every interior point must lie within `radius` of the
    // axis. When the cylinder face is a corner FILLET (an arc spanning < 90°,
    // not a full bore) the rest of the solid extends far beyond that radius, so
    // a pipe model would wrongly classify those points Outside. If ANY outer-
    // wire vertex of the solid lies beyond `radius + tol`, the pipe model is
    // invalid — bail to the geometrically-exact ray-cast classifier.
    if outer_reach(topo, faces, origin, axis)? > radius + tol.linear {
        return None;
    }
    // A plane not square to the axis cuts the pipe: a side wall of a sector
    // or an oblique end, which the pipe-between-caps model ignores (a wedge
    // with a cylinder patch for a side read as a whole disc).
    if !planes_square_to_axis(topo, faces, axis, radius, tol.linear) {
        return None;
    }

    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for &fid in faces {
        let face = topo.face(fid).ok()?;
        if let FaceSurface::Plane { normal, d } = face.surface() {
            let dot = normal.dot(axis);
            if dot.abs() > 0.5 {
                let origin_vec = Vec3::new(origin.x(), origin.y(), origin.z());
                let z = *d / dot - axis.dot(origin_vec);
                z_min = z_min.min(z);
                z_max = z_max.max(z);
            }
        }
    }
    if z_min < z_max {
        Some(AnalyticClassifier::Cylinder {
            origin,
            axis,
            radius,
            z_min,
            z_max,
        })
    } else {
        None
    }
}

/// Try to build a cone classifier from cone + plane caps.
#[allow(clippy::too_many_lines)]
fn try_build_cone_classifier(
    topo: &Topology,
    faces: &[brepkit_topology::face::FaceId],
    (apex, axis, _half_angle): (Point3, Vec3, f64),
    tol: &Tolerance,
) -> Option<AnalyticClassifier> {
    let origin = apex;
    let origin_vec = Vec3::new(origin.x(), origin.y(), origin.z());
    let reach = outer_reach(topo, faces, origin, axis)?;
    if !planes_square_to_axis(topo, faces, axis, reach, tol.linear) {
        return None;
    }

    let mut caps: Vec<(f64, f64)> = Vec::new();
    for &fid in faces {
        let face = topo.face(fid).ok()?;
        if let FaceSurface::Plane { normal, d } = face.surface() {
            let dot = normal.dot(axis);
            if dot.abs() > 0.5 {
                let z = *d / dot - axis.dot(origin_vec);
                let wire = topo.wire(face.outer_wire()).ok()?;
                let mut max_r_sq = 0.0_f64;
                for oe in wire.edges() {
                    let edge = topo.edge(oe.edge()).ok()?;
                    for vid in [edge.start(), edge.end()] {
                        let v = topo.vertex(vid).ok()?;
                        let diff = v.point() - origin;
                        let axial_comp = axis * diff.dot(axis);
                        let radial = diff - axial_comp;
                        let r_sq = radial.x() * radial.x()
                            + radial.y() * radial.y()
                            + radial.z() * radial.z();
                        max_r_sq = max_r_sq.max(r_sq);
                    }
                }
                caps.push((z, max_r_sq.sqrt()));
            }
        }
    }

    caps.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut r_at_z_min, mut r_at_z_max) = (0.0, 0.0);
    for &(z, r) in &caps {
        if z < z_min {
            z_min = z;
            r_at_z_min = r;
        }
        if z > z_max {
            z_max = z;
            r_at_z_max = r;
        }
    }

    if !z_min.is_finite() {
        z_min = 0.0;
        r_at_z_min = 0.0;
    }
    if !z_max.is_finite() {
        z_max = 0.0;
        r_at_z_max = 0.0;
    }

    if (z_max - z_min).abs() <= tol.linear {
        return None;
    }

    // Pipe/cone-validity guard (mirror of the cylinder case). The `Cone`
    // classifier models a single linear-radius pipe; a corner FILLET cone (an
    // arc spanning < 90°) leaves the rest of the solid beyond that envelope and
    // would mis-classify those points Outside. If ANY outer-wire vertex lies
    // beyond the cone-interpolated radius by more than tolerance, bail to
    // ray-cast.
    {
        let dz = z_max - z_min;
        for &fid in faces {
            let Ok(face) = topo.face(fid) else {
                return None;
            };
            let Ok(wire) = topo.wire(face.outer_wire()) else {
                return None;
            };
            for oe in wire.edges() {
                let Ok(edge) = topo.edge(oe.edge()) else {
                    return None;
                };
                for vid in [edge.start(), edge.end()] {
                    let Ok(v) = topo.vertex(vid) else {
                        return None;
                    };
                    let diff = v.point() - origin;
                    let axial = diff.dot(axis);
                    let radial = (diff - axis * axial).length();
                    let t = if dz.abs() > tol.linear {
                        ((axial - z_min) / dz).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let expected_r = r_at_z_min + t * (r_at_z_max - r_at_z_min);
                    if radial > expected_r + tol.linear {
                        return None;
                    }
                }
            }
        }
    }

    Some(AnalyticClassifier::Cone {
        origin,
        axis,
        z_min,
        z_max,
        r_at_z_min,
        r_at_z_max,
    })
}

/// Build a `ConvexAnalytic` classifier from a convex solid with mixed surface types.
#[allow(clippy::too_many_lines)]
fn try_build_convex_analytic(topo: &Topology, solid: SolidId) -> Option<AnalyticClassifier> {
    let s = topo.solid(solid).ok()?;
    let shell = topo.shell(s.outer_shell()).ok()?;
    let tol = Tolerance::new();

    let mut planes: Vec<(Vec3, f64)> = Vec::new();
    let mut cylinders: Vec<(Point3, Vec3, f64, f64, f64)> = Vec::new();
    let mut cones: Vec<(Point3, Vec3, f64, f64, f64, f64)> = Vec::new();

    for &fid in shell.faces() {
        let face = topo.face(fid).ok()?;
        match face.surface() {
            FaceSurface::Plane { normal, d } => {
                let (n, dv) = if face.is_reversed() {
                    (-*normal, -*d)
                } else {
                    (*normal, *d)
                };
                planes.push((n, dv));
            }
            FaceSurface::Cylinder(cyl) => {
                let origin = cyl.origin();
                let axis = cyl.axis();
                let r = cyl.radius();
                let origin_v = Vec3::new(origin.x(), origin.y(), origin.z());
                let wire = topo.wire(face.outer_wire()).ok()?;
                let (z_min, z_max) = wire_axial_extent(topo, wire, origin_v, axis)?;
                cylinders.push((origin, axis, r, z_min, z_max));
            }
            FaceSurface::Cone(con) => {
                let apex = con.apex();
                let axis = con.axis();
                let apex_v = Vec3::new(apex.x(), apex.y(), apex.z());
                let wire = topo.wire(face.outer_wire()).ok()?;
                let (z_min, z_max, r_min, r_max) = wire_cone_extent(topo, wire, apex_v, axis)?;
                cones.push((apex, axis, z_min, z_max, r_min, r_max));
            }
            // Sphere, Torus, and NURBS faces are not supported by the
            // ConvexAnalytic classifier — bail out to ray-cast.
            FaceSurface::Sphere(_) | FaceSurface::Torus(_) | FaceSurface::Nurbs(_) => return None,
        }
    }

    if planes.is_empty() {
        return None;
    }

    // Convexity check: vertex centroid must be inside all constraints.
    // The model is the INTERSECTION of the planes' half-spaces and the
    // cylinders' and cones' interiors, which only describes the solid when
    // it is convex. The vertex centroid alone cannot tell: a rod fused to a
    // bracket whose faces meet on the rod's axis has its centroid in the
    // bracket's quadrant, yet the rod's far rim vertices violate the
    // bracket's half-spaces, and the "classifier" then reads any point on
    // that side as outside (the pin bore's wall band was dropped from the
    // cut). Every boundary vertex must satisfy every constraint as well.
    let inside_all = |p: Point3, band: f64| -> bool {
        convex_model_admits(&planes, &cylinders, &cones, p, band, tol.linear)
    };

    let mut centroid = Vec3::new(0.0, 0.0, 0.0);
    let mut vert_count = 0u32;
    for &fid in shell.faces() {
        let face = topo.face(fid).ok()?;
        let wire = topo.wire(face.outer_wire()).ok()?;
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge()).ok()?;
            let v = topo.vertex(edge.start()).ok()?;
            let p = v.point();
            if !inside_all(p, tol.linear * 10.0) {
                return None;
            }
            centroid += Vec3::new(p.x(), p.y(), p.z());
            vert_count += 1;
        }
    }
    if vert_count == 0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let centroid = centroid * (1.0 / vert_count as f64);
    if !inside_all(
        Point3::new(centroid.x(), centroid.y(), centroid.z()),
        tol.linear,
    ) {
        return None;
    }

    Some(AnalyticClassifier::ConvexAnalytic {
        planes,
        cylinders,
        cones,
    })
}

/// Whether `p` lies inside the convex model (every plane's half-space, every
/// cylinder's and cone's interior) within `band`.
fn convex_model_admits(
    planes: &[(Vec3, f64)],
    cylinders: &[(Point3, Vec3, f64, f64, f64)],
    cones: &[(Point3, Vec3, f64, f64, f64, f64)],
    p: Point3,
    band: f64,
    tol_linear: f64,
) -> bool {
    let pv = Vec3::new(p.x(), p.y(), p.z());
    if planes.iter().any(|&(normal, d)| normal.dot(pv) - d > band) {
        return false;
    }
    for &(origin, axis, radius, z_min, z_max) in cylinders {
        let diff = p - origin;
        let diff_v = Vec3::new(diff.x(), diff.y(), diff.z());
        let axial = diff_v.dot(axis);
        if axial < z_min - band || axial > z_max + band {
            return false;
        }
        let projected = axis * axial;
        if (diff_v - projected).length() > radius + band {
            return false;
        }
    }
    for &(origin, axis, z_min, z_max, r_min, r_max) in cones {
        let diff = p - origin;
        let diff_v = Vec3::new(diff.x(), diff.y(), diff.z());
        let axial = diff_v.dot(axis);
        if axial < z_min - band || axial > z_max + band {
            return false;
        }
        let dz = z_max - z_min;
        let t = if dz.abs() > tol_linear {
            (axial - z_min) / dz
        } else {
            0.5
        };
        let expected_r = r_min + t * (r_max - r_min);
        let projected = axis * axial;
        if (diff_v - projected).length() > expected_r + band {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Composite classifier
// ---------------------------------------------------------------------------

/// Try to build a composite classifier for a shelled/hollow solid.
#[allow(clippy::too_many_lines)]
fn try_build_composite_classifier(topo: &Topology, solid: SolidId) -> Option<AnalyticClassifier> {
    let s = topo.solid(solid).ok()?;
    let shell = topo.shell(s.outer_shell()).ok()?;
    let tol = Tolerance::new();

    // Compute vertex centroid for inner/outer classification.
    let centroid = {
        let mut c = Vec3::new(0.0, 0.0, 0.0);
        let mut count = 0u32;
        for &fid in shell.faces() {
            let face = topo.face(fid).ok()?;
            let wire = topo.wire(face.outer_wire()).ok()?;
            for oe in wire.edges() {
                let e = topo.edge(oe.edge()).ok()?;
                let p = topo.vertex(e.start()).ok()?.point();
                c += Vec3::new(p.x(), p.y(), p.z());
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        #[allow(clippy::cast_precision_loss)]
        let inv = 1.0 / count as f64;
        Point3::new(c.x() * inv, c.y() * inv, c.z() * inv)
    };

    let mut outer_planes: Vec<(Vec3, f64)> = Vec::new();
    let mut inner_planes: Vec<(Vec3, f64)> = Vec::new();
    let mut outer_cylinders: Vec<(Point3, Vec3, f64, f64, f64)> = Vec::new();
    let mut inner_cylinders: Vec<(Point3, Vec3, f64, f64, f64)> = Vec::new();
    let mut outer_cones: Vec<(Point3, Vec3, f64, f64, f64, f64)> = Vec::new();
    let mut inner_cones: Vec<(Point3, Vec3, f64, f64, f64, f64)> = Vec::new();
    let mut cavity_corners: Vec<Point3> = Vec::new();
    let mut outer_rims: Vec<Vec<Point3>> = Vec::new();

    for &fid in shell.faces() {
        let face = topo.face(fid).ok()?;
        match face.surface() {
            FaceSurface::Plane { normal, d } => {
                let (n, dv) = if face.is_reversed() {
                    (-*normal, -*d)
                } else {
                    (*normal, *d)
                };
                let cv = Vec3::new(centroid.x(), centroid.y(), centroid.z());
                let signed_dist = n.dot(cv) - dv;
                let mut rim = Vec::new();
                for oe in topo.wire(face.outer_wire()).ok()?.edges() {
                    let edge = topo.edge(oe.edge()).ok()?;
                    let (a, b) = (
                        topo.vertex(edge.start()).ok()?.point(),
                        topo.vertex(edge.end()).ok()?.point(),
                    );
                    let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                    let middle = edge
                        .curve()
                        .evaluate_with_endpoints(f64::midpoint(t0, t1), a, b);
                    rim.extend([a, middle, b]);
                }
                if signed_dist < 0.0 {
                    outer_planes.push((n, dv));
                    outer_rims.push(rim);
                } else {
                    inner_planes.push((n, dv));
                    cavity_corners.append(&mut rim);
                }
            }
            FaceSurface::Cylinder(cyl) => {
                let origin = cyl.origin();
                let axis = cyl.axis();
                let r = cyl.radius();
                let origin_v = Vec3::new(origin.x(), origin.y(), origin.z());
                let wire = topo.wire(face.outer_wire()).ok()?;
                let (z_min, z_max) = wire_axial_extent(topo, wire, origin_v, axis)?;
                let diff = centroid - origin;
                let diff_v = Vec3::new(diff.x(), diff.y(), diff.z());
                let projected = axis * diff_v.dot(axis);
                let radial_dist = (diff_v - projected).length();
                // The centroid lying OUTSIDE this cylinder means it is a corner
                // fillet (or off-axis bore), not a body/cavity-bounding cylinder.
                // The `ConvexAnalytic` model intersects "inside every cylinder",
                // which cannot represent a rounded-rect prism (its centre is far
                // from each corner arc) — it would classify interior points as
                // Outside. Bail so `classify_point` falls back to the
                // geometrically-exact ray-cast classifier.
                if radial_dist > r + tol.linear {
                    return None;
                }
                if radial_dist < r {
                    outer_cylinders.push((origin, axis, r, z_min, z_max));
                } else {
                    inner_cylinders.push((origin, axis, r, z_min, z_max));
                }
            }
            FaceSurface::Cone(con) => {
                let apex = con.apex();
                let axis = con.axis();
                let apex_v = Vec3::new(apex.x(), apex.y(), apex.z());
                let wire = topo.wire(face.outer_wire()).ok()?;
                let (z_min, z_max, r_min, r_max) = wire_cone_extent(topo, wire, apex_v, axis)?;
                let diff = centroid - apex;
                let diff_v = Vec3::new(diff.x(), diff.y(), diff.z());
                let axial = diff_v.dot(axis);
                let dz = z_max - z_min;
                let t = if dz.abs() > tol.linear {
                    ((axial - z_min) / dz).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let expected_r = r_min + t * (r_max - r_min);
                let projected = axis * axial;
                let radial_dist = (diff_v - projected).length();
                // See the cylinder arm: a centroid outside this cone means a
                // corner-fillet/off-axis cone the ConvexAnalytic intersection
                // model can't represent — bail to ray-cast.
                if radial_dist > expected_r + tol.linear {
                    return None;
                }
                if radial_dist < expected_r {
                    outer_cones.push((apex, axis, z_min, z_max, r_min, r_max));
                } else {
                    inner_cones.push((apex, axis, z_min, z_max, r_min, r_max));
                }
            }
            // Neither model holds such a face: a dent it leaves would read as
            // material.
            FaceSurface::Sphere(_) | FaceSurface::Torus(_) | FaceSurface::Nurbs(_) => return None,
        }
    }

    // A box model is only valid when the plane set actually IS a box: every
    // plane axis-aligned, with at most one offset for each of the six ways a
    // plane can face. Plane soups from solids with extra features (e.g. an
    // oblique-walled hole cut through a cavity wall) would otherwise collapse
    // into a garbage box that misclassifies interior cavity points, poisoning
    // every subsequent boolean on the solid.
    //
    // The planes face out of the solid, so a cavity's face into the cavity.
    // A cavity can be open on a side, and has no bound there.
    let build_box = |planes: &[(Vec3, f64)], cavity: bool| -> Option<AnalyticClassifier> {
        if planes.len() < 4 {
            return None;
        }
        let mut bounds = [[None::<f64>; 2]; 3];
        for &(normal, d) in planes {
            let n = [normal.x(), normal.y(), normal.z()];
            let axis = axis_along(normal, &tol)?;
            let at = d / n[axis];
            let upper = (n[axis] > 0.0) != cavity;
            let bound = &mut bounds[axis][usize::from(upper)];
            if bound.is_some_and(|b| (b - at).abs() >= tol.linear) {
                return None;
            }
            *bound = Some(at);
        }
        let closed = |side: [Option<f64>; 2]| match side {
            [Some(lo), Some(hi)] => (lo < hi).then_some((lo, hi)),
            [Some(lo), None] if cavity => Some((lo, f64::INFINITY)),
            [None, Some(hi)] if cavity => Some((f64::NEG_INFINITY, hi)),
            [_, _] => None,
        };
        let [x, y, z] = bounds.map(closed);
        let (x, y, z) = (x?, y?, z?);
        Some(AnalyticClassifier::Box {
            min: Point3::new(x.0, y.0, z.0),
            max: Point3::new(x.1, y.1, z.1),
        })
    };

    // The same convexity guard as `try_build_convex_analytic`: every vertex
    // of the group's faces must satisfy the group's intersection model, or
    // the model does not describe that shell.
    let build_classifier = |planes: &[(Vec3, f64)],
                            cylinders: &[(Point3, Vec3, f64, f64, f64)],
                            cones: &[(Point3, Vec3, f64, f64, f64, f64)],
                            reversed: bool|
     -> Option<AnalyticClassifier> {
        if (!cylinders.is_empty() || !cones.is_empty()) && planes.len() >= 2 {
            for &fid in shell.faces() {
                let face = topo.face(fid).ok()?;
                if face.is_reversed() != reversed {
                    continue;
                }
                let wire = topo.wire(face.outer_wire()).ok()?;
                for oe in wire.edges() {
                    let edge = topo.edge(oe.edge()).ok()?;
                    let p = topo.vertex(edge.start()).ok()?.point();
                    if !convex_model_admits(
                        planes,
                        cylinders,
                        cones,
                        p,
                        tol.linear * 10.0,
                        tol.linear,
                    ) {
                        return None;
                    }
                }
            }
            Some(AnalyticClassifier::ConvexAnalytic {
                planes: planes.to_vec(),
                cylinders: cylinders.to_vec(),
                cones: cones.to_vec(),
            })
        } else {
            build_box(planes, reversed)
        }
    };

    let outer = build_classifier(&outer_planes, &outer_cylinders, &outer_cones, false)?;
    let inner = build_classifier(&inner_planes, &inner_cylinders, &inner_cones, true)?;
    // Two slots that meet leave faces past the box their planes bound. A wall
    // of the cavity that faces away from the centroid counts as an outer plane:
    // the box then runs on through the material behind that wall.
    if let AnalyticClassifier::Box { min, max } = &inner {
        let band = tol.linear * 10.0;
        let holds = |p: &Point3| {
            [
                (p.x(), min.x(), max.x()),
                (p.y(), min.y(), max.y()),
                (p.z(), min.z(), max.z()),
            ]
            .iter()
            .all(|&(c, lo, hi)| c >= lo - band && c <= hi + band)
        };
        if !cavity_corners.iter().all(holds) || outer_rims.iter().any(|r| r.iter().all(holds)) {
            return None;
        }
    }

    Some(AnalyticClassifier::Composite {
        outer: std::boxed::Box::new(outer),
        inner: std::boxed::Box::new(inner),
    })
}

// ---------------------------------------------------------------------------
// Wire geometry helpers
// ---------------------------------------------------------------------------

/// Points of `wire` and each one's height along `axis` from `origin`: the
/// edges' ends, and for a curved edge (an arc, an ellipse, a B-spline) points
/// along it, since such an edge can rise past both its ends (a hyperbola cut
/// across a cone's side by a plane along the axis has both ends on the base
/// rim and its crown far above them). Also returns how far apart in height
/// two neighbouring samples come at most, which bounds how far an arc or an
/// ellipse can reach past its highest and lowest samples, and the heights
/// the wire's B-spline edges keep within: those of their control points,
/// since samples even in a B-spline's parameter can miss its extremes.
fn wire_heights(
    topo: &Topology,
    wire: &brepkit_topology::wire::Wire,
    origin: Vec3,
    axis: Vec3,
) -> Option<WireHeights> {
    const SAMPLES: u32 = 64;
    let origin = Point3::new(origin.x(), origin.y(), origin.z());
    let at = |p: Point3| {
        let d = p - origin;
        let d = Vec3::new(d.x(), d.y(), d.z());
        (d.dot(axis), d)
    };
    let mut points = Vec::new();
    let mut step = 0.0_f64;
    let mut hull: Option<(f64, f64)> = None;
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let start = topo.vertex(edge.start()).ok()?.point();
        let end = topo.vertex(edge.end()).ok()?.point();
        points.push(at(start));
        points.push(at(end));
        if let EdgeCurve::NurbsCurve(curve) = edge.curve() {
            // A B-spline lies in its control points' hull only where its
            // weights are positive.
            if curve.weights().iter().any(|&w| w.is_nan() || w <= 0.0) {
                return None;
            }
            for &c in curve.control_points() {
                let h = at(c).0;
                hull = Some(hull.map_or((h, h), |(lo, hi)| (lo.min(h), hi.max(h))));
            }
        }
        if matches!(edge.curve(), EdgeCurve::Line) {
            continue;
        }
        let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
        let mut last = at(start).0;
        for k in 1..=SAMPLES {
            let t = t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES);
            let h = at(edge.curve().evaluate_with_endpoints(t, start, end));
            step = step.max((h.0 - last).abs());
            last = h.0;
            points.push(h);
        }
    }
    let finite = points.iter().all(|(z, _)| z.is_finite())
        && hull.is_none_or(|(lo, hi)| lo.is_finite() && hi.is_finite());
    (finite && !points.is_empty()).then_some(WireHeights { points, step, hull })
}

/// A wire's heights along an axis, as [`wire_heights`] reads them.
struct WireHeights {
    /// The points read, each with its height and its offset from the origin.
    points: Vec<(f64, Vec3)>,
    /// The largest change in height between two neighbouring samples.
    step: f64,
    /// The lowest and highest heights of the B-spline edges' control points.
    hull: Option<(f64, f64)>,
}

impl WireHeights {
    /// The heights the wire keeps within: its points' range, widened by the
    /// step and out to its B-spline edges' control points.
    fn reach(&self, z_min: f64, z_max: f64) -> (f64, f64) {
        let (lo, hi) = (z_min - self.step, z_max + self.step);
        self.hull
            .map_or((lo, hi), |(h_lo, h_hi)| (lo.min(h_lo), hi.max(h_hi)))
    }
}

fn wire_axial_extent(
    topo: &Topology,
    wire: &brepkit_topology::wire::Wire,
    origin: Vec3,
    axis: Vec3,
) -> Option<(f64, f64)> {
    let heights = wire_heights(topo, wire, origin, axis)?;
    let z_min = heights
        .points
        .iter()
        .map(|p| p.0)
        .fold(f64::INFINITY, f64::min);
    let z_max = heights
        .points
        .iter()
        .map(|p| p.0)
        .fold(f64::NEG_INFINITY, f64::max);
    // A cylinder's other faces bound it, so a range a little too long is
    // safe.
    Some(heights.reach(z_min, z_max))
}

/// Compute axial extent + radius range for a cone face's wire: its lowest
/// and highest heights from the apex along the axis, and the radii there.
/// The range is widened to where the wire can reach (see [`wire_heights`]),
/// the radii carried along the cone's slope with it, but never past the
/// apex, where that slope meets the axis: the range picks the cone's nappe,
/// and the face's other neighbours bound it. A range that cannot be carried
/// along a slope is refused.
fn wire_cone_extent(
    topo: &Topology,
    wire: &brepkit_topology::wire::Wire,
    apex: Vec3,
    axis: Vec3,
) -> Option<(f64, f64, f64, f64)> {
    let heights = wire_heights(topo, wire, apex, axis)?;
    let radius = |(z, d): (f64, Vec3)| (d - axis * z).length();
    let lowest = heights
        .points
        .iter()
        .copied()
        .min_by(|a, b| a.0.total_cmp(&b.0))?;
    let highest = heights
        .points
        .iter()
        .copied()
        .max_by(|a, b| a.0.total_cmp(&b.0))?;
    let (z_min, z_max) = (lowest.0, highest.0);
    let (r_min, r_max) = (radius(lowest), radius(highest));
    let (reach_lo, reach_hi) = heights.reach(z_min, z_max);
    let dz = z_max - z_min;
    if dz <= f64::EPSILON * (z_min.abs() + z_max.abs()) {
        let tol = Tolerance::new().linear;
        return (reach_lo >= z_min - tol && reach_hi <= z_max + tol)
            .then_some((z_min, z_max, r_min, r_max));
    }
    let slope = (r_max - r_min) / dz;
    let lo = if slope > 0.0 {
        reach_lo.max(z_min - r_min / slope)
    } else {
        reach_lo
    };
    let hi = if slope < 0.0 {
        reach_hi.min(z_max - r_max / slope)
    } else {
        reach_hi
    };
    Some((
        lo,
        hi,
        (r_min - slope * (z_min - lo)).max(0.0),
        (r_max + slope * (hi - z_max)).max(0.0),
    ))
}

#[cfg(test)]
mod square_cap_tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::Face;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    /// A cap of radius 100 whose plane leaves its height by 5e-5 at the rim,
    /// stored on a normal of unit length and on one a thousandth as long.
    #[test]
    fn a_tilted_cap_is_not_square_however_long_its_normal() {
        let axis = Vec3::new(0.0, 0.0, 1.0);
        for (tilt, length, square) in [
            (0.0_f64, 1.0, true),
            (5e-10, 1.0, true),
            (5e-7, 1.0, false),
            (5e-7, 1e-3, false),
        ] {
            let mut topo = Topology::new();
            let v = topo.add_vertex(Vertex::new(Point3::new(100.0, 0.0, 0.0), 1e-7));
            let edge = topo.add_edge(Edge::new(v, v, EdgeCurve::Line));
            let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap());
            let normal = Vec3::new(tilt.sin(), 0.0, tilt.cos()) * length;
            let cap = topo.add_face(Face::new(
                wire,
                vec![],
                FaceSurface::Plane { normal, d: 0.0 },
            ));
            assert_eq!(
                planes_square_to_axis(&topo, &[cap], axis, 100.0, 1e-7),
                square,
                "tilt {tilt}, normal of length {length}"
            );
        }
    }
}

#[cfg(test)]
mod composite_tests {
    use super::*;

    /// A block with a pocket open at the top, so that the pocket's box has no
    /// upper bound.
    #[test]
    fn a_pockets_wall_is_the_solids_boundary_and_its_mouth_is_not() {
        let solid = AnalyticClassifier::Composite {
            outer: std::boxed::Box::new(AnalyticClassifier::Box {
                min: Point3::new(0.0, 0.0, 0.0),
                max: Point3::new(10.0, 10.0, 10.0),
            }),
            inner: std::boxed::Box::new(AnalyticClassifier::Box {
                min: Point3::new(2.0, 2.0, 5.0),
                max: Point3::new(8.0, 8.0, f64::INFINITY),
            }),
        };
        for (at, want) in [
            ((1.0, 5.0, 7.0), FaceClass::Inside),
            ((5.0, 5.0, 7.0), FaceClass::Outside),
            ((2.0, 5.0, 7.0), FaceClass::On),
            ((5.0, 5.0, 5.0), FaceClass::On),
            ((0.0, 5.0, 7.0), FaceClass::On),
            ((1.0, 5.0, 10.0), FaceClass::On),
            ((2.0, 5.0, 10.0), FaceClass::On),
            ((5.0, 5.0, 10.0), FaceClass::Outside),
            ((11.0, 5.0, 7.0), FaceClass::Outside),
        ] {
            let point = Point3::new(at.0, at.1, at.2);
            assert_eq!(
                solid.classify(point, Tolerance::new()),
                Some(want),
                "at {at:?}"
            );
        }
    }
}

#[cfg(test)]
mod pipe_guard_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::CylindricalSurface;
    use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
    use brepkit_topology::face::Face;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    /// Build a single-corner solid: one cylinder lateral face (radius 4 at the
    /// origin, axis +Z, z in [0, 10]) plus top/bottom cap planes. When
    /// `far_corner` is true the cap wires also include a vertex at (80, 80)
    /// — far beyond the radius — modelling a corner FILLET (the cylinder is one
    /// rounded corner of a much larger prism, not a full bore). When false the
    /// cap wires stay within the radius (a genuine narrow pillar).
    fn make_corner_cyl_solid(topo: &mut Topology, far_corner: bool) -> SolidId {
        let r = 4.0;
        let z0 = 0.0;
        let z1 = 10.0;
        // Cylinder arc endpoints on the radius-r circle.
        let a_bot = topo.add_vertex(Vertex::new(Point3::new(r, 0.0, z0), 1e-7));
        let b_bot = topo.add_vertex(Vertex::new(Point3::new(0.0, r, z0), 1e-7));
        let a_top = topo.add_vertex(Vertex::new(Point3::new(r, 0.0, z1), 1e-7));
        let b_top = topo.add_vertex(Vertex::new(Point3::new(0.0, r, z1), 1e-7));
        // Optional far corner vertex (the rest of the prism).
        let far_bot = topo.add_vertex(Vertex::new(Point3::new(80.0, 80.0, z0), 1e-7));
        let far_top = topo.add_vertex(Vertex::new(Point3::new(80.0, 80.0, z1), 1e-7));

        let circ_bot =
            Circle3D::new(Point3::new(0.0, 0.0, z0), Vec3::new(0.0, 0.0, 1.0), r).unwrap();
        let circ_top =
            Circle3D::new(Point3::new(0.0, 0.0, z1), Vec3::new(0.0, 0.0, 1.0), r).unwrap();
        let arc_bot = topo.add_edge(Edge::new(a_bot, b_bot, EdgeCurve::Circle(circ_bot)));
        let arc_top = topo.add_edge(Edge::new(a_top, b_top, EdgeCurve::Circle(circ_top)));
        let seam_a = topo.add_edge(Edge::new(a_bot, a_top, EdgeCurve::Line));
        let seam_b = topo.add_edge(Edge::new(b_bot, b_top, EdgeCurve::Line));

        let cyl = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), r)
            .unwrap();
        let cyl_wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(arc_bot, true),
                    OrientedEdge::new(seam_b, true),
                    OrientedEdge::new(arc_top, false),
                    OrientedEdge::new(seam_a, false),
                ],
                true,
            )
            .unwrap(),
        );
        let cyl_face = topo.add_face(Face::new(cyl_wire, vec![], FaceSurface::Cylinder(cyl)));

        // Cap planes perpendicular to the axis. The outer wires carry the arc
        // endpoints and (optionally) the far corner vertex.
        let cap_wire = |topo: &mut Topology, va, vb, vfar| {
            let e_arc = topo.add_edge(Edge::new(va, vb, EdgeCurve::Line));
            if far_corner {
                let e1 = topo.add_edge(Edge::new(vb, vfar, EdgeCurve::Line));
                let e2 = topo.add_edge(Edge::new(vfar, va, EdgeCurve::Line));
                topo.add_wire(
                    Wire::new(
                        vec![
                            OrientedEdge::new(e_arc, true),
                            OrientedEdge::new(e1, true),
                            OrientedEdge::new(e2, true),
                        ],
                        true,
                    )
                    .unwrap(),
                )
            } else {
                let e_back = topo.add_edge(Edge::new(vb, va, EdgeCurve::Line));
                topo.add_wire(
                    Wire::new(
                        vec![
                            OrientedEdge::new(e_arc, true),
                            OrientedEdge::new(e_back, true),
                        ],
                        true,
                    )
                    .unwrap(),
                )
            }
        };
        let w_bot = cap_wire(topo, a_bot, b_bot, far_bot);
        let w_top = cap_wire(topo, a_top, b_top, far_top);
        let f_bot = topo.add_face(Face::new(
            w_bot,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, -1.0),
                d: -z0,
            },
        ));
        let f_top = topo.add_face(Face::new(
            w_top,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: z1,
            },
        ));

        let shell = topo.add_shell(Shell::new(vec![cyl_face, f_bot, f_top]).unwrap());
        topo.add_solid(Solid::new(shell, vec![]))
    }

    #[test]
    fn fillet_corner_cylinder_rejects_pipe_classifier() {
        let mut topo = Topology::new();
        let solid = make_corner_cyl_solid(&mut topo, true);
        // The cap wires reach (80,80), far beyond the radius-4 cylinder. A
        // `Cylinder` (pipe) classifier would call those points Outside, so the
        // pipe-validity guard must reject it and force ray-cast fallback.
        let c = try_build_analytic_classifier(&topo, solid);
        assert!(
            !matches!(c, Some(AnalyticClassifier::Cylinder { .. })),
            "fillet-corner cylinder must NOT build a pipe Cylinder classifier"
        );
    }

    /// A half cylinder of radius 4 about +Z, z in [0, 10], on the +x side:
    /// its lateral face, the flat side x = 0, and two caps.
    fn make_half_cylinder(topo: &mut Topology) -> SolidId {
        let (r, z0, z1) = (4.0, 0.0, 10.0);
        let a_bot = topo.add_vertex(Vertex::new(Point3::new(0.0, -r, z0), 1e-7));
        let b_bot = topo.add_vertex(Vertex::new(Point3::new(0.0, r, z0), 1e-7));
        let a_top = topo.add_vertex(Vertex::new(Point3::new(0.0, -r, z1), 1e-7));
        let b_top = topo.add_vertex(Vertex::new(Point3::new(0.0, r, z1), 1e-7));
        let circle = |z: f64| {
            EdgeCurve::Circle(
                Circle3D::new(Point3::new(0.0, 0.0, z), Vec3::new(0.0, 0.0, 1.0), r).unwrap(),
            )
        };
        let arc_bot = topo.add_edge(Edge::new(a_bot, b_bot, circle(z0)));
        let arc_top = topo.add_edge(Edge::new(a_top, b_top, circle(z1)));
        let seam_a = topo.add_edge(Edge::new(a_bot, a_top, EdgeCurve::Line));
        let seam_b = topo.add_edge(Edge::new(b_bot, b_top, EdgeCurve::Line));
        let chord_bot = topo.add_edge(Edge::new(b_bot, a_bot, EdgeCurve::Line));
        let chord_top = topo.add_edge(Edge::new(b_top, a_top, EdgeCurve::Line));
        let face = |topo: &mut Topology, edges: Vec<(EdgeId, bool)>, surface| {
            let wire = Wire::new(
                edges
                    .into_iter()
                    .map(|(e, fwd)| OrientedEdge::new(e, fwd))
                    .collect(),
                true,
            )
            .unwrap();
            let wire = topo.add_wire(wire);
            topo.add_face(Face::new(wire, vec![], surface))
        };
        let cyl = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), r)
            .unwrap();
        let lateral = face(
            topo,
            vec![
                (arc_bot, true),
                (seam_b, true),
                (arc_top, false),
                (seam_a, false),
            ],
            FaceSurface::Cylinder(cyl),
        );
        let side = face(
            topo,
            vec![
                (seam_a, true),
                (chord_top, false),
                (seam_b, false),
                (chord_bot, true),
            ],
            FaceSurface::Plane {
                normal: Vec3::new(-1.0, 0.0, 0.0),
                d: 0.0,
            },
        );
        let bottom = face(
            topo,
            vec![(arc_bot, false), (chord_bot, false)],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, -1.0),
                d: -z0,
            },
        );
        let top = face(
            topo,
            vec![(arc_top, true), (chord_top, true)],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: z1,
            },
        );
        let shell = topo.add_shell(Shell::new(vec![lateral, side, bottom, top]).unwrap());
        topo.add_solid(Solid::new(shell, vec![]))
    }

    #[test]
    fn a_half_cylinder_is_no_pipe() {
        let mut topo = Topology::new();
        let solid = make_half_cylinder(&mut topo);
        assert!(
            !matches!(
                try_build_analytic_classifier(&topo, solid),
                Some(AnalyticClassifier::Cylinder { .. })
            ),
            "a side wall along the axis cuts the pipe in half"
        );
        assert_ne!(
            classify_analytic(&topo, solid, Point3::new(-2.0, 0.0, 5.0)),
            Some(FaceClass::Inside),
            "a point across the flat side is outside the half"
        );
        assert_eq!(
            classify_analytic(&topo, solid, Point3::new(2.0, 0.0, 5.0)),
            Some(FaceClass::Inside)
        );
    }

    #[test]
    fn genuine_narrow_pillar_still_builds_cylinder_classifier() {
        let mut topo = Topology::new();
        let solid = make_corner_cyl_solid(&mut topo, false);
        // Every cap vertex lies on the radius-4 circle — the pipe model IS valid
        // here, so the guard must not over-fire.
        let c = try_build_analytic_classifier(&topo, solid);
        assert!(
            matches!(c, Some(AnalyticClassifier::Cylinder { .. })),
            "a genuine within-radius pillar should still build a Cylinder classifier; got {:?}",
            c.map(|_| "non-cylinder")
        );
    }

    /// A wire of a B-spline arch from (-1, 0, 0) to (1, 0, 0) rising to
    /// z = 10 at its crown and the line back: the arch a parabola as one
    /// rational quadratic span of weights 1, 1e6 and 1e12, the same curve
    /// as weights 1, 1, 1 run unevenly, nearly all of its parameter by its
    /// end. Samples spaced evenly in the parameter never reach the crown.
    fn unevenly_run_arch(topo: &mut Topology) -> brepkit_topology::wire::WireId {
        let (a, b) = (Point3::new(-1.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0));
        let arch = brepkit_math::nurbs::curve::NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![a, Point3::new(0.0, 0.0, 20.0), b],
            vec![1.0, 1e6, 1e12],
        )
        .unwrap();
        let crown = (0..=1000)
            .map(|k| arch.evaluate(f64::from(k) / 1000.0).z())
            .fold(0.0_f64, f64::max);
        assert!(crown < 1.0, "even samples reach {crown}");
        let va = topo.add_vertex(Vertex::new(a, 1e-7));
        let vb = topo.add_vertex(Vertex::new(b, 1e-7));
        let up = topo.add_edge(Edge::new(va, vb, EdgeCurve::NurbsCurve(arch)));
        let back = topo.add_edge(Edge::new(vb, va, EdgeCurve::Line));
        topo.add_wire(
            Wire::new(
                vec![OrientedEdge::new(up, true), OrientedEdge::new(back, true)],
                true,
            )
            .unwrap(),
        )
    }

    /// The arch's heights along z reach its crown at 10, though no even
    /// sample of its parameter does: a B-spline edge is bounded by its
    /// control points.
    #[test]
    fn a_wire_extent_reaches_the_crown_of_an_unevenly_run_spline() {
        let mut topo = Topology::new();
        let wire = unevenly_run_arch(&mut topo);
        let wire = topo.wire(wire).unwrap().clone();
        let origin = Vec3::new(0.0, 0.0, 0.0);
        let up = Vec3::new(0.0, 0.0, 1.0);
        let (lo, hi) = wire_axial_extent(&topo, &wire, origin, up).unwrap();
        assert!(lo <= 0.0 && hi >= 10.0, "{lo} to {hi}");
    }
}
