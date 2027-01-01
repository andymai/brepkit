// Walking engine infrastructure — used progressively as more blend paths are wired up.
#![allow(dead_code)]
//! Analytic fast paths for common surface pairs.
//!
//! Closed-form fillet and chamfer solutions for surface pairs that admit
//! axisymmetric or planar blend geometry. These bypass the walking engine
//! entirely, producing exact geometry 10–100× faster than Newton-Raphson
//! marching.
//!
//! # Coverage matrix
//!
//! Each pair below has fast paths for both fillet and chamfer (unless
//! noted), handling all four convex/concave combinations via per-face
//! `signed_offset_i ∈ {+1, −1}`:
//!
//! | Pair                           | Blend surface           | Axis-alignment requirement      |
//! |--------------------------------|-------------------------|---------------------------------|
//! | Plane × Plane                  | Cylinder (fillet) / Plane (chamfer) | none — dihedral edge       |
//! | Plane × {Cylinder, Cone, Sphere} | Torus (fillet) / Cone (chamfer) | other surface's axis ⟂ plate     |
//! | Plane × Cylinder (fillet only) | Cylinder                | cyl axis parallel to the plate  |
//! | Sphere × {Cylinder, Cone}      | Torus (fillet) / Cone (chamfer) | sphere centre on cyl/cone axis line |
//! | Sphere × Sphere                | Torus (fillet) / Cone (chamfer) | none — axis is line C1→C2 by construction |
//! | Cylinder × Cylinder (parallel axes) | Cylinder (fillet) / Plane (chamfer) | parallel cyl axes, intersecting   |
//! | Cone × Cone (coaxial)          | Torus (fillet) / Cone (chamfer) | shared axis line, β1 ≠ β2         |
//!
//! # Fallthrough configurations
//!
//! Each helper returns `Ok(None)` when its preconditions don't hold,
//! so the walker takes over. Common reasons to fall through:
//!   - Required axis alignment fails (e.g. sphere centre off the
//!     cylinder axis, cone axes not coincident, cyl axes not parallel)
//!   - Pair has no closed-form blend at all (Cyl × Cone in any
//!     orientation, perpendicular cyl × cyl, non-coaxial cone × cone)
//!   - Helper-specific guards (degenerate spine, spindle torus,
//!     `r ≥ R_s` for concave-sphere, etc. — see each helper's docs)
//!   - Surface variant not yet wired analytically (Torus, NURBS)
//!
//! Roughly 80% of real-world fillets fit one of the analytic pairs, so
//! these fast paths are high-impact optimizations.

use brepkit_math::curves2d::{Curve2D, Line2D};
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::surfaces::CylindricalSurface;
use brepkit_math::traits::ParametricSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::{FaceId, FaceSurface};

use crate::BlendError;
use crate::section::CircSection;
use crate::spine::Spine;
use crate::stripe::{Stripe, StripeResult};

/// Linear tolerance for "essentially zero" guards in analytic helpers.
///
/// 1e-9 is tighter than `Tolerance::default().linear` (= 1e-7, the
/// vertex-tolerance default) — appropriate here because we're checking
/// whether floating-point intermediates have collapsed to zero (e.g.
/// `r_p_sq <= ANALYTIC_TOL_LIN²` flags a degenerate spine), not whether
/// two coordinates are "geometrically equal" up to vertex tol.
const ANALYTIC_TOL_LIN: f64 = 1e-9;

/// Dimensionless tolerance for parallelism / perpendicularity checks in
/// analytic helpers, used in `1 − |cos θ|` form (dot products of unit
/// vectors) and `|sin θ|` form (cross-product magnitudes).
///
/// The naming parallels `ANALYTIC_TOL_LIN` for grep-ability, but the
/// unit is dimensionless, NOT radians. The effective angular gate
/// depends on which form the check uses:
///   - `dot.abs() < 1.0 − ANALYTIC_TOL_ANG` (most common): for unit
///     vectors with `cos θ ≈ 1 − θ²/2`, the threshold corresponds to
///     `θ ≈ √(2 · ANALYTIC_TOL_ANG) ≈ 4.5e-5 rad ≈ 9 arcseconds`.
///   - `cross(a, b).length() > ANALYTIC_TOL_ANG`: this is `|sin θ|`,
///     so the threshold is `θ ≈ ANALYTIC_TOL_ANG ≈ 5.7e-8°` directly.
///
/// 1e-9 was chosen to match the `ANALYTIC_TOL_LIN` floating-point-noise
/// scale in the same helpers, NOT to mirror `Tolerance::default().angular
/// = 1e-12`. A blend pair beyond either gate is no longer axis-aligned
/// in a way that admits a closed-form solution.
const ANALYTIC_TOL_ANG: f64 = 1e-9;

/// The turn about a circle of `radius` whose chord is `d`: a chamfer's
/// distance along a curved face, as the walked chamfer and the chamfer
/// chains measure it (its legs are straight). `None` when `d` reaches past
/// the diameter.
fn chord_turn(d: f64, radius: f64) -> Option<f64> {
    let half = 0.5 * d / radius;
    (half.is_finite() && half < 1.0).then(|| 2.0 * half.asin())
}

/// Result of an analytic fillet/chamfer computation.
///
/// Contains the blend surface and contact geometry, but not yet
/// integrated into topology (no new edges created at this stage).
pub struct AnalyticResult {
    /// The blend surface (cylinder for plane-plane fillet, plane for chamfer).
    pub surface: FaceSurface,
    /// 3D contact curve on face 1.
    pub contact1: NurbsCurve,
    /// 3D contact curve on face 2.
    pub contact2: NurbsCurve,
    /// PCurve on face 1 (UV-space).
    pub pcurve1: Curve2D,
    /// PCurve on face 2 (UV-space).
    pub pcurve2: Curve2D,
    /// Cross-sections at spine start and end.
    pub sections: Vec<CircSection>,
}

/// Try to compute a fillet analytically for two surfaces.
///
/// Returns `Some(StripeResult)` if the surface pair has a closed-form solution,
/// `None` otherwise (caller should fall back to the walking engine).
///
/// # Errors
/// Returns `BlendError` if topology lookups or math operations fail.
#[allow(clippy::too_many_arguments)]
pub fn try_analytic_fillet(
    surf1: &FaceSurface,
    surf2: &FaceSurface,
    spine: &Spine,
    topo: &Topology,
    radius: f64,
    face1: FaceId,
    face2: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    match (surf1, surf2) {
        (FaceSurface::Plane { normal: n1, d: d1 }, FaceSurface::Plane { normal: n2, d: d2 }) => {
            // The cylinder runs along the edge, which has to be where the
            // planes meet: a round resting on a face the edge does not lie
            // on (past a switch of support over a crease) is walked.
            for s in [0.0, spine.length()] {
                let p = spine.evaluate(topo, s)?;
                let p = Vec3::new(p.x(), p.y(), p.z());
                if (n1.dot(p) - d1).abs().max((n2.dot(p) - d2).abs()) > 1e-2 * radius {
                    return Ok(None);
                }
            }
            let result = plane_plane_fillet(spine, topo, *n1, *n2, radius, face1, face2)?;
            Ok(Some(result))
        }
        (FaceSurface::Plane { normal, d }, FaceSurface::Cylinder(cyl)) => {
            match plane_cylinder_fillet(*normal, *d, cyl, spine, topo, radius, face1, face2)? {
                Some(result) => Ok(Some(result)),
                None => {
                    plane_cylinder_ruling_fillet(*normal, cyl, spine, topo, radius, face1, face2)
                }
            }
        }
        (FaceSurface::Cylinder(cyl), FaceSurface::Plane { normal, d }) => {
            // Plane is on side 2; swap to keep the analytic helper's argument
            // order canonical (plane first), and remember to swap the
            // resulting Stripe's face/pcurve/contact assignments.
            let mut result =
                match plane_cylinder_fillet(*normal, *d, cyl, spine, topo, radius, face2, face1)? {
                    Some(result) => Some(result),
                    None => plane_cylinder_ruling_fillet(
                        *normal, cyl, spine, topo, radius, face2, face1,
                    )?,
                };
            if let Some(ref mut r) = result {
                swap_stripe_sides(r);
            }
            Ok(result)
        }
        (FaceSurface::Plane { normal, d }, FaceSurface::Cone(cone)) => {
            plane_cone_fillet(*normal, *d, cone, spine, topo, radius, face1, face2)
        }
        (FaceSurface::Cone(cone), FaceSurface::Plane { normal, d }) => {
            let mut result =
                plane_cone_fillet(*normal, *d, cone, spine, topo, radius, face2, face1)?;
            if let Some(ref mut r) = result {
                swap_stripe_sides(r);
            }
            Ok(result)
        }
        (FaceSurface::Plane { normal, d }, FaceSurface::Sphere(sph)) => {
            plane_sphere_fillet(*normal, *d, sph, spine, topo, radius, face1, face2)
        }
        (FaceSurface::Sphere(sph), FaceSurface::Plane { normal, d }) => {
            let mut result =
                plane_sphere_fillet(*normal, *d, sph, spine, topo, radius, face2, face1)?;
            if let Some(ref mut r) = result {
                swap_stripe_sides(r);
            }
            Ok(result)
        }
        (FaceSurface::Sphere(s1), FaceSurface::Sphere(s2)) => {
            sphere_sphere_fillet(s1, s2, spine, topo, radius, face1, face2)
        }
        (FaceSurface::Cylinder(cyl), FaceSurface::Sphere(sph)) => {
            let mut result = sphere_cylinder_fillet(sph, cyl, spine, topo, radius, face2, face1)?;
            if let Some(ref mut r) = result {
                swap_stripe_sides(r);
            }
            Ok(result)
        }
        (FaceSurface::Sphere(sph), FaceSurface::Cylinder(cyl)) => {
            sphere_cylinder_fillet(sph, cyl, spine, topo, radius, face1, face2)
        }
        (FaceSurface::Sphere(sph), FaceSurface::Cone(cone)) => {
            sphere_cone_fillet(sph, cone, spine, topo, radius, face1, face2)
        }
        (FaceSurface::Cone(cone), FaceSurface::Sphere(sph)) => {
            let mut result = sphere_cone_fillet(sph, cone, spine, topo, radius, face2, face1)?;
            if let Some(ref mut r) = result {
                swap_stripe_sides(r);
            }
            Ok(result)
        }
        (FaceSurface::Cylinder(c1), FaceSurface::Cylinder(c2)) => {
            cylinder_cylinder_fillet(c1, c2, spine, topo, radius, face1, face2)
        }
        (FaceSurface::Cone(co1), FaceSurface::Cone(co2)) => {
            cone_cone_coaxial_fillet(co1, co2, spine, topo, radius, face1, face2)
        }
        // Pairs without an analytic path → walker fallback. Enumerated
        // exhaustively (matching `try_analytic_chamfer`) so adding a new
        // `FaceSurface` variant produces a compile error at this site
        // rather than silently routing through the walker.
        (
            FaceSurface::Plane { .. }
            | FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_)
            | FaceSurface::Nurbs(_),
            FaceSurface::Torus(_) | FaceSurface::Nurbs(_),
        )
        | (
            FaceSurface::Cylinder(_) | FaceSurface::Cone(_),
            FaceSurface::Cylinder(_) | FaceSurface::Cone(_),
        )
        | (
            FaceSurface::Torus(_) | FaceSurface::Nurbs(_),
            FaceSurface::Plane { .. }
            | FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Sphere(_),
        ) => Ok(None),
    }
}

/// Swap face1↔face2, pcurve1↔pcurve2, contact1↔contact2, and section.p1↔p2,
/// uv1↔uv2 in a `StripeResult`. Used when the analytic helper is called with
/// the canonical "plane first" ordering but the dispatcher saw the pair
/// reversed; the caller-facing `face1`/`face2` must reflect the original
/// ordering, not the helper's internal one.
fn swap_stripe_sides(r: &mut StripeResult) {
    std::mem::swap(&mut r.stripe.face1, &mut r.stripe.face2);
    std::mem::swap(&mut r.stripe.pcurve1, &mut r.stripe.pcurve2);
    std::mem::swap(&mut r.stripe.contact1, &mut r.stripe.contact2);
    for s in &mut r.stripe.sections {
        std::mem::swap(&mut s.p1, &mut s.p2);
        std::mem::swap(&mut s.uv1, &mut s.uv2);
    }
}

/// Try to compute a chamfer analytically for two surfaces.
///
/// Returns `Some(StripeResult)` if the surface pair has a closed-form solution,
/// `None` otherwise (caller should fall back to the walking engine).
///
/// # Errors
/// Returns `BlendError` if topology lookups or math operations fail.
#[allow(clippy::too_many_arguments)]
pub fn try_analytic_chamfer(
    surf1: &FaceSurface,
    surf2: &FaceSurface,
    spine: &Spine,
    topo: &Topology,
    d1: f64,
    d2: f64,
    face1: FaceId,
    face2: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    match (surf1, surf2) {
        (
            FaceSurface::Plane {
                normal: n1,
                d: _dd1,
            },
            FaceSurface::Plane {
                normal: n2,
                d: _dd2,
            },
        ) => {
            let result = plane_plane_chamfer(spine, topo, *n1, *n2, d1, d2, face1, face2)?;
            Ok(Some(result))
        }
        (FaceSurface::Plane { normal, d }, FaceSurface::Cylinder(cyl)) => {
            plane_cylinder_chamfer(*normal, *d, cyl, spine, topo, d1, d2, face1, face2)
        }
        (FaceSurface::Cylinder(cyl), FaceSurface::Plane { normal, d }) => {
            // Plane on side 2: swap d1↔d2 (so they refer to the right surface
            // in the canonical helper ordering) and swap result sides back.
            let mut result =
                plane_cylinder_chamfer(*normal, *d, cyl, spine, topo, d2, d1, face2, face1)?;
            if let Some(ref mut r) = result {
                swap_stripe_sides(r);
            }
            Ok(result)
        }
        (FaceSurface::Plane { normal, d }, FaceSurface::Cone(cone)) => {
            plane_cone_chamfer(*normal, *d, cone, spine, topo, d1, d2, face1, face2)
        }
        (FaceSurface::Cone(cone), FaceSurface::Plane { normal, d }) => {
            let mut result =
                plane_cone_chamfer(*normal, *d, cone, spine, topo, d2, d1, face2, face1)?;
            if let Some(ref mut r) = result {
                swap_stripe_sides(r);
            }
            Ok(result)
        }
        (FaceSurface::Plane { normal, d }, FaceSurface::Sphere(sph)) => {
            plane_sphere_chamfer(*normal, *d, sph, spine, topo, d1, d2, face1, face2)
        }
        (FaceSurface::Sphere(sph), FaceSurface::Plane { normal, d }) => {
            let mut result =
                plane_sphere_chamfer(*normal, *d, sph, spine, topo, d2, d1, face2, face1)?;
            if let Some(ref mut r) = result {
                swap_stripe_sides(r);
            }
            Ok(result)
        }
        (FaceSurface::Sphere(s1), FaceSurface::Sphere(s2)) => {
            sphere_sphere_chamfer(s1, s2, spine, topo, d1, d2, face1, face2)
        }
        (FaceSurface::Sphere(sph), FaceSurface::Cylinder(cyl)) => {
            sphere_cylinder_chamfer(sph, cyl, spine, topo, d1, d2, face1, face2)
        }
        (FaceSurface::Cylinder(cyl), FaceSurface::Sphere(sph)) => {
            let mut result = sphere_cylinder_chamfer(sph, cyl, spine, topo, d2, d1, face2, face1)?;
            if let Some(ref mut r) = result {
                swap_stripe_sides(r);
            }
            Ok(result)
        }
        (FaceSurface::Sphere(sph), FaceSurface::Cone(cone)) => {
            sphere_cone_chamfer(sph, cone, spine, topo, d1, d2, face1, face2)
        }
        (FaceSurface::Cone(cone), FaceSurface::Sphere(sph)) => {
            let mut result = sphere_cone_chamfer(sph, cone, spine, topo, d2, d1, face2, face1)?;
            if let Some(ref mut r) = result {
                swap_stripe_sides(r);
            }
            Ok(result)
        }
        (FaceSurface::Cylinder(c1), FaceSurface::Cylinder(c2)) => {
            cylinder_cylinder_chamfer(c1, c2, spine, topo, d1, d2, face1, face2)
        }
        (FaceSurface::Cone(co1), FaceSurface::Cone(co2)) => {
            cone_cone_coaxial_chamfer(co1, co2, spine, topo, d1, d2, face1, face2)
        }
        (
            FaceSurface::Plane { .. }
            | FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_)
            | FaceSurface::Nurbs(_),
            FaceSurface::Torus(_) | FaceSurface::Nurbs(_),
        )
        | (
            FaceSurface::Cylinder(_) | FaceSurface::Cone(_),
            FaceSurface::Cylinder(_) | FaceSurface::Cone(_),
        )
        | (
            FaceSurface::Torus(_) | FaceSurface::Nurbs(_),
            FaceSurface::Plane { .. }
            | FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Sphere(_),
        ) => Ok(None),
    }
}

/// Make a degree-1 NURBS line between two 3D points.
pub fn nurbs_line(p0: Point3, p1: Point3) -> Result<NurbsCurve, BlendError> {
    let curve = NurbsCurve::new(1, vec![0.0, 0.0, 1.0, 1.0], vec![p0, p1], vec![1.0, 1.0])?;
    Ok(curve)
}

/// Half-angle of the material wedge between two planes, from their inward
/// normals: `(pi - angle_between_normals) / 2`. The fillet centre sits at
/// `r / sin(half)` up the bisector and the contacts at `r / tan(half)` from
/// the edge. Halving the normal angle instead coincides with this only at a
/// 90-degree dihedral (both give 45) and explodes near tangency: a 178.9-deg
/// ridge has a wedge half-angle of 89.45 deg (contacts ~r*0.01 from the
/// edge), not 0.55 deg (contacts 100*r away).
fn dihedral_half_angle(n1: Vec3, n2: Vec3) -> f64 {
    let cos_angle = n1.dot(n2).clamp(-1.0, 1.0);
    (std::f64::consts::PI - cos_angle.acos()) / 2.0
}

/// Compute the section plane basis from two plane normals and spine tangent.
///
/// Returns `(bisector, cross_dir)` where bisector points from edge toward
/// fillet center and `cross_dir` is perpendicular to both in the section plane.
fn section_basis(n1: Vec3, n2: Vec3, spine_tangent: Vec3) -> (Vec3, Vec3) {
    let bisector_raw = n1 + n2;
    let bisector = bisector_raw.normalize().unwrap_or_else(|_| {
        // Normals are antiparallel (180 deg) — use cross product with tangent
        spine_tangent.cross(n1)
    });

    let cross_dir_raw = spine_tangent.cross(bisector);
    let cross_dir = cross_dir_raw
        .normalize()
        .unwrap_or(Vec3::new(0.0, 0.0, 1.0));

    (bisector, cross_dir)
}

/// Compute the direction from edge toward contact point on a plane.
///
/// This is the component of the bisector projected onto the plane surface,
/// pointing away from the edge toward where the fillet touches the plane.
fn compute_contact_direction(normal: Vec3, bisector: Vec3) -> Vec3 {
    let proj = bisector - normal * bisector.dot(normal);
    proj.normalize().unwrap_or(bisector)
}

/// Compute the midpoint of two 3D points.
fn midpoint_3d(a: Point3, b: Point3) -> Point3 {
    Point3::new(
        f64::midpoint(a.x(), b.x()),
        f64::midpoint(a.y(), b.y()),
        f64::midpoint(a.z(), b.z()),
    )
}

/// Fillet between two planes: the result is a cylindrical surface.
///
/// # Geometry
///
/// Given two planes meeting at a straight edge:
/// - The fillet surface is a cylinder whose axis is parallel to the edge
/// - The cylinder radius equals the fillet radius
/// - The center is offset from the edge along the angle bisector
/// - Contact lines are straight lines on each plane
///
/// # Errors
/// Returns `BlendError` if topology lookups or math operations fail.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
/// Signed extent of `face`'s vertices against another plane's inward normal
/// `n_other`, measured from the spine point `p`. The extreme-magnitude vertex
/// is the witness: positive means the face reaches into the material side of
/// the other plane (convex edge), negative means the void side (concave).
pub fn material_side_witness(
    topo: &Topology,
    face: FaceId,
    n_other: Vec3,
    p: Point3,
) -> Result<f64, BlendError> {
    let f = topo.face(face)?;
    let mut wires = vec![f.outer_wire()];
    wires.extend(f.inner_wires().iter().copied());
    let mut extreme = 0.0_f64;
    for wid in wires {
        for oe in topo.wire(wid)?.edges() {
            let e = topo.edge(oe.edge())?;
            for vid in [e.start(), e.end()] {
                let s = n_other.dot(topo.vertex(vid)?.point() - p);
                if s.abs() > extreme.abs() {
                    extreme = s;
                }
            }
        }
    }
    Ok(extreme)
}

/// How far a straight edge's end may stand off the line its two planes meet
/// in for the round to follow that line: a file's vertex stands off its edges
/// by up to its tolerance, and the edge, drawn between its vertices, with it.
const VERTEX_OFF_PLANES: f64 = 1e-4;

/// `point`, an end of the edge the plane faces `f1` and `f2` share, moved
/// square on to the line they meet in. As it was where it lies on both
/// already, stands farther off than a file's tolerance, or a face is not a
/// plane.
fn onto_both_planes(
    topo: &Topology,
    f1: FaceId,
    f2: FaceId,
    point: Point3,
) -> Result<Point3, BlendError> {
    let (FaceSurface::Plane { normal: n1, d: d1 }, FaceSurface::Plane { normal: n2, d: d2 }) =
        (topo.face(f1)?.surface(), topo.face(f2)?.surface())
    else {
        return Ok(point);
    };
    let to = Vec3::new(point.x(), point.y(), point.z());
    let (off1, off2) = (d1 - n1.dot(to), d2 - n2.dot(to));
    if off1.abs().max(off2.abs()) <= 1e-9 {
        return Ok(point);
    }
    let (a, b, c) = (n1.dot(*n1), n1.dot(*n2), n2.dot(*n2));
    let det = a * c - b * b;
    if det <= 1e-12 * a * c {
        return Ok(point);
    }
    let shift = *n1 * ((off1 * c - off2 * b) / det) + *n2 * ((off2 * a - off1 * b) / det);
    Ok(if shift.length() <= VERTEX_OFF_PLANES {
        point + shift
    } else {
        point
    })
}

fn plane_plane_fillet(
    spine: &Spine,
    topo: &Topology,
    n1: Vec3,
    n2: Vec3,
    radius: f64,
    face1: FaceId,
    face2: FaceId,
) -> Result<StripeResult, BlendError> {
    let (from, to) = (
        spine.evaluate(topo, 0.0)?,
        spine.evaluate(topo, spine.length())?,
    );
    // Rounds between planes that end at one vertex meet there, each where the
    // others do; and one end moved without the other would turn the round.
    let end = |point: Point3| {
        if spine.on_faces() == [true, true] {
            onto_both_planes(topo, face1, face2, point)
        } else {
            Ok(point)
        }
    };
    let (p_start, p_end) = (end(from)?, end(to)?);
    // Not read again off a line left as it was.
    let tangent = if p_start == from && p_end == to {
        spine.tangent(topo, 0.0)?
    } else {
        crate::spine::note_allowance();
        (p_end - p_start).normalize()?
    };

    let half_angle = dihedral_half_angle(n1, n2);
    let sin_half = half_angle.sin();
    let cos_half = half_angle.cos();

    // Guard against degenerate cases (parallel or antiparallel normals)
    if sin_half.abs() < 1e-10 {
        return Err(BlendError::Math(brepkit_math::MathError::ZeroVector));
    }

    let (bisector, _cross_dir) = section_basis(n1, n2, tangent);

    // The inward normals alone cannot distinguish a convex edge from a
    // concave (notch) one — both wedges share the same bounding planes.
    // The tie-breaker is which side of the other plane each face runs to
    // from the edge: a convex neighbour face lies on the material (inward)
    // side of the other plane, a concave one on the void side. On a concave
    // edge the fillet centre and contacts sit up the OUTWARD bisector, and
    // the in-plane contact projections then follow the real walls instead of
    // their extensions. The side is read at the edge, across it into the
    // face: a wide face notched at the edge (a wall running on past a step)
    // can reach the other plane's far side elsewhere. Where no wire of the
    // face runs along the spine's edge, the face's farthest vertex decides.
    let side = |face: FaceId, n_other: Vec3| -> Result<f64, BlendError> {
        match spine.edges().first() {
            Some(&edge) => match crate::builder_utils::into_face_from_edge(topo, face, edge)? {
                Some(into_face) => Ok(into_face.dot(n_other)),
                None => material_side_witness(topo, face, n_other, p_start),
            },
            None => material_side_witness(topo, face, n_other, p_start),
        }
    };
    let w1 = side(face1, n2)?;
    let w2 = side(face2, n1)?;
    let bisector = if w1 < -ANALYTIC_TOL_LIN && w2 < -ANALYTIC_TOL_LIN {
        -bisector
    } else {
        bisector
    };

    let center_offset = radius / sin_half;

    let cyl_origin = p_start + bisector * center_offset;
    let cyl_axis = tangent;

    let cylinder = CylindricalSurface::new(cyl_origin, cyl_axis, radius)?;

    // The contact point on each plane is at distance R/tan(half_angle) from the edge.
    let contact_offset = radius * cos_half / sin_half; // = R / tan(half_angle)

    let contact_dir1 = compute_contact_direction(n1, bisector);
    let contact_dir2 = compute_contact_direction(n2, bisector);

    let c1_start = p_start + contact_dir1 * contact_offset;
    let c1_end = p_end + contact_dir1 * contact_offset;
    let c2_start = p_start + contact_dir2 * contact_offset;
    let c2_end = p_end + contact_dir2 * contact_offset;
    let contact1 = nurbs_line(c1_start, c1_end)?;
    let contact2 = nurbs_line(c2_start, c2_end)?;

    let pcurve1 = {
        let adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(n1, 0.0);
        let (u0, v0) = adapter.project_point(c1_start);
        let (u1, v1) = adapter.project_point(c1_end);
        Curve2D::Line(Line2D::new(
            brepkit_math::vec::Point2::new(u0, v0),
            brepkit_math::vec::Vec2::new(u1 - u0, v1 - v0),
        )?)
    };
    let pcurve2 = {
        let adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(n2, 0.0);
        let (u0, v0) = adapter.project_point(c2_start);
        let (u1, v1) = adapter.project_point(c2_end);
        Curve2D::Line(Line2D::new(
            brepkit_math::vec::Point2::new(u0, v0),
            brepkit_math::vec::Vec2::new(u1 - u0, v1 - v0),
        )?)
    };

    let section_start = CircSection {
        p1: c1_start,
        p2: c2_start,
        center: cyl_origin,
        radius,
        uv1: (0.0, 0.0),
        uv2: (0.0, 0.0),
        t: 0.0,
    };
    let cyl_end = p_end + bisector * center_offset;
    let section_end = CircSection {
        p1: c1_end,
        p2: c2_end,
        center: cyl_end,
        radius,
        uv1: (1.0, 0.0),
        uv2: (1.0, 0.0),
        t: 1.0,
    };

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Cylinder(cylinder),
        pcurve1,
        pcurve2,
        contact1,
        contact2,
        face1,
        face2,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };

    Ok(StripeResult {
        stripe,
        new_edges: Vec::new(),
    })
}

/// A round between two planes as the cylinder through the ball centres
/// `c_start` and `c_end` (at the spine's start and end), each ball touching
/// both planes; `n1` and `n2` are the planes' outward normals. For a round
/// whose spine is not where the planes meet (it rests past a switch of
/// support on a face its edge does not lie on).
///
/// # Errors
///
/// Geometry.
#[allow(clippy::too_many_arguments)]
pub fn plane_plane_fillet_between(
    spine: &Spine,
    n1: Vec3,
    n2: Vec3,
    c_start: Point3,
    c_end: Point3,
    radius: f64,
    face1: FaceId,
    face2: FaceId,
) -> Result<StripeResult, BlendError> {
    let axis = (c_end - c_start).normalize()?;
    let cylinder = CylindricalSurface::new(c_start, axis, radius)?;
    let (c1_start, c1_end) = (c_start + n1 * radius, c_end + n1 * radius);
    let (c2_start, c2_end) = (c_start + n2 * radius, c_end + n2 * radius);
    let pcurve = |n: Vec3, a: Point3, b: Point3| -> Result<Curve2D, BlendError> {
        let adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(-n, 0.0);
        let (u0, v0) = adapter.project_point(a);
        let (u1, v1) = adapter.project_point(b);
        Ok(Curve2D::Line(Line2D::new(
            brepkit_math::vec::Point2::new(u0, v0),
            brepkit_math::vec::Vec2::new(u1 - u0, v1 - v0),
        )?))
    };
    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Cylinder(cylinder),
        pcurve1: pcurve(n1, c1_start, c1_end)?,
        pcurve2: pcurve(n2, c2_start, c2_end)?,
        contact1: nurbs_line(c1_start, c1_end)?,
        contact2: nurbs_line(c2_start, c2_end)?,
        face1,
        face2,
        beyond: Default::default(),
        sections: vec![
            CircSection {
                p1: c1_start,
                p2: c2_start,
                center: c_start,
                radius,
                uv1: (0.0, 0.0),
                uv2: (0.0, 0.0),
                t: 0.0,
            },
            CircSection {
                p1: c1_end,
                p2: c2_end,
                center: c_end,
                radius,
                uv1: (1.0, 0.0),
                uv2: (1.0, 0.0),
                t: 1.0,
            },
        ],
    };
    Ok(StripeResult {
        stripe,
        new_edges: Vec::new(),
    })
}

/// Chamfer between two planes: the result is a flat ruled surface (plane).
///
/// # Geometry
///
/// Given two planes meeting at an edge with chamfer distances d1, d2:
/// - The chamfer surface is a plane connecting two lines
/// - Line 1 is at distance d1 from the edge on plane 1
/// - Line 2 is at distance d2 from the edge on plane 2
///
/// # Errors
/// Returns `BlendError` if topology lookups or math operations fail.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn plane_plane_chamfer(
    spine: &Spine,
    topo: &Topology,
    n1: Vec3,
    n2: Vec3,
    d1: f64,
    d2: f64,
    face1: FaceId,
    face2: FaceId,
) -> Result<StripeResult, BlendError> {
    let p_start = spine.evaluate(topo, 0.0)?;
    let p_end = spine.evaluate(topo, spine.length())?;
    let tangent = spine.tangent(topo, 0.0)?;

    let (bisector, _cross_dir) = section_basis(n1, n2, tangent);

    // Material-oriented contact directions: the bisector projection points
    // INTO each face's material only on a CONVEX edge — on a concave edge it
    // flips onto the faces' extensions, placing the contacts on the external
    // tangent branch (a 0.02 chamfer on a reflex notch grew the solid by
    // 6.7%). The exact, convexity-independent direction is the left of the
    // face's wire along the edge about the plane's own normal, which a
    // reversed face's wire winds about too (a pocket's wall); the bisector
    // projection remains the fallback when the spine edge is not found in a
    // face's wires.
    let into = |face: FaceId, normal: Vec3| -> Result<Vec3, BlendError> {
        let side = match spine.edges().first() {
            Some(&edge) => crate::builder_utils::into_face_from_edge(topo, face, edge)?,
            None => None,
        };
        Ok(side.unwrap_or_else(|| compute_contact_direction(normal, bisector)))
    };
    let contact_dir1 = into(face1, n1)?;
    let contact_dir2 = into(face2, n2)?;

    let c1_start = p_start + contact_dir1 * d1;
    let c1_end = p_end + contact_dir1 * d1;
    let c2_start = p_start + contact_dir2 * d2;
    let c2_end = p_end + contact_dir2 * d2;

    let contact1 = nurbs_line(c1_start, c1_end)?;
    let contact2 = nurbs_line(c2_start, c2_end)?;

    // The chamfer surface is a plane through the two contact lines.
    // Its normal is perpendicular to both the spine tangent and the line
    // connecting corresponding contact points.
    let chamfer_span = c2_start - c1_start;
    let chamfer_normal_raw = tangent.cross(chamfer_span);
    let chamfer_normal = chamfer_normal_raw
        .normalize()
        .map_err(|_| BlendError::Math(brepkit_math::MathError::ZeroVector))?;

    let chamfer_d = chamfer_normal.dot(Vec3::new(c1_start.x(), c1_start.y(), c1_start.z()));

    let pcurve1 = {
        let adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(n1, 0.0);
        let (u0, v0) = adapter.project_point(c1_start);
        let (u1, v1) = adapter.project_point(c1_end);
        Curve2D::Line(Line2D::new(
            brepkit_math::vec::Point2::new(u0, v0),
            brepkit_math::vec::Vec2::new(u1 - u0, v1 - v0),
        )?)
    };
    let pcurve2 = {
        let adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(n2, 0.0);
        let (u0, v0) = adapter.project_point(c2_start);
        let (u1, v1) = adapter.project_point(c2_end);
        Curve2D::Line(Line2D::new(
            brepkit_math::vec::Point2::new(u0, v0),
            brepkit_math::vec::Vec2::new(u1 - u0, v1 - v0),
        )?)
    };

    let midpoint_start = midpoint_3d(c1_start, c2_start);
    let midpoint_end = midpoint_3d(c1_end, c2_end);
    let chamfer_radius = (c1_start - c2_start).length() / 2.0;

    let section_start = CircSection {
        p1: c1_start,
        p2: c2_start,
        center: midpoint_start,
        radius: chamfer_radius,
        uv1: (0.0, 0.0),
        uv2: (0.0, 0.0),
        t: 0.0,
    };
    let section_end = CircSection {
        p1: c1_end,
        p2: c2_end,
        center: midpoint_end,
        radius: chamfer_radius,
        uv1: (1.0, 0.0),
        uv2: (1.0, 0.0),
        t: 1.0,
    };

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Plane {
            normal: chamfer_normal,
            d: chamfer_d,
        },
        pcurve1,
        pcurve2,
        contact1,
        contact2,
        face1,
        face2,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };

    Ok(StripeResult {
        stripe,
        new_edges: Vec::new(),
    })
}

/// Fillet between a plane and a cylinder whose axis is parallel to the
/// plane normal.
///
/// Returns `Some(StripeResult)` with an exact toroidal blend surface for a
/// convex post on a plate, a concave hole through a plate, and a bounded-disc
/// rim. A post and a hole both contact a larger plane outside the spine, so
/// their torus major radius is `r_c + r`. A bounded disc is the only inward
/// case, with `major = r_c - r`.
///
/// The axial placement follows the material side. A hole and a bounded rim
/// move one radius along `n_p_inward`; a post moves along `-n_p_inward`.
/// This keeps the plane contact inside the support face instead of placing a
/// hole fillet's contact circle in the void.
///
/// A cylinder whose axis is parallel to the plane meets it on straight
/// lines; `plane_cylinder_side_fillet` rounds those.
///
/// Returns `None` (walker fallback) when the cylinder axis is neither
/// parallel to the plane normal nor to the plane, the spine is too short or
/// degenerate, or the requested radius reaches `r_c`. A bounded rim at
/// `r >= r_c / 2` is a spindle torus; the quarter tube the blend uses lies
/// outside the major radius, clear of the self-intersection.
///
/// # Errors
///
/// Returns `BlendError` if topology lookups fail.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn plane_cylinder_fillet(
    n_p_inward: Vec3,
    d_plane: f64,
    cyl: &brepkit_math::surfaces::CylindricalSurface,
    spine: &Spine,
    topo: &Topology,
    radius: f64,
    face_plane: FaceId,
    face_cyl: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ToroidalSurface;

    let tol_ang = ANALYTIC_TOL_ANG;
    let tol_lin = ANALYTIC_TOL_LIN;

    // 1) Cylinder axis must be parallel (up to sign) to the inward plane
    //    normal — this is the perpendicular plane-cylinder case. An axis
    //    parallel to the plane meets it on straight lines instead.
    let axis_c = cyl.axis();
    let n_dot = axis_c.dot(n_p_inward);
    if n_dot.abs() <= tol_ang {
        return plane_cylinder_side_fillet(
            n_p_inward, d_plane, cyl, spine, topo, radius, face_plane, face_cyl,
        );
    }
    if n_dot.abs() < 1.0 - tol_ang {
        return Ok(None);
    }

    // 2) The ball rolls in the wedge between the plate and the wall where
    //    they meet. The plane face says which side of the cylinder the plate
    //    lies on: inside the rim (a rod's end disc, a tube's mouth, a round
    //    pocket's floor, the floor of a prism whose outline runs along part
    //    of the cylinder), where the plate contact moves to `r_c - r`, or
    //    outside it (a post on a plate, a bore through one), where it moves
    //    to `r_c + r`. The cylinder face's `reversed` flag says which side of
    //    the wall the material lies on: away from the axis when reversed.
    let reversed = topo.face(face_cyl)?.is_reversed();
    let r_c = cyl.radius();
    let inside = match plane_inside_cylinder(topo, face_plane, n_p_inward, cyl, spine)? {
        Some(inside) => inside,
        // A bore's wall keeps the plate it passes through outside the rim.
        None if reversed => false,
        None => return Ok(None),
    };

    // 3) Only a plate inside the rim contracts toward the axis, to a spindle
    // torus once `r >= r_c / 2`. Every case keeps `r < r_c`.
    let inward = inside;
    let max_radius = r_c;
    if radius <= tol_lin || radius >= max_radius {
        return Ok(None);
    }

    // 4) Project the cylinder origin onto the plane along axis_c. The
    // projection lands on the spine plane and on the cylinder axis line.
    let o_c = cyl.origin();
    let step = d_plane - n_p_inward.dot(Vec3::new(o_c.x(), o_c.y(), o_c.z()));
    let p_axis_on_plane = o_c + n_p_inward * step;

    // 5) Torus placement. The ball sits one radius off the plate on the side
    // the wall lies on: the plate's material side at a convex rim (a rod's
    // end, a bore's mouth), which is when exactly one of `inside` and
    // `reversed` holds, and its air side at a concave one (a post's foot, a
    // round pocket's floor).
    let z_axis_dir = if inside == reversed {
        -n_p_inward
    } else {
        n_p_inward
    };
    // 6) Spine must span an arc to be useful. `Spine::from_single_edge`
    //    measures CHORD length, which is zero for a closed-circle spine
    //    (start vertex == end vertex), so we detect closure by walking the
    //    spine's first edge directly.
    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };

    // The wall contact must land on the wall, short of its far boundary; a
    // closed rim's may land on the boundary itself (a wall exactly a radius
    // high, which the rim's rebuild then drops), to a file's digits.
    let reach = wall_reach(topo, face_cyl, p_axis_on_plane, z_axis_dir)?;
    let on_far_rim = is_closed_spine && (radius - reach).abs() <= 1e-6 * r_c.max(1.0);
    if radius >= reach - tol_lin && !on_far_rim {
        return Ok(None);
    }
    let torus_center = p_axis_on_plane + z_axis_dir * radius;
    let major_radius = if inward { r_c - radius } else { r_c + radius };
    let minor_radius = radius;
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }

    // 7) Build the torus. Use the `with_axis_and_ref_dir` constructor so the
    //    torus inherits a u=0 reference direction matching the cylinder
    //    frame — this lets us derive (u, v) parameters for sections cleanly.
    let cyl_x = cyl.x_axis();
    let torus = ToroidalSurface::with_axis_and_ref_dir(
        torus_center,
        major_radius,
        minor_radius,
        axis_c,
        cyl_x,
    )?;

    // 8) Spine endpoints in 3D and corresponding cylinder u-parameters.
    //    For a closed spine (full revolution) we span [u_start, u_start + 2π]
    //    regardless of where the projection lands. Otherwise we disambiguate
    //    the seam so u_end > u_start when the spine sweeps CCW.
    let p_spine_start = spine.evaluate(topo, 0.0)?;
    let u_start = ParametricSurface::project_point(cyl, p_spine_start).0;
    let u_end = if is_closed_spine {
        u_start + 2.0 * std::f64::consts::PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let u_end_raw = ParametricSurface::project_point(cyl, p_spine_end).0;
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        let u_mid = ParametricSurface::project_point(cyl, p_spine_mid).0;
        arc_span_end(u_start, u_mid, u_end_raw)
    };

    // 9) 3D contact curves.
    //    - On the plane: a circle of radius `major` (= `r_c ± r`) around the
    //      cylinder axis on the spine plane.
    //    - On the cylinder: a circle of radius `r_c` at axial offset `r` along
    //      `z_axis_dir` (the height of the ball trajectory above the plane).
    let contact_plane_circle = brepkit_math::curves::Circle3D::with_axes(
        p_axis_on_plane,
        axis_c,
        major_radius,
        cyl_x,
        cyl.y_axis(),
    )?;
    let contact_cyl_center = p_axis_on_plane + z_axis_dir * radius;
    let contact_cyl_circle = brepkit_math::curves::Circle3D::with_axes(
        contact_cyl_center,
        axis_c,
        r_c,
        cyl_x,
        cyl.y_axis(),
    )?;

    // Convert to arc NURBS over [u_start, u_end].
    let contact_plane = circle_arc_to_nurbs(&contact_plane_circle, u_start, u_end)?;
    let contact_cyl = circle_arc_to_nurbs(&contact_cyl_circle, u_start, u_end)?;

    // 10) PCurves.
    //     - On the plane (face_plane): use PlaneAdapter so UV matches what
    //       the rest of the fillet pipeline expects for plane faces.
    //     - On the cylinder (face_cyl): contact runs at constant axial
    //       offset (v = `radius`, i.e. the height above the plane along the
    //       cylinder's v parameter). PCurve is a horizontal Line2D in (u, v)
    //       UV-space spanning u_start → u_end at v = `r`.
    let v_cyl = cyl_v_at_point(cyl, contact_cyl_center);
    let plane_adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(n_p_inward, d_plane);

    // The plane contact is always an arc on a circle (the rolling-ball
    // trajectory at z=0), so represent the pcurve as `Curve2D::Circle` in
    // the plane's local frame. A line-segment pcurve would zero out for the
    // closed-spine case (start and end project to the same point).
    let pcurve_plane = {
        let (cu, cv) = plane_adapter.project_point(p_axis_on_plane);
        Curve2D::Circle(brepkit_math::curves2d::Circle2D::new(
            brepkit_math::vec::Point2::new(cu, cv),
            major_radius,
        )?)
    };
    let pcurve_cyl = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_start, v_cyl),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    // 11) Cross-sections at the spine endpoints. `uv1` is the plane contact
    //     in the PlaneAdapter local frame; `uv2` is the cylinder contact in
    //     `(u, v)` cylinder UV. The plane has no native UV — we use the same
    //     adapter as `pcurve_plane` so any downstream consumer gets a
    //     consistent local-frame pair instead of zeros or cylinder coords.
    let p_plane_at = |u: f64| contact_plane_circle.evaluate(u);
    let p_cyl_at = |u: f64| contact_cyl_circle.evaluate(u);
    let center_at = |u: f64| {
        // Ball trajectory: same circle as `contact_plane_circle` but lifted
        // to the height of the cylinder contact (axial offset `r`).
        contact_plane_circle.evaluate(u) + z_axis_dir * radius
    };
    let plane_uv_at = |u: f64| plane_adapter.project_point(p_plane_at(u));
    let section_start = CircSection {
        p1: p_plane_at(u_start),
        p2: p_cyl_at(u_start),
        center: center_at(u_start),
        radius,
        uv1: plane_uv_at(u_start),
        uv2: (u_start, v_cyl),
        t: 0.0,
    };
    let section_end = CircSection {
        p1: p_plane_at(u_end),
        p2: p_cyl_at(u_end),
        center: center_at(u_end),
        radius,
        uv1: plane_uv_at(u_end),
        uv2: (u_end, v_cyl),
        t: 1.0,
    };

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Torus(torus),
        pcurve1: pcurve_plane,
        pcurve2: pcurve_cyl,
        contact1: contact_plane,
        contact2: contact_cyl,
        face1: face_plane,
        face2: face_cyl,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Fillet along a straight line where a plane meets a cylinder whose axis
/// is parallel to the plane.
///
/// The ball's centre runs along a line parallel to the axis, so the blend is
/// a cylinder of the fillet radius. In the section across the axis, the
/// ball sits in the wedge between the two faces at the edge, convex or
/// concave: one radius off the plate on the side the wall runs to, and one
/// radius off the wall on the side the plate runs to, `r_c + r` from the
/// axis where the plate runs away from it and `r_c - r` where the plate
/// runs toward it. Of the two such centres, the ball's is on the edge's
/// side of the plane through the axis square to the plate.
///
/// Returns `None` (walker fallback) when the spine is not a straight line
/// along the axis on both surfaces, a face does not hold the spine's edge,
/// the plate is tangent to the wall at the edge, or no ball of the radius
/// fits the wedge.
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or curve construction fail.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn plane_cylinder_side_fillet(
    n_p_inward: Vec3,
    d_plane: f64,
    cyl: &CylindricalSurface,
    spine: &Spine,
    topo: &Topology,
    radius: f64,
    face_plane: FaceId,
    face_cyl: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    let tol_lin = ANALYTIC_TOL_LIN;
    let tol_ang = ANALYTIC_TOL_ANG;
    let r_c = cyl.radius();
    if radius <= tol_lin {
        return Ok(None);
    }
    let Some(&spine_edge) = spine.edges().first() else {
        return Ok(None);
    };
    let first = topo.edge(spine_edge)?;
    let spine_len = spine.length();
    if first.start() == first.end() || spine_len < tol_lin {
        return Ok(None);
    }

    // The spine is the line where the two surfaces meet: along the axis,
    // with its ends and middle on both.
    let axis = cyl.axis();
    let tangent = spine.tangent(topo, 0.0)?;
    if tangent.dot(axis).abs() < 1.0 - tol_ang {
        return Ok(None);
    }
    let along = if tangent.dot(axis) > 0.0 { axis } else { -axis };
    let o = cyl.origin();
    let off_axis = |p: Point3| {
        let v = p - o;
        v - axis * axis.dot(v)
    };
    let height = |p: Point3| n_p_inward.dot(Vec3::new(p.x(), p.y(), p.z())) - d_plane;
    let p_start = spine.evaluate(topo, 0.0)?;
    let p_end = spine.evaluate(topo, spine_len)?;
    let match_tol = tol_lin * 1e3 * r_c.max(10.0);
    for p in [p_start, spine.evaluate(topo, 0.5 * spine_len)?, p_end] {
        if height(p).abs() > match_tol
            || (off_axis(p).length() - r_c).abs() > match_tol
            || (off_axis(p) - off_axis(p_start)).length() > match_tol
        {
            return Ok(None);
        }
    }

    // Which way each face runs from the edge, square to it.
    let (Some(into_plate), Some(into_wall)) = (
        crate::builder_utils::into_face_from_edge(topo, face_plane, spine_edge)?,
        crate::builder_utils::into_face_from_edge(topo, face_cyl, spine_edge)?,
    ) else {
        return Ok(None);
    };
    let out = off_axis(p_start).normalize()?;
    let plate_away = into_plate.dot(out);
    let wall_side = into_wall.dot(n_p_inward);
    if plate_away.abs() <= tol_lin || wall_side.abs() <= tol_lin {
        return Ok(None);
    }

    // Section coordinates about the axis: `h` along the plate's inward
    // normal, `t` along the plate square to the axis.
    let across = axis.cross(n_p_inward).normalize()?;
    let h_plate = d_plane - n_p_inward.dot(Vec3::new(o.x(), o.y(), o.z()));
    let t_edge = across.dot(p_start - o);
    let h_ball = if wall_side > 0.0 {
        h_plate + radius
    } else {
        h_plate - radius
    };
    let q = if plate_away > 0.0 {
        r_c + radius
    } else {
        r_c - radius
    };
    let t_sq = q * q - h_ball * h_ball;
    if q <= tol_lin || t_sq <= tol_lin * tol_lin || t_edge.abs() <= tol_lin {
        return Ok(None);
    }
    let t_ball = t_edge.signum() * t_sq.sqrt();
    let at = |h: f64, t: f64, axial: f64| o + n_p_inward * h + across * t + axis * axial;
    let axial_start = axis.dot(p_start - o);
    let axial_end = axis.dot(p_end - o);
    let to_wall = r_c / q;
    let centre_start = at(h_ball, t_ball, axial_start);
    let centre_end = at(h_ball, t_ball, axial_end);
    let c1_start = at(h_plate, t_ball, axial_start);
    let c1_end = at(h_plate, t_ball, axial_end);
    let c2_start = at(h_ball * to_wall, t_ball * to_wall, axial_start);
    let c2_end = at(h_ball * to_wall, t_ball * to_wall, axial_end);
    // Both contacts lie on their faces' sides of the edge.
    if (c1_start - p_start).dot(into_plate) <= 0.0 || (c2_start - p_start).dot(into_wall) <= 0.0 {
        return Ok(None);
    }

    let fillet_cyl = CylindricalSurface::new(centre_start, along, radius)?;
    let contact1 = nurbs_line(c1_start, c1_end)?;
    let contact2 = nurbs_line(c2_start, c2_end)?;

    let plane_adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(n_p_inward, d_plane);
    let uv1_start = plane_adapter.project_point(c1_start);
    let uv1_end = plane_adapter.project_point(c1_end);
    let pcurve1 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(uv1_start.0, uv1_start.1),
        brepkit_math::vec::Vec2::new(uv1_end.0 - uv1_start.0, uv1_end.1 - uv1_start.1),
    )?);
    let u2 = ParametricSurface::project_point(cyl, c2_start).0;
    let v2_start = cyl_v_at_point(cyl, c2_start);
    let v2_end = cyl_v_at_point(cyl, c2_end);
    let pcurve2 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u2, v2_start),
        brepkit_math::vec::Vec2::new(0.0, v2_end - v2_start),
    )?);

    let section_start = CircSection {
        p1: c1_start,
        p2: c2_start,
        center: centre_start,
        radius,
        uv1: uv1_start,
        uv2: (u2, v2_start),
        t: 0.0,
    };
    let section_end = CircSection {
        p1: c1_end,
        p2: c2_end,
        center: centre_end,
        radius,
        uv1: uv1_end,
        uv2: (u2, v2_end),
        t: 1.0,
    };

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Cylinder(fillet_cyl),
        pcurve1,
        pcurve2,
        contact1,
        contact2,
        face1: face_plane,
        face2: face_cyl,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Fillet between a plane and a cylinder meeting along one of its rulings
/// (the plane parallel to the axis, cutting the wall): the result is a
/// cylinder of the fillet's radius about a line parallel to the axis.
///
/// In the section square to the axis the plane is a line and the wall a
/// circle. The ball's centre is the point at `radius` from both, on their
/// material side for a convex edge or their void side for a concave one:
/// the meet, nearest the edge, of the line offset by `radius` and the circle
/// offset to `R -/+ radius`. Returns `None` for any other pose, or when the
/// contacts would not land on both faces (the walker then takes the edge).
///
/// # Errors
/// Returns `BlendError` if topology lookups or math operations fail.
#[allow(clippy::too_many_arguments)]
fn plane_cylinder_ruling_fillet(
    n_p_inward: Vec3,
    cyl: &CylindricalSurface,
    spine: &Spine,
    topo: &Topology,
    radius: f64,
    face_plane: FaceId,
    face_cyl: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    // A plane off parallel to the axis meets the wall in an ellipse, along
    // which no cylinder band rolls: over a long wall a band laid along its
    // chord stands off the wall. The walker takes it.
    const PARALLEL_TOL: f64 = ANALYTIC_TOL_ANG;
    let axis = cyl.axis();
    if spine.is_closed() || spine.edges().len() != 1 || n_p_inward.dot(axis).abs() > PARALLEL_TOL {
        return Ok(None);
    }
    let p_start = spine.evaluate(topo, 0.0)?;
    let p_end = spine.evaluate(topo, spine.length())?;
    let run = p_end - p_start;
    let length = run.length();
    if length <= ANALYTIC_TOL_LIN || run.cross(axis).length() > PARALLEL_TOL * length {
        return Ok(None);
    }
    let tangent = run * (1.0 / length);
    let radial = |point: Point3| {
        let offset = point - cyl.origin();
        offset - axis * offset.dot(axis)
    };
    let Ok(outward) = radial(p_start).normalize() else {
        return Ok(None);
    };
    // Where the plane face lies off the edge, and the wall's material side
    // there: a convex edge's plane face reaches into the wall's material.
    // A face's wire winds about its surface's normal, reversed or not, so
    // the face lies on the wire's left about that normal.
    let edge = spine.edges()[0];
    let Some(into_plane) = crate::builder_utils::into_face_from_edge(topo, face_plane, edge)?
    else {
        return Ok(None);
    };
    let cylinder_reversed = topo.face(face_cyl)?.is_reversed();
    let wall_inward = if cylinder_reversed { outward } else { -outward };
    let side = if into_plane.dot(wall_inward) > 0.0 {
        1.0
    } else {
        -1.0
    };
    let offset_radius = if cylinder_reversed {
        cyl.radius() + side * radius
    } else {
        cyl.radius() - side * radius
    };
    if offset_radius <= ANALYTIC_TOL_LIN {
        return Ok(None);
    }
    // The offset plane through the edge, walked along `across`, meets the
    // offset circle where `t^2 + 2 t b + c = 0`.
    let across = axis.cross(n_p_inward).normalize()?;
    let base = radial(p_start + n_p_inward * (side * radius));
    let b = base.dot(across);
    let c = base.dot(base) - offset_radius * offset_radius;
    let discriminant = b * b - c;
    if discriminant < 0.0 {
        return Ok(None);
    }
    let root = discriminant.sqrt();
    let t = if (-b + root).abs() <= (-b - root).abs() {
        -b + root
    } else {
        -b - root
    };
    let centre_offset = n_p_inward * (side * radius) + across * t;
    let at = |point: Point3| {
        let centre = point + centre_offset;
        let plane_contact = centre - n_p_inward * (side * radius);
        let towards = radial(centre).normalize().unwrap_or(outward);
        let wall_contact = centre + towards * (cyl.radius() - radial(centre).length());
        (centre, plane_contact, wall_contact)
    };
    let (centre_start, plane_start, wall_start) = at(p_start);
    let (centre_end, plane_end, wall_end) = at(p_end);
    // Each contact must lie off the edge on its own face's side.
    if (plane_start - p_start).dot(into_plane) <= 0.0 {
        return Ok(None);
    }
    let Some(into_wall) = crate::builder_utils::into_face_from_edge(topo, face_cyl, edge)? else {
        return Ok(None);
    };
    if (wall_start - p_start).dot(into_wall) <= 0.0 {
        return Ok(None);
    }

    let band = CylindricalSurface::new(centre_start, tangent, radius)?;
    let pcurve_plane = {
        let adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(n_p_inward, 0.0);
        let (u0, v0) = adapter.project_point(plane_start);
        let (u1, v1) = adapter.project_point(plane_end);
        Curve2D::Line(Line2D::new(
            brepkit_math::vec::Point2::new(u0, v0),
            brepkit_math::vec::Vec2::new(u1 - u0, v1 - v0),
        )?)
    };
    let pcurve_wall = {
        let (u0, v0) = ParametricSurface::project_point(cyl, wall_start);
        let (_, v1) = ParametricSurface::project_point(cyl, wall_end);
        Curve2D::Line(Line2D::new(
            brepkit_math::vec::Point2::new(u0, v0),
            brepkit_math::vec::Vec2::new(0.0, v1 - v0),
        )?)
    };
    let section = |p1: Point3, p2: Point3, center: Point3, t: f64| CircSection {
        p1,
        p2,
        center,
        radius,
        uv1: (t, 0.0),
        uv2: (t, 0.0),
        t,
    };
    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Cylinder(band),
        pcurve1: pcurve_plane,
        pcurve2: pcurve_wall,
        contact1: nurbs_line(plane_start, plane_end)?,
        contact2: nurbs_line(wall_start, wall_end)?,
        face1: face_plane,
        face2: face_cyl,
        beyond: Default::default(),
        sections: vec![
            section(plane_start, wall_start, centre_start, 0.0),
            section(plane_end, wall_end, centre_end, 1.0),
        ],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Whether the plane face lies inside the cylinder where the two meet: a
/// short step from the spine's middle toward the axis lands on the face and
/// the same step away from it does not. `None` when neither or both do.
fn plane_inside_cylinder(
    topo: &Topology,
    face_plane: FaceId,
    n_p_inward: Vec3,
    cyl: &brepkit_math::surfaces::CylindricalSurface,
    spine: &Spine,
) -> Result<Option<bool>, BlendError> {
    plane_inside_rim(
        topo,
        face_plane,
        n_p_inward,
        (cyl.origin(), cyl.axis()),
        spine,
        cyl.radius(),
    )
}

/// Whether the plane face lies inside the rim, toward the axis, where it
/// meets a wall turned about `axis` (a point and a direction) along the
/// spine; `None` when it does not clearly lie on one side.
fn plane_inside_rim(
    topo: &Topology,
    face_plane: FaceId,
    n_p_inward: Vec3,
    axis: (Point3, Vec3),
    spine: &Spine,
    rim_radius: f64,
) -> Result<Option<bool>, BlendError> {
    let mid = spine.evaluate(topo, 0.5 * spine.length())?;
    let (origin, axis) = axis;
    let from_axis = mid - origin;
    let Ok(out) = (from_axis - axis * axis.dot(from_axis)).normalize() else {
        return Ok(None);
    };
    let Ok(across) = n_p_inward.cross(out).normalize() else {
        return Ok(None);
    };
    let Some(region) = brepkit_topology::planar::face_region_2d(
        topo,
        face_plane,
        mid,
        out,
        across,
        ANALYTIC_TOL_LIN,
    )?
    else {
        return Ok(None);
    };
    let step = rim_radius * 1e-3;
    let on_face =
        |x: f64| region.contains_clear(brepkit_math::vec::Point2::new(x, 0.0), step * 0.5);
    Ok(match (on_face(-step), on_face(step)) {
        (true, false) => Some(true),
        (false, true) => Some(false),
        _ => None,
    })
}

/// Recover the cylinder's axial v-parameter for a 3D point known to lie on
/// the cylinder lateral.
fn cyl_v_at_point(cyl: &brepkit_math::surfaces::CylindricalSurface, p: Point3) -> f64 {
    let axis = cyl.axis();
    let to_p = p - cyl.origin();
    axis.dot(to_p)
}

/// Chamfer between a plane and a cylinder whose axis is parallel to the
/// plane normal, for the convex bottom-rim case.
///
/// `d1` is the chamfer distance on the plane (radially inward from the
/// spine on the plate face); `d2` is the distance on the cylinder lateral
/// (axially into the material from the spine).
///
/// # Geometry
///
/// The chamfer surface is a frustum of a cone:
///   - axis = cylinder axis (the cone's `+axis_c` direction points toward
///     the cylinder material; `v` grows from apex into the material);
///   - half-angle `α = atan2(d1, d2)` (45° for symmetric `d1 = d2`),
///   - apex on the cylinder axis, axial offset `(r_c - d1)·d2/d1` away
///     from the cylinder material (in the empty-wedge half-space — i.e.
///     opposite to the cylinder body relative to the plate);
///   - contact 1 on the plate: circle at radial `r_c - d1`, on the plate;
///   - contact 2 on the cylinder lateral: circle at radial `r_c`, axially
///     offset `+d2` into the material.
///
/// Both contacts are circles around the cylinder axis. The chamfer face
/// connects them with a flat cone (ruled surface).
///
/// Returns `None` (walker fallback) when:
///   - the cylinder axis isn't parallel to the plane normal,
///   - the cylinder face is reversed (concave / hole),
///   - either chamfer distance is non-positive or `d1 >= r_c` (would
///     pass through the cylinder axis), or
///   - the spine is too short.
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn plane_cylinder_chamfer(
    n_p_inward: Vec3,
    d_plane: f64,
    cyl: &brepkit_math::surfaces::CylindricalSurface,
    spine: &Spine,
    topo: &Topology,
    d1: f64,
    d2: f64,
    face_plane: FaceId,
    face_cyl: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ConicalSurface;
    use std::f64::consts::PI;

    let tol_ang = ANALYTIC_TOL_ANG;
    let tol_lin = ANALYTIC_TOL_LIN;

    // 1) Cylinder axis must be parallel (up to sign) to the inward plane
    //    normal — perpendicular plane-cylinder configuration.
    let axis_c = cyl.axis();
    let n_dot = axis_c.dot(n_p_inward);
    if n_dot.abs() < 1.0 - tol_ang {
        return Ok(None);
    }

    // 2) Detect convex ("post on plate") vs concave ("hole through plate")
    //    via the cylinder face's `reversed` flag, mirroring the fillet
    //    path. The geometry differs only in a single signed factor.
    let concave = topo.face(face_cyl)?.is_reversed();
    let signed_offset: f64 = if concave { -1.0 } else { 1.0 };

    // 3) Both distances must be positive. The convex case additionally
    //    requires `d1 < r_c` (so the plate-side contact at radial
    //    `r_c − d1` doesn't pass through the cylinder axis); the concave
    //    case has no upper bound from the cylinder geometry since plate
    //    contact lives at `r_c + d1` (always outside the spine).
    let r_c = cyl.radius();
    if d1 <= tol_lin || d2 <= tol_lin {
        return Ok(None);
    }
    if !concave && d1 >= r_c {
        return Ok(None);
    }

    // 4) Project the cylinder origin onto the plate.
    let o_c = cyl.origin();
    let step = d_plane - n_p_inward.dot(Vec3::new(o_c.x(), o_c.y(), o_c.z()));
    let p_axis_on_plane = o_c + n_p_inward * step;

    // 5) The chamfer dispatcher does NOT apply `orient_plane_surface`, so
    //    `n_p_inward` here is the face's raw geometric outward normal.
    //    Material lives on `-n_p_inward` for both convex AND concave cases,
    //    so the cylinder-side contact (at axial offset `d2 along
    //    -n_p_inward`) is built identically. The chamfer cone's apex
    //    sits in the `−ẑ` direction in absolute coords for *both* cases,
    //    but expressed relative to `n_p_inward` it differs:
    //      * Convex (`s = +1`): apex direction = `+n_p_inward` (the
    //        empty-wedge side, where the rolling-ball-equivalent lives).
    //      * Concave (`s = -1`): apex direction = `-n_p_inward` (the
    //        material side; the cone *opens* upward through the plate
    //        toward the empty wedge inside the hole).
    //    We bake this into a single `apex_dir = s · n_p_inward` factor.
    let axis_toward_material = -n_p_inward;

    // 6) Spine: detect closed-circle case so we can spin a full 2π.
    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }

    // 7) Build the chamfer cone. brepkit's `ConicalSurface` measures
    //    `half_angle` from the AXIS to the generator, so the radial
    //    component per unit v is `cos(β)` and the axial is `sin(β)`.
    //    Generator slope `dr/dz = cos β / sin β = cot β`, matching our
    //    generator's `d1/d2` ratio (same in both cases — the sign of
    //    Δr and Δz both flip together going from convex to concave).
    //    So `β = atan2(d2, d1)` for either case.
    let half_angle = d2.atan2(d1);
    // Plate-side contact radius:
    //   - convex (s = +1): r_c − d1 (inside the spine, into post material)
    //   - concave (s = −1): r_c + d1 (outside the spine, into surrounding
    //     plate material around the hole)
    let plate_contact_radius = r_c - signed_offset * d1;
    // Apex magnitude (always positive): plate_contact_radius · d2 / d1.
    // The factor (r_c − s·d1) is exactly `plate_contact_radius`, so the
    // formula is uniform across cases.
    let apex_offset = plate_contact_radius * d2 / d1;
    let apex_dir = n_p_inward * signed_offset;
    let apex_pos = p_axis_on_plane + apex_dir * apex_offset;
    // Cone opens in the opposite direction from the apex so v grows from
    // apex through the plate toward (in convex) or past (in concave) the
    // cylinder material side.
    let cone_axis = -apex_dir;
    let cyl_x = cyl.x_axis();
    let cone = ConicalSurface::with_ref_dir(apex_pos, cone_axis, half_angle, cyl_x)?;

    // 8) 3D contact curves: both are circles around the cylinder axis.
    let cone_y = cyl.y_axis();
    let contact_plane_circle = brepkit_math::curves::Circle3D::with_axes(
        p_axis_on_plane,
        axis_c,
        plate_contact_radius,
        cyl_x,
        cone_y,
    )?;
    let cyl_contact_center = p_axis_on_plane + axis_toward_material * d2;
    let contact_cyl_circle =
        brepkit_math::curves::Circle3D::with_axes(cyl_contact_center, axis_c, r_c, cyl_x, cone_y)?;

    // 9) Spine angular range, derived from the cylinder's u-parameter
    //    projection of the endpoints.
    let p_spine_start = spine.evaluate(topo, 0.0)?;
    let u_start = ParametricSurface::project_point(cyl, p_spine_start).0;
    let u_end = if is_closed_spine {
        u_start + 2.0 * PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let u_end_raw = ParametricSurface::project_point(cyl, p_spine_end).0;
        // The arc runs the way its middle lies, round either way.
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        arc_span_end(
            u_start,
            ParametricSurface::project_point(cyl, p_spine_mid).0,
            u_end_raw,
        )
    };

    let contact_plane = circle_arc_to_nurbs(&contact_plane_circle, u_start, u_end)?;
    let contact_cyl = circle_arc_to_nurbs(&contact_cyl_circle, u_start, u_end)?;

    // 10) PCurves.
    let plane_adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(n_p_inward, d_plane);
    let pcurve_plane = {
        let (cu, cv) = plane_adapter.project_point(p_axis_on_plane);
        Curve2D::Circle(brepkit_math::curves2d::Circle2D::new(
            brepkit_math::vec::Point2::new(cu, cv),
            r_c - d1,
        )?)
    };
    let v_cyl = cyl_v_at_point(cyl, cyl_contact_center);
    let pcurve_cyl = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_start, v_cyl),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    // 11) Cross-sections at the spine endpoints. The chamfer "section"
    //     is the straight segment between the two contacts (no rolling
    //     ball). Use the segment midpoint as the section center and the
    //     half-length as the section radius — `CircSection` is shaped for
    //     fillets but the field semantics still describe the chord.
    let p_plane_at = |u: f64| contact_plane_circle.evaluate(u);
    let p_cyl_at = |u: f64| contact_cyl_circle.evaluate(u);
    let plane_uv_at = |u: f64| plane_adapter.project_point(p_plane_at(u));
    let section_at = |u: f64, t: f64| {
        let p1 = p_plane_at(u);
        let p2 = p_cyl_at(u);
        let mid = midpoint_3d(p1, p2);
        CircSection {
            p1,
            p2,
            center: mid,
            radius: (p1 - p2).length() * 0.5,
            uv1: plane_uv_at(u),
            uv2: (u, v_cyl),
            t,
        }
    };
    let section_start = section_at(u_start, 0.0);
    let section_end = section_at(u_end, 1.0);

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Cone(cone),
        pcurve1: pcurve_plane,
        pcurve2: pcurve_cyl,
        contact1: contact_plane,
        contact2: contact_cyl,
        face1: face_plane,
        face2: face_cyl,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };

    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Fillet between a plane and a cone whose axis is parallel to the plane
/// normal: a frustum's rim, a tapered post's foot on a plate, a tapered
/// hole's mouth, or a conical pocket's floor.
///
/// # Geometry
///
/// In a half-plane through the axis the rim is a corner between two rays:
/// the plate's, running toward the axis when the plate lies inside the rim
/// and away from it when the plate lies outside, and the wall's, along the
/// cone's generator toward the side of the plate the wall lies on. The ball
/// rolls in the wedge between them, material at a convex rim and air at a
/// concave one, so with `θ` the wedge's angle it touches each ray at
/// `t = r / tan(θ/2)` from the corner and sits one radius off the plate,
/// over the plate contact. The wall lies on the plate's material side when
/// the rim is convex, which is when exactly one of "the plate lies inside
/// the rim" and "the cone face is reversed" holds.
///
/// At `α = π/2`, where the cone becomes a cylinder, `θ = π/2` and the plate
/// contact moves `r` from the rim, as in `plane_cylinder_fillet`.
///
/// Returns `None` when:
///   - the cone axis isn't parallel to the plane normal,
///   - the half-angle α is too close to 0 or π/2 (degenerate),
///   - the spine is too short or the apex lies on the plate,
///   - the plate face does not lie clearly on one side of the rim, or
///   - the ball's path would not leave a ring torus (`major ≤ minor`).
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn plane_cone_fillet(
    n_p_inward: Vec3,
    d_plane: f64,
    cone: &brepkit_math::surfaces::ConicalSurface,
    spine: &Spine,
    topo: &Topology,
    radius: f64,
    face_plane: FaceId,
    face_cone: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ToroidalSurface;
    use std::f64::consts::PI;

    let tol_ang = ANALYTIC_TOL_ANG;
    let tol_lin = ANALYTIC_TOL_LIN;

    // 1) Cone axis must be parallel (up to sign) to the inward plane
    //    normal, so the rim is a circle about the axis.
    let axis_c = cone.axis();
    let n_dot = axis_c.dot(n_p_inward);
    if n_dot.abs() < 1.0 - tol_ang {
        return Ok(None);
    }

    // 2) Reject degenerate half-angles. Too close to 0 → flat disk; too
    //    close to π/2 → cylinder limit (callers should hit
    //    `plane_cylinder_fillet` instead since the surface tag would be
    //    `Cylinder`, not `Cone`, for that case).
    let alpha = cone.half_angle();
    if alpha <= 1e-3 || alpha >= std::f64::consts::FRAC_PI_2 - 1e-3 {
        return Ok(None);
    }

    // 3) Where the axis meets the plate, and the spine radius
    //    `r_p = apex_height · cot(α)`.
    let apex = cone.apex();
    let step = d_plane - n_p_inward.dot(Vec3::new(apex.x(), apex.y(), apex.z()));
    if step.abs() <= tol_lin {
        return Ok(None);
    }
    let p_axis_on_plane = apex + n_p_inward * step;
    let r_p = step.abs() * (alpha.cos() / alpha.sin());

    // 4) The corner's two rays (see the doc comment): the plate's toward or
    //    away from the axis, the wall's along the generator to the wall's
    //    side of the plate.
    let Some(plate_inside) =
        plane_inside_rim(topo, face_plane, n_p_inward, (apex, axis_c), spine, r_p)?
    else {
        return Ok(None);
    };
    let reversed = topo.face(face_cone)?.is_reversed();
    let toward_wall = if plate_inside == reversed {
        -n_p_inward
    } else {
        n_p_inward
    };
    let plate_ray = if plate_inside { -1.0 } else { 1.0 };
    let apex_height = (apex - p_axis_on_plane).dot(toward_wall);
    let generator = r_p.hypot(apex_height);
    let wall_rho = -apex_height.signum() * r_p / generator;
    let wall_h = apex_height.abs() / generator;
    let theta = (plate_ray * wall_rho).clamp(-1.0, 1.0).acos();
    if theta <= tol_ang || theta >= PI - tol_ang {
        return Ok(None);
    }
    let reach = radius / (theta * 0.5).tan();

    // 5) The ball sits one radius off the plate on the wall's side, over the
    //    plate contact, so the torus's major radius is that contact's.
    let major_radius = r_p + plate_ray * reach;
    let minor_radius = radius;
    let contact_cone_radius = r_p + wall_rho * reach;
    let contact_cone_height = wall_h * reach;
    if major_radius - minor_radius < tol_lin || contact_cone_radius <= tol_lin {
        return Ok(None);
    }
    // The wall contact must land on the wall, short of its far boundary.
    if contact_cone_height >= wall_reach(topo, face_cone, p_axis_on_plane, toward_wall)? - tol_lin {
        return Ok(None);
    }
    let torus_center = p_axis_on_plane + toward_wall * radius;
    let axis_dir = -n_p_inward;

    // 7) Spine: detect closed-circle case so we can spin a full 2π without
    //    relying on `Spine::length()` (which measures chord length and is
    //    zero for closed-loop edges).
    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }

    // 8) Build the torus. The torus's ref direction is the cone's x_axis so
    //    its angular u parameter aligns with the cone's u parameter.
    let cone_x = cone.x_axis();
    let cone_y = cone.y_axis();
    let torus = ToroidalSurface::with_axis_and_ref_dir(
        torus_center,
        major_radius,
        minor_radius,
        axis_dir,
        cone_x,
    )?;

    // 9) Spine angular range. Project endpoints into the (cone_x, cone_y)
    //    plane to recover their u parameter.
    let u_at = |p: Point3| {
        let v = p - p_axis_on_plane;
        cone_y.dot(v).atan2(cone_x.dot(v))
    };
    let p_spine_start = spine.evaluate(topo, 0.0)?;
    let u_start = u_at(p_spine_start);
    let u_end = if is_closed_spine {
        u_start + 2.0 * PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        arc_span_end(u_start, u_at(p_spine_mid), u_at(p_spine_end))
    };

    // 10) 3D contact curves: the plate contact around the axis on the
    //     plate, the cone contact one reach along the wall's generator.
    let contact_plane_radius = major_radius;
    let cone_contact_center = p_axis_on_plane + toward_wall * contact_cone_height;

    let contact_plane_circle = brepkit_math::curves::Circle3D::with_axes(
        p_axis_on_plane,
        axis_dir,
        contact_plane_radius,
        cone_x,
        cone_y,
    )?;
    let contact_cone_circle = brepkit_math::curves::Circle3D::with_axes(
        cone_contact_center,
        axis_dir,
        contact_cone_radius,
        cone_x,
        cone_y,
    )?;

    let contact_plane = circle_arc_to_nurbs(&contact_plane_circle, u_start, u_end)?;
    let contact_cone = circle_arc_to_nurbs(&contact_cone_circle, u_start, u_end)?;

    // 11) PCurves.
    //     Plane contact is a `Curve2D::Circle` in the PlaneAdapter local
    //     frame (a Line2D would zero out for the closed-spine case).
    //     Cone contact runs at constant `v_cone` in the cone's UV; v_cone
    //     is recovered by projecting the cone-contact center onto the cone.
    let plane_adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(n_p_inward, d_plane);
    let pcurve_plane = {
        let (cu, cv) = plane_adapter.project_point(p_axis_on_plane);
        Curve2D::Circle(brepkit_math::curves2d::Circle2D::new(
            brepkit_math::vec::Point2::new(cu, cv),
            major_radius,
        )?)
    };
    let v_cone = ParametricSurface::project_point(cone, contact_cone_circle.evaluate(u_start)).1;
    let pcurve_cone = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_start, v_cone),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    // 12) Cross-sections at the spine endpoints.
    let p_plane_at = |u: f64| contact_plane_circle.evaluate(u);
    let p_cone_at = |u: f64| contact_cone_circle.evaluate(u);
    let center_at = |u: f64| {
        // Ball trajectory: over the plate contact, one radius toward the wall.
        contact_plane_circle.evaluate(u) + toward_wall * radius
    };
    let plane_uv_at = |u: f64| plane_adapter.project_point(p_plane_at(u));
    let section_start = CircSection {
        p1: p_plane_at(u_start),
        p2: p_cone_at(u_start),
        center: center_at(u_start),
        radius,
        uv1: plane_uv_at(u_start),
        uv2: (u_start, v_cone),
        t: 0.0,
    };
    let section_end = CircSection {
        p1: p_plane_at(u_end),
        p2: p_cone_at(u_end),
        center: center_at(u_end),
        radius,
        uv1: plane_uv_at(u_end),
        uv2: (u_end, v_cone),
        t: 1.0,
    };

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Torus(torus),
        pcurve1: pcurve_plane,
        pcurve2: pcurve_cone,
        contact1: contact_plane,
        contact2: contact_cone,
        face1: face_plane,
        face2: face_cone,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };

    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Chamfer between a plane and a cone whose axis is parallel to the plane
/// normal, for the convex regular-frustum bottom-rim case.
///
/// `d1` is the chamfer distance on the plate (radially inward from the
/// spine on the plate face); `d2` is the distance along the cone's
/// generator (going from the spine toward the apex into the cylinder
/// material).
///
/// # Geometry
///
/// At a frustum bottom rim with cone half-angle `α`, the plate-side
/// contact is a circle at radial `r_p - d1` on the plate, while the
/// cone-side contact lands at radial `r_p - d2·cos α` and axial offset
/// `+d2·sin α` into the cylinder material. Connecting these two
/// concentric circles with a flat ruled surface gives a cone:
///
///   - chamfer half-angle `β = atan2(d2·sin α, d1 - d2·cos α)`
///     (collapses to `β = π/2 - α/2` for symmetric `d1 = d2`, and to
///     `β = π/4` in the cylinder limit `α → π/2` — matching
///     `plane_cylinder_chamfer`);
///   - apex on the cone axis, axial offset
///     `(r_p - d1)·d2·sin α / (d1 - d2·cos α)` *out* of the cylinder
///     material (in the empty-wedge half-space);
///   - axis parallel to the cone's axis, oriented so `+axis_c` points
///     into the cylinder material (cone evaluation walks from apex,
///     across the plate, into the material as `v` grows).
///
/// Returns `None` (walker fallback) for any case the analytic path
/// doesn't yet cover:
///   - cone axis not anti-parallel to the inward plane normal,
///   - cone face reversed (concave / "tapered hole"),
///   - half-angle α too close to 0 or π/2 (degenerate),
///   - apex on the plate-material side (`step >= 0`),
///   - either chamfer distance non-positive,
///   - `d1 >= r_p` (would pass through cone axis),
///   - `d1 - d2·cos α <= 0` (chamfer "flares outward" on the cone — apex
///     would land above the plate, distinct geometric configuration).
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn plane_cone_chamfer(
    n_p_inward: Vec3,
    d_plane: f64,
    cone: &brepkit_math::surfaces::ConicalSurface,
    spine: &Spine,
    topo: &Topology,
    d1: f64,
    d2: f64,
    face_plane: FaceId,
    face_cone: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ConicalSurface;
    use std::f64::consts::PI;

    let tol_ang = ANALYTIC_TOL_ANG;
    let tol_lin = ANALYTIC_TOL_LIN;

    // 1) Cone axis must be (anti)parallel to the raw plate normal. The
    //    chamfer dispatcher does NOT apply `orient_plane_surface`, so
    //    `n_p_inward` here is actually the face's raw geometric (outward)
    //    normal. Two configurations are accepted:
    //      • convex (frustum-as-post-on-plate): axis_c ∥ n_p_inward
    //        (`axis_c · n_p_inward ≈ +1`); cone primitive's apex sits on
    //        the +n_p_inward side of the plate.
    //      • concave (frustum-as-hole-tool, top rim): axis_c ⫯ n_p_inward
    //        (`axis_c · n_p_inward ≈ -1`); cone primitive's apex sits on
    //        the -n_p_inward side of the plate.
    //    The sign of `n_dot` distinguishes these and drives the
    //    `signed_offset = ±1` factor that flips contact-radius and
    //    apex-direction signs throughout.
    let axis_c = cone.axis();
    let n_dot = axis_c.dot(n_p_inward);
    if n_dot.abs() < 1.0 - tol_ang {
        return Ok(None);
    }
    let signed_offset: f64 = if n_dot > 0.0 { 1.0 } else { -1.0 };
    let concave = signed_offset < 0.0;
    // Cross-check geometric sign against the topological flag — if a
    // caller hands us a non-reversed face whose cone axis happens to be
    // antiparallel to the plate normal (or vice versa), the geometry-only
    // detection above would silently apply the wrong formula. Hard-bail
    // (release + debug) on disagreement so callers fall back to the
    // walker rather than getting a malformed analytic stripe.
    if concave != topo.face(face_cone)?.is_reversed() {
        return Ok(None);
    }

    // 2) Validate half-angle and chamfer distances.
    let alpha = cone.half_angle();
    if alpha <= 1e-3 || alpha >= std::f64::consts::FRAC_PI_2 - 1e-3 {
        return Ok(None);
    }
    if d1 <= tol_lin || d2 <= tol_lin {
        return Ok(None);
    }

    // 3) Apex projection onto the plate. With raw normals, `step` is
    //    positive for convex (apex on +n_p_inward side) and negative for
    //    concave; we require the magnitude exceed the linear tol and
    //    cross-check that its sign agrees with `signed_offset`.
    let apex = cone.apex();
    let step = d_plane - n_p_inward.dot(Vec3::new(apex.x(), apex.y(), apex.z()));
    if step.abs() <= tol_lin {
        return Ok(None);
    }
    if step * signed_offset <= 0.0 {
        return Ok(None);
    }
    let apex_height = step.abs();
    let p_axis_on_plane = apex + n_p_inward * step;

    // 4) Spine radius from cone-plate intersection.
    let r_p = apex_height * (alpha.cos() / alpha.sin());
    // For convex: contact_plane sits at radius `r_p - d1` so we need
    //   `d1 < r_p`. For concave: contact_plane is at `r_p + d1`, no upper
    //   bound from cone geometry (plate extends radially).
    if !concave && d1 >= r_p {
        return Ok(None);
    }

    // 6) Compute chamfer cone parameters via 2D (radial, axial) generator
    //    direction connecting the two contact points.
    let (sin_a, cos_a) = alpha.sin_cos();
    let dr = d1 - d2 * cos_a;
    let dz = d2 * sin_a;
    if dz <= tol_lin {
        return Ok(None);
    }
    // V1 only handles `dr > 0` (chamfer "tilts inward" on the cone side
    // — apex below the plate). The `dr <= 0` case ("outward-flaring"
    // chamfer) needs a different apex placement.
    if dr <= tol_lin {
        return Ok(None);
    }
    // brepkit's `ConicalSurface` measures the half-angle from the AXIS to
    // the generator (so the radial component of `position(0, v)` per unit v
    // is `cos(β)`, the axial component is `sin(β)`, and the generator slope
    // in (r, z) is `cot β = cos β / sin β`). Matching that to our generator
    // slope `dr/dz`: cot β = dr/dz ⇒ tan β = dz/dr ⇒ β = atan2(dz, dr).
    // For symmetric `d1 = d2` and frustum half-angle α this collapses to
    // `β = π/2 − α/2`, and to `β = π/4` in the α → π/2 cylinder limit.
    let chamfer_half_angle = dz.atan2(dr);
    if chamfer_half_angle <= 1e-3 || chamfer_half_angle >= std::f64::consts::FRAC_PI_2 - 1e-3 {
        return Ok(None);
    }

    // 7) Apex of the chamfer cone — extrapolate the generator from the
    //    plate-side contact backward (or forward, in the concave case) to
    //    the axis.
    //
    //    Plate-contact radius = `r_p − signed_offset · d1`, generator slope
    //    `dr/dz = (d1 − d2·cos α)/(d2·sin α)` (same magnitude in both
    //    cases). The chamfer-cone apex lands on the same side of the plate
    //    as the cone primitive's "open" side (i.e. on the +n_p_inward side
    //    for convex and the −n_p_inward side for concave); both reduce to
    //    `axis_toward_apex = n_p_inward · signed_offset`. Note that
    //    `axis_toward_apex` and `axis_toward_material` only coincide in
    //    sign for the convex case — for concave the chamfer apex sits on
    //    the OPPOSITE side from the plate material it tucks into, so we
    //    track them as independent directions:
    //      • `axis_toward_apex` — apex placement (z = ∓mag below/above)
    //      • `chamfer_axis` — direction the chamfer cone opens (always
    //        −axis_toward_apex, so it grows from apex through the plate
    //        into the empty wedge)
    //      • `axis_into_material` — direction from spine into plate
    //        material; always equal to `−n_p_inward` (NOT
    //        `−axis_toward_apex`, which differs from this in concave).
    let plate_contact_radius = r_p - signed_offset * d1;
    let chamfer_apex_offset = plate_contact_radius * dz / dr;
    let axis_toward_apex = n_p_inward * signed_offset;
    let chamfer_apex_pos = p_axis_on_plane + axis_toward_apex * chamfer_apex_offset;
    let chamfer_axis = -axis_toward_apex;
    let axis_into_material = -n_p_inward;

    // 8) Spine: detect closed-circle case so we can spin a full 2π without
    //    relying on `Spine::length()` (chord-based, zero for closed loops).
    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }

    // 9) Build the chamfer cone.
    let cone_x = cone.x_axis();
    let cone_y = cone.y_axis();
    let chamfer_cone =
        ConicalSurface::with_ref_dir(chamfer_apex_pos, chamfer_axis, chamfer_half_angle, cone_x)?;

    // 10) 3D contact circles. Both lie around the cone axis.
    //     Concave flips the cone-side contact circle's radius: instead of
    //     `r_p − d2·cos α` (post case, contact moves inward toward axis)
    //     it becomes `r_p + d2·cos α` (hole case, contact moves outward
    //     into surrounding plate material). The axial offset direction
    //     `axis_into_material` is always `−n_p_inward` regardless of
    //     convex/concave.
    let cone_contact_radius = r_p - signed_offset * d2 * cos_a;
    let cone_contact_axial_offset = d2 * sin_a;
    let cone_contact_center = p_axis_on_plane + axis_into_material * cone_contact_axial_offset;

    let contact_plane_circle = brepkit_math::curves::Circle3D::with_axes(
        p_axis_on_plane,
        axis_c,
        plate_contact_radius,
        cone_x,
        cone_y,
    )?;
    let contact_cone_circle = brepkit_math::curves::Circle3D::with_axes(
        cone_contact_center,
        axis_c,
        cone_contact_radius,
        cone_x,
        cone_y,
    )?;

    // 11) Spine angular range, derived from the cone's u parameter
    //     projection of the endpoints.
    let u_at = |p: Point3| {
        let v = p - p_axis_on_plane;
        cone_y.dot(v).atan2(cone_x.dot(v))
    };
    let p_spine_start = spine.evaluate(topo, 0.0)?;
    let u_start = u_at(p_spine_start);
    let u_end = if is_closed_spine {
        u_start + 2.0 * PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let u_end_raw = u_at(p_spine_end);
        // The arc runs the way its middle lies, round either way.
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        arc_span_end(u_start, u_at(p_spine_mid), u_end_raw)
    };

    let contact_plane = circle_arc_to_nurbs(&contact_plane_circle, u_start, u_end)?;
    let contact_cone = circle_arc_to_nurbs(&contact_cone_circle, u_start, u_end)?;

    // 12) PCurves.
    let plane_adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(n_p_inward, d_plane);
    let pcurve_plane = {
        let (cu, cv) = plane_adapter.project_point(p_axis_on_plane);
        Curve2D::Circle(brepkit_math::curves2d::Circle2D::new(
            brepkit_math::vec::Point2::new(cu, cv),
            plate_contact_radius,
        )?)
    };
    let v_cone = ParametricSurface::project_point(cone, contact_cone_circle.evaluate(u_start)).1;
    let pcurve_cone = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_start, v_cone),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    // 13) Cross-sections at the spine endpoints.
    let p_plane_at = |u: f64| contact_plane_circle.evaluate(u);
    let p_cone_at = |u: f64| contact_cone_circle.evaluate(u);
    let plane_uv_at = |u: f64| plane_adapter.project_point(p_plane_at(u));
    let section_at = |u: f64, t: f64| {
        let p1 = p_plane_at(u);
        let p2 = p_cone_at(u);
        let mid = midpoint_3d(p1, p2);
        CircSection {
            p1,
            p2,
            center: mid,
            radius: (p1 - p2).length() * 0.5,
            uv1: plane_uv_at(u),
            uv2: (u, v_cone),
            t,
        }
    };
    let section_start = section_at(u_start, 0.0);
    let section_end = section_at(u_end, 1.0);

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Cone(chamfer_cone),
        pcurve1: pcurve_plane,
        pcurve2: pcurve_cone,
        contact1: contact_plane,
        contact2: contact_cone,
        face1: face_plane,
        face2: face_cone,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };

    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Fillet between a plane and a sphere whose center sits along the plate
/// normal. Handles all four sub-configurations of plane × sphere fillet
/// via a unified `signed_offset = ±1` factor:
///
///   1. Convex post-on-slab — sphere face NOT reversed, sphere center on
///      the empty-wedge side (`h_signed < 0`, e.g. a hemisphere on a plate
///      slab). Rolling ball **externally** tangent to sphere (`R + r`).
///   2. Convex sphere-buried — sphere face NOT reversed, sphere center on
///      the plate-material side (`h_signed > 0`, e.g. half-buried sphere).
///   3. Concave spherical pocket — sphere face REVERSED, sphere center on
///      plate-material side (`h_signed > 0`). Rolling ball **internally**
///      tangent to sphere (`R − r`); ball is INSIDE the pocket air.
///   4. Concave spherical hole-through-plate — sphere face REVERSED,
///      sphere center on empty-wedge side (`h_signed < 0`). Rolling ball
///      internally tangent, INSIDE the hole.
///
/// All four collapse to a single closed-form torus blend; the formulas
/// differ only in the sign of one term.
///
/// # Geometry
///
/// Let `h_signed = (sphere_center − p_axis_on_plane) · n_p_inward` (signed)
/// and `R = sphere.radius()`. With `signed_offset = +1` for the convex
/// (face not reversed) configuration and `signed_offset = −1` for concave
/// (reversed):
///
///   - spine radius `r_p = √(R² − h_signed²)`;
///   - rolling-ball axial offset along `n_p_inward`: `−signed_offset · r`
///     (convex puts the ball on the −n_p_inward side / empty wedge,
///     concave on the +n_p_inward side / inside the cavity);
///   - **major radius** `R_t² = r_p² + signed_offset · 2r·(R − h_signed)`;
///   - fillet surface: torus with axis ⊥ plate, major `R_t`, minor `r`;
///   - plate-side contact: circle of radius `R_t` on the spine plane;
///   - sphere-side contact: circle at radial `R · R_t / (R + signed_offset·r)`,
///     axially offset `signed_offset · r · (h_signed − R) / (R + signed_offset·r)`
///     along `n_p_inward`.
///
/// # Returns
///
/// `Ok(None)` (walker fallback) when:
///   - sphere doesn't intersect the plate (`|h_signed| ≥ R`),
///   - the spindle bound is exceeded (`major < minor` — torus
///     self-intersects), or
///   - `radius` is non-positive, or the spine is degenerate.
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn plane_sphere_fillet(
    n_p_inward: Vec3,
    d_plane: f64,
    sphere: &brepkit_math::surfaces::SphericalSurface,
    spine: &Spine,
    topo: &Topology,
    radius: f64,
    face_plane: FaceId,
    face_sphere: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ToroidalSurface;
    use std::f64::consts::PI;

    let tol_lin = ANALYTIC_TOL_LIN;
    let tol_ang = ANALYTIC_TOL_ANG;

    // 1) Convex (face not reversed) vs concave (face reversed) drive a
    //    `signed_offset = ±1` factor that flips the rolling-ball axial
    //    side and the sphere tangency type (external `R+r` for convex,
    //    internal `R−r` for concave).
    if radius <= tol_lin {
        return Ok(None);
    }
    let concave = topo.face(face_sphere)?.is_reversed();
    let signed_offset: f64 = if concave { -1.0 } else { 1.0 };

    // The pcurve_sphere construction below assumes the contact circle is
    // a constant-v latitude on the sphere — which only holds when the
    // sphere's parametric axis is (anti)parallel to the plate normal. If
    // the sphere has an oblique frame, fall back to the walker.
    if sphere.z_axis().dot(n_p_inward).abs() < 1.0 - tol_ang {
        return Ok(None);
    }

    let big_r = sphere.radius();
    let center = sphere.center();
    let center_v = Vec3::new(center.x(), center.y(), center.z());

    // 2) Project sphere center onto the plate to get the spine-circle
    //    center. By construction `p_axis_on_plane − center` is along
    //    `n_p_inward`, so the spine is automatically axisymmetric about
    //    the plate normal — the only valid configuration for the analytic
    //    formula.
    let step = d_plane - n_p_inward.dot(center_v);
    let p_axis_on_plane = center + n_p_inward * step;

    // 3) Signed distance from plate to sphere center along n_p_inward:
    //    `h_signed = (sphere_center − p_axis_on_plane) · n_p_inward`.
    //    Negative means sphere center is on the side OPPOSITE the plate
    //    material (the typical "sphere post on plate slab"); positive
    //    means same side as plate material (sphere buried with cap
    //    emerging). The R_t formula and contact_sphere placement use
    //    `h_signed` directly — both convex configurations share a
    //    unified expression `R_t² = r_p² + 2r(R − h_signed)` once the
    //    sign is preserved.
    let h_signed = -step;
    let h_abs = h_signed.abs();

    // 4) Sphere must intersect the plate to give a spine. `|h_signed| < R`
    //    ⇒ spine exists.
    if h_abs >= big_r - tol_lin {
        return Ok(None);
    }

    let r_p_sq = big_r * big_r - h_abs * h_abs;
    if r_p_sq <= tol_lin * tol_lin {
        return Ok(None);
    }

    // 5) Major radius via rolling-ball constraint, unified across convex
    //    (external tangency `R + r`) and concave (internal tangency
    //    `R − r`). Ball axial offset is `−signed_offset · r` along
    //    n_p_inward. Solving
    //      R_t² + (signed_offset·r + h_signed)² = (R + signed_offset·r)²
    //    expands to
    //      R_t² = r_p² + signed_offset · 2r·(R − h_signed).
    //    For convex this is `r_p² + 2r(R − h_signed)` (always ≥ r_p²
    //    since h_signed ≤ R); for concave it's `r_p² − 2r(R − h_signed)`,
    //    which can shrink below r_p² and even below r² (spindle).
    let major_radius_sq = r_p_sq + signed_offset * 2.0 * radius * (big_r - h_signed);
    if major_radius_sq <= tol_lin * tol_lin {
        return Ok(None);
    }
    let major_radius = major_radius_sq.sqrt();
    let minor_radius = radius;
    // Spindle check: a torus with major < minor self-intersects and is
    // invalid as a fillet surface. Tightest in the concave case (and
    // also in the convex buried-sphere sub-case where h_signed near R).
    if major_radius < minor_radius - tol_lin {
        return Ok(None);
    }

    // 6) Spine span — same closed-circle handling as plane-cylinder.
    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }

    // 7) Construct the torus. Axis: parallel to n_p_inward (always — the
    //    torus is symmetric about the line from sphere center perpendicular
    //    to the plate, which IS the n_p_inward axis). Reference direction:
    //    inherit the sphere's u=0 frame so contact-circle parameterization
    //    aligns with the sphere's u-coord. For brepkit's SphericalSurface
    //    `Frame3::from_normal(axis)` produces (x_axis, y_axis) consistent
    //    with the spine's u parameter when projected.
    let torus_axis = n_p_inward;
    let sphere_x = sphere.x_axis();
    let sphere_y = sphere.y_axis();
    // `with_axis_and_ref_dir` requires the ref dir non-parallel to the
    // axis. sphere_x ⊥ sphere_z and torus_axis ∥ ±sphere_z (alignment
    // guard above), so they're perpendicular — but guard with sphere_y
    // as a backup against floating-point drift.
    let ref_dir = if sphere_x.cross(torus_axis).length() > tol_ang {
        sphere_x
    } else {
        sphere_y
    };

    // Torus center on the rolling-ball side: convex puts it on the
    // −n_p_inward side (empty wedge above plate), concave on the
    // +n_p_inward side (inside the cavity). `−signed_offset` unifies.
    let torus_center = p_axis_on_plane - n_p_inward * (signed_offset * radius);
    let torus = ToroidalSurface::with_axis_and_ref_dir(
        torus_center,
        major_radius,
        minor_radius,
        torus_axis,
        ref_dir,
    )?;

    // 8) Spine endpoints in 3D and corresponding u-parameters. We
    //    parameterize the contact circles with the sphere's frame so the
    //    pcurve on the sphere is a horizontal Line2D in (u, v).
    let u_at = |p: Point3| {
        let v = p - p_axis_on_plane;
        sphere_y.dot(v).atan2(sphere_x.dot(v))
    };
    let p_spine_start = spine.evaluate(topo, 0.0)?;
    let u_start = u_at(p_spine_start);
    let u_end = if is_closed_spine {
        u_start + 2.0 * PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        arc_span_end(u_start, u_at(p_spine_mid), u_at(p_spine_end))
    };

    // 9) Contact circles.
    //
    //    Plate-side: circle of radius `major_radius` at z = plate (where
    //    the torus tube touches the plate face).
    //
    //    Sphere-side contact, unified across convex/concave:
    //    `contact = sphere_center + R · (ball − sphere_center) / |ball − sc|`
    //    with `|ball − sc| = R + signed_offset·r`. Decomposed:
    //      contact_radial = R_t · R / (R + signed_offset·r),
    //      contact_axial_along_n_p_inward
    //          = signed_offset · r · (h_signed − R) / (R + signed_offset·r).
    //    For convex this is the negative of `r·(R − h_signed)/(R+r)` (i.e.
    //    a positive axial when h_signed < 0, meaning contact lies on the
    //    upper hemisphere); for concave the sign flips so the contact
    //    lies on the lower hemisphere where the actual sphere face lives.
    let denom = big_r + signed_offset * radius;
    let contact_sphere_radial = major_radius * big_r / denom;
    let contact_sphere_axial = signed_offset * radius * (h_signed - big_r) / denom;
    let contact_sphere_center = p_axis_on_plane + n_p_inward * contact_sphere_axial;

    let contact_plane_circle = brepkit_math::curves::Circle3D::with_axes(
        p_axis_on_plane,
        torus_axis,
        major_radius,
        sphere_x,
        sphere_y,
    )?;
    let contact_sphere_circle = brepkit_math::curves::Circle3D::with_axes(
        contact_sphere_center,
        torus_axis,
        contact_sphere_radial,
        sphere_x,
        sphere_y,
    )?;
    let contact_plane = circle_arc_to_nurbs(&contact_plane_circle, u_start, u_end)?;
    let contact_sphere = circle_arc_to_nurbs(&contact_sphere_circle, u_start, u_end)?;

    // 10) PCurves.
    let plane_adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(n_p_inward, d_plane);
    let pcurve_plane = {
        let (cu, cv) = plane_adapter.project_point(p_axis_on_plane);
        Curve2D::Circle(brepkit_math::curves2d::Circle2D::new(
            brepkit_math::vec::Point2::new(cu, cv),
            major_radius,
        )?)
    };
    // Sphere pcurve at constant v (latitude on sphere). Use
    // ParametricSurface::project_point to get the correct (u, v) for one
    // point on the contact circle, then sweep u. For brepkit's
    // SphericalSurface the v-parameter is co-latitude from the +axis.
    let sample_p = contact_sphere_circle.evaluate(u_start);
    let v_sphere = ParametricSurface::project_point(sphere, sample_p).1;
    let pcurve_sphere = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_start, v_sphere),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    // 11) Cross-sections at spine endpoints.
    let p_plane_at = |u: f64| contact_plane_circle.evaluate(u);
    let p_sphere_at = |u: f64| contact_sphere_circle.evaluate(u);
    let center_at =
        |u: f64| contact_plane_circle.evaluate(u) - n_p_inward * (signed_offset * radius);
    let plane_uv_at = |u: f64| plane_adapter.project_point(p_plane_at(u));
    let section_at = |u: f64, t: f64| CircSection {
        p1: p_plane_at(u),
        p2: p_sphere_at(u),
        center: center_at(u),
        radius,
        uv1: plane_uv_at(u),
        uv2: (u, v_sphere),
        t,
    };
    let section_start = section_at(u_start, 0.0);
    let section_end = section_at(u_end, 1.0);

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Torus(torus),
        pcurve1: pcurve_plane,
        pcurve2: pcurve_sphere,
        contact1: contact_plane,
        contact2: contact_sphere,
        face1: face_plane,
        face2: face_sphere,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Chamfer between a plane and a sphere whose center sits along the plate
/// normal, from the circle where they meet.
///
/// `d1` is the chamfer distance on the plate, from the rim into the plate
/// face (toward the axis or away from it, as the face lies). `d2` is a
/// chord on the sphere, from the rim along the meridian into the sphere
/// face, as the walked chamfer and the chamfer chains measure a distance on
/// a curved face.
///
/// # Geometry
///
/// In a local frame where `n_p_inward` is +z and `p_axis_on_plane` is
/// the origin (spine center), with sphere center at `(0, 0, h_signed)`,
/// `δ = 2 asin(d2 / (2R))`, `plate_radial = r_p − d1` for a plate inside
/// the rim and `r_p + d1` for one outside it, and `signed_offset = +1` when
/// the sphere face runs from the rim along `+n_p_inward` (`−1` along
/// `−n_p_inward`):
///
///   - plate contact:  `(plate_radial, 0, 0)`,
///   - sphere contact: `(r_p cos δ + signed_offset · h_signed sin δ, 0,
///                       h_signed(1 − cos δ) + signed_offset · r_p sin δ)`.
///
/// The sphere face runs to the plate's outward side when the plate lies
/// inside the rim and the face is reversed, or outside it and the face is
/// not reversed (a ball on a slab). It runs to the plate's inner side
/// otherwise (a ball under a flat cap, a pocket in a plate). The chamfer
/// surface is the cone generated by rotating the line through these
/// contacts around the plate normal:
///
///   Δr = sphere_radial − plate_radial
///   Δz = sphere_axial
///   z_apex = −plate_radial · Δz / Δr
///   cone half-angle β = atan(|z_apex| / plate_radial)
///   chamfer_axis     = −sign(z_apex) · n_p_inward  (apex above ⇒ axis −,
///                                                   apex below ⇒ axis +)
///
/// # Returns
///
/// `Ok(None)` (walker fallback) when:
///   - sphere doesn't intersect the plate (`|h_signed| ≥ R`),
///   - sphere axis isn't aligned with plate normal (oblique frame),
///   - `d1` or `d2` non-positive, or `d2` longer than the diameter,
///   - the plate face does not clearly lie on one side of the rim, or a
///     plate inside the rim is narrower than `d1`,
///   - `Δr ≈ 0` (the line is parallel to the axis) or `Δz ≈ 0` (a flat
///     disk), or
///   - the spine is degenerate.
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn plane_sphere_chamfer(
    n_p_inward: Vec3,
    d_plane: f64,
    sphere: &brepkit_math::surfaces::SphericalSurface,
    spine: &Spine,
    topo: &Topology,
    d1: f64,
    d2: f64,
    face_plane: FaceId,
    face_sphere: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ConicalSurface;
    use std::f64::consts::PI;

    let tol_lin = ANALYTIC_TOL_LIN;
    let tol_ang = ANALYTIC_TOL_ANG;

    if d1 <= tol_lin || d2 <= tol_lin {
        return Ok(None);
    }
    let Some(delta) = chord_turn(d2, sphere.radius()) else {
        return Ok(None);
    };

    // The pcurve_sphere construction below assumes the contact circle is
    // a constant-v latitude on the sphere — which only holds when the
    // sphere's parametric axis is (anti)parallel to the plate normal. If
    // the sphere has an oblique frame, fall back to the walker.
    if sphere.z_axis().dot(n_p_inward).abs() < 1.0 - tol_ang {
        return Ok(None);
    }

    let big_r = sphere.radius();
    let center = sphere.center();
    let center_v = Vec3::new(center.x(), center.y(), center.z());

    // 2) Project sphere center onto the plate to get spine-circle center.
    let step = d_plane - n_p_inward.dot(center_v);
    let p_axis_on_plane = center + n_p_inward * step;
    let h_signed = -step;
    let h_abs = h_signed.abs();
    if h_abs >= big_r - tol_lin {
        return Ok(None);
    }
    let r_p_sq = big_r * big_r - h_abs * h_abs;
    if r_p_sq <= tol_lin * tol_lin {
        return Ok(None);
    }
    let r_p = r_p_sq.sqrt();

    // 3) The plate contact lies `d1` into the plate face, toward the axis
    //    or away from it. The sphere face meets the plate across the
    //    material at a convex rim and across the air at a concave one, so
    //    it runs to the plate's outward side exactly when the plate lies
    //    inside the rim and the face is reversed, or outside it and the
    //    face is not. `signed_offset` reads that side along `n_p_inward`.
    let Some(plate_inside) = plane_inside_rim(
        topo,
        face_plane,
        n_p_inward,
        (center, n_p_inward),
        spine,
        r_p,
    )?
    else {
        return Ok(None);
    };
    let plate_radial = if plate_inside { r_p - d1 } else { r_p + d1 };
    if plate_radial <= tol_lin {
        return Ok(None);
    }
    let outward: f64 = if topo.face(face_plane)?.is_reversed() {
        -1.0
    } else {
        1.0
    };
    let reversed = topo.face(face_sphere)?.is_reversed();
    let signed_offset = if plate_inside == reversed {
        outward
    } else {
        -outward
    };

    // 4) Sphere-side contact: the meridian point a chord `d2` from the rim,
    //    on the side `signed_offset` names (sphere_axial is the offset along
    //    +n_p_inward from p_axis_on_plane):
    //      sphere_radial = r_p cos δ + signed_offset · h_signed · sin δ
    //      sphere_axial  = h_signed (1 − cos δ) + signed_offset · r_p · sin δ
    let (sin_d, cos_d) = delta.sin_cos();
    let sphere_radial = r_p * cos_d + signed_offset * h_signed * sin_d;
    let sphere_axial = h_signed * (1.0 - cos_d) + signed_offset * r_p * sin_d;
    // For very large `d2` the meridian can sweep past the pole and
    // sphere_radial collapses to ≤ 0 — at that point Circle3D would
    // reject the construction. Bail to the walker first.
    if sphere_radial <= tol_lin {
        return Ok(None);
    }

    // The chamfer line between the plate contact and the sphere contact. A
    // line parallel to the axis sweeps a cylinder, not a cone, and one in
    // the plate sweeps a flat disk.
    let delta_r = sphere_radial - plate_radial;
    let delta_z = sphere_axial;
    if delta_r.abs() <= tol_lin || delta_z.abs() <= tol_lin {
        return Ok(None);
    }

    // 5) Cone apex on the n_p_inward axis, half-angle β from the radial
    //    plane. At apex r = 0, so the line through (plate_radial, 0) and
    //    (sphere_radial, sphere_axial) hits axial position
    //      z_apex = −plate_radial · Δz / Δr.
    //    The sign of z_apex tells which side of the plate the apex sits
    //    on. The cone axis points AWAY from the apex toward the contacts,
    //    i.e. `−sign(z_apex) · n_p_inward`.
    //    `tan β = |z_apex| / plate_radial`.
    let z_apex = -plate_radial * delta_z / delta_r;
    let cone_half_angle = (z_apex.abs() / plate_radial).atan();
    if cone_half_angle <= 1e-3 || cone_half_angle >= std::f64::consts::FRAC_PI_2 - 1e-3 {
        return Ok(None);
    }
    let chamfer_apex_pos = p_axis_on_plane + n_p_inward * z_apex;
    let chamfer_axis = if z_apex > 0.0 {
        -n_p_inward
    } else {
        n_p_inward
    };

    // 6) Spine span (closed-circle aware).
    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }

    // 7) Build the chamfer cone using the sphere's u=0 frame as ref dir.
    //    `with_ref_dir` requires the ref dir to be NON-parallel to the
    //    cone axis; sphere_x ⊥ sphere_z and chamfer_axis ∥ ±sphere_z (by
    //    the alignment guard above), so sphere_x ⊥ chamfer_axis — but
    //    guard with sphere_y as a backup against floating-point drift.
    let sphere_x = sphere.x_axis();
    let sphere_y = sphere.y_axis();
    let ref_dir = if sphere_x.cross(chamfer_axis).length() > tol_ang {
        sphere_x
    } else {
        sphere_y
    };
    let chamfer_cone =
        ConicalSurface::with_ref_dir(chamfer_apex_pos, chamfer_axis, cone_half_angle, ref_dir)?;

    // 8) Spine endpoints in 3D and corresponding u-parameters around the
    //    n_p_inward axis.
    let u_at = |p: Point3| {
        let v = p - p_axis_on_plane;
        sphere_y.dot(v).atan2(sphere_x.dot(v))
    };
    let p_spine_start = spine.evaluate(topo, 0.0)?;
    let u_start = u_at(p_spine_start);
    let u_end = if is_closed_spine {
        u_start + 2.0 * PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let u_end_raw = u_at(p_spine_end);
        // The arc runs the way its middle lies, round either way.
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        arc_span_end(u_start, u_at(p_spine_mid), u_end_raw)
    };

    // 9) 3D contact circles around the n_p_inward axis.
    let plate_axis = n_p_inward;
    let contact_plane_circle = brepkit_math::curves::Circle3D::with_axes(
        p_axis_on_plane,
        plate_axis,
        plate_radial,
        sphere_x,
        sphere_y,
    )?;
    let contact_sphere_center = p_axis_on_plane + n_p_inward * sphere_axial;
    let contact_sphere_circle = brepkit_math::curves::Circle3D::with_axes(
        contact_sphere_center,
        plate_axis,
        sphere_radial,
        sphere_x,
        sphere_y,
    )?;
    let contact_plane = circle_arc_to_nurbs(&contact_plane_circle, u_start, u_end)?;
    let contact_sphere = circle_arc_to_nurbs(&contact_sphere_circle, u_start, u_end)?;

    // 10) PCurves.
    let plane_adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(n_p_inward, d_plane);
    let pcurve_plane = {
        let (cu, cv) = plane_adapter.project_point(p_axis_on_plane);
        Curve2D::Circle(brepkit_math::curves2d::Circle2D::new(
            brepkit_math::vec::Point2::new(cu, cv),
            plate_radial,
        )?)
    };
    let sample_p = contact_sphere_circle.evaluate(u_start);
    let v_sphere = ParametricSurface::project_point(sphere, sample_p).1;
    let pcurve_sphere = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_start, v_sphere),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    // 11) Cross-sections at spine endpoints.
    let p_plane_at = |u: f64| contact_plane_circle.evaluate(u);
    let p_sphere_at = |u: f64| contact_sphere_circle.evaluate(u);
    let plane_uv_at = |u: f64| plane_adapter.project_point(p_plane_at(u));
    let section_at = |u: f64, t: f64| {
        let p1 = p_plane_at(u);
        let p2 = p_sphere_at(u);
        let mid = midpoint_3d(p1, p2);
        CircSection {
            p1,
            p2,
            center: mid,
            radius: (p1 - p2).length() * 0.5,
            uv1: plane_uv_at(u),
            uv2: (u, v_sphere),
            t,
        }
    };
    let section_start = section_at(u_start, 0.0);
    let section_end = section_at(u_end, 1.0);

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Cone(chamfer_cone),
        pcurve1: pcurve_plane,
        pcurve2: pcurve_sphere,
        contact1: contact_plane,
        contact2: contact_sphere,
        face1: face_plane,
        face2: face_sphere,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Fillet between two intersecting spheres — the rolling-ball blend is
/// an exact torus around the line connecting the sphere centers.
///
/// Handles all four convex/concave combinations via per-sphere
/// `signed_offset_i = ±1`:
///   - face NOT reversed (`+1`): rolling ball externally tangent
///     (`|ball − Ci| = Ri + r`)
///   - face REVERSED (`−1`): rolling ball internally tangent
///     (`|ball − Ci| = Ri − r`)
///
/// # Geometry
///
/// Place the C1→C2 line as the symmetry axis (length `D = |C2 − C1|`).
/// With effective radii `Q1 = R1 + s1·r`, `Q2 = R2 + s2·r`:
///   `a_ball = (Q1² − Q2² + D²) / (2D)`
///   `R_t² = Q1² − a_ball²`
///   torus axis     = (C2 − C1) / D
///   torus center   = C1 + axis · a_ball
///   minor radius   = r
///
/// The spine circle itself depends ONLY on the original sphere radii
/// and center distance — `a₀ = (R1² − R2² + D²)/(2D)` with radius
/// `r_p = √(R1² − a₀²)` — and is independent of `r` and the convexity
/// flags. The `Q`-substitution flips the rolling-ball trajectory
/// (`a_ball`, `R_t`) and per-sphere contact circles, but not the spine.
///
/// # Returns
///
/// `Ok(None)` (walker fallback) when:
///   - the spheres don't intersect properly (`D ≤ |R1−R2|` or
///     `D ≥ R1+R2`),
///   - a concave-side effective radius collapses (`Qi ≤ tol`, e.g.
///     fillet radius ≥ a concave sphere's radius),
///   - the resulting major < minor (spindle), or
///   - the spine is degenerate, or sphere axes don't align with
///     C1→C2 (oblique frames).
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn sphere_sphere_fillet(
    s1: &brepkit_math::surfaces::SphericalSurface,
    s2: &brepkit_math::surfaces::SphericalSurface,
    spine: &Spine,
    topo: &Topology,
    radius: f64,
    face1: FaceId,
    face2: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ToroidalSurface;
    use std::f64::consts::PI;

    let tol_lin = ANALYTIC_TOL_LIN;

    if radius <= tol_lin {
        return Ok(None);
    }
    let s1_signed: f64 = if topo.face(face1)?.is_reversed() {
        -1.0
    } else {
        1.0
    };
    let s2_signed: f64 = if topo.face(face2)?.is_reversed() {
        -1.0
    } else {
        1.0
    };

    let big_r1 = s1.radius();
    let big_r2 = s2.radius();
    let c1 = s1.center();
    let c2 = s2.center();
    let c1_to_c2 = c2 - c1;
    let big_d = c1_to_c2.length();
    if big_d <= tol_lin {
        return Ok(None);
    }
    // Spheres must form a real intersection circle: |R1−R2| < D < R1+R2.
    if big_d <= (big_r1 - big_r2).abs() + tol_lin || big_d >= big_r1 + big_r2 - tol_lin {
        return Ok(None);
    }

    let axis = (c1_to_c2 * (1.0 / big_d)).normalize()?;

    // Spine geometry along the C1→C2 axis.
    let a0 = (big_r1 * big_r1 - big_r2 * big_r2 + big_d * big_d) / (2.0 * big_d);
    let r_p_sq = big_r1 * big_r1 - a0 * a0;
    if r_p_sq <= tol_lin * tol_lin {
        return Ok(None);
    }

    // Effective radii pick up the per-sphere tangency direction. For
    // concave (face reversed, ball internally tangent) Q_i shrinks
    // below R_i; if the fillet radius approaches R_i, Q_i collapses to
    // 0 (rolling ball would coincide with sphere center) — bail.
    let q1 = big_r1 + s1_signed * radius;
    let q2 = big_r2 + s2_signed * radius;
    if q1 <= tol_lin || q2 <= tol_lin {
        return Ok(None);
    }

    // Rolling-ball axial position and major radius. With Q-substitution
    // the formulas mirror the convex case exactly.
    let a_ball = (q1 * q1 - q2 * q2 + big_d * big_d) / (2.0 * big_d);
    let major_radius_sq = q1 * q1 - a_ball * a_ball;
    if major_radius_sq <= tol_lin * tol_lin {
        return Ok(None);
    }
    let major_radius = major_radius_sq.sqrt();
    let minor_radius = radius;
    if major_radius < minor_radius - tol_lin {
        return Ok(None);
    }

    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }

    // Axisymmetry guards: each sphere's parametric z-axis must align
    // with the C1→C2 axis so the contact circles are constant-v
    // latitudes on the respective spheres (otherwise the pcurves we
    // build below as constant-v Line2Ds are wrong).
    let tol_ang = ANALYTIC_TOL_ANG;
    if s1.z_axis().dot(axis).abs() < 1.0 - tol_ang || s2.z_axis().dot(axis).abs() < 1.0 - tol_ang {
        return Ok(None);
    }

    // Pick a reference direction perpendicular to the axis. Inherit
    // sphere1's frame (well-defined when its z-axis is aligned with
    // `axis`); fall back to sphere1.y_axis if x_axis happens to coincide
    // with axis under floating-point drift.
    let s1_x = s1.x_axis();
    let s1_y = s1.y_axis();
    let ref_dir = if s1_x.cross(axis).length() > tol_ang {
        s1_x
    } else {
        s1_y
    };

    let torus_center = c1 + axis * a_ball;
    let torus = ToroidalSurface::with_axis_and_ref_dir(
        torus_center,
        major_radius,
        minor_radius,
        axis,
        ref_dir,
    )?;

    let spine_plane_center = c1 + axis * a0;

    // u-parameter for a point on a contact circle around the axis.
    // Use the in-axis-perpendicular component of (point − spine_center)
    // projected onto (ref_dir, axis × ref_dir) to recover u.
    let perp_y = axis.cross(ref_dir).normalize()?;
    let u_at = |p: Point3| {
        let v = p - spine_plane_center;
        perp_y.dot(v).atan2(ref_dir.dot(v))
    };
    let p_spine_start = spine.evaluate(topo, 0.0)?;
    let u_start = u_at(p_spine_start);
    let u_end = if is_closed_spine {
        u_start + 2.0 * PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        arc_span_end(u_start, u_at(p_spine_mid), u_at(p_spine_end))
    };

    // 3D contact circles. Each is a small circle on its sphere in a
    // plane perpendicular to the axis. The contact = sphere_center +
    // R_i · (ball − sphere_center) / |ball − sphere_center|, with
    // |ball − Ci| = Qi (the effective tangency distance).
    //   axial component (from Ci toward ball-center direction)
    //     = R_i · (ball_axial_from_Ci) / Qi
    //   radial component
    //     = R_i · R_t / Qi
    let s1_contact_axial = big_r1 * a_ball / q1;
    let s1_contact_radial = big_r1 * major_radius / q1;
    let s1_contact_center = c1 + axis * s1_contact_axial;
    let contact1_circle = brepkit_math::curves::Circle3D::with_axes(
        s1_contact_center,
        axis,
        s1_contact_radial,
        ref_dir,
        perp_y,
    )?;

    let s2_contact_axial_from_c2 = big_r2 * (a_ball - big_d) / q2;
    let s2_contact_radial = big_r2 * major_radius / q2;
    let s2_contact_center = c2 + axis * s2_contact_axial_from_c2;
    let contact2_circle = brepkit_math::curves::Circle3D::with_axes(
        s2_contact_center,
        axis,
        s2_contact_radial,
        ref_dir,
        perp_y,
    )?;

    let contact1 = circle_arc_to_nurbs(&contact1_circle, u_start, u_end)?;
    let contact2 = circle_arc_to_nurbs(&contact2_circle, u_start, u_end)?;

    // PCurves on each sphere — constant-v latitude lines at the
    // contact's v-parameter (constant by axisymmetry guard above).
    let sample1 = contact1_circle.evaluate(u_start);
    let v1 = ParametricSurface::project_point(s1, sample1).1;
    let pcurve1 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_start, v1),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);
    let sample2 = contact2_circle.evaluate(u_start);
    let v2 = ParametricSurface::project_point(s2, sample2).1;
    let pcurve2 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_start, v2),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    let p1_at = |u: f64| contact1_circle.evaluate(u);
    let p2_at = |u: f64| contact2_circle.evaluate(u);
    let center_at = |u: f64| {
        let on_torus_eq = spine_plane_center
            + ref_dir * (major_radius * u.cos())
            + perp_y * (major_radius * u.sin());
        on_torus_eq + axis * (a_ball - a0)
    };
    let section_at = |u: f64, t: f64| CircSection {
        p1: p1_at(u),
        p2: p2_at(u),
        center: center_at(u),
        radius,
        uv1: (u, v1),
        uv2: (u, v2),
        t,
    };
    let section_start = section_at(u_start, 0.0);
    let section_end = section_at(u_end, 1.0);

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Torus(torus),
        pcurve1,
        pcurve2,
        contact1,
        contact2,
        face1,
        face2,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Fillet between a sphere and a cylinder whose axis passes through the
/// sphere center — the rolling-ball blend is an exact torus around the
/// cylinder axis.
///
/// Spine exists only when the cylinder axis-line passes through the
/// sphere center: the sphere–cylinder intersection is then a pair of
/// circles at axial offsets `±h_s = ±√(R_s² − r_c²)` from the sphere
/// center along the cylinder axis (each of radius `r_c`). The user
/// passes ONE of these as the spine.
///
/// Handles all four convex/concave combinations via per-face
/// `signed_offset_i = ±1` (face NOT reversed = +1 = external tangency
/// `Q_i = R_i + r`; face REVERSED = −1 = internal tangency `Q_i = R_i − r`).
///
/// # Geometry
///
/// Place sphere center at the origin, cylinder axis = +z. Define
///   `Q_s = R_s + s_s · r`,
///   `Q_c = r_c + s_c · r`.
/// Tangency constraints `|ball − C_s| = Q_s`, `|ball − cyl_axis| = Q_c`
/// give:
///   torus axis    = cyl axis (same direction as the spine's signed
///                   axial offset from sphere center)
///   torus center  = sphere_center + axis · a_ball
///   major         = R_t = Q_c
///   a_ball        = sign(spine_axial) · √(Q_s² − Q_c²)
///   minor         = r
///
/// # Returns
///
/// `Ok(None)` (walker fallback) when:
///   - sphere center isn't on the cylinder axis,
///   - sphere doesn't enclose cylinder (`r_c ≥ R_s`),
///   - effective radii collapse (e.g. `Q_c ≤ 0` for very large `r` in
///     concave-cylinder),
///   - resulting major < minor (spindle: `Q_c < r` ⇒ `r > r_c/2` for
///     concave cylinder), or
///   - `Q_s ≤ Q_c` (the rolling ball can't reach axially), or
///   - the spine is degenerate.
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn sphere_cylinder_fillet(
    sph: &brepkit_math::surfaces::SphericalSurface,
    cyl: &brepkit_math::surfaces::CylindricalSurface,
    spine: &Spine,
    topo: &Topology,
    radius: f64,
    face_sphere: FaceId,
    face_cyl: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ToroidalSurface;
    use std::f64::consts::PI;

    let tol_lin = ANALYTIC_TOL_LIN;
    let tol_ang = ANALYTIC_TOL_ANG;

    if radius <= tol_lin {
        return Ok(None);
    }
    let s_sphere: f64 = if topo.face(face_sphere)?.is_reversed() {
        -1.0
    } else {
        1.0
    };
    let s_cyl: f64 = if topo.face(face_cyl)?.is_reversed() {
        -1.0
    } else {
        1.0
    };

    let big_r_s = sph.radius();
    let r_c = cyl.radius();
    let c_s = sph.center();
    let cyl_origin = cyl.origin();
    let cyl_axis = cyl.axis();

    // Sphere center must lie on the cylinder axis line.
    let to_sphere = c_s - cyl_origin;
    let to_sphere_v = Vec3::new(to_sphere.x(), to_sphere.y(), to_sphere.z());
    let along = to_sphere_v.dot(cyl_axis);
    let perp = to_sphere_v - cyl_axis * along;
    if perp.length() > tol_lin {
        return Ok(None);
    }

    // Sphere's parametric z_axis must be (anti)parallel to the cylinder
    // axis so the contact circle on the sphere is a constant-v latitude.
    if sph.z_axis().dot(cyl_axis).abs() < 1.0 - tol_ang {
        return Ok(None);
    }

    // Sphere must enclose cylinder: r_c < R_s for spine to exist.
    if r_c >= big_r_s - tol_lin {
        return Ok(None);
    }
    let h_s_sq = big_r_s * big_r_s - r_c * r_c;
    if h_s_sq <= tol_lin * tol_lin {
        return Ok(None);
    }
    let h_s = h_s_sq.sqrt();

    // Determine which spine the user passed (z = +h_s or z = −h_s
    // along cyl_axis from sphere center). Project a spine sample.
    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }
    let p_spine_sample = spine.evaluate(topo, 0.0)?;
    let to_sample = p_spine_sample - c_s;
    let to_sample_v = Vec3::new(to_sample.x(), to_sample.y(), to_sample.z());
    let sample_axial = to_sample_v.dot(cyl_axis);
    let sample_radial_v = to_sample_v - cyl_axis * sample_axial;
    let sample_radial = sample_radial_v.length();
    // Spine must lie on one of the two intersection circles: at axial
    // ±h_s and radial r_c from the cylinder axis. Otherwise it's an
    // oblique slice the helper can't handle.
    if (sample_axial.abs() - h_s).abs() > tol_lin || (sample_radial - r_c).abs() > tol_lin {
        return Ok(None);
    }
    let spine_sign = if sample_axial >= 0.0 { 1.0 } else { -1.0 };

    let q_s = big_r_s + s_sphere * radius;
    let q_c = r_c + s_cyl * radius;
    if q_s <= tol_lin || q_c <= tol_lin {
        return Ok(None);
    }

    // Rolling-ball position. Q_s² − Q_c² must be ≥ 0 (else ball can't
    // reach the spine axially).
    let a_ball_sq = q_s * q_s - q_c * q_c;
    if a_ball_sq <= tol_lin * tol_lin {
        return Ok(None);
    }
    let a_ball = spine_sign * a_ball_sq.sqrt();

    let major_radius = q_c;
    let minor_radius = radius;
    if major_radius < minor_radius - tol_lin {
        return Ok(None);
    }

    let cyl_x = cyl.x_axis();
    let cyl_y = cyl.y_axis();
    let ref_dir = if cyl_x.cross(cyl_axis).length() > tol_ang {
        cyl_x
    } else {
        cyl_y
    };
    let torus_center = c_s + cyl_axis * a_ball;
    let torus = ToroidalSurface::with_axis_and_ref_dir(
        torus_center,
        major_radius,
        minor_radius,
        cyl_axis,
        ref_dir,
    )?;

    let spine_plane_center = c_s + cyl_axis * sample_axial;
    let perp_y = cyl_axis.cross(ref_dir).normalize()?;
    let u_at = |p: Point3| {
        let v = p - spine_plane_center;
        perp_y.dot(v).atan2(ref_dir.dot(v))
    };
    let u_start = u_at(p_spine_sample);
    let u_end = if is_closed_spine {
        u_start + 2.0 * PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        arc_span_end(u_start, u_at(p_spine_mid), u_at(p_spine_end))
    };

    // Sphere contact: sphere_center + R_s · (ball − sphere_center) / Q_s.
    let sph_contact_axial = big_r_s * a_ball / q_s;
    let sph_contact_radial = big_r_s * major_radius / q_s;
    let sph_contact_center = c_s + cyl_axis * sph_contact_axial;
    let contact_sph_circle = brepkit_math::curves::Circle3D::with_axes(
        sph_contact_center,
        cyl_axis,
        sph_contact_radial,
        ref_dir,
        perp_y,
    )?;

    // Cylinder contact: at axial = a_ball (along cyl axis from sphere
    // center; convert to cyl-origin frame), radial = r_c.
    let cyl_contact_axial_world = c_s + cyl_axis * a_ball; // same as torus_center
    let contact_cyl_circle = brepkit_math::curves::Circle3D::with_axes(
        cyl_contact_axial_world,
        cyl_axis,
        r_c,
        ref_dir,
        perp_y,
    )?;

    let contact_sph = circle_arc_to_nurbs(&contact_sph_circle, u_start, u_end)?;
    let contact_cyl = circle_arc_to_nurbs(&contact_cyl_circle, u_start, u_end)?;

    // PCurves on each surface. The sphere's u parameter is measured in
    // its OWN frame (sph.x_axis / sph.y_axis) — which can differ from
    // the cylinder frame's `ref_dir` even when their z-axes align.
    // Project the start sample to recover the sphere's u, then sweep
    // by the same angular delta `u_end − u_start` (the angular change
    // is frame-independent on a circle around the shared axis).
    let sample_sph = contact_sph_circle.evaluate(u_start);
    let (u_sph_start, v_sph) = ParametricSurface::project_point(sph, sample_sph);
    let pcurve_sph = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_sph_start, v_sph),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);
    // Cylinder pcurve. Same frame-independence reasoning: derive the
    // cylinder's own u for the start sample.
    let sample_cyl = contact_cyl_circle.evaluate(u_start);
    let u_cyl_start = ParametricSurface::project_point(cyl, sample_cyl).0;
    let v_cyl = cyl_v_at_point(cyl, sample_cyl);
    let pcurve_cyl = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_cyl_start, v_cyl),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    // Cross-sections. Section uv1/uv2 must use each surface's own u
    // parameter (matching the pcurves above), not the cylinder-frame
    // `u` we used for the contact-circle parameterization.
    let p_sph_at = |u: f64| contact_sph_circle.evaluate(u);
    let p_cyl_at = |u: f64| contact_cyl_circle.evaluate(u);
    let section_at = |u: f64, t: f64| CircSection {
        p1: p_sph_at(u),
        p2: p_cyl_at(u),
        center: torus_center
            + ref_dir * (major_radius * u.cos())
            + perp_y * (major_radius * u.sin()),
        radius,
        uv1: (u_sph_start + (u - u_start), v_sph),
        uv2: (u_cyl_start + (u - u_start), v_cyl),
        t,
    };
    let section_start = section_at(u_start, 0.0);
    let section_end = section_at(u_end, 1.0);

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Torus(torus),
        pcurve1: pcurve_sph,
        pcurve2: pcurve_cyl,
        contact1: contact_sph,
        contact2: contact_cyl,
        face1: face_sphere,
        face2: face_cyl,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Fillet between a sphere and a cone whose axis passes through the
/// sphere center — the rolling-ball blend is an exact torus around the
/// cone axis.
///
/// Spine exists when the cone surface intersects the sphere; the
/// intersection is a pair of circles (where they exist), and the user
/// passes ONE of them as the spine.
///
/// Handles all four convex/concave combinations via per-face
/// `signed_offset_i = ±1` (face NOT reversed = +1, face REVERSED = −1).
/// `s_sph` flips sphere tangency type (external `R+r` ↔ internal
/// `R−r`); `s_cone` flips cone tangency direction (ball outside cone
/// ↔ inside).
///
/// # Geometry
///
/// Place sphere center at origin, cone axis = +z, cone apex at
/// `(0, 0, a_apex)`, half-angle β (radial plane to generator,
/// brepkit convention). With `h = 0 − a_apex`, `Q_s = R_s + s_sph · r`,
/// `A = s_cone · r + h · cos β`. Tangency constraints
///   R_t · sin β − (z_b + h) · cos β = s_cone · r       (cone)
///   R_t² + z_b² = Q_s²                                  (sphere)
/// yield a quadratic in `c = z_b`:
///
///   `(c + A · cos β)² = sin²β · (Q_s² − A²)`
///
/// Both roots correspond to the two spine candidates; the user-supplied
/// spine selects the closer one. Once `c = z_b` is known,
/// `R_t = (s_cone · r + (c + h)·cos β) / sin β`.
///
/// At `β → π/2` the formulas collapse to plane-sphere; at `β → 0`
/// (degenerate cone = cylinder) they collapse to sphere-cylinder.
///
/// # Returns
///
/// `Ok(None)` (walker fallback) when:
///   - sphere center isn't on the cone axis line,
///   - sphere parametric z-axis isn't aligned with cone axis,
///   - `Q_s ≤ tol` (concave-sphere with `r ≥ R_s` — degenerate),
///   - `Q_s² < A²` (no valid rolling-ball position),
///   - the spine isn't at the predicted axial position (within tol),
///   - the resulting major < minor (spindle), or
///   - the spine is degenerate.
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn sphere_cone_fillet(
    sph: &brepkit_math::surfaces::SphericalSurface,
    cone: &brepkit_math::surfaces::ConicalSurface,
    spine: &Spine,
    topo: &Topology,
    radius: f64,
    face_sphere: FaceId,
    face_cone: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ToroidalSurface;
    use std::f64::consts::PI;

    let tol_lin = ANALYTIC_TOL_LIN;
    let tol_ang = ANALYTIC_TOL_ANG;

    if radius <= tol_lin {
        return Ok(None);
    }
    let s_sph: f64 = if topo.face(face_sphere)?.is_reversed() {
        -1.0
    } else {
        1.0
    };
    let s_cone: f64 = if topo.face(face_cone)?.is_reversed() {
        -1.0
    } else {
        1.0
    };

    let big_r_s = sph.radius();
    let c_s = sph.center();
    let cone_apex = cone.apex();
    let cone_axis = cone.axis();
    let beta = cone.half_angle();

    // Sphere center must lie on cone axis line.
    let to_sphere = c_s - cone_apex;
    let to_sphere_v = Vec3::new(to_sphere.x(), to_sphere.y(), to_sphere.z());
    let along = to_sphere_v.dot(cone_axis);
    let perp = to_sphere_v - cone_axis * along;
    if perp.length() > tol_lin {
        return Ok(None);
    }

    // Sphere z-axis aligned with cone axis.
    if sph.z_axis().dot(cone_axis).abs() < 1.0 - tol_ang {
        return Ok(None);
    }

    let (sin_b, cos_b) = beta.sin_cos();
    if sin_b <= tol_lin || cos_b <= tol_lin {
        return Ok(None);
    }

    // h = sphere_center_axial − apex_axial along cone_axis. Positive
    // when sphere center is on the +cone_axis side of the apex.
    let h_signed = along; // along = cone_axis · (c_s − apex)

    // Quadratic for c = z_b (ball axial position relative to sphere center
    // along cone_axis), generalized for all 4 convex/concave combinations
    // via per-face signed_offset:
    //   (c + A·cos β)² = sin²β · (Q_s² − A²)
    // where:
    //   Q_s = R_s + s_sph · r       (effective sphere tangency radius)
    //   A   = s_cone · r + h_signed · cos β   (effective cone offset)
    // For convex-convex (s_sph = s_cone = +1) this matches the original
    // formula. For concave-sphere s_sph = −1 ⇒ Q_s = R_s − r (internal
    // tangency to sphere). For concave-cone s_cone = −1 ⇒ A flips sign
    // on the radius term (ball inside cone region instead of outside).
    let q_s = big_r_s + s_sph * radius;
    if q_s <= tol_lin {
        return Ok(None);
    }
    let big_a = s_cone * radius + h_signed * cos_b;
    let disc = q_s * q_s - big_a * big_a;
    if disc <= tol_lin * tol_lin {
        return Ok(None);
    }
    let disc_sqrt = disc.sqrt();
    let c_root_a = -big_a * cos_b + sin_b * disc_sqrt;
    let c_root_b = -big_a * cos_b - sin_b * disc_sqrt;

    // Spine validation + root selection.
    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }
    let p_spine_sample = spine.evaluate(topo, 0.0)?;
    let to_sample = p_spine_sample - c_s;
    let to_sample_v = Vec3::new(to_sample.x(), to_sample.y(), to_sample.z());
    let sample_axial = to_sample_v.dot(cone_axis);
    let sample_radial_v = to_sample_v - cone_axis * sample_axial;
    let sample_radial = sample_radial_v.length();
    // Find the spine candidate axial — the spine axial is determined
    // by sphere ∩ cone, NOT by `c` directly. Solve sphere ∩ cone:
    //   r_spine² + z_spine² = R_s²,
    //   r_spine = (z_spine + h_signed)·cot β.
    // ⇒ z_spine²·(1 + cot²β) + 2 z_spine·h_signed·cot²β + h_signed²·cot²β = R_s²
    // ⇒ z_spine²/sin²β + 2 z_spine·h_signed·cot²β + (h_signed²·cot²β − R_s²) = 0.
    let cot_b = cos_b / sin_b;
    let qa = 1.0 / (sin_b * sin_b);
    let qb = 2.0 * h_signed * cot_b * cot_b;
    let qc = h_signed * h_signed * cot_b * cot_b - big_r_s * big_r_s;
    let q_disc = qb * qb - 4.0 * qa * qc;
    if q_disc <= tol_lin * tol_lin {
        return Ok(None);
    }
    let q_disc_sqrt = q_disc.sqrt();
    let z_spine_root_a = (-qb + q_disc_sqrt) / (2.0 * qa);
    let z_spine_root_b = (-qb - q_disc_sqrt) / (2.0 * qa);
    // Pick the spine root that matches the sample (axial within tol).
    let spine_match_tol = tol_lin * 1e3;
    let spine_z = if (sample_axial - z_spine_root_a).abs() < spine_match_tol {
        z_spine_root_a
    } else if (sample_axial - z_spine_root_b).abs() < spine_match_tol {
        z_spine_root_b
    } else {
        return Ok(None);
    };
    // Verify radial.
    let r_spine = (spine_z + h_signed) * cot_b;
    if r_spine <= tol_lin || (sample_radial - r_spine).abs() > spine_match_tol {
        return Ok(None);
    }

    // Pick rolling-ball root. Each `c` root corresponds to a torus
    // around ONE of the two spines; the rolling-ball axial position is
    // close to (but not equal to) the spine axial — the small offset
    // is the ball's perpendicular shift away from the spine into the
    // empty wedge. Pick the root whose distance to `spine_z` is
    // smallest. This is robust even for small half-angles where both
    // c roots could share a sign.
    let z_b = if (c_root_a - spine_z).abs() <= (c_root_b - spine_z).abs() {
        c_root_a
    } else {
        c_root_b
    };
    // R_t from cone tangency: s_cone · r + (z_b + h_signed) · cos β = R_t · sin β.
    let r_t = (s_cone * radius + (z_b + h_signed) * cos_b) / sin_b;
    if r_t <= tol_lin {
        return Ok(None);
    }

    let major_radius = r_t;
    let minor_radius = radius;
    if major_radius < minor_radius - tol_lin {
        return Ok(None);
    }

    let cone_x = cone.x_axis();
    let ref_dir = cone_x;

    let torus_center = c_s + cone_axis * z_b;
    let torus = ToroidalSurface::with_axis_and_ref_dir(
        torus_center,
        major_radius,
        minor_radius,
        cone_axis,
        ref_dir,
    )?;

    let spine_plane_center = c_s + cone_axis * spine_z;
    let perp_y = cone_axis.cross(ref_dir).normalize()?;
    let u_at = |p: Point3| {
        let v = p - spine_plane_center;
        perp_y.dot(v).atan2(ref_dir.dot(v))
    };
    let u_start = u_at(p_spine_sample);
    let u_end = if is_closed_spine {
        u_start + 2.0 * PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        arc_span_end(u_start, u_at(p_spine_mid), u_at(p_spine_end))
    };

    // Sphere contact: sphere_center + R_s · (ball − sphere_center) / |ball − sphere_center|.
    // |ball − sphere_center| = Q_s = R_s + s_sph · r, so
    //   sphere_contact_axial = R_s · z_b / Q_s,
    //   sphere_contact_radial = R_s · R_t / Q_s.
    let sph_contact_axial = big_r_s * z_b / q_s;
    let sph_contact_radial = big_r_s * major_radius / q_s;
    let sph_contact_center = c_s + cone_axis * sph_contact_axial;
    let contact_sph_circle = brepkit_math::curves::Circle3D::with_axes(
        sph_contact_center,
        cone_axis,
        sph_contact_radial,
        ref_dir,
        perp_y,
    )?;

    // Cone contact: closest point on cone to ball center, along the
    // outward cone normal. The cone surface at the contact has
    // axial offset (from apex) = z_b − a_apex_offset_from_sphere_center
    // − r·sin β (since the ball is offset r from the surface along the
    // outward normal direction, which has axis-component −cos β).
    //
    // Equivalently, contact_cone is on the cone surface line
    //   r = (z + h_signed) · cot β
    // closest to (R_t, z_b). Cone line in (axial, radial) form:
    // cos β · (z + h_signed) − sin β · r = 0 with unit normal
    // (cos β, −sin β). The cone tangency constraint chose R_t such
    // that R_t · sin β − (z_b + h_signed) · cos β = s_cone · r,
    // i.e. signed distance from (R_t, z_b) to the line = −s_cone · r.
    // Foot of perpendicular = (R_t, z_b) − (cos β, −sin β) · (−s_cone · r):
    //   cone_contact_axial = z_b + s_cone · r · cos β
    //   cone_contact_radial = R_t − s_cone · r · sin β
    let cone_contact_axial = z_b + s_cone * radius * cos_b;
    let cone_contact_radial = major_radius - s_cone * radius * sin_b;
    if cone_contact_radial <= tol_lin {
        return Ok(None);
    }
    let cone_contact_center = c_s + cone_axis * cone_contact_axial;
    let contact_cone_circle = brepkit_math::curves::Circle3D::with_axes(
        cone_contact_center,
        cone_axis,
        cone_contact_radial,
        ref_dir,
        perp_y,
    )?;

    let contact_sph = circle_arc_to_nurbs(&contact_sph_circle, u_start, u_end)?;
    let contact_cone = circle_arc_to_nurbs(&contact_cone_circle, u_start, u_end)?;

    // PCurves on each surface (constant-v Line2D).
    let sample_sph = contact_sph_circle.evaluate(u_start);
    let (u_sph_start, v_sph) = ParametricSurface::project_point(sph, sample_sph);
    let pcurve_sph = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_sph_start, v_sph),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);
    let sample_cone = contact_cone_circle.evaluate(u_start);
    let (u_cone_start, v_cone) = ParametricSurface::project_point(cone, sample_cone);
    let pcurve_cone = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_cone_start, v_cone),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    let p_sph_at = |u: f64| contact_sph_circle.evaluate(u);
    let p_cone_at = |u: f64| contact_cone_circle.evaluate(u);
    let section_at = |u: f64, t: f64| CircSection {
        p1: p_sph_at(u),
        p2: p_cone_at(u),
        center: torus_center
            + ref_dir * (major_radius * u.cos())
            + perp_y * (major_radius * u.sin()),
        radius,
        uv1: (u_sph_start + (u - u_start), v_sph),
        uv2: (u_cone_start + (u - u_start), v_cone),
        t,
    };
    let section_start = section_at(u_start, 0.0);
    let section_end = section_at(u_end, 1.0);

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Torus(torus),
        pcurve1: pcurve_sph,
        pcurve2: pcurve_cone,
        contact1: contact_sph,
        contact2: contact_cone,
        face1: face_sphere,
        face2: face_cone,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Chamfer between two intersecting spheres — the chamfer surface is an
/// axisymmetric cone connecting the two sphere-side contact circles.
///
/// `d1` is the geodesic distance on sphere1 (arc length along the
/// meridian from the spine, going INTO sphere1's face); `d2` likewise
/// on sphere2. Each sphere's "into face" direction is determined by
/// its convexity (face NOT reversed = convex, going AWAY from the
/// other sphere's center; face REVERSED = concave, going TOWARD).
///
/// All four convex/concave combinations are unified via per-sphere
/// `signed_offset_i = ±1` flipping the meridian arm.
///
/// # Geometry
///
/// Place the C1→C2 line as the symmetry axis. Spine at axial position
/// `a₀ = (R1² − R2² + D²)/(2D)`, radius `r_p = √(R1² − a₀²)`. With
/// `δi = 2 asin(di / (2 Ri))` (the turn whose chord is `di`), contact_i in
/// cylindrical (r, axial) coordinates (axial measured along C1→C2 from C1):
///   contact1.r = r_p cos δ1 + s1 · a₀ · sin δ1
///   contact1.z = a₀ cos δ1 − s1 · r_p · sin δ1
///   contact2.r = r_p cos δ2 + s2 · (D − a₀) · sin δ2
///   contact2.z = D − (D − a₀) cos δ2 + s2 · r_p · sin δ2
///
/// (At s1 = +1 / s2 = +1 the contacts go to the OUTSIDE caps — the
/// usual convex-convex case where each sphere's face is the cap
/// further from the other sphere's center.)
///
/// The chamfer surface is the cone obtained by rotating the line from
/// contact1 to contact2 around the C1→C2 axis. Apex on that axis at
/// `z_apex` where the line P1P2 hits `r = 0`; cone half-angle from
/// the radial plane is determined by the line's slope.
///
/// # Returns
///
/// `Ok(None)` (walker fallback) when:
///   - spheres don't intersect properly (`D ≤ |R1−R2|` or
///     `D ≥ R1+R2`),
///   - contact line is degenerate (r-axial parallel: a flat disk; or
///     constant-r: a cylinder rather than a cone),
///   - sphere axes don't align with C1→C2,
///   - `d1` or `d2` non-positive, or
///   - the spine is degenerate.
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn sphere_sphere_chamfer(
    s1: &brepkit_math::surfaces::SphericalSurface,
    s2: &brepkit_math::surfaces::SphericalSurface,
    spine: &Spine,
    topo: &Topology,
    d1: f64,
    d2: f64,
    face1: FaceId,
    face2: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ConicalSurface;
    use std::f64::consts::PI;

    let tol_lin = ANALYTIC_TOL_LIN;
    let tol_ang = ANALYTIC_TOL_ANG;

    if d1 <= tol_lin || d2 <= tol_lin {
        return Ok(None);
    }
    let s1_signed: f64 = if topo.face(face1)?.is_reversed() {
        -1.0
    } else {
        1.0
    };
    let s2_signed: f64 = if topo.face(face2)?.is_reversed() {
        -1.0
    } else {
        1.0
    };

    let big_r1 = s1.radius();
    let big_r2 = s2.radius();
    let c1 = s1.center();
    let c2 = s2.center();
    let c1_to_c2 = c2 - c1;
    let big_d = c1_to_c2.length();
    if big_d <= tol_lin {
        return Ok(None);
    }
    if big_d <= (big_r1 - big_r2).abs() + tol_lin || big_d >= big_r1 + big_r2 - tol_lin {
        return Ok(None);
    }

    let axis = (c1_to_c2 * (1.0 / big_d)).normalize()?;

    // Axisymmetry guards.
    if s1.z_axis().dot(axis).abs() < 1.0 - tol_ang || s2.z_axis().dot(axis).abs() < 1.0 - tol_ang {
        return Ok(None);
    }

    let a0 = (big_r1 * big_r1 - big_r2 * big_r2 + big_d * big_d) / (2.0 * big_d);
    let r_p_sq = big_r1 * big_r1 - a0 * a0;
    if r_p_sq <= tol_lin * tol_lin {
        return Ok(None);
    }
    let r_p = r_p_sq.sqrt();

    // Contact 1 on sphere 1 in (radial, axial-from-C1) coords.
    let Some(delta1) = chord_turn(d1, big_r1) else {
        return Ok(None);
    };
    let (sin1, cos1) = delta1.sin_cos();
    let p1_r = r_p * cos1 + s1_signed * a0 * sin1;
    let p1_z_from_c1 = a0 * cos1 - s1_signed * r_p * sin1;

    // Contact 2 on sphere 2 in (radial, axial-from-C1) coords. Sphere 2
    // is centered at C2 (axial offset = D from C1), so its formulas use
    // `(D − a0)` (axial distance from C2 to spine) where sphere 1 used
    // `a0`. That structural asymmetry — not `s2_signed` — is what
    // encodes the convex-convex case's "spheres extend away from each
    // other" geometry: in the convex-convex case both contacts lie on
    // their respective FAR caps. `s2_signed` only flips when sphere 2's
    // FACE is reversed (concave), redirecting its meridian arm just
    // like `s1_signed` does for sphere 1.
    let Some(delta2) = chord_turn(d2, big_r2) else {
        return Ok(None);
    };
    let (sin2, cos2) = delta2.sin_cos();
    let p2_r = r_p * cos2 + s2_signed * (big_d - a0) * sin2;
    let p2_z_from_c1 = big_d - (big_d - a0) * cos2 + s2_signed * r_p * sin2;

    // Both contacts have positive radial (must be on the sphere
    // surfaces — not past the pole/equator on the wrong side).
    if p1_r <= tol_lin || p2_r <= tol_lin {
        return Ok(None);
    }

    // Chamfer line P1→P2 in 2D (r, z). For an axisymmetric CONE we
    // need:
    //   - p1_r ≠ p2_r (else line is constant-r ⇒ cylinder, degenerate)
    //   - p1_z ≠ p2_z (else line is constant-z ⇒ flat disk)
    let dr = p2_r - p1_r;
    let dz = p2_z_from_c1 - p1_z_from_c1;
    if dr.abs() <= tol_lin || dz.abs() <= tol_lin {
        return Ok(None);
    }

    // Apex position: line P1→P2 extrapolated to r = 0.
    // r(t) = p1_r + t·dr = 0 ⇒ t = -p1_r/dr.
    // z(t) = p1_z + t·dz = p1_z - p1_r·dz/dr.
    let z_apex_from_c1 = p1_z_from_c1 - p1_r * dz / dr;

    // Cone axis: pointing AWAY from apex toward the contacts. The
    // contacts are at z_from_c1 = p1_z, p2_z; if z_apex < min(p1_z,
    // p2_z) the contacts are above apex and axis = +c1_to_c2; if
    // z_apex > max(p1_z, p2_z) the contacts are below and axis =
    // -c1_to_c2. The mid-contact direction sign tells us which:
    let mid_z_from_c1 = 0.5 * (p1_z_from_c1 + p2_z_from_c1);
    let cone_axis = if mid_z_from_c1 > z_apex_from_c1 {
        axis
    } else {
        -axis
    };

    // Cone half-angle from radial plane: generator from apex to a
    // contact has slope `tan β = |Δz_from_apex| / r_at_contact`.
    let dz_from_apex = mid_z_from_c1 - z_apex_from_c1;
    let r_avg = 0.5 * (p1_r + p2_r);
    let cone_half_angle = (dz_from_apex.abs() / r_avg).atan();
    if cone_half_angle <= 1e-3 || cone_half_angle >= std::f64::consts::FRAC_PI_2 - 1e-3 {
        return Ok(None);
    }

    let chamfer_apex_pos = c1 + axis * z_apex_from_c1;

    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }

    // Reference direction perpendicular to the axis. Inherit sphere1's
    // frame (well-defined when its z-axis is aligned with `axis`).
    let s1_x = s1.x_axis();
    let s1_y = s1.y_axis();
    let ref_dir = if s1_x.cross(axis).length() > tol_ang {
        s1_x
    } else {
        s1_y
    };

    let chamfer_cone =
        ConicalSurface::with_ref_dir(chamfer_apex_pos, cone_axis, cone_half_angle, ref_dir)?;

    let spine_plane_center = c1 + axis * a0;
    let perp_y = axis.cross(ref_dir).normalize()?;
    let u_at = |p: Point3| {
        let v = p - spine_plane_center;
        perp_y.dot(v).atan2(ref_dir.dot(v))
    };
    let p_spine_start = spine.evaluate(topo, 0.0)?;
    let u_start = u_at(p_spine_start);
    let u_end = if is_closed_spine {
        u_start + 2.0 * PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let u_end_raw = u_at(p_spine_end);
        // The arc runs the way its middle lies, round either way.
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        arc_span_end(u_start, u_at(p_spine_mid), u_end_raw)
    };

    let contact1_center = c1 + axis * p1_z_from_c1;
    let contact1_circle =
        brepkit_math::curves::Circle3D::with_axes(contact1_center, axis, p1_r, ref_dir, perp_y)?;
    let contact2_center = c1 + axis * p2_z_from_c1;
    let contact2_circle =
        brepkit_math::curves::Circle3D::with_axes(contact2_center, axis, p2_r, ref_dir, perp_y)?;
    let contact1 = circle_arc_to_nurbs(&contact1_circle, u_start, u_end)?;
    let contact2 = circle_arc_to_nurbs(&contact2_circle, u_start, u_end)?;

    // PCurves on each sphere — constant-v Line2D (axisymmetry guard).
    let sample1 = contact1_circle.evaluate(u_start);
    let v1 = ParametricSurface::project_point(s1, sample1).1;
    let pcurve1 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_start, v1),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);
    let sample2 = contact2_circle.evaluate(u_start);
    let v2 = ParametricSurface::project_point(s2, sample2).1;
    let pcurve2 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_start, v2),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    let p1_at = |u: f64| contact1_circle.evaluate(u);
    let p2_at = |u: f64| contact2_circle.evaluate(u);
    let section_at = |u: f64, t: f64| {
        let p1 = p1_at(u);
        let p2 = p2_at(u);
        let mid = midpoint_3d(p1, p2);
        CircSection {
            p1,
            p2,
            center: mid,
            radius: (p1 - p2).length() * 0.5,
            uv1: (u, v1),
            uv2: (u, v2),
            t,
        }
    };
    let section_start = section_at(u_start, 0.0);
    let section_end = section_at(u_end, 1.0);

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Cone(chamfer_cone),
        pcurve1,
        pcurve2,
        contact1,
        contact2,
        face1,
        face2,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Chamfer between a sphere and a cylinder whose axis passes through
/// the sphere center — the chamfer surface is an axisymmetric cone
/// connecting the sphere-side and cylinder-side contact circles.
///
/// Handles all four convex/concave combinations via per-face
/// `signed_offset_i = ±1` (face NOT reversed = +1, face REVERSED = −1).
/// `signed_offset_sphere` flips the sphere meridian arm; `signed_offset_cyl`
/// flips the cylinder's "into face" axial direction.
///
/// `d1` is the geodesic distance on the sphere; `d2` is the axial
/// distance along the cylinder lateral.
///
/// # Geometry
///
/// Place sphere center at origin, cylinder axis = +z. Spine at axial
/// `a_spine = ±h_s = ±√(R_s² − r_c²)`, radial `r_c`. With
/// `δ = 2 asin(d1 / (2 R_s))`, `s_sph` = sphere signed_offset, `s_cyl` =
/// cylinder signed_offset:
///
///   sphere_arm_sign = −spine_sign · s_sph
///   r_sph = r_c · cos δ + sphere_arm_sign · a_spine · sin δ
///         = r_c · cos δ − s_sph · h_s · sin δ      (using a_spine = spine_sign·h_s)
///   z_sph = a_spine · cos δ + s_sph · spine_sign · r_c · sin δ
///
///   z_cyl = a_spine − spine_sign · s_cyl · d2
///   r_cyl = r_c
///
/// For convex-convex (s_sph = s_cyl = +1) sphere goes toward the cap
/// AWAY from cylinder; cylinder goes AWAY from sphere along axis. For
/// concave (s = −1) the corresponding face flips its meridian arm.
///
/// The chamfer surface is the cone generated by rotating the line from
/// (r_sph, z_sph) to (r_cyl, z_cyl) around the cylinder axis. Apex on
/// the axis at `z_apex = z_sph − r_sph · (z_cyl − z_sph)/(r_cyl − r_sph)`.
///
/// # Returns
///
/// `Ok(None)` (walker fallback) when:
///   - sphere center isn't on the cylinder axis line,
///   - sphere parametric z-axis isn't aligned with cyl axis,
///   - sphere doesn't enclose cylinder (`r_c ≥ R_s`),
///   - the spine isn't at one of the two intersection circles
///     (axial = ±h_s, radial = r_c),
///   - chamfer line is degenerate (Δr ≈ 0 or Δz ≈ 0), or
///   - `d1` or `d2` non-positive.
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn sphere_cylinder_chamfer(
    sph: &brepkit_math::surfaces::SphericalSurface,
    cyl: &brepkit_math::surfaces::CylindricalSurface,
    spine: &Spine,
    topo: &Topology,
    d1: f64,
    d2: f64,
    face_sphere: FaceId,
    face_cyl: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ConicalSurface;
    use std::f64::consts::PI;

    let tol_lin = ANALYTIC_TOL_LIN;
    let tol_ang = ANALYTIC_TOL_ANG;

    if d1 <= tol_lin || d2 <= tol_lin {
        return Ok(None);
    }
    let s_sph: f64 = if topo.face(face_sphere)?.is_reversed() {
        -1.0
    } else {
        1.0
    };
    let s_cyl: f64 = if topo.face(face_cyl)?.is_reversed() {
        -1.0
    } else {
        1.0
    };

    let big_r_s = sph.radius();
    let r_c = cyl.radius();
    let c_s = sph.center();
    let cyl_origin = cyl.origin();
    let cyl_axis = cyl.axis();

    // Sphere center on cylinder axis line.
    let to_sphere = c_s - cyl_origin;
    let to_sphere_v = Vec3::new(to_sphere.x(), to_sphere.y(), to_sphere.z());
    let along = to_sphere_v.dot(cyl_axis);
    let perp = to_sphere_v - cyl_axis * along;
    if perp.length() > tol_lin {
        return Ok(None);
    }

    // Sphere parametric axis aligned with cyl axis.
    if sph.z_axis().dot(cyl_axis).abs() < 1.0 - tol_ang {
        return Ok(None);
    }

    if r_c >= big_r_s - tol_lin {
        return Ok(None);
    }
    let h_s_sq = big_r_s * big_r_s - r_c * r_c;
    let h_s = h_s_sq.sqrt();

    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }
    let p_spine_sample = spine.evaluate(topo, 0.0)?;
    let to_sample = p_spine_sample - c_s;
    let to_sample_v = Vec3::new(to_sample.x(), to_sample.y(), to_sample.z());
    let sample_axial = to_sample_v.dot(cyl_axis);
    let sample_radial_v = to_sample_v - cyl_axis * sample_axial;
    let sample_radial = sample_radial_v.length();
    if (sample_axial.abs() - h_s).abs() > tol_lin || (sample_radial - r_c).abs() > tol_lin {
        return Ok(None);
    }
    let spine_sign = if sample_axial >= 0.0 { 1.0 } else { -1.0 };
    let a_spine = spine_sign * h_s;

    // Sphere contact along meridian going INTO sphere face. For
    // convex (s_sph=+1) this is the cap AWAY from cylinder; for
    // concave (s_sph=−1) it's the cap TOWARD cylinder. The
    // sphere_arm_sign (= −spine_sign · s_sph) selects the meridian
    // direction.
    let Some(delta) = chord_turn(d1, big_r_s) else {
        return Ok(None);
    };
    let (sin_d, cos_d) = delta.sin_cos();
    let r_sph = r_c * cos_d - s_sph * h_s * sin_d;
    let z_sph = a_spine * cos_d + s_sph * r_c * spine_sign * sin_d;
    if r_sph <= tol_lin {
        // Sphere meridian swept past the pole — d1 too large.
        // (Only reachable for s_sph = +1, where r_sph = r_c·cos δ −
        // h_s·sin δ shrinks with δ. For s_sph = −1, r_sph =
        // r_c·cos δ + h_s·sin δ grows monotonically and never reaches
        // zero.)
        return Ok(None);
    }

    // Cylinder contact going INTO cylinder material from spine. For
    // convex (s_cyl=+1) we go AWAY from sphere along axis; for concave
    // (s_cyl=−1, cylinder = hole tool) we go TOWARD sphere.
    let r_cyl = r_c;
    let z_cyl = a_spine - spine_sign * s_cyl * d2;

    // Chamfer line P_sph → P_cyl in (r, axial) coords.
    let dr = r_cyl - r_sph;
    let dz = z_cyl - z_sph;
    if dr.abs() <= tol_lin || dz.abs() <= tol_lin {
        return Ok(None);
    }

    // Apex on cyl axis at the line's r=0 intersection.
    let z_apex = z_sph - r_sph * dz / dr;
    let mid_z = 0.5 * (z_sph + z_cyl);
    let chamfer_axis = if mid_z > z_apex { cyl_axis } else { -cyl_axis };
    let r_avg = 0.5 * (r_sph + r_cyl);
    let cone_half_angle = ((mid_z - z_apex).abs() / r_avg).atan();
    if cone_half_angle <= 1e-3 || cone_half_angle >= std::f64::consts::FRAC_PI_2 - 1e-3 {
        return Ok(None);
    }

    let chamfer_apex_pos = c_s + cyl_axis * z_apex;

    // Build chamfer cone using the cyl frame as ref dir.
    // `cyl.x_axis()` is always perpendicular to `cyl_axis` by
    // construction, so we don't need a fallback to `cyl_y`.
    let ref_dir = cyl.x_axis();
    let chamfer_cone =
        ConicalSurface::with_ref_dir(chamfer_apex_pos, chamfer_axis, cone_half_angle, ref_dir)?;

    let spine_plane_center = c_s + cyl_axis * a_spine;
    let perp_y = cyl_axis.cross(ref_dir).normalize()?;
    let u_at = |p: Point3| {
        let v = p - spine_plane_center;
        perp_y.dot(v).atan2(ref_dir.dot(v))
    };
    let u_start = u_at(p_spine_sample);
    let u_end = if is_closed_spine {
        u_start + 2.0 * PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let u_end_raw = u_at(p_spine_end);
        // The arc runs the way its middle lies, round either way.
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        arc_span_end(u_start, u_at(p_spine_mid), u_end_raw)
    };

    let sph_contact_center = c_s + cyl_axis * z_sph;
    let contact_sph_circle = brepkit_math::curves::Circle3D::with_axes(
        sph_contact_center,
        cyl_axis,
        r_sph,
        ref_dir,
        perp_y,
    )?;
    let cyl_contact_center = c_s + cyl_axis * z_cyl;
    let contact_cyl_circle = brepkit_math::curves::Circle3D::with_axes(
        cyl_contact_center,
        cyl_axis,
        r_cyl,
        ref_dir,
        perp_y,
    )?;
    let contact_sph = circle_arc_to_nurbs(&contact_sph_circle, u_start, u_end)?;
    let contact_cyl = circle_arc_to_nurbs(&contact_cyl_circle, u_start, u_end)?;

    // PCurves on each surface, derived in the surface's own u frame.
    let sample_sph = contact_sph_circle.evaluate(u_start);
    let (u_sph_start, v_sph) = ParametricSurface::project_point(sph, sample_sph);
    let pcurve_sph = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_sph_start, v_sph),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);
    let sample_cyl = contact_cyl_circle.evaluate(u_start);
    let u_cyl_start = ParametricSurface::project_point(cyl, sample_cyl).0;
    let v_cyl = cyl_v_at_point(cyl, sample_cyl);
    let pcurve_cyl = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_cyl_start, v_cyl),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    let p_sph_at = |u: f64| contact_sph_circle.evaluate(u);
    let p_cyl_at = |u: f64| contact_cyl_circle.evaluate(u);
    let section_at = |u: f64, t: f64| {
        let p1 = p_sph_at(u);
        let p2 = p_cyl_at(u);
        let mid = midpoint_3d(p1, p2);
        CircSection {
            p1,
            p2,
            center: mid,
            radius: (p1 - p2).length() * 0.5,
            uv1: (u_sph_start + (u - u_start), v_sph),
            uv2: (u_cyl_start + (u - u_start), v_cyl),
            t,
        }
    };
    let section_start = section_at(u_start, 0.0);
    let section_end = section_at(u_end, 1.0);

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Cone(chamfer_cone),
        pcurve1: pcurve_sph,
        pcurve2: pcurve_cyl,
        contact1: contact_sph,
        contact2: contact_cyl,
        face1: face_sphere,
        face2: face_cyl,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Chamfer between a sphere and a cone whose axis passes through the
/// sphere center — the chamfer surface is an axisymmetric cone
/// connecting the sphere-side and cone-side contact circles.
///
/// `d1` is the geodesic distance on the sphere (arc length along the
/// meridian from the spine, going INTO sphere face); `d2` is the
/// linear distance along the cone's generator (going INTO cone
/// material from the spine, toward the apex).
///
/// Handles all four convex/concave combinations via per-face
/// `signed_offset_i = ±1`. `s_sph` flips the sphere meridian arm;
/// `s_cone` flips the cone-generator direction (toward vs away from
/// apex).
///
/// # Geometry
///
/// Place sphere center at origin, cone axis = +z, cone apex at
/// `(0, 0, −h_signed)`. Spine on sphere ∩ cone: `r² + z² = R_s²` AND
/// `r = (z + h_signed) · cot β`.
///
/// With `δ1 = 2 asin(d1 / (2 R_s))` and
/// `sphere_arm_sign = −spine_sign · s_sph`:
///   r_sph = r_spine · cos δ1 + sphere_arm_sign · spine_z · sin δ1
///   z_sph = spine_z · cos δ1 − sphere_arm_sign · r_spine · sin δ1
///
/// Cone contact along the generator. For convex (s_cone=+1) the
/// "into face" direction is TOWARD apex; for concave (s_cone=−1, cone
/// is a hole tool) it's AWAY from apex:
///   r_cone = r_spine − s_cone · d2 · cos β
///   z_cone = spine_z − s_cone · d2 · sin β
///
/// The chamfer surface is the cone obtained by rotating the line
/// P_sph → P_cone around the cone axis. Apex on axis at the line's
/// r=0 intersection.
///
/// # Returns
///
/// `Ok(None)` (walker fallback) when:
///   - sphere center isn't on the cone axis line,
///   - sphere parametric z-axis isn't aligned with cone axis,
///   - β is degenerate (≤ tol or ≥ π/2 − tol),
///   - the spine isn't at a valid sphere ∩ cone intersection circle,
///   - chamfer line is degenerate (Δr ≈ 0 or Δz ≈ 0), or
///   - `d1` or `d2` non-positive.
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn sphere_cone_chamfer(
    sph: &brepkit_math::surfaces::SphericalSurface,
    cone: &brepkit_math::surfaces::ConicalSurface,
    spine: &Spine,
    topo: &Topology,
    d1: f64,
    d2: f64,
    face_sphere: FaceId,
    face_cone: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ConicalSurface;
    use std::f64::consts::PI;

    let tol_lin = ANALYTIC_TOL_LIN;
    let tol_ang = ANALYTIC_TOL_ANG;

    if d1 <= tol_lin || d2 <= tol_lin {
        return Ok(None);
    }
    let s_sph: f64 = if topo.face(face_sphere)?.is_reversed() {
        -1.0
    } else {
        1.0
    };
    let s_cone: f64 = if topo.face(face_cone)?.is_reversed() {
        -1.0
    } else {
        1.0
    };

    let big_r_s = sph.radius();
    let c_s = sph.center();
    let cone_apex = cone.apex();
    let cone_axis = cone.axis();
    let beta = cone.half_angle();

    // Sphere center on cone axis line.
    let to_sphere = c_s - cone_apex;
    let to_sphere_v = Vec3::new(to_sphere.x(), to_sphere.y(), to_sphere.z());
    let along = to_sphere_v.dot(cone_axis);
    let perp = to_sphere_v - cone_axis * along;
    if perp.length() > tol_lin {
        return Ok(None);
    }

    // Sphere z-axis aligned with cone axis.
    if sph.z_axis().dot(cone_axis).abs() < 1.0 - tol_ang {
        return Ok(None);
    }

    let (sin_b, cos_b) = beta.sin_cos();
    if sin_b <= tol_lin || cos_b <= tol_lin {
        return Ok(None);
    }
    let cot_b = cos_b / sin_b;

    let h_signed = along; // axial offset of sphere center from apex along cone_axis

    // Spine validation: solve sphere ∩ cone for the two candidate spine
    // axials (in sphere-centered coords).
    let qa = 1.0 / (sin_b * sin_b);
    let qb = 2.0 * h_signed * cot_b * cot_b;
    let qc = h_signed * h_signed * cot_b * cot_b - big_r_s * big_r_s;
    let q_disc = qb * qb - 4.0 * qa * qc;
    if q_disc <= tol_lin * tol_lin {
        return Ok(None);
    }
    let q_disc_sqrt = q_disc.sqrt();
    let z_spine_root_a = (-qb + q_disc_sqrt) / (2.0 * qa);
    let z_spine_root_b = (-qb - q_disc_sqrt) / (2.0 * qa);

    // Match the spine sample.
    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }
    let p_spine_sample = spine.evaluate(topo, 0.0)?;
    let to_sample = p_spine_sample - c_s;
    let to_sample_v = Vec3::new(to_sample.x(), to_sample.y(), to_sample.z());
    let sample_axial = to_sample_v.dot(cone_axis);
    let sample_radial_v = to_sample_v - cone_axis * sample_axial;
    let sample_radial = sample_radial_v.length();
    let spine_match_tol = tol_lin * 1e3;
    let spine_z = if (sample_axial - z_spine_root_a).abs() < spine_match_tol {
        z_spine_root_a
    } else if (sample_axial - z_spine_root_b).abs() < spine_match_tol {
        z_spine_root_b
    } else {
        return Ok(None);
    };
    let r_spine = (spine_z + h_signed) * cot_b;
    if r_spine <= tol_lin || (sample_radial - r_spine).abs() > spine_match_tol {
        return Ok(None);
    }
    // Spine must be above apex along cone_axis (spine_z + h_signed > 0
    // for r_spine > 0 with cot β > 0).
    if spine_z + h_signed <= tol_lin {
        return Ok(None);
    }

    // Sphere-side contact going INTO sphere face. For convex (s_sph=+1)
    // this is the cap AWAY from cone (`sphere_arm_sign = -spine_sign`);
    // for concave (s_sph=-1) it's the cap TOWARD cone (sign flipped).
    let spine_sign = if spine_z >= 0.0 { 1.0 } else { -1.0 };
    let sphere_arm_sign = -spine_sign * s_sph;
    let Some(delta1) = chord_turn(d1, big_r_s) else {
        return Ok(None);
    };
    let (sin_d1, cos_d1) = delta1.sin_cos();
    let r_sph = r_spine * cos_d1 + sphere_arm_sign * spine_z * sin_d1;
    let z_sph = spine_z * cos_d1 - sphere_arm_sign * r_spine * sin_d1;
    if r_sph <= tol_lin {
        // Sphere meridian swept past the pole — d1 too large.
        // (Reachable in both convex and concave depending on direction;
        // the sign of `sphere_arm_sign · spine_z` decides whether r_sph
        // shrinks or grows with d1.)
        return Ok(None);
    }

    // Cone-side contact along the generator. For convex (s_cone=+1) we
    // go TOWARD apex (away from spine on the apex side). For concave
    // (s_cone=−1, cone is a hole tool) we go AWAY from apex along the
    // generator. The cone-arm sign is `s_cone` directly (since the
    // generator unit vector going TOWARD apex is `-(cos β, sin β)` in
    // r-z, and `−s_cone` flips the sign for concave).
    let r_cone = r_spine - s_cone * d2 * cos_b;
    let z_cone = spine_z - s_cone * d2 * sin_b;
    if r_cone <= tol_lin {
        // Cone overshoot toward the apex — only reachable for the convex
        // case (s_cone = +1). For concave (s_cone = −1), `r_cone =
        // r_spine + d2·cos β` strictly grows with d2 and never reaches
        // tol; this branch is dead in concave but harmless.
        return Ok(None);
    }

    // Chamfer line from sphere-contact to cone-contact in (r, z).
    let dr = r_cone - r_sph;
    let dz = z_cone - z_sph;
    if dr.abs() <= tol_lin || dz.abs() <= tol_lin {
        return Ok(None);
    }

    // Apex of chamfer cone on axis at line P_sph→P_cone extrapolated to r=0.
    let z_apex_chamfer = z_sph - r_sph * dz / dr;
    let mid_z = 0.5 * (z_sph + z_cone);
    let chamfer_axis = if mid_z > z_apex_chamfer {
        cone_axis
    } else {
        -cone_axis
    };
    let r_avg = 0.5 * (r_sph + r_cone);
    let cone_half_angle = ((mid_z - z_apex_chamfer).abs() / r_avg).atan();
    if cone_half_angle <= 1e-3 || cone_half_angle >= std::f64::consts::FRAC_PI_2 - 1e-3 {
        return Ok(None);
    }

    let chamfer_apex_pos = c_s + cone_axis * z_apex_chamfer;

    // Build chamfer cone using cone's frame as ref dir (cone.x_axis()
    // is always perpendicular to cone_axis).
    let ref_dir = cone.x_axis();
    let chamfer_cone =
        ConicalSurface::with_ref_dir(chamfer_apex_pos, chamfer_axis, cone_half_angle, ref_dir)?;

    let spine_plane_center = c_s + cone_axis * spine_z;
    let perp_y = cone_axis.cross(ref_dir).normalize()?;
    let u_at = |p: Point3| {
        let v = p - spine_plane_center;
        perp_y.dot(v).atan2(ref_dir.dot(v))
    };
    let u_start = u_at(p_spine_sample);
    let u_end = if is_closed_spine {
        u_start + 2.0 * PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let u_end_raw = u_at(p_spine_end);
        // The arc runs the way its middle lies, round either way.
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        arc_span_end(u_start, u_at(p_spine_mid), u_end_raw)
    };

    let sph_contact_center = c_s + cone_axis * z_sph;
    let contact_sph_circle = brepkit_math::curves::Circle3D::with_axes(
        sph_contact_center,
        cone_axis,
        r_sph,
        ref_dir,
        perp_y,
    )?;
    let cone_contact_center = c_s + cone_axis * z_cone;
    let contact_cone_circle = brepkit_math::curves::Circle3D::with_axes(
        cone_contact_center,
        cone_axis,
        r_cone,
        ref_dir,
        perp_y,
    )?;
    let contact_sph = circle_arc_to_nurbs(&contact_sph_circle, u_start, u_end)?;
    let contact_cone = circle_arc_to_nurbs(&contact_cone_circle, u_start, u_end)?;

    // PCurves on each surface — derive u in surface's own frame.
    let sample_sph = contact_sph_circle.evaluate(u_start);
    let (u_sph_start, v_sph) = ParametricSurface::project_point(sph, sample_sph);
    let pcurve_sph = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_sph_start, v_sph),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);
    let sample_cone = contact_cone_circle.evaluate(u_start);
    let (u_cone_start, v_cone) = ParametricSurface::project_point(cone, sample_cone);
    let pcurve_cone = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_cone_start, v_cone),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    let p_sph_at = |u: f64| contact_sph_circle.evaluate(u);
    let p_cone_at = |u: f64| contact_cone_circle.evaluate(u);
    let section_at = |u: f64, t: f64| {
        let p1 = p_sph_at(u);
        let p2 = p_cone_at(u);
        let mid = midpoint_3d(p1, p2);
        CircSection {
            p1,
            p2,
            center: mid,
            radius: (p1 - p2).length() * 0.5,
            uv1: (u_sph_start + (u - u_start), v_sph),
            uv2: (u_cone_start + (u - u_start), v_cone),
            t,
        }
    };
    let section_start = section_at(u_start, 0.0);
    let section_end = section_at(u_end, 1.0);

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Cone(chamfer_cone),
        pcurve1: pcurve_sph,
        pcurve2: pcurve_cone,
        contact1: contact_sph,
        contact2: contact_cone,
        face1: face_sphere,
        face2: face_cone,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Fillet between two cylinders with **parallel axes**, intersecting in
/// a pair of straight lines (not circles). The rolling-ball blend is an
/// exact cylinder around an axis parallel to the original cylinder axes.
///
/// This is the only cylinder × cylinder configuration with a clean
/// closed-form blend — perpendicular or oblique-axis cylinders intersect
/// in a 4th-degree curve and require the walker.
///
/// Handles all four convex/concave combinations via per-face
/// `signed_offset_i = ±1`.
///
/// # Geometry
///
/// Place cyl1 axis = +z through origin (axis-aligned in cyl1's frame).
/// cyl2 axis is parallel; project its origin offset onto the perpendicular
/// plane to get displacement vector `d_perp` of length `D`. The two cyls
/// intersect when `|r1 − r2| < D < r1 + r2`; their intersection consists
/// of two straight lines parallel to the cyl axes at perpendicular
/// position
///   x_spine = (r1² − r2² + D²) / (2D)   along d_perp from cyl1 axis,
///   y_spine = ±√(r1² − x_spine²)        perpendicular to both.
///
/// With `Q1 = r1 + s1·r`, `Q2 = r2 + s2·r`, the rolling-ball position
/// follows the same algebra:
///   x_ball = (Q1² − Q2² + D²) / (2D),
///   y_ball = sign(spine_y) · √(Q1² − x_ball²).
///
/// The fillet surface is the cylinder of radius `r` around the ball
/// trajectory line `(x_ball, y_ball, z)`. Cyl1-side contact line at
/// `(R1·x_ball/Q1, R1·y_ball/Q1, z)`, cyl2-side at `(D + R2·(x_ball−D)/Q2,
/// R2·y_ball/Q2, z)`.
///
/// # Returns
///
/// `Ok(None)` (walker fallback) when:
///   - cylinder axes aren't parallel (general cyl-cyl is non-analytic),
///   - cylinders don't intersect (`D ≤ |r1−r2|` or `D ≥ r1+r2`),
///   - effective radii collapse (`Q_i ≤ tol`),
///   - the spine isn't on one of the two intersection lines, or
///   - the spine is degenerate.
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn cylinder_cylinder_fillet(
    cyl1: &brepkit_math::surfaces::CylindricalSurface,
    cyl2: &brepkit_math::surfaces::CylindricalSurface,
    spine: &Spine,
    topo: &Topology,
    radius: f64,
    face1: FaceId,
    face2: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::CylindricalSurface;

    let tol_lin = ANALYTIC_TOL_LIN;
    let tol_ang = ANALYTIC_TOL_ANG;

    if radius <= tol_lin {
        return Ok(None);
    }
    let s1: f64 = if topo.face(face1)?.is_reversed() {
        -1.0
    } else {
        1.0
    };
    let s2: f64 = if topo.face(face2)?.is_reversed() {
        -1.0
    } else {
        1.0
    };

    let r1 = cyl1.radius();
    let r2 = cyl2.radius();
    let a1 = cyl1.axis();
    let a2 = cyl2.axis();

    // Cylinder axes must be parallel (or anti-parallel).
    if a1.dot(a2).abs() < 1.0 - tol_ang {
        return Ok(None);
    }
    // Use cyl1's axis as the canonical direction; flip cyl2's if needed.
    let a_cyl = a1; // shared direction

    // Perpendicular displacement from cyl1 axis to cyl2 axis.
    let o1 = cyl1.origin();
    let o2 = cyl2.origin();
    let d_axes = o2 - o1;
    let d_axes_v = Vec3::new(d_axes.x(), d_axes.y(), d_axes.z());
    let along = d_axes_v.dot(a_cyl);
    let d_perp = d_axes_v - a_cyl * along;
    let big_d = d_perp.length();
    if big_d <= tol_lin {
        // Coaxial cylinders — no intersection (parallel surfaces).
        return Ok(None);
    }

    // Intersection requires |r1 − r2| < D < r1 + r2.
    if big_d <= (r1 - r2).abs() + tol_lin || big_d >= r1 + r2 - tol_lin {
        return Ok(None);
    }

    // Build local frame in the perpendicular plane: x̂ along d_perp,
    // ŷ perpendicular (in the perpendicular plane).
    let x_hat = d_perp * (1.0 / big_d);
    let y_hat = a_cyl.cross(x_hat).normalize()?;

    // Spine geometry (sphere-cylinder pattern, but with two LINEAR spines).
    let x_spine = (r1 * r1 - r2 * r2 + big_d * big_d) / (2.0 * big_d);
    let y_spine_sq = r1 * r1 - x_spine * x_spine;
    if y_spine_sq <= tol_lin * tol_lin {
        return Ok(None);
    }
    let y_spine_abs = y_spine_sq.sqrt();

    // Spine validation: parallel-axis cyl-cyl spines are LINEAR (parallel
    // to the cyl axes), so a closed spine signals degenerate or erroneous
    // input — straight lines can't form loops. Bail to walker.
    let edges = spine.edges();
    if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        if e.start() == e.end() {
            return Ok(None);
        }
    }
    let spine_len = spine.length();
    if spine_len < tol_lin {
        return Ok(None);
    }
    let p_spine_sample = spine.evaluate(topo, 0.0)?;
    let to_sample = p_spine_sample - o1;
    let to_sample_v = Vec3::new(to_sample.x(), to_sample.y(), to_sample.z());
    let sample_x = to_sample_v.dot(x_hat);
    let sample_y = to_sample_v.dot(y_hat);
    let spine_match_tol = tol_lin * 1e3;
    if (sample_x - x_spine).abs() > spine_match_tol {
        return Ok(None);
    }
    let y_spine = if (sample_y - y_spine_abs).abs() < spine_match_tol {
        y_spine_abs
    } else if (sample_y + y_spine_abs).abs() < spine_match_tol {
        -y_spine_abs
    } else {
        return Ok(None);
    };
    let y_sign = if y_spine >= 0.0 { 1.0 } else { -1.0 };

    let q1 = r1 + s1 * radius;
    let q2 = r2 + s2 * radius;
    if q1 <= tol_lin || q2 <= tol_lin {
        return Ok(None);
    }

    // Rolling-ball center in (x, y) of the perpendicular plane.
    let x_ball = (q1 * q1 - q2 * q2 + big_d * big_d) / (2.0 * big_d);
    let y_ball_sq = q1 * q1 - x_ball * x_ball;
    if y_ball_sq <= tol_lin * tol_lin {
        return Ok(None);
    }
    let y_ball = y_sign * y_ball_sq.sqrt();

    let p_spine_start = p_spine_sample;
    let spine_tangent = spine.tangent(topo, 0.0)?;
    // Confirm spine direction is parallel to the cyl axis (linear spine
    // must be along the parallel axis).
    if spine_tangent.dot(a_cyl).abs() < 1.0 - tol_ang {
        return Ok(None);
    }
    let p_spine_end = spine.evaluate(topo, spine_len)?;

    // Project spine endpoints axially to (x_spine, y_spine, z).
    // The spine line has fixed (x, y) in cyl1's frame; only z varies.
    // Get z extent from spine endpoint axials relative to o1.
    let to_start = p_spine_start - o1;
    let to_start_v = Vec3::new(to_start.x(), to_start.y(), to_start.z());
    let z_start = to_start_v.dot(a_cyl);
    let to_end = p_spine_end - o1;
    let to_end_v = Vec3::new(to_end.x(), to_end.y(), to_end.z());
    let z_end = to_end_v.dot(a_cyl);

    // Fillet cylinder: axis parallel to a_cyl, origin at the ball line
    // at the spine_start z.
    let ball_line_origin = o1 + x_hat * x_ball + y_hat * y_ball + a_cyl * z_start;
    let fillet_cyl = CylindricalSurface::new(ball_line_origin, a_cyl, radius)?;

    // Cyl1 contact line in 3D: (r1·x_ball/q1, r1·y_ball/q1, z) in cyl1's frame.
    let c1_x = r1 * x_ball / q1;
    let c1_y = r1 * y_ball / q1;
    let c1_start = o1 + x_hat * c1_x + y_hat * c1_y + a_cyl * z_start;
    let c1_end = o1 + x_hat * c1_x + y_hat * c1_y + a_cyl * z_end;

    // Cyl2 contact line in 3D: ((D + R2·(x_ball−D)/q2), R2·y_ball/q2, z)
    // in cyl1's frame.
    let c2_x = big_d + r2 * (x_ball - big_d) / q2;
    let c2_y = r2 * y_ball / q2;
    let c2_start = o1 + x_hat * c2_x + y_hat * c2_y + a_cyl * z_start;
    let c2_end = o1 + x_hat * c2_x + y_hat * c2_y + a_cyl * z_end;

    let contact1 = nurbs_line(c1_start, c1_end)?;
    let contact2 = nurbs_line(c2_start, c2_end)?;

    // PCurves: each contact line lies at constant cyl-radial direction
    // on its respective cylinder — so it's a constant-u line with v
    // ranging over [z_start, z_end] (cylinder's v parameter is axial).
    let u1 = ParametricSurface::project_point(cyl1, c1_start).0;
    let v1_start = cyl_v_at_point(cyl1, c1_start);
    let v1_end = cyl_v_at_point(cyl1, c1_end);
    let pcurve1 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u1, v1_start),
        brepkit_math::vec::Vec2::new(0.0, v1_end - v1_start),
    )?);
    let u2 = ParametricSurface::project_point(cyl2, c2_start).0;
    let v2_start = cyl_v_at_point(cyl2, c2_start);
    let v2_end = cyl_v_at_point(cyl2, c2_end);
    let pcurve2 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u2, v2_start),
        brepkit_math::vec::Vec2::new(0.0, v2_end - v2_start),
    )?);

    let section_start = CircSection {
        p1: c1_start,
        p2: c2_start,
        center: ball_line_origin,
        radius,
        uv1: (u1, v1_start),
        uv2: (u2, v2_start),
        t: 0.0,
    };
    let ball_end = ball_line_origin + a_cyl * (z_end - z_start);
    let section_end = CircSection {
        p1: c1_end,
        p2: c2_end,
        center: ball_end,
        radius,
        uv1: (u1, v1_end),
        uv2: (u2, v2_end),
        t: 1.0,
    };

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Cylinder(fillet_cyl),
        pcurve1,
        pcurve2,
        contact1,
        contact2,
        face1,
        face2,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Fillet between two **coaxial** cones with different half-angles —
/// the rolling-ball blend is an exact torus around the shared axis.
///
/// The two cones must share the SAME axis line (axes coincident) AND
/// have different half-angles; otherwise the cones either don't
/// intersect or coincide identically. When both conditions hold,
/// they intersect in a single circle on the shared axis.
///
/// Handles all four convex/concave combinations via per-face
/// `signed_offset_i = ±1`.
///
/// # Geometry
///
/// Place the shared axis = +z, cone1 apex at z = 0 (β1), cone2 apex at
/// z = h_2 (β2). At axial z, cone_i radius = (z − z_apex_i) · cot β_i.
/// Setting equal yields the spine z:
///   z_spine = h_2 · cos β2 · sin β1 / sin(β1 − β2)
/// and r_spine = z_spine · cot β1 (must be > 0; both cones must exist
/// at z_spine).
///
/// For the rolling ball, two linear cone-tangency constraints
/// (one per cone) solve uniquely for `(R_t, z_b)`:
///   z_b = [h_2 · cos β2 · sin β1 + r · (s1 · sin β2 − s2 · sin β1)] / sin(β1 − β2)
///   R_t = [z_b · (cos β1 − cos β2) + h_2 · cos β2 + (s1 − s2) · r] / (sin β1 − sin β2)
/// Note: unlike sphere-cone, there's no quadratic — the rolling ball
/// has a unique position because the cone-cone intersection is a
/// SINGLE circle (not a pair).
///
/// # Returns
///
/// `Ok(None)` (walker fallback) when:
///   - cones aren't coaxial (axis lines don't coincide),
///   - half-angles equal (sin(β1−β2) ≈ 0; cones identical or shifted),
///   - resulting r_spine ≤ tol or major < minor (spindle), or
///   - the spine isn't at the predicted (axial, radial) position, or
///   - the spine is degenerate.
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn cone_cone_coaxial_fillet(
    cone1: &brepkit_math::surfaces::ConicalSurface,
    cone2: &brepkit_math::surfaces::ConicalSurface,
    spine: &Spine,
    topo: &Topology,
    radius: f64,
    face1: FaceId,
    face2: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ToroidalSurface;
    use std::f64::consts::PI;

    let tol_lin = ANALYTIC_TOL_LIN;
    let tol_ang = ANALYTIC_TOL_ANG;

    if radius <= tol_lin {
        return Ok(None);
    }
    let s1: f64 = if topo.face(face1)?.is_reversed() {
        -1.0
    } else {
        1.0
    };
    let s2: f64 = if topo.face(face2)?.is_reversed() {
        -1.0
    } else {
        1.0
    };

    let beta1 = cone1.half_angle();
    let beta2 = cone2.half_angle();
    let apex1 = cone1.apex();
    let apex2 = cone2.apex();
    let axis1 = cone1.axis();
    let axis2 = cone2.axis();

    // Axes must point in the SAME direction. Cone axis direction is
    // geometrically significant: flipping the axis selects the opposite
    // nappe (v ≥ 0 from apex). Anti-parallel axes would feed the
    // formulas the wrong cone, producing incorrect z_spine and
    // potentially silently bypassing the spine-validation gate. Reject.
    if axis1.dot(axis2) < 1.0 - tol_ang {
        return Ok(None);
    }
    let a_cone = axis1; // shared axis direction

    // Apex line: A2 must lie on the line through A1 along a_cone.
    let to_apex2 = apex2 - apex1;
    let to_apex2_v = Vec3::new(to_apex2.x(), to_apex2.y(), to_apex2.z());
    let along = to_apex2_v.dot(a_cone);
    let perp = to_apex2_v - a_cone * along;
    if perp.length() > tol_lin {
        return Ok(None);
    }
    let h_2 = along; // axial offset of cone2 apex from cone1 apex.

    // Different half-angles required. With both half-angles in
    // (0, π/2) (per `ConicalSurface::new`), `sin` is strictly monotone,
    // so `sin(β1 − β2) ≈ 0 ⇔ β1 ≈ β2 ⇔ sin β1 ≈ sin β2`. A single
    // sin-minus check therefore suffices; sin_diff has the same zero set.
    let (sin_b1, cos_b1) = beta1.sin_cos();
    let (sin_b2, cos_b2) = beta2.sin_cos();
    let sin_diff = sin_b1 - sin_b2;
    let sin_minus = (beta1 - beta2).sin();
    if sin_minus.abs() <= tol_ang {
        return Ok(None);
    }

    // Solve linear system for (R_t, z_b).
    let z_b = (h_2 * cos_b2 * sin_b1 + radius * (s1 * sin_b2 - s2 * sin_b1)) / sin_minus;
    let r_t = (z_b * (cos_b1 - cos_b2) + h_2 * cos_b2 + (s1 - s2) * radius) / sin_diff;
    if r_t <= tol_lin {
        return Ok(None);
    }

    let major_radius = r_t;
    let minor_radius = radius;
    if major_radius < minor_radius - tol_lin {
        return Ok(None);
    }

    // Spine z (r=0 case) and r_spine.
    let z_spine = h_2 * cos_b2 * sin_b1 / sin_minus;
    let cot_b1 = cos_b1 / sin_b1;
    let r_spine = z_spine * cot_b1;
    if r_spine <= tol_lin {
        return Ok(None);
    }

    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }
    let p_spine_sample = spine.evaluate(topo, 0.0)?;
    let to_sample = p_spine_sample - apex1;
    let to_sample_v = Vec3::new(to_sample.x(), to_sample.y(), to_sample.z());
    let sample_axial = to_sample_v.dot(a_cone);
    let sample_radial_v = to_sample_v - a_cone * sample_axial;
    let sample_radial = sample_radial_v.length();
    let spine_match_tol = tol_lin * 1e3;
    if (sample_axial - z_spine).abs() > spine_match_tol
        || (sample_radial - r_spine).abs() > spine_match_tol
    {
        return Ok(None);
    }

    let ref_dir = cone1.x_axis();
    let torus_center = apex1 + a_cone * z_b;
    let torus = ToroidalSurface::with_axis_and_ref_dir(
        torus_center,
        major_radius,
        minor_radius,
        a_cone,
        ref_dir,
    )?;

    let spine_plane_center = apex1 + a_cone * z_spine;
    let perp_y = a_cone.cross(ref_dir).normalize()?;
    let u_at = |p: Point3| {
        let v = p - spine_plane_center;
        perp_y.dot(v).atan2(ref_dir.dot(v))
    };
    let u_start = u_at(p_spine_sample);
    let u_end = if is_closed_spine {
        u_start + 2.0 * PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        arc_span_end(u_start, u_at(p_spine_mid), u_at(p_spine_end))
    };

    // Cone i contact: foot of perpendicular from ball (R_t, z_b) onto
    // cone_i's meridian line. Same formula as sphere-cone:
    //   contact_axial_from_apex_i = (z_b − z_apex_i) + s_i · r · cos β_i
    //   contact_radial            = R_t − s_i · r · sin β_i.
    // Express axials in apex1-relative coords.
    let cone1_contact_axial = z_b + s1 * radius * cos_b1;
    let cone1_contact_radial = major_radius - s1 * radius * sin_b1;
    let cone2_contact_axial = z_b + s2 * radius * cos_b2;
    let cone2_contact_radial = major_radius - s2 * radius * sin_b2;
    if cone1_contact_radial <= tol_lin || cone2_contact_radial <= tol_lin {
        return Ok(None);
    }

    let cone1_contact_center = apex1 + a_cone * cone1_contact_axial;
    let contact1_circle = brepkit_math::curves::Circle3D::with_axes(
        cone1_contact_center,
        a_cone,
        cone1_contact_radial,
        ref_dir,
        perp_y,
    )?;
    let cone2_contact_center = apex1 + a_cone * cone2_contact_axial;
    let contact2_circle = brepkit_math::curves::Circle3D::with_axes(
        cone2_contact_center,
        a_cone,
        cone2_contact_radial,
        ref_dir,
        perp_y,
    )?;

    let contact1 = circle_arc_to_nurbs(&contact1_circle, u_start, u_end)?;
    let contact2 = circle_arc_to_nurbs(&contact2_circle, u_start, u_end)?;

    // PCurves on each cone (constant-v Line2D).
    let sample_c1 = contact1_circle.evaluate(u_start);
    let (u_c1_start, v_c1) = ParametricSurface::project_point(cone1, sample_c1);
    let pcurve1 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_c1_start, v_c1),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);
    let sample_c2 = contact2_circle.evaluate(u_start);
    let (u_c2_start, v_c2) = ParametricSurface::project_point(cone2, sample_c2);
    let pcurve2 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_c2_start, v_c2),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    let p1_at = |u: f64| contact1_circle.evaluate(u);
    let p2_at = |u: f64| contact2_circle.evaluate(u);
    let section_at = |u: f64, t: f64| CircSection {
        p1: p1_at(u),
        p2: p2_at(u),
        center: torus_center
            + ref_dir * (major_radius * u.cos())
            + perp_y * (major_radius * u.sin()),
        radius,
        uv1: (u_c1_start + (u - u_start), v_c1),
        uv2: (u_c2_start + (u - u_start), v_c2),
        t,
    };
    let section_start = section_at(u_start, 0.0);
    let section_end = section_at(u_end, 1.0);

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Torus(torus),
        pcurve1,
        pcurve2,
        contact1,
        contact2,
        face1,
        face2,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Chamfer between two **coaxial** cones with different half-angles —
/// the chamfer surface is an axisymmetric cone connecting the two
/// cone-generator contact circles.
///
/// `d1` is the linear distance along cone1's generator from the spine
/// (going INTO cone1's face); `d2` likewise for cone2. The convex
/// "into face" direction on each cone is opposite: cone1 goes TOWARD
/// apex1 and cone2 goes AWAY from apex2 (since they extend from
/// opposite sides of the spine in the typical β1 > β2 setup).
///
/// Handles all four convex/concave combinations via per-face
/// `signed_offset_i = ±1`.
///
/// # Geometry
///
/// Place shared axis = +z, cone1 apex at z=0, cone2 apex at z=h_2.
/// Spine at axial z_spine, radial r_spine (from `cone_cone_coaxial_fillet`).
///
/// Generator unit direction on cone i (away from apex): `(cos β_i, sin β_i)`
/// in (r, z). Contact along generator going INTO face material:
///   contact1 = (r_spine − s1·d1·cos β1, z_spine − s1·d1·sin β1)
///   contact2 = (r_spine + s2·d2·cos β2, z_spine + s2·d2·sin β2)
///
/// (For convex s1 = s2 = +1: cone1 retreats toward apex1 (down-left),
/// cone2 extends away from apex2 (up-right). The chord goes
/// up-and-out from contact1 to contact2.)
///
/// The chamfer cone is the surface of revolution of the line from
/// contact1 to contact2 around the shared axis. Apex on axis at the
/// line's r=0 intersection; cone axis points from apex toward the
/// contacts (whichever side they're on).
///
/// # Returns
///
/// `Ok(None)` (walker fallback) when:
///   - cones aren't coaxial,
///   - half-angles equal (sin(β1−β2) ≈ 0),
///   - chamfer line is degenerate (Δr ≈ 0 or Δz ≈ 0),
///   - the spine isn't at the predicted (axial, radial),
///   - either contact lands at non-positive radial, or
///   - the spine is degenerate.
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn cone_cone_coaxial_chamfer(
    cone1: &brepkit_math::surfaces::ConicalSurface,
    cone2: &brepkit_math::surfaces::ConicalSurface,
    spine: &Spine,
    topo: &Topology,
    d1: f64,
    d2: f64,
    face1: FaceId,
    face2: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    use brepkit_math::surfaces::ConicalSurface;
    use std::f64::consts::PI;

    let tol_lin = ANALYTIC_TOL_LIN;
    let tol_ang = ANALYTIC_TOL_ANG;

    if d1 <= tol_lin || d2 <= tol_lin {
        return Ok(None);
    }
    let s1: f64 = if topo.face(face1)?.is_reversed() {
        -1.0
    } else {
        1.0
    };
    let s2: f64 = if topo.face(face2)?.is_reversed() {
        -1.0
    } else {
        1.0
    };

    let beta1 = cone1.half_angle();
    let beta2 = cone2.half_angle();
    let apex1 = cone1.apex();
    let apex2 = cone2.apex();
    let axis1 = cone1.axis();
    let axis2 = cone2.axis();

    if axis1.dot(axis2) < 1.0 - tol_ang {
        return Ok(None);
    }
    let a_cone = axis1;

    let to_apex2 = apex2 - apex1;
    let to_apex2_v = Vec3::new(to_apex2.x(), to_apex2.y(), to_apex2.z());
    let along = to_apex2_v.dot(a_cone);
    let perp = to_apex2_v - a_cone * along;
    if perp.length() > tol_lin {
        return Ok(None);
    }
    let h_2 = along;

    let (sin_b1, cos_b1) = beta1.sin_cos();
    let (sin_b2, cos_b2) = beta2.sin_cos();
    let sin_minus = (beta1 - beta2).sin();
    if sin_minus.abs() <= tol_ang {
        return Ok(None);
    }

    let z_spine = h_2 * cos_b2 * sin_b1 / sin_minus;
    let cot_b1 = cos_b1 / sin_b1;
    let r_spine = z_spine * cot_b1;
    if r_spine <= tol_lin {
        return Ok(None);
    }

    let edges = spine.edges();
    let is_closed_spine = if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        e.start() == e.end()
    } else {
        false
    };
    let spine_len = spine.length();
    if !is_closed_spine && spine_len < tol_lin {
        return Ok(None);
    }
    let p_spine_sample = spine.evaluate(topo, 0.0)?;
    let to_sample = p_spine_sample - apex1;
    let to_sample_v = Vec3::new(to_sample.x(), to_sample.y(), to_sample.z());
    let sample_axial = to_sample_v.dot(a_cone);
    let sample_radial_v = to_sample_v - a_cone * sample_axial;
    let sample_radial = sample_radial_v.length();
    let spine_match_tol = tol_lin * 1e3;
    if (sample_axial - z_spine).abs() > spine_match_tol
        || (sample_radial - r_spine).abs() > spine_match_tol
    {
        return Ok(None);
    }

    // Per-cone contacts along generators.
    let r_c1 = r_spine - s1 * d1 * cos_b1;
    let z_c1 = z_spine - s1 * d1 * sin_b1;
    let r_c2 = r_spine + s2 * d2 * cos_b2;
    let z_c2 = z_spine + s2 * d2 * sin_b2;
    if r_c1 <= tol_lin || r_c2 <= tol_lin {
        return Ok(None);
    }

    // Chamfer line P1 → P2 in (r, z). The Δr guard avoids `r_c1·dz/dr`
    // blowing up to ±∞ when the line is vertical (Δr = 0); the
    // `dz ≈ 0` case (horizontal line ⇒ flat-disk chamfer) is caught
    // downstream by the half-angle ≤ 1e-3 check, so we don't need a
    // separate guard for it.
    let dr = r_c2 - r_c1;
    let dz = z_c2 - z_c1;
    if dr.abs() <= tol_lin {
        return Ok(None);
    }

    // Apex on axis at line r=0.
    let z_apex_chamfer = z_c1 - r_c1 * dz / dr;
    let mid_z = 0.5 * (z_c1 + z_c2);
    let chamfer_axis = if mid_z > z_apex_chamfer {
        a_cone
    } else {
        -a_cone
    };
    let r_avg = 0.5 * (r_c1 + r_c2);
    let cone_half_angle = ((mid_z - z_apex_chamfer).abs() / r_avg).atan();
    // Reject near-degenerate cone (close to flat disk or needle).
    // brepkit's `ConicalSurface::new` rejects β ≤ 0 or β ≥ π/2; the
    // 1e-3 rad ≈ 0.057° margin is a project-wide convention used by all
    // analytic chamfer helpers (plane-cone, sphere-cone, cyl-cyl-fillet)
    // for the same purpose — see `plane_cone_chamfer` for context.
    if cone_half_angle <= 1e-3 || cone_half_angle >= std::f64::consts::FRAC_PI_2 - 1e-3 {
        return Ok(None);
    }

    let chamfer_apex_pos = apex1 + a_cone * z_apex_chamfer;
    let ref_dir = cone1.x_axis();
    let chamfer_cone =
        ConicalSurface::with_ref_dir(chamfer_apex_pos, chamfer_axis, cone_half_angle, ref_dir)?;

    let spine_plane_center = apex1 + a_cone * z_spine;
    let perp_y = a_cone.cross(ref_dir).normalize()?;
    let u_at = |p: Point3| {
        let v = p - spine_plane_center;
        perp_y.dot(v).atan2(ref_dir.dot(v))
    };
    let u_start = u_at(p_spine_sample);
    let u_end = if is_closed_spine {
        u_start + 2.0 * PI
    } else {
        let p_spine_end = spine.evaluate(topo, spine_len)?;
        let u_end_raw = u_at(p_spine_end);
        // The arc runs the way its middle lies, round either way.
        let p_spine_mid = spine.evaluate(topo, 0.5 * spine_len)?;
        arc_span_end(u_start, u_at(p_spine_mid), u_end_raw)
    };

    let c1_center = apex1 + a_cone * z_c1;
    let contact1_circle =
        brepkit_math::curves::Circle3D::with_axes(c1_center, a_cone, r_c1, ref_dir, perp_y)?;
    let c2_center = apex1 + a_cone * z_c2;
    let contact2_circle =
        brepkit_math::curves::Circle3D::with_axes(c2_center, a_cone, r_c2, ref_dir, perp_y)?;
    let contact1 = circle_arc_to_nurbs(&contact1_circle, u_start, u_end)?;
    let contact2 = circle_arc_to_nurbs(&contact2_circle, u_start, u_end)?;

    // PCurves on each cone (constant-v Line2D).
    let sample_c1 = contact1_circle.evaluate(u_start);
    let (u_c1_start, v_c1) = ParametricSurface::project_point(cone1, sample_c1);
    let pcurve1 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_c1_start, v_c1),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);
    let sample_c2 = contact2_circle.evaluate(u_start);
    let (u_c2_start, v_c2) = ParametricSurface::project_point(cone2, sample_c2);
    let pcurve2 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u_c2_start, v_c2),
        brepkit_math::vec::Vec2::new(u_end - u_start, 0.0),
    )?);

    let p1_at = |u: f64| contact1_circle.evaluate(u);
    let p2_at = |u: f64| contact2_circle.evaluate(u);
    let section_at = |u: f64, t: f64| {
        let p1 = p1_at(u);
        let p2 = p2_at(u);
        let mid = midpoint_3d(p1, p2);
        CircSection {
            p1,
            p2,
            center: mid,
            radius: (p1 - p2).length() * 0.5,
            uv1: (u_c1_start + (u - u_start), v_c1),
            uv2: (u_c2_start + (u - u_start), v_c2),
            t,
        }
    };
    let section_start = section_at(u_start, 0.0);
    let section_end = section_at(u_end, 1.0);

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Cone(chamfer_cone),
        pcurve1,
        pcurve2,
        contact1,
        contact2,
        face1,
        face2,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// Chamfer between two cylinders with **parallel axes**, intersecting in
/// a pair of straight lines. The chamfer surface is a **plane** that
/// contains the two contact lines (each parallel to the cyl axes).
///
/// Each contact turns off the spine into its face, the side the face's
/// wire keeps along the edge. Where the edge is in no wire of a face, the
/// per-face `signed_offset_i = ±1` below picks the side: both contacts
/// move AWAY from the other cyl for outward faces, both TOWARD for
/// reversed ones, and mixed configurations swap one.
///
/// # Geometry
///
/// In the perpendicular plane (cyl1's frame: x along d_perp, y
/// perpendicular, z along axis), with the spine at `(x_spine, y_spine, *)`:
///
///   cyl1 contact angular displacement:
///     Δθ_1 = sign(y_spine) · s1 · 2 asin(d1 / (2 r1))
///   cyl1 contact (x, y) =
///     (x_spine·cos Δθ_1 − y_spine·sin Δθ_1,
///      y_spine·cos Δθ_1 + x_spine·sin Δθ_1)
///
///   cyl2 contact (in cyl2's local frame, then translated by D along x):
///     Δθ_2 = −sign(y_spine) · s2 · 2 asin(d2 / (2 r2)) (note the
///     negation: cyl2's "AWAY from cyl1" direction is opposite cyl1's
///     "AWAY from cyl2")
///     contact_in_cyl2 =
///       ((x_spine−D)·cos Δθ_2 − y_spine·sin Δθ_2,
///        y_spine·cos Δθ_2 + (x_spine−D)·sin Δθ_2)
///     contact_global = (D + that.x, that.y)
///
/// The chamfer surface is a plane whose normal is `ẑ × (c2 − c1)`
/// (perpendicular to both the chord between contacts and the shared
/// axis direction; defined up to sign).
///
/// # Returns
///
/// `Ok(None)` (walker fallback) when:
///   - cylinder axes aren't parallel,
///   - cylinders don't intersect (`D ≤ |r1−r2|` or `D ≥ r1+r2`),
///   - the spine isn't on one of the two intersection lines, or
///   - chamfer line is degenerate (both contacts coincide).
///
/// # Errors
///
/// Returns `BlendError` if topology lookups or NURBS construction fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn cylinder_cylinder_chamfer(
    cyl1: &brepkit_math::surfaces::CylindricalSurface,
    cyl2: &brepkit_math::surfaces::CylindricalSurface,
    spine: &Spine,
    topo: &Topology,
    d1: f64,
    d2: f64,
    face1: FaceId,
    face2: FaceId,
) -> Result<Option<StripeResult>, BlendError> {
    let tol_lin = ANALYTIC_TOL_LIN;
    let tol_ang = ANALYTIC_TOL_ANG;

    if d1 <= tol_lin || d2 <= tol_lin {
        return Ok(None);
    }
    let s1: f64 = if topo.face(face1)?.is_reversed() {
        -1.0
    } else {
        1.0
    };
    let s2: f64 = if topo.face(face2)?.is_reversed() {
        -1.0
    } else {
        1.0
    };

    let r1 = cyl1.radius();
    let r2 = cyl2.radius();
    let a1 = cyl1.axis();
    let a2 = cyl2.axis();

    // Cylinder axes must be parallel.
    if a1.dot(a2).abs() < 1.0 - tol_ang {
        return Ok(None);
    }
    let a_cyl = a1;

    // Perpendicular displacement between cyl axes.
    let o1 = cyl1.origin();
    let o2 = cyl2.origin();
    let d_axes = o2 - o1;
    let d_axes_v = Vec3::new(d_axes.x(), d_axes.y(), d_axes.z());
    let perp = d_axes_v - a_cyl * d_axes_v.dot(a_cyl);
    let big_d = perp.length();
    if big_d <= tol_lin {
        return Ok(None);
    }
    if big_d <= (r1 - r2).abs() + tol_lin || big_d >= r1 + r2 - tol_lin {
        return Ok(None);
    }

    let x_hat = perp * (1.0 / big_d);
    let y_hat = a_cyl.cross(x_hat).normalize()?;

    // Spine intersection lines.
    let x_spine = (r1 * r1 - r2 * r2 + big_d * big_d) / (2.0 * big_d);
    let y_spine_sq = r1 * r1 - x_spine * x_spine;
    if y_spine_sq <= tol_lin * tol_lin {
        return Ok(None);
    }
    let y_spine_abs = y_spine_sq.sqrt();

    // Spine-line validation.
    let edges = spine.edges();
    if edges.len() == 1 {
        let e = topo.edge(edges[0])?;
        if e.start() == e.end() {
            return Ok(None);
        }
    }
    let spine_len = spine.length();
    if spine_len < tol_lin {
        return Ok(None);
    }
    let p_spine_sample = spine.evaluate(topo, 0.0)?;
    let to_sample = p_spine_sample - o1;
    let to_sample_v = Vec3::new(to_sample.x(), to_sample.y(), to_sample.z());
    let sample_x = to_sample_v.dot(x_hat);
    let sample_y = to_sample_v.dot(y_hat);
    let spine_match_tol = tol_lin * 1e3;
    if (sample_x - x_spine).abs() > spine_match_tol {
        return Ok(None);
    }
    let y_spine = if (sample_y - y_spine_abs).abs() < spine_match_tol {
        y_spine_abs
    } else if (sample_y + y_spine_abs).abs() < spine_match_tol {
        -y_spine_abs
    } else {
        return Ok(None);
    };
    let y_sign = if y_spine >= 0.0 { 1.0 } else { -1.0 };

    let p_spine_start = p_spine_sample;
    let p_spine_end = spine.evaluate(topo, spine_len)?;
    let spine_tangent = spine.tangent(topo, 0.0)?;
    if spine_tangent.dot(a_cyl).abs() < 1.0 - tol_ang {
        return Ok(None);
    }
    let to_start = p_spine_start - o1;
    let z_start = Vec3::new(to_start.x(), to_start.y(), to_start.z()).dot(a_cyl);
    let to_end = p_spine_end - o1;
    let z_end = Vec3::new(to_end.x(), to_end.y(), to_end.z()).dot(a_cyl);

    // Angular displacements per the unified formula.
    let (Some(turn1), Some(turn2)) = (chord_turn(d1, r1), chord_turn(d2, r2)) else {
        return Ok(None);
    };
    // A face's reversal does not tell which way round its axis it runs off
    // the ridge: the lens two cylinders share and their union both have
    // outward faces, and run off the ridge opposite ways. The side the
    // face's wire keeps does, where it runs along the edge; on cyl1 a turn
    // `+θ` from the ridge runs along `ẑ × (x_spine, y_spine)`.
    let side = |face: FaceId, tangent: Vec3| -> Result<Option<f64>, BlendError> {
        let Some(&edge) = edges.first() else {
            return Ok(None);
        };
        Ok(crate::builder_utils::into_face_from_edge(topo, face, edge)?
            .map(|into| into.dot(tangent).signum()))
    };
    let ccw1 = a_cyl.cross(x_hat * x_spine + y_hat * y_spine);
    let ccw2 = a_cyl.cross(x_hat * (x_spine - big_d) + y_hat * y_spine);
    let dtheta1 = side(face1, ccw1)?.unwrap_or(y_sign * s1) * turn1;
    let dtheta2 = side(face2, ccw2)?.unwrap_or(-y_sign * s2) * turn2;
    let (sin1, cos1) = dtheta1.sin_cos();
    let (sin2, cos2) = dtheta2.sin_cos();

    // Cyl1 contact in cyl1's frame.
    let c1_x = x_spine * cos1 - y_spine * sin1;
    let c1_y = y_spine * cos1 + x_spine * sin1;
    // Cyl2 contact: in cyl2's frame use spine_local = (x_spine − D, y_spine).
    let c2_local_x = (x_spine - big_d) * cos2 - y_spine * sin2;
    let c2_local_y = y_spine * cos2 + (x_spine - big_d) * sin2;
    // Translate cyl2 contact back to global frame (cyl2 origin is at +D along x_hat).
    let c2_x = c2_local_x + big_d;
    let c2_y = c2_local_y;

    // Contact lines in 3D (parallel to a_cyl).
    let c1_start = o1 + x_hat * c1_x + y_hat * c1_y + a_cyl * z_start;
    let c1_end = o1 + x_hat * c1_x + y_hat * c1_y + a_cyl * z_end;
    let c2_start = o1 + x_hat * c2_x + y_hat * c2_y + a_cyl * z_start;
    let c2_end = o1 + x_hat * c2_x + y_hat * c2_y + a_cyl * z_end;

    let chamfer_span_v = c2_start - c1_start;
    if chamfer_span_v.length() <= tol_lin {
        return Ok(None);
    }
    let chamfer_normal_raw = a_cyl.cross(chamfer_span_v);
    let chamfer_normal = chamfer_normal_raw
        .normalize()
        .map_err(|_| BlendError::Math(brepkit_math::MathError::ZeroVector))?;
    let chamfer_d = chamfer_normal.dot(Vec3::new(c1_start.x(), c1_start.y(), c1_start.z()));

    let contact1 = nurbs_line(c1_start, c1_end)?;
    let contact2 = nurbs_line(c2_start, c2_end)?;

    // PCurves: each contact line is at constant u (angular) and varying
    // v (axial) on its respective cylinder.
    let u1 = ParametricSurface::project_point(cyl1, c1_start).0;
    let v1_start = cyl_v_at_point(cyl1, c1_start);
    let v1_end = cyl_v_at_point(cyl1, c1_end);
    let pcurve1 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u1, v1_start),
        brepkit_math::vec::Vec2::new(0.0, v1_end - v1_start),
    )?);
    let u2 = ParametricSurface::project_point(cyl2, c2_start).0;
    let v2_start = cyl_v_at_point(cyl2, c2_start);
    let v2_end = cyl_v_at_point(cyl2, c2_end);
    let pcurve2 = Curve2D::Line(Line2D::new(
        brepkit_math::vec::Point2::new(u2, v2_start),
        brepkit_math::vec::Vec2::new(0.0, v2_end - v2_start),
    )?);

    let chamfer_radius = (c1_start - c2_start).length() * 0.5;
    let section_start = CircSection {
        p1: c1_start,
        p2: c2_start,
        center: midpoint_3d(c1_start, c2_start),
        radius: chamfer_radius,
        uv1: (u1, v1_start),
        uv2: (u2, v2_start),
        t: 0.0,
    };
    let section_end = CircSection {
        p1: c1_end,
        p2: c2_end,
        center: midpoint_3d(c1_end, c2_end),
        radius: chamfer_radius,
        uv1: (u1, v1_end),
        uv2: (u2, v2_end),
        t: 1.0,
    };

    let stripe = Stripe {
        spine: spine.clone(),
        surface: FaceSurface::Plane {
            normal: chamfer_normal,
            d: chamfer_d,
        },
        pcurve1,
        pcurve2,
        contact1,
        contact2,
        face1,
        face2,
        beyond: Default::default(),
        sections: vec![section_start, section_end],
    };
    Ok(Some(StripeResult {
        stripe,
        new_edges: Vec::new(),
    }))
}

/// How far the wall face's boundary reaches from the plate along `toward`,
/// read from its vertices and samples along its edges.
fn wall_reach(
    topo: &Topology,
    wall: FaceId,
    on_plate: Point3,
    toward: Vec3,
) -> Result<f64, BlendError> {
    let face = topo.face(wall)?;
    let mut reach = 0.0_f64;
    for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oriented in topo.wire(wire)?.edges() {
            let edge = topo.edge(oriented.edge())?;
            let a = topo.vertex(edge.start())?.point();
            let b = topo.vertex(edge.end())?.point();
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            for k in 0..=8 {
                let t = t0 + (t1 - t0) * f64::from(k) / 8.0;
                let p = edge.curve().evaluate_with_endpoints(t, a, b);
                reach = reach.max((p - on_plate).dot(toward));
            }
        }
    }
    Ok(reach)
}

/// The end angle of an arc that starts at `u_start` and passes `u_mid` on its
/// way to `u_end`, unwrapped so the span from `u_start` runs the arc's way
/// round: counter-clockwise past `u_start` or clockwise below it.
fn arc_span_end(u_start: f64, u_mid: f64, u_end: f64) -> f64 {
    use std::f64::consts::TAU;
    let ccw = |u: f64| u_start + (u - u_start).rem_euclid(TAU);
    let end_ccw = ccw(u_end);
    if ccw(u_mid) <= end_ccw {
        end_ccw
    } else {
        end_ccw - TAU
    }
}

/// Build a rational quadratic NURBS for an arc on a `Circle3D` from
/// `t_start` to `t_end` (radians).
///
/// Decomposes the arc span into quarter-pi pieces; each piece becomes one
/// rational quadratic Bezier with weight `cos(half_angle)` on the off-curve
/// middle control point. The result is geometrically exact for circles
/// (unlike the chord-only approximation used by `nurbs_line` for short
/// arcs).
///
/// Inlined here to keep `crates/blend` from picking up a dependency on
/// `brepkit-geometry`. The geometry crate has the same algorithm in
/// `convert::curve_to_nurbs::circle_to_nurbs`; consolidating both into the
/// math layer is a follow-up.
pub fn circle_arc_to_nurbs(
    circle: &brepkit_math::curves::Circle3D,
    t_start: f64,
    t_end: f64,
) -> Result<brepkit_math::nurbs::curve::NurbsCurve, BlendError> {
    use std::f64::consts::FRAC_PI_2;

    let span = t_end - t_start;
    if span.abs() < 1e-15 {
        return Err(BlendError::Math(brepkit_math::MathError::ZeroVector));
    }

    let n_arcs = ((span.abs() / FRAC_PI_2).ceil() as usize).max(1);
    #[allow(clippy::cast_precision_loss)]
    let delta = span / n_arcs as f64;

    let n_cps = 2 * n_arcs + 1;
    let mut cps: Vec<Point3> = Vec::with_capacity(n_cps);
    let mut weights: Vec<f64> = Vec::with_capacity(n_cps);

    let mut knots: Vec<f64> = Vec::with_capacity(2 * n_arcs + 5);
    knots.push(0.0);
    knots.push(0.0);
    knots.push(0.0);
    for i in 1..n_arcs {
        #[allow(clippy::cast_precision_loss)]
        let knot = i as f64 / n_arcs as f64;
        knots.push(knot);
        knots.push(knot);
    }
    knots.push(1.0);
    knots.push(1.0);
    knots.push(1.0);

    for arc_idx in 0..n_arcs {
        #[allow(clippy::cast_precision_loss)]
        let t0 = t_start + arc_idx as f64 * delta;
        let t1 = t0 + delta;
        let half_angle = delta * 0.5;
        let r = circle.radius();

        let p0 = circle.evaluate(t0);
        let p1 = circle.evaluate(t1);
        // Tangent at endpoints, scaled by `r` so the segment-segment
        // intersection lands at the off-curve control point.
        let tan0 = circle.tangent(t0) * r;
        let tan1 = circle.tangent(t1) * r;
        let p_mid = tangent_intersection(p0, tan0, p1, tan1);

        let w_mid = half_angle.abs().cos();
        if arc_idx == 0 {
            cps.push(p0);
            weights.push(1.0);
        }
        cps.push(p_mid);
        weights.push(w_mid);
        cps.push(p1);
        weights.push(1.0);
    }

    Ok(brepkit_math::nurbs::curve::NurbsCurve::new(
        2, knots, cps, weights,
    )?)
}

/// Intersect two parametric rays `p0 + s·d0`, `p1 + t·d1` and return the
/// 3D point. Falls back to the midpoint when the rays are near-parallel,
/// which matches the round-trip behavior of `circle_arc_to_nurbs` for
/// degenerate inputs.
fn tangent_intersection(p0: Point3, d0: Vec3, p1: Point3, d1: Vec3) -> Point3 {
    let rhs = p1 - p0;
    let cross = d0.cross(d1);
    let cx = cross.x().abs();
    let cy = cross.y().abs();
    let cz = cross.z().abs();
    let (a00, a01, b0, a10, a11, b1) = if cz >= cx && cz >= cy {
        (d0.x(), -d1.x(), rhs.x(), d0.y(), -d1.y(), rhs.y())
    } else if cy >= cx {
        (d0.x(), -d1.x(), rhs.x(), d0.z(), -d1.z(), rhs.z())
    } else {
        (d0.y(), -d1.y(), rhs.y(), d0.z(), -d1.z(), rhs.z())
    };
    let det = a00 * a11 - a01 * a10;
    if det.abs() < 1e-30 {
        return Point3::new(
            (p0.x() + p1.x()) * 0.5,
            (p0.y() + p1.y()) * 0.5,
            (p0.z() + p1.z()) * 0.5,
        );
    }
    let s = (b0 * a11 - b1 * a01) / det;
    p0 + d0 * s
}

#[cfg(test)]
mod tests;
