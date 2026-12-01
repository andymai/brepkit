use super::*;
use crate::madd::Madd;
use std::f64::consts::{FRAC_PI_2, PI};

const TOL: f64 = 1e-10;

fn approx_eq(a: f64, b: f64) -> bool {
    (a - b).abs() < TOL
}

fn point_approx_eq(a: Point3, b: Point3) -> bool {
    approx_eq(a.x(), b.x()) && approx_eq(a.y(), b.y()) && approx_eq(a.z(), b.z())
}

// ── Cylinder tests ────────────────────────────────

#[test]
fn cylinder_at_origin() {
    let cyl =
        CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();

    let p = cyl.evaluate(0.0, 0.0);
    assert!(approx_eq((p - Point3::new(0.0, 0.0, 0.0)).length(), 2.0));

    let p = cyl.evaluate(0.0, 5.0);
    assert!(approx_eq(p.z(), 5.0));
}

#[test]
fn cylinder_normal_is_radial() {
    let cyl =
        CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();

    let n = cyl.normal(0.0, 0.0);
    // Normal should be perpendicular to axis
    assert!(approx_eq(n.dot(Vec3::new(0.0, 0.0, 1.0)), 0.0));
    // And unit length
    assert!(approx_eq(n.length(), 1.0));
}

#[test]
fn cylinder_zero_radius_error() {
    assert!(
        CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 0.0,)
            .is_err()
    );
}

// ── Cone tests ────────────────────────────────────

#[test]
fn cone_apex() {
    let cone = ConicalSurface::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        PI / 4.0,
    )
    .unwrap();

    // At v=0, all points should be at the apex
    let p = cone.evaluate(0.0, 0.0);
    assert!(point_approx_eq(p, Point3::new(0.0, 0.0, 0.0)));
}

#[test]
fn cone_radius_at() {
    let half_angle = PI / 6.0; // 30 degrees
    let cone = ConicalSurface::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        half_angle,
    )
    .unwrap();

    let r = cone.radius_at(10.0);
    assert!(approx_eq(r, 10.0 * half_angle.cos()));
}

#[test]
fn cone_invalid_half_angle() {
    assert!(
        ConicalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 0.0,).is_err()
    );

    assert!(
        ConicalSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            FRAC_PI_2,
        )
        .is_err()
    );
}

// ── Sphere tests ──────────────────────────────────

#[test]
fn sphere_north_pole() {
    let s = SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 3.0).unwrap();
    let p = s.evaluate(0.0, FRAC_PI_2);
    assert!(point_approx_eq(p, Point3::new(0.0, 0.0, 3.0)));
}

#[test]
fn sphere_equator() {
    let s = SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 2.0).unwrap();

    // u=0, v=0 → along x-axis
    let p = s.evaluate(0.0, 0.0);
    assert!(approx_eq(p.x(), 2.0));
    assert!(approx_eq(p.y(), 0.0));
    assert!(approx_eq(p.z(), 0.0));
}

#[test]
fn sphere_normal_is_radial() {
    let sphere = SphericalSurface::new(Point3::new(1.0, 2.0, 3.0), 5.0).unwrap();

    let param_u = 1.0;
    let param_v = 0.5;
    let point = sphere.evaluate(param_u, param_v);
    let normal = sphere.normal(param_u, param_v);

    // Normal should point from center to surface point
    let expected_dir = point - sphere.center();
    let expected_norm = expected_dir.normalize().expect("non-zero");
    assert!(approx_eq(normal.dot(expected_norm), 1.0));
}

#[test]
fn sphere_zero_radius_error() {
    assert!(SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 0.0).is_err());
}

// ── Torus tests ───────────────────────────────────

#[test]
fn torus_outer_point() {
    let t = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 5.0, 2.0).unwrap();

    // u=0, v=0 → outermost point at (R+r, 0, 0) = (7, 0, 0) along x
    let p = t.evaluate(0.0, 0.0);
    assert!(approx_eq((p - Point3::new(0.0, 0.0, 0.0)).length(), 7.0));
}

#[test]
fn torus_inner_point() {
    let t = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 5.0, 2.0).unwrap();

    // v=π → innermost point at distance R-r = 3
    let p = t.evaluate(0.0, PI);
    assert!(approx_eq((p - Point3::new(0.0, 0.0, 0.0)).length(), 3.0));
}

/// On a spindle torus (ring radius 1, tube radius 2) the point `(1, 0, 0)`
/// lies on the tube swung half a turn round; the nearest projection finds it
/// there, where the near tube's is 2 away.
#[test]
fn spindle_torus_projects_onto_its_far_tube() {
    let t = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 1.0, 2.0).unwrap();
    let p = Point3::new(1.0, 0.0, 0.0);
    let (u, v) = t.project_point_nearest(p);
    assert!((t.evaluate(u, v) - p).length() < 1e-12, "({u}, {v})");
    let (u, v) = t.project_point(p);
    assert!(approx_eq((t.evaluate(u, v) - p).length(), 2.0));
}

#[test]
fn torus_zero_radius_error() {
    assert!(ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 0.0, 1.0).is_err());
    assert!(ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 5.0, 0.0).is_err());
}

// ── Revolution surface tests ──────────────────────

#[test]
fn revolution_cylinder_like() {
    // A revolution surface with constant radius = cylinder
    let rev = RevolutionSurface::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        vec![3.0, 3.0],
        vec![0.0, 10.0],
    )
    .unwrap();

    let p = rev.evaluate(0.0, 0.0);
    assert!(approx_eq((p - Point3::new(0.0, 0.0, 0.0)).length(), 3.0));

    let p = rev.evaluate(0.0, 1.0);
    assert!(approx_eq(p.z(), 10.0));
}

// ── Additional coverage tests ─────────────────────

#[test]
fn cylinder_with_x_aligned_axis() {
    // Tests the other branch of the axis-candidate selection (a.x().abs() >= 0.9)
    let cyl =
        CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 2.0).unwrap();
    assert!(approx_eq(cyl.radius(), 2.0));
    let p = cyl.evaluate(0.0, 3.0);
    assert!(approx_eq(p.x(), 3.0));
}

#[test]
fn cylinder_accessors() {
    let cyl =
        CylindricalSurface::new(Point3::new(1.0, 2.0, 3.0), Vec3::new(0.0, 0.0, 1.0), 5.0).unwrap();
    assert!(approx_eq(cyl.origin().x(), 1.0));
    assert!(approx_eq(cyl.axis().z(), 1.0));
    assert!(approx_eq(cyl.radius(), 5.0));
}

#[test]
fn cone_normal() {
    let cone = ConicalSurface::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        PI / 4.0,
    )
    .unwrap();
    let n = cone.normal(0.0, 1.0);
    // Normal should be non-zero and perpendicular to surface at that point
    assert!(n.length() > 0.5);
}

#[test]
fn cone_accessors() {
    let cone = ConicalSurface::new(
        Point3::new(1.0, 2.0, 3.0),
        Vec3::new(0.0, 0.0, 1.0),
        PI / 6.0,
    )
    .unwrap();
    assert!(point_approx_eq(cone.apex(), Point3::new(1.0, 2.0, 3.0)));
    assert!(approx_eq(cone.axis().z(), 1.0));
    assert!(approx_eq(cone.half_angle(), PI / 6.0));
}

#[test]
fn cone_with_x_axis() {
    let cone = ConicalSurface::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        PI / 4.0,
    )
    .unwrap();
    let p = cone.evaluate(0.0, 1.0);
    assert!((p - Point3::new(0.0, 0.0, 0.0)).length() > 0.5);
}

#[test]
fn sphere_with_custom_axis() {
    let s = SphericalSurface::with_axis(Point3::new(0.0, 0.0, 0.0), 2.0, Vec3::new(1.0, 0.0, 0.0))
        .unwrap();
    assert!(approx_eq(s.radius(), 2.0));
    // North pole should be along x
    let p = s.evaluate(0.0, FRAC_PI_2);
    assert!(approx_eq((p - Point3::new(0.0, 0.0, 0.0)).length(), 2.0));
}

#[test]
fn sphere_with_axis_zero_radius_error() {
    assert!(
        SphericalSurface::with_axis(Point3::new(0.0, 0.0, 0.0), 0.0, Vec3::new(0.0, 0.0, 1.0))
            .is_err()
    );
}

#[test]
fn torus_normal() {
    let t = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 5.0, 2.0).unwrap();
    let n = t.normal(0.0, 0.0);
    // At u=0, v=0 (outermost point), normal should point radially outward
    assert!(n.length() > 0.5);
}

#[test]
fn torus_accessors() {
    let t = ToroidalSurface::new(Point3::new(1.0, 2.0, 3.0), 5.0, 2.0).unwrap();
    assert!(point_approx_eq(t.center(), Point3::new(1.0, 2.0, 3.0)));
    assert!(approx_eq(t.major_radius(), 5.0));
    assert!(approx_eq(t.minor_radius(), 2.0));
}

#[test]
fn sphere_aabb_at_origin() {
    let s = SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 3.0).unwrap();
    let bb = s.aabb();
    assert!(point_approx_eq(bb.min, Point3::new(-3.0, -3.0, -3.0)));
    assert!(point_approx_eq(bb.max, Point3::new(3.0, 3.0, 3.0)));
}

#[test]
fn sphere_aabb_offcenter() {
    // The census case: sphere r=6 centered at (5,5,5).
    let s = SphericalSurface::new(Point3::new(5.0, 5.0, 5.0), 6.0).unwrap();
    let bb = s.aabb();
    assert!(point_approx_eq(bb.min, Point3::new(-1.0, -1.0, -1.0)));
    assert!(point_approx_eq(bb.max, Point3::new(11.0, 11.0, 11.0)));
}

#[test]
fn sphere_aabb_region_north_hemisphere() {
    // Pole +z: the box is the upper half-ball (flat at the equator z=0).
    let s = SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 6.0).unwrap();
    let bb = s.aabb_region(Vec3::new(0.0, 0.0, 1.0));
    assert!(point_approx_eq(bb.min, Point3::new(-6.0, -6.0, 0.0)));
    assert!(point_approx_eq(bb.max, Point3::new(6.0, 6.0, 6.0)));
}

#[test]
fn sphere_aabb_region_south_hemisphere() {
    let s = SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 6.0).unwrap();
    let bb = s.aabb_region(Vec3::new(0.0, 0.0, -1.0));
    assert!(point_approx_eq(bb.min, Point3::new(-6.0, -6.0, -6.0)));
    assert!(point_approx_eq(bb.max, Point3::new(6.0, 6.0, 0.0)));
}

#[test]
fn sphere_aabb_region_degenerate_pole_is_full_sphere() {
    // A zero pole axis is ambiguous → fall back to the full-sphere box.
    let s = SphericalSurface::new(Point3::new(1.0, 2.0, 3.0), 4.0).unwrap();
    let bb = s.aabb_region(Vec3::new(0.0, 0.0, 0.0));
    assert!(point_approx_eq(bb.min, Point3::new(-3.0, -2.0, -1.0)));
    assert!(point_approx_eq(bb.max, Point3::new(5.0, 6.0, 7.0)));
}

#[test]
fn torus_aabb_canonical() {
    // Axis +z: radial reach R+r=13 in x/y, tube ±r=3 in z.
    let t = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 10.0, 3.0).unwrap();
    let bb = t.aabb();
    assert!(point_approx_eq(bb.min, Point3::new(-13.0, -13.0, -3.0)));
    assert!(point_approx_eq(bb.max, Point3::new(13.0, 13.0, 3.0)));
}

#[test]
fn torus_aabb_x_axis() {
    // Axis along +x: tube ±r=3 in x, radial reach R+r=13 in y/z.
    let t = ToroidalSurface::with_axis(
        Point3::new(0.0, 0.0, 0.0),
        10.0,
        3.0,
        Vec3::new(1.0, 0.0, 0.0),
    )
    .unwrap();
    let bb = t.aabb();
    assert!(point_approx_eq(bb.min, Point3::new(-3.0, -13.0, -13.0)));
    assert!(point_approx_eq(bb.max, Point3::new(3.0, 13.0, 13.0)));
}

/// The band of an upright ring's outer side between two latitudes reaches
/// the outer equator all round, past the box of its two rims.
#[test]
fn torus_patch_aabb_of_an_outer_band() {
    let t = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 10.0, 3.0).unwrap();
    let bb = t.patch_aabb((0.0, 2.0 * PI), (-FRAC_PI_2, FRAC_PI_2));
    assert!(point_approx_eq(bb.min, Point3::new(-13.0, -13.0, -3.0)));
    assert!(point_approx_eq(bb.max, Point3::new(13.0, 13.0, 3.0)));
    let top = t.patch_aabb((0.0, FRAC_PI_2), (FRAC_PI_2, PI));
    assert!(point_approx_eq(top.min, Point3::new(0.0, 0.0, 0.0)));
    assert!(point_approx_eq(top.max, Point3::new(10.0, 10.0, 3.0)));
}

/// Every point of a patch of a tilted ring, its tube angles running across
/// the angle's origin, lies in the patch's box.
#[test]
fn torus_patch_aabb_holds_its_patch() {
    let t = ToroidalSurface::with_axis(
        Point3::new(1.0, -2.0, 0.5),
        10.0,
        3.0,
        Vec3::new(0.3, -0.4, 1.0),
    )
    .unwrap();
    let (u, v) = ((2.5, 4.0), (5.0, 7.5));
    let bb = t.patch_aabb(u, v);
    let n = 200;
    for i in 0..=n {
        for j in 0..=n {
            let s = f64::from(i) / f64::from(n);
            let w = f64::from(j) / f64::from(n);
            let p = t.evaluate((u.1 - u.0).madd(s, u.0), (v.1 - v.0).madd(w, v.0));
            assert!(bb.expanded(1e-9).contains_point(p), "{p:?} off {bb:?}");
        }
    }
}

#[test]
fn revolution_with_x_axis() {
    // Tests the other candidate branch for revolution surfaces
    let rev = RevolutionSurface::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        vec![2.0, 2.0],
        vec![0.0, 5.0],
    )
    .unwrap();
    assert!(point_approx_eq(rev.origin(), Point3::new(0.0, 0.0, 0.0)));
    assert!(approx_eq(rev.axis().x(), 1.0));
}

#[test]
fn revolution_empty_input_error() {
    assert!(
        RevolutionSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            vec![],
            vec![],
        )
        .is_err()
    );
}

/// `evaluate` walks the segment between two neighbouring profile points, so
/// a profile of one point has none to walk. A radius below zero is no
/// distance from the axis, and a radius or height that is not finite or is
/// past the size limit gives points that may not be finite, as does such an
/// origin. Each is refused; a profile through the axis, with a radius of
/// zero, is built.
#[test]
fn revolution_refuses_a_profile_it_cannot_walk() {
    use crate::curves::SIZE_LIMIT;
    let rev = |radii: Vec<f64>, heights: Vec<f64>| {
        RevolutionSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            radii,
            heights,
        )
    };
    assert!(rev(vec![0.0, 2.0, 0.0], vec![-1.0, 0.0, 1.0]).is_ok());
    assert!(rev(vec![SIZE_LIMIT, 1.0], vec![-SIZE_LIMIT, SIZE_LIMIT]).is_ok());
    assert!(rev(vec![1.0], vec![0.0]).is_err());
    for bad in [-1.0, f64::NAN, f64::INFINITY, SIZE_LIMIT * 2.0] {
        assert!(rev(vec![1.0, bad], vec![0.0, 1.0]).is_err(), "radius {bad}");
    }
    for bad in [f64::NAN, f64::NEG_INFINITY, -SIZE_LIMIT * 2.0] {
        assert!(rev(vec![1.0, 1.0], vec![0.0, bad]).is_err(), "height {bad}");
    }
    for bad in [f64::NAN, f64::INFINITY, SIZE_LIMIT * 2.0, -SIZE_LIMIT * 2.0] {
        for origin in [Point3::new(bad, 0.0, 0.0), Point3::new(0.0, 0.0, bad)] {
            let at = RevolutionSurface::new(
                origin,
                Vec3::new(0.0, 0.0, 1.0),
                vec![1.0, 1.0],
                vec![0.0, 1.0],
            );
            assert!(at.is_err(), "origin {origin:?}");
        }
    }
}

/// A spindle torus, its minor radius past its major one, is a surface the
/// constructor builds: fillets make them and the projection reads them.
#[test]
fn torus_new_builds_a_spindle_torus() {
    let t = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 1.0, 2.0).unwrap();
    assert!(approx_eq(t.evaluate(0.0, PI).x(), -1.0));
    assert!(ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 1.0, f64::NAN).is_err());
}

#[test]
fn revolution_mismatched_lengths_error() {
    assert!(
        RevolutionSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            vec![1.0, 2.0],
            vec![0.0],
        )
        .is_err()
    );
}

#[test]
fn revolution_midpoint_evaluation() {
    let rev = RevolutionSurface::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        vec![1.0, 3.0, 1.0],
        vec![0.0, 5.0, 10.0],
    )
    .unwrap();
    // At v=0.5 (midpoint of generatrix): radius should be 3.0, height 5.0
    let p = rev.evaluate(0.0, 0.5);
    assert!(approx_eq(p.z(), 5.0));
}

#[test]
fn cylinder_evaluate_at_quarter_circle() {
    let cyl =
        CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
    let p = cyl.evaluate(FRAC_PI_2, 0.0);
    // At u=π/2, should be at 90° around the cylinder
    assert!(approx_eq((p - Point3::new(0.0, 0.0, 0.0)).length(), 3.0));
}

#[test]
fn cylinder_project_point_roundtrip() {
    let cyl =
        CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();

    // Evaluate at known parameters, then project back.
    let (u_orig, v_orig) = (1.0, 3.0);
    let pt = cyl.evaluate(u_orig, v_orig);
    let (u_proj, v_proj) = cyl.project_point(pt);

    assert!(
        approx_eq(u_proj, u_orig),
        "u should roundtrip: expected {u_orig}, got {u_proj}"
    );
    assert!(
        approx_eq(v_proj, v_orig),
        "v should roundtrip: expected {v_orig}, got {v_proj}"
    );
}

#[test]
fn cylinder_project_external_point() {
    let cyl =
        CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();

    // Project a point and verify its v-parameter (axial position).
    let (_, v) = cyl.project_point(Point3::new(5.0, 0.0, 2.0));
    assert!(approx_eq(v, 2.0), "v should be 2, got {v}");

    // Verify that evaluating at the projected parameters gives a point
    // on the cylinder surface closest to the original point.
    let (u, v) = cyl.project_point(Point3::new(3.0, 4.0, 7.0));
    let on_surface = cyl.evaluate(u, v);
    assert!(
        approx_eq(on_surface.z(), 7.0),
        "projected z should be 7.0, got {}",
        on_surface.z()
    );
    // The surface point should be at distance = radius from the axis.
    let radial_dist = (on_surface.x() * on_surface.x() + on_surface.y() * on_surface.y()).sqrt();
    assert!(
        approx_eq(radial_dist, 1.0),
        "surface point should be at radius 1.0, got {radial_dist}"
    );
}

#[test]
fn sphere_project_point_roundtrip() {
    let sphere = SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 3.0).unwrap();

    let (u_orig, v_orig) = (1.5, 0.3);
    let pt = sphere.evaluate(u_orig, v_orig);
    let (u_proj, v_proj) = sphere.project_point(pt);

    assert!(
        approx_eq(u_proj, u_orig),
        "u should roundtrip: expected {u_orig}, got {u_proj}"
    );
    assert!(
        approx_eq(v_proj, v_orig),
        "v should roundtrip: expected {v_orig}, got {v_proj}"
    );
}

#[test]
fn cone_project_point_roundtrip() {
    let cone = ConicalSurface::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        PI / 6.0, // 30° half-angle
    )
    .unwrap();

    let (u_orig, v_orig) = (1.2, 2.5);
    let pt = cone.evaluate(u_orig, v_orig);
    let (u_proj, v_proj) = cone.project_point(pt);

    assert!(
        approx_eq(u_proj, u_orig),
        "cone u should roundtrip: expected {u_orig}, got {u_proj}"
    );
    assert!(
        approx_eq(v_proj, v_orig),
        "cone v should roundtrip: expected {v_orig}, got {v_proj}"
    );
}

#[test]
fn cone_project_external_point() {
    let cone = ConicalSurface::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        PI / 4.0, // 45° half-angle
    )
    .unwrap();

    // A point above the cone should project with correct v.
    let (_, v) = cone.project_point(Point3::new(5.0, 0.0, 5.0));
    assert!(v > 0.0, "v should be positive above cone apex, got {v}");
}

#[test]
fn torus_project_point_roundtrip() {
    let torus = ToroidalSurface::new(
        Point3::new(0.0, 0.0, 0.0),
        3.0, // major radius
        1.0, // minor radius
    )
    .unwrap();

    let (u_orig, v_orig) = (0.8, 1.5);
    let pt = torus.evaluate(u_orig, v_orig);
    let (u_proj, v_proj) = torus.project_point(pt);

    assert!(
        approx_eq(u_proj, u_orig),
        "torus u should roundtrip: expected {u_orig}, got {u_proj}"
    );
    assert!(
        approx_eq(v_proj, v_orig),
        "torus v should roundtrip: expected {v_orig}, got {v_proj}"
    );
}

#[test]
fn torus_project_external_point() {
    let torus = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 5.0, 1.0).unwrap();

    // Point on the outer equator (x=6, y=0, z=0) should project to u=0, v=0.
    let (u, v) = torus.project_point(Point3::new(6.0, 0.0, 0.0));
    assert!(approx_eq(u, 0.0), "outer equator u should be 0, got {u}");
    assert!(approx_eq(v, 0.0), "outer equator v should be 0, got {v}");

    // Point directly above the tube center at u=0 → v=π/2.
    let (_, v) = torus.project_point(Point3::new(5.0, 0.0, 1.5));
    assert!(
        approx_eq(v, FRAC_PI_2),
        "above tube center v should be π/2, got {v}"
    );
}

// ── Partial derivative tests ─────────────────────

use crate::traits::ParametricSurface;

#[test]
fn cylinder_partial_u_is_tangential() {
    let cyl =
        CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
    let u = 1.0;
    let v = 2.0;
    let du = ParametricSurface::partial_u(&cyl, u, v);
    let n = cyl.normal(u, v);
    // du should be perpendicular to outward normal
    assert!(du.dot(n).abs() < TOL, "du·n = {} (expected ~0)", du.dot(n));
    // |du| should equal radius
    assert!(
        approx_eq(du.length(), 3.0),
        "|du| = {} (expected 3.0)",
        du.length()
    );
}

#[test]
fn cylinder_partial_v_is_axial() {
    let cyl =
        CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();
    let dv = ParametricSurface::partial_v(&cyl, 0.5, 1.0);
    assert!(
        approx_eq(dv.x(), 0.0) && approx_eq(dv.y(), 0.0) && approx_eq(dv.z(), 1.0),
        "dv should equal axis (0,0,1), got ({}, {}, {})",
        dv.x(),
        dv.y(),
        dv.z()
    );
}

#[test]
fn sphere_partials_are_perpendicular() {
    let sphere = SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 5.0).unwrap();
    let u = 1.2;
    let v = 0.4;
    let du = ParametricSurface::partial_u(&sphere, u, v);
    let dv = ParametricSurface::partial_v(&sphere, u, v);
    assert!(
        du.dot(dv).abs() < TOL,
        "du·dv = {} (expected ~0)",
        du.dot(dv)
    );
}

#[test]
fn torus_partial_u_magnitude() {
    let big_r = 5.0;
    let small_r = 2.0;
    let torus = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), big_r, small_r).unwrap();
    let u = 0.7;
    let v = 1.3;
    let du = ParametricSurface::partial_u(&torus, u, v);
    let expected_mag = big_r + small_r * v.cos();
    assert!(
        approx_eq(du.length(), expected_mag),
        "|du| = {} (expected {})",
        du.length(),
        expected_mag
    );
}

#[test]
fn cone_partial_v_is_unit_at_v1() {
    let cone = ConicalSurface::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        PI / 6.0,
    )
    .unwrap();
    // dv is independent of v; it should be a unit vector (cos²a + sin²a = 1)
    let dv = ParametricSurface::partial_v(&cone, 0.0, 1.0);
    assert!(
        approx_eq(dv.length(), 1.0),
        "|dv| = {} (expected 1.0)",
        dv.length()
    );
}

/// The rational torus is the torus: every point of it lies at the minor
/// radius from the tube's centre circle, where the bilinear `to_nurbs` grid
/// sags off a small tube between its rows.
#[test]
fn rational_torus_lies_on_the_torus() {
    let torus = ToroidalSurface::new(Point3::new(1.0, -2.0, 0.5), 4.0, 1.5).unwrap();
    let nurbs = torus.to_rational_nurbs().unwrap();
    let ((u0, u1), (v0, v1)) = (nurbs.domain_u(), nurbs.domain_v());
    for i in 0..=40 {
        for j in 0..=40 {
            let p = nurbs.evaluate(
                (u1 - u0).madd(f64::from(i) / 40.0, u0),
                (v1 - v0).madd(f64::from(j) / 40.0, v0),
            );
            let d = p - Point3::new(1.0, -2.0, 0.5);
            let ring = d.x().hypot(d.y()) - 4.0;
            assert!(
                (ring.hypot(d.z()) - 1.5).abs() < 1e-9,
                "({i}, {j}) lies {} off the tube",
                ring.hypot(d.z()) - 1.5
            );
        }
    }
}

#[test]
fn rational_sphere_lies_on_the_sphere() {
    let centre = Point3::new(1.0, -2.0, 0.5);
    let sphere = SphericalSurface::with_axis_and_ref_dir(
        centre,
        2.0,
        Vec3::new(0.3, -0.4, 1.0),
        Vec3::new(1.0, 0.0, -0.3),
    )
    .unwrap();
    let nurbs = sphere.to_rational_nurbs().unwrap();
    let ((u0, u1), (v0, v1)) = (nurbs.domain_u(), nurbs.domain_v());
    for i in 0..=40 {
        for j in 0..=40 {
            let p = nurbs.evaluate(
                (u1 - u0).madd(f64::from(i) / 40.0, u0),
                (v1 - v0).madd(f64::from(j) / 40.0, v0),
            );
            let off = (p - centre).length() - 2.0;
            assert!(off.abs() < 1e-12, "({i}, {j}) lies {off} off the sphere");
        }
    }
    let poles = [nurbs.evaluate(u0, v0), nurbs.evaluate(u0, v1)];
    let axis = sphere.z_axis();
    assert!((poles[0] - (centre - axis * 2.0)).length() < 1e-12);
    assert!((poles[1] - (centre + axis * 2.0)).length() < 1e-12);
}

/// A turned surface is the same surface read from another angle: each
/// point a quarter turn on at the same `u` here sits at `u` plus the turn.
#[test]
fn a_turned_surface_reads_its_points_a_turn_on() {
    let axis = Vec3::new(0.3, -0.5, 0.8);
    let origin = Point3::new(1.0, 2.0, -0.5);
    let cylinder = CylindricalSurface::new(origin, axis, 1.25).unwrap();
    let cone = ConicalSurface::new(origin, axis, 0.6).unwrap();
    let sphere =
        SphericalSurface::with_axis_and_ref_dir(origin, 2.0, axis, Vec3::new(1.0, 0.0, 0.0))
            .unwrap();
    let torus =
        ToroidalSurface::with_axis_and_ref_dir(origin, 3.0, 0.75, axis, Vec3::new(1.0, 0.0, 0.0))
            .unwrap();
    let turn = 1.9;
    for (u, v) in [(0.0, 0.4), (2.5, 1.1), (5.9, 0.2)] {
        let pairs = [
            (
                cylinder.turned(turn).evaluate(u, v),
                cylinder.evaluate(u + turn, v),
            ),
            (cone.turned(turn).evaluate(u, v), cone.evaluate(u + turn, v)),
            (
                sphere.turned(turn).evaluate(u, v),
                sphere.evaluate(u + turn, v),
            ),
            (
                torus.turned(turn).evaluate(u, v),
                torus.evaluate(u + turn, v),
            ),
        ];
        for (k, (turned, original)) in pairs.iter().enumerate() {
            assert!(
                (*turned - *original).length() < 1e-12,
                "surface {k} at ({u}, {v})"
            );
        }
    }
}

/// The cone's rational NURBS lies on the cone: each point stands its height
/// times the half-angle's cotangent from the axis, where the sampled
/// `to_nurbs` sags half a percent of the radius inside it between columns.
#[test]
fn rational_cone_lies_on_the_cone() {
    let apex = Point3::new(1.0, -2.0, 0.5);
    let cone = ConicalSurface::new(apex, Vec3::new(0.0, 0.0, 1.0), 0.6).unwrap();
    let nurbs = cone.to_rational_nurbs(0.5, 4.0).unwrap();
    let ((u0, u1), (v0, v1)) = (nurbs.domain_u(), nurbs.domain_v());
    for i in 0..=40 {
        for j in 0..=40 {
            let p = nurbs.evaluate(
                (u1 - u0).madd(f64::from(i) / 40.0, u0),
                (v1 - v0).madd(f64::from(j) / 40.0, v0),
            );
            let d = p - apex;
            let off = d.x().hypot(d.y()) - d.z() / 0.6_f64.tan();
            assert!(off.abs() < 1e-9, "({i}, {j}) lies {off} off the cone");
        }
    }
}

/// Each constructor refuses a radius or angle that is not finite and in
/// range. A test of `value <= 0.0` alone lets NaN through, since every
/// comparison with NaN is false.
#[test]
fn constructors_refuse_sizes_that_are_not_finite_and_in_range() {
    let (o, z, x) = (
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 0.0),
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
        assert!(CylindricalSurface::new(o, z, bad).is_err(), "{bad}");
        assert!(
            CylindricalSurface::with_ref_dir(o, z, bad, x).is_err(),
            "{bad}"
        );
        assert!(SphericalSurface::new(o, bad).is_err(), "{bad}");
        assert!(SphericalSurface::with_axis(o, bad, z).is_err(), "{bad}");
        assert!(
            SphericalSurface::with_axis_and_ref_dir(o, bad, z, x).is_err(),
            "{bad}"
        );
        for (major, minor) in [(bad, 1.0), (3.0, bad)] {
            assert!(
                ToroidalSurface::new(o, major, minor).is_err(),
                "{major} {minor}"
            );
            assert!(
                ToroidalSurface::with_axis(o, major, minor, z).is_err(),
                "{major} {minor}"
            );
            assert!(
                ToroidalSurface::with_axis_and_ref_dir(o, major, minor, z, x).is_err(),
                "{major} {minor}"
            );
        }
    }
    for bad in [f64::NAN, f64::INFINITY, 0.0, FRAC_PI_2, 2.0] {
        assert!(ConicalSurface::new(o, z, bad).is_err(), "{bad}");
        assert!(ConicalSurface::with_ref_dir(o, z, bad, x).is_err(), "{bad}");
    }
    assert!(CylindricalSurface::new(o, z, 2.0).is_ok());
    assert!(ConicalSurface::new(o, z, 0.5).is_ok());
    assert!(SphericalSurface::new(o, 2.0).is_ok());
    assert!(ToroidalSurface::new(o, 3.0, 1.0).is_ok());
}

/// An annulus written as a cone 1e-8 from flat, its apex 1e-7 off the
/// annulus's plane (as a file's digits leave it): a point of the annulus
/// lies within 1e-7 of the cone and projects to its distance from the apex
/// along the generator, not its height over the apex over the angle's sine.
#[test]
fn a_nearly_flat_cone_projects_points_along_its_generator() {
    let cone =
        ConicalSurface::new(Point3::new(0.0, 0.0, -1e-7), Vec3::new(0.0, 0.0, 1.0), 1e-8).unwrap();
    for r in [10.0, 15.0, 21.0] {
        let (u, v) = cone.project_point(Point3::new(0.0, r, 0.0));
        assert!((v - r).abs() < 1e-6, "r {r}: v {v}");
        let back = cone.evaluate(u, v);
        assert!((back - Point3::new(0.0, r, 0.0)).length() < 1e-6, "r {r}");
    }
}

/// A negative `v` marks the other nappe, and a caller that reads one adds
/// half a turn to `u`. So a point of that nappe projects to a negative `v`,
/// also within the linear tolerance of the apex plane (`5e-8` under it here).
#[test]
fn a_flat_cone_projects_a_point_of_its_other_nappe_to_a_negative_v() {
    let cone =
        ConicalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1e-8).unwrap();
    let p = cone.evaluate(0.0, -5.0);
    let (u, v) = cone.project_point(p);
    assert!((v + 5.0).abs() < 1e-9, "v {v}");
    let back = cone.evaluate(u + std::f64::consts::PI, v);
    assert!((back - p).length() < 1e-9, "u {u}, v {v}: {back:?}");
}

/// At or under a sine of 1e-15 the two nappes lie within rounding of each
/// other, so a point a hair past the apex plane still projects to a positive
/// `v`, which `evaluate` gives back without a half turn, in any pose.
#[test]
fn a_cone_flat_to_rounding_projects_a_point_past_its_apex_to_a_positive_v() {
    let slant = Vec3::new(0.3, -0.5, 0.8).normalize().unwrap();
    for axis in [Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, -1.0), slant] {
        let apex = Point3::new(1.0, -2.0, 3.0);
        let cone = ConicalSurface::new(apex, axis, 1e-16).unwrap();
        let across = cone.x_axis() * 0.6 + cone.y_axis() * 0.8;
        for r in [2.0, 15.0] {
            let p = apex + across * r - axis * 1e-7;
            let (u, v) = cone.project_point(p);
            assert!((v - r).abs() < 1e-9, "{axis:?} r {r}: v {v}");
            let back = cone.evaluate(u, v);
            assert!((back - p).length() < 1e-6, "{axis:?} r {r}: {back:?}");
        }
    }
}

/// A height over the apex within rounding of the coordinates places a point
/// on neither nappe: a point of a flat cone's apex plane, a hair under it,
/// reads on the nappe where `v` grows, with `evaluate` giving it back. A
/// point clearly under the plane still reads on the far nappe.
#[test]
fn a_point_a_rounding_under_a_flat_cone_s_apex_plane_reads_on_its_near_nappe() {
    let slant = Vec3::new(0.3, -0.5, 0.8).normalize().unwrap();
    for axis in [Vec3::new(0.0, 0.0, 1.0), slant] {
        let apex = Point3::new(1.0, -2.0, 3.0);
        let cone = ConicalSurface::new(apex, axis, 1e-8).unwrap();
        let across = cone.x_axis() * 0.6 + cone.y_axis() * 0.8;
        for r in [2.0, 15.0] {
            let p = apex + across * r - axis * 1e-14;
            let (u, v) = cone.project_point(p);
            assert!((v - r).abs() < 1e-9, "{axis:?} r {r}: v {v}");
            assert!((cone.evaluate(u, v) - p).length() < 1e-6, "{axis:?} r {r}");
            let under = apex + across * r - axis * 1e-9;
            let (_, v) = cone.project_point(under);
            assert!((v + r).abs() < 1e-9, "{axis:?} r {r}: v {v} 1e-9 under");
        }
    }
}

/// A cone moved far from the origin across its axis keeps its far nappe: the
/// coordinates across the axis leave no rounding in a height along it.
#[test]
fn a_cone_far_from_the_origin_across_its_axis_keeps_its_far_nappe() {
    let axis = Vec3::new(0.0, 0.0, 1.0);
    for (far, r, under) in [(1e8, 5.0, 5e-8), (1e12, 0.0, 0.01)] {
        let cone = ConicalSurface::new(Point3::new(far, 0.0, 0.0), axis, 1e-8).unwrap();
        let (_, v) = cone.project_point(Point3::new(far + r, 0.0, -under));
        assert!(v < 0.0, "{far:e} across, {under:e} under: v {v}");
        let (_, v) = cone.project_point(Point3::new(far + r, 0.0, under));
        assert!(v >= 0.0, "{far:e} across, {under:e} over: v {v}");
    }
}
