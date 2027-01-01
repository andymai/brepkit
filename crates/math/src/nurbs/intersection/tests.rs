#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::nurbs::surface::NurbsSurface;
use crate::vec::{Point3, Vec3};

use super::chaining::Ends;
use super::surface_marching::march_intersection;
use super::surface_marching::{
    chord_bulge, near_existing_segment, point_to_segment_dist, second_order_tangent,
};
use super::surface_seeding::{
    KeptSections, REFINE_CALLS, SeedCells, find_ssi_seeds_grid, find_ssi_seeds_subdivision,
    grid_seeds, keep_sections, planar_patch_sections, plane_of, refine_ssi_point, sections_kept,
    surfaces_apart,
};
use super::*;

/// The ends of chains that stop on no patch's rim.
const INSIDE: Ends<'static> = Ends {
    on_rim: &|_| false,
    straight: &|_, _| false,
};

/// Create a simple bilinear NURBS surface (flat plane at z=0, from (0,0) to (1,1)).
fn flat_surface() -> NurbsSurface {
    NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 1.0, 0.0)],
            vec![Point3::new(1.0, 0.0, 0.0), Point3::new(1.0, 1.0, 0.0)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap()
}

/// Create a curved surface (saddle shape).
fn saddle_surface() -> NurbsSurface {
    NurbsSurface::new(
        2,
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.0, 0.5, 0.25),
                Point3::new(0.0, 1.0, 0.0),
            ],
            vec![
                Point3::new(0.5, 0.0, -0.25),
                Point3::new(0.5, 0.5, 0.0),
                Point3::new(0.5, 1.0, 0.25),
            ],
            vec![
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(1.0, 0.5, -0.25),
                Point3::new(1.0, 1.0, 0.0),
            ],
        ],
        vec![vec![1.0; 3]; 3],
    )
    .unwrap()
}

// -- Plane-NURBS intersection --

#[test]
fn flat_surface_plane_no_intersection() {
    let surface = flat_surface();
    // Plane at z=1 shouldn't intersect surface at z=0.
    let result = intersect_plane_nurbs(&surface, Vec3::new(0.0, 0.0, 1.0), 1.0, 30).unwrap();

    assert!(result.is_empty(), "no intersection expected");
}

#[test]
fn saddle_surface_plane_intersection() {
    let surface = saddle_surface();
    // Plane at z=0 should intersect the saddle surface.
    let result = intersect_plane_nurbs(&surface, Vec3::new(0.0, 0.0, 1.0), 0.0, 50).unwrap();

    assert!(
        !result.is_empty(),
        "saddle surface should intersect z=0 plane"
    );

    // The intersection curve should have points near z=0.
    for curve in &result {
        for pt in &curve.points {
            assert!(
                pt.point.z().abs() < 1e-4,
                "intersection point should be near z=0, got z={}",
                pt.point.z()
            );
        }
    }
}

// -- Line-NURBS intersection --

#[test]
fn line_flat_surface_intersection() {
    let surface = flat_surface();
    // Vertical ray through (0.5, 0.5) should hit the surface at z=0.
    let result = intersect_line_nurbs(
        &surface,
        Point3::new(0.5, 0.5, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
        20,
    )
    .unwrap();

    assert!(!result.is_empty(), "ray should hit flat surface");

    let pt = &result[0];
    assert!(
        (pt.point.x() - 0.5).abs() < 1e-4,
        "x should be ~0.5, got {}",
        pt.point.x()
    );
    assert!(
        (pt.point.y() - 0.5).abs() < 1e-4,
        "y should be ~0.5, got {}",
        pt.point.y()
    );
    assert!(
        pt.point.z().abs() < 1e-4,
        "z should be ~0.0, got {}",
        pt.point.z()
    );
}

#[test]
fn an_oblique_line_crosses_a_surface_once_on_its_exact_point() {
    let surface = flat_surface();
    // About 12 degrees off the surface: every grid seed near the ray refines
    // to the one crossing at t = 0.4.
    let dir = Vec3::new(1.0, 0.7, -0.25);
    let result = intersect_line_nurbs(&surface, Point3::new(0.2, 0.3, 0.1), dir, 20).unwrap();
    assert_eq!(result.len(), 1, "{result:?}");
    let exact = Point3::new(0.6, 0.58, 0.0);
    assert!(
        (result[0].point - exact).length() < 1e-9,
        "{:?}",
        result[0].point
    );
}

#[test]
fn line_misses_surface() {
    let surface = flat_surface();
    // Ray parallel to the surface should miss.
    let result = intersect_line_nurbs(
        &surface,
        Point3::new(0.5, 0.5, 1.0),
        Vec3::new(1.0, 0.0, 0.0),
        20,
    )
    .unwrap();

    assert!(result.is_empty(), "parallel ray should miss");
}

// -- Intersection point quality --

#[test]
fn refined_points_are_on_plane() {
    let surface = saddle_surface();
    let normal = Vec3::new(0.0, 0.0, 1.0);
    let d = 0.1; // Slightly above z=0.
    let result = intersect_plane_nurbs(&surface, normal, d, 50).unwrap();

    for curve in &result {
        for pt in &curve.points {
            let signed_dist = Vec3::new(pt.point.x(), pt.point.y(), pt.point.z()).dot(normal) - d;
            assert!(
                signed_dist.abs() < 1e-4,
                "point should be on plane, signed_dist={signed_dist}"
            );
        }
    }
}

// -- NURBS-NURBS intersection --

/// Create a flat surface at z=0.5 (overlapping region with `flat_surface` at z=0).
fn flat_surface_offset() -> NurbsSurface {
    NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![Point3::new(0.0, 0.0, 0.5), Point3::new(0.0, 1.0, 0.5)],
            vec![Point3::new(1.0, 0.0, 0.5), Point3::new(1.0, 1.0, 0.5)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap()
}

/// Create a tilted flat surface that intersects the flat z=0 surface.
fn tilted_surface() -> NurbsSurface {
    // Surface tilted in the XZ plane: goes from z=-0.5 at x=0 to z=0.5 at x=1.
    NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![Point3::new(0.0, 0.0, -0.5), Point3::new(0.0, 1.0, -0.5)],
            vec![Point3::new(1.0, 0.0, 0.5), Point3::new(1.0, 1.0, 0.5)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap()
}

#[test]
fn parallel_surfaces_no_intersection() {
    let s1 = flat_surface();
    let s2 = flat_surface_offset();
    let result = intersect_nurbs_nurbs(&s1, &s2, 15, 0.02).unwrap();
    assert!(result.is_empty(), "parallel surfaces should not intersect");
}

#[test]
fn refine_ssi_basic() {
    let s1 = flat_surface();
    let s2 = tilted_surface();
    // At u1=0.5, v1=0.5 on flat -> (0.5, 0.5, 0)
    // At u2=0.5, v2=0.5 on tilted -> (0.5, 0.5, 0)
    // These should refine to an intersection point.
    let result = refine_ssi_point(&s1, &s2, 0.5, 0.5, 0.5, 0.5, 1e-6);
    assert!(
        result.is_some(),
        "refine should find intersection at (0.5, 0.5)"
    );
}

#[test]
fn seed_finding_basic() {
    let s1 = flat_surface();
    let s2 = tilted_surface();

    // Verify surfaces evaluate correctly.
    let p1 = s1.evaluate(0.5, 0.5);
    let p2 = s2.evaluate(0.5, 0.5);
    let dist = (p1 - p2).length();
    assert!(
        dist < 0.01,
        "flat(0.5,0.5)={p1:?} tilted(0.5,0.5)={p2:?} dist={dist}",
    );

    // Verify refine works from off-center guess.
    let refined = refine_ssi_point(&s1, &s2, 0.5263, 0.5, 0.5263, 0.5, 1e-6);
    assert!(
        refined.is_some(),
        "refine should converge from off-center guess"
    );

    let seeds = find_ssi_seeds_grid(&s1, &s2, 10, 1e-6);
    assert!(
        !seeds.is_empty(),
        "should find seeds between flat and tilted surfaces"
    );
}

#[test]
fn tilted_intersects_flat() {
    let s1 = flat_surface();
    let s2 = tilted_surface();

    // First verify seed finding works.
    let seeds = find_ssi_seeds_grid(&s1, &s2, 10, 1e-6);
    assert!(
        !seeds.is_empty(),
        "should find at least one seed point, got 0"
    );

    let result = intersect_nurbs_nurbs(&s1, &s2, 10, 0.05).unwrap();

    assert!(
        !result.is_empty(),
        "tilted surface should intersect flat surface (seeds: {})",
        seeds.len()
    );

    for curve in &result {
        for pt in &curve.points {
            assert!(
                pt.point.z().abs() < 0.15,
                "point should be near z=0, got z={}",
                pt.point.z()
            );
        }
    }
}

/// A plane crossing that runs between grid columns (one crossing per row,
/// each on an interior horizontal edge) must come back as ONE curve. The
/// scan used to visit every interior cell edge from both adjacent cells, so
/// every crossing refined to an identical duplicate; each point's nearest
/// neighbor was its own twin, the proximity chainer's average-spacing
/// statistic collapsed to ~0, and the threshold degenerated to its floor —
/// below the real row pitch, so the crossing chained as dashes (the kumiko
/// strut end-patch x wedge plane).
#[test]
fn plane_crossing_between_grid_columns_is_one_curve() {
    // tilted_surface: z from -0.5 at x=0 to +0.5 at x=1; plane z=0 cuts it
    // along the vertical UV line u=0.5. At 10 samples the row pitch (0.111)
    // exceeds the 5%-of-diagonal threshold floor (0.05).
    let surface = tilted_surface();
    let curves = intersect_plane_nurbs(&surface, Vec3::new(0.0, 0.0, 1.0), 0.0, 10).unwrap();
    assert_eq!(
        curves.len(),
        1,
        "one transversal plane crossing must chain into one curve, got {}",
        curves.len()
    );
}

/// A marched section that leaves the domain must end ON the exact domain
/// boundary, not at the marcher's 0.1%-of-span interior clamp margin. Two
/// faces sharing a boundary edge each march their own section; if both stop
/// a margin short, the chain ends miss by twice the margin scaled by patch
/// size (~2e-3 on the kumiko strut quads) and no downstream weld can close
/// the junction.
#[test]
fn marched_section_ends_on_exact_domain_boundary() {
    let s1 = flat_surface();
    let s2 = tilted_surface();

    // Intersection: the line x=0.5 on z=0, crossing v (= y) from 0 to 1.
    let result = intersect_nurbs_nurbs(&s1, &s2, 10, 0.05).unwrap();
    assert!(!result.is_empty());

    let mut y_min = f64::MAX;
    let mut y_max = f64::MIN;
    for curve in &result {
        for pt in [curve.points.first(), curve.points.last()]
            .into_iter()
            .flatten()
        {
            y_min = y_min.min(pt.point.y());
            y_max = y_max.max(pt.point.y());
        }
    }
    assert!(
        y_min.abs() < 1e-6,
        "chain end must reach the v=0 boundary exactly, got y_min={y_min:.9}"
    );
    assert!(
        (y_max - 1.0).abs() < 1e-6,
        "chain end must reach the v=1 boundary exactly, got y_max={y_max:.9}"
    );
}

#[test]
fn ssi_points_lie_on_both_surfaces() {
    let s1 = flat_surface();
    let s2 = tilted_surface();
    let result = intersect_nurbs_nurbs(&s1, &s2, 10, 0.02).unwrap();

    for curve in &result {
        for pt in &curve.points {
            // Check point lies on surface 1.
            let p1 = s1.evaluate(pt.param1.0, pt.param1.1);
            let dist1 = (p1 - pt.point).length();
            assert!(dist1 < 0.05, "point should lie on surface 1, dist={dist1}");

            // Check point lies on surface 2.
            let p2 = s2.evaluate(pt.param2.0, pt.param2.1);
            let dist2 = (p2 - pt.point).length();
            assert!(dist2 < 0.05, "point should lie on surface 2, dist={dist2}");
        }
    }
}

/// Create a dome-shaped NURBS surface (quadratic, unit domain).
/// High at center (z=2), low at edges (z=-1), so slicing at z=0
/// produces a closed ring-like intersection.
fn dome_surface() -> NurbsSurface {
    NurbsSurface::new(
        2,
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            vec![
                Point3::new(0.0, 0.0, -1.0),
                Point3::new(0.0, 0.5, 0.5),
                Point3::new(0.0, 1.0, -1.0),
            ],
            vec![
                Point3::new(0.5, 0.0, 0.5),
                Point3::new(0.5, 0.5, 2.0),
                Point3::new(0.5, 1.0, 0.5),
            ],
            vec![
                Point3::new(1.0, 0.0, -1.0),
                Point3::new(1.0, 0.5, 0.5),
                Point3::new(1.0, 1.0, -1.0),
            ],
        ],
        vec![vec![1.0; 3]; 3],
    )
    .unwrap()
}

/// Create a flat surface at a given z height, mapping [0,1]^2 to the
/// same XY extent [0,1]x[0,1] as the dome.
fn flat_plane_at_z(z: f64) -> NurbsSurface {
    NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![Point3::new(0.0, 0.0, z), Point3::new(0.0, 1.0, z)],
            vec![Point3::new(1.0, 0.0, z), Point3::new(1.0, 1.0, z)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap()
}

#[test]
fn ssi_tangential_touch() {
    // Two surfaces that touch tangentially: a dome and a flat plane at the
    // dome's peak height. The normals are parallel at the touch point, so
    // this exercises the singular_tangent_direction fallback.
    let dome = dome_surface();
    // The dome peaks around z=2 at the center. Use a plane slightly below
    // to create a tangential touch region.
    let peak_z = dome.evaluate(0.5, 0.5).z();

    // Place the plane at the peak height -- tangential contact.
    let plane = flat_plane_at_z(peak_z);

    // At the tangent point both normals point in +z, so cross product vanishes.
    // The marching should handle this gracefully via singular_tangent_direction.
    let seed = refine_ssi_point(&dome, &plane, 0.5, 0.5, 0.5, 0.5, 1e-6);
    assert!(
        seed.is_some(),
        "should find a seed at the tangential contact point"
    );

    let seed = seed.unwrap();
    assert!(
        (seed.point.z() - peak_z).abs() < 0.2,
        "seed should be near z={peak_z}, got z={}",
        seed.point.z()
    );

    // March from the tangential point. The key requirement is that this
    // does not panic and handles the singular point.
    let traced = march_intersection(&dome, &plane, &seed, 0.05, 1e-6);

    // At a true tangential touch (single point contact), marching may
    // produce few or no additional points -- that's acceptable. The test
    // ensures we don't crash/panic at the singular point.
    // If the plane is slightly below peak, there may be a small intersection
    // loop.
    for pt in &traced {
        // All traced points should be reasonably close to both surfaces.
        let p1 = dome.evaluate(pt.param1.0, pt.param1.1);
        let p2 = plane.evaluate(pt.param2.0, pt.param2.1);
        let dist1 = (p1 - pt.point).length();
        let dist2 = (p2 - pt.point).length();
        assert!(
            dist1 < 0.5,
            "traced point should be near dome surface, dist={dist1}"
        );
        assert!(
            dist2 < 0.5,
            "traced point should be near plane surface, dist={dist2}"
        );
    }
}

#[test]
fn ssi_closed_loop() {
    // Intersect a dome surface with a horizontal plane.
    // Use a known seed point and march directly to test closed-loop
    // detection without the expensive O(n^4) seed search.
    let dome = dome_surface();
    let plane = flat_plane_at_z(0.0);

    // Find one seed by refining a point we know is on the intersection
    // (from the debug test: the z=0 contour passes through the region
    // around u=0.25 on the dome).
    let seed = refine_ssi_point(&dome, &plane, 0.25, 0.5, 0.25, 0.5, 1e-6)
        .expect("should refine to a seed on the dome-plane intersection");

    // Verify the seed is near z=0.
    assert!(
        seed.point.z().abs() < 0.1,
        "seed should be near z=0, got z={}",
        seed.point.z()
    );

    // March from the seed.
    let traced = march_intersection(&dome, &plane, &seed, 0.05, 1e-6);

    assert!(
        traced.len() >= 5,
        "should trace at least 5 points, got {}",
        traced.len()
    );

    // Check that the curve closes: first and last points should be close.
    let first = &traced[0];
    let last = &traced[traced.len() - 1];
    let gap = (first.point - last.point).length();

    assert!(
        gap < 0.5,
        "expected closed loop (first-last gap < 0.5), got gap={gap:.4}"
    );

    // All points should lie near z=0.
    for pt in &traced {
        assert!(
            pt.point.z().abs() < 0.15,
            "intersection point should be near z=0, got z={}",
            pt.point.z()
        );
    }
}

// -- Subdivision seed finder tests --

#[test]
fn subdivision_finds_seeds() {
    let s1 = flat_surface();
    let s2 = tilted_surface();

    let seeds = find_ssi_seeds_subdivision(&s1, &s2, 1e-6);
    assert!(
        !seeds.is_empty(),
        "subdivision should find seeds between flat and tilted"
    );

    // All seeds should lie on both surfaces
    for seed in &seeds {
        let p1 = s1.evaluate(seed.param1.0, seed.param1.1);
        let p2 = s2.evaluate(seed.param2.0, seed.param2.1);
        assert!(
            (p1 - seed.point).length() < 0.01,
            "seed should lie on surface 1"
        );
        assert!(
            (p2 - seed.point).length() < 0.01,
            "seed should lie on surface 2"
        );
    }
}

// -- Chain building tests --

#[test]
fn chain_separates_branches() {
    // Two clusters of points with a gap between them
    let points = vec![
        IntersectionPoint {
            point: Point3::new(0.0, 0.0, 0.0),
            param1: (0.0, 0.0),
            param2: (0.0, 0.0),
        },
        IntersectionPoint {
            point: Point3::new(0.1, 0.0, 0.0),
            param1: (0.1, 0.0),
            param2: (0.1, 0.0),
        },
        IntersectionPoint {
            point: Point3::new(0.2, 0.0, 0.0),
            param1: (0.2, 0.0),
            param2: (0.2, 0.0),
        },
        // Gap
        IntersectionPoint {
            point: Point3::new(5.0, 0.0, 0.0),
            param1: (0.5, 0.0),
            param2: (0.5, 0.0),
        },
        IntersectionPoint {
            point: Point3::new(5.1, 0.0, 0.0),
            param1: (0.6, 0.0),
            param2: (0.6, 0.0),
        },
    ];

    let chains = chain_intersection_points(&points, 0.5);
    assert_eq!(
        chains.len(),
        2,
        "should separate into 2 branches, got {}",
        chains.len()
    );
}

#[test]
fn chain_detects_single_group() {
    // Points close together: should form 1 chain
    let points: Vec<IntersectionPoint> = (0..5)
        .map(|i| {
            let x = f64::from(i) * 0.1;
            IntersectionPoint {
                point: Point3::new(x, 0.0, 0.0),
                param1: (x, 0.0),
                param2: (x, 0.0),
            }
        })
        .collect();

    let chains = chain_intersection_points(&points, 0.5);
    assert_eq!(chains.len(), 1, "all close points should form 1 chain");
    assert_eq!(chains[0].len(), 5);
}

/// Test second-order tangent analysis with two nearly-tangent surfaces.
#[test]
fn second_order_tangent_finds_direction() {
    // Two surfaces that touch at (0.5, 0.5): one flat, one dome.
    // At the touch point, normals are parallel (both ~+z), so
    // first-order tangent n1 x n2 ~ 0.
    let dome = dome_surface();
    let peak_z = dome.evaluate(0.5, 0.5).z();

    // Place a flat plane at the dome's peak height.
    let plane = flat_plane_at_z(peak_z);

    // Try the second-order analysis.
    let result = second_order_tangent(&dome, &plane, 0.5, 0.5, 0.5, 0.5);

    // The result should be Some (a direction was found) or None
    // (degenerate -- surfaces osculate to second order).
    // For a dome with quadratic curvature vs flat plane, the
    // curvature difference is non-zero, so we should get a direction.
    if let Some(dir) = result {
        // The direction should be a unit vector in the tangent plane.
        let len = dir.length();
        assert!(
            (len - 1.0).abs() < 0.01,
            "tangent direction should be unit length, got {len}"
        );
        // The direction should be roughly in the XY plane (since
        // both surfaces are horizontal at the touch point).
        assert!(
            dir.z().abs() < 0.5,
            "tangent direction should be mostly horizontal, got z={}",
            dir.z()
        );
    }
    // None is also acceptable for this degenerate case -- it means
    // the perturbation fallback will be used.
}

// -- Non-normalized domain tests --

/// Create a bilinear surface over domain [0, 100] x [0, 100].
fn wide_domain_surface(z: f64) -> NurbsSurface {
    NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 100.0, 100.0],
        vec![0.0, 0.0, 100.0, 100.0],
        vec![
            vec![Point3::new(0.0, 0.0, z), Point3::new(0.0, 10.0, z)],
            vec![Point3::new(10.0, 0.0, z), Point3::new(10.0, 10.0, z)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap()
}

/// Create a tilted surface over domain [0, 100] x [0, 100] that
/// crosses z=0 at x=5.
fn wide_domain_tilted() -> NurbsSurface {
    NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 100.0, 100.0],
        vec![0.0, 0.0, 100.0, 100.0],
        vec![
            vec![Point3::new(0.0, 0.0, -5.0), Point3::new(0.0, 10.0, -5.0)],
            vec![Point3::new(10.0, 0.0, 5.0), Point3::new(10.0, 10.0, 5.0)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap()
}

#[test]
fn plane_nurbs_wide_domain() {
    // Surface with knot domain [0, 100] -- should still find the
    // intersection with the z=0 plane.
    let tilted = wide_domain_tilted();

    // Verify domain is actually [0, 100].
    let (u_min, u_max) = tilted.domain_u();
    let (v_min, v_max) = tilted.domain_v();
    assert!(u_min.abs() < 1e-10);
    assert!((u_max - 100.0).abs() < 1e-10);
    assert!(v_min.abs() < 1e-10);
    assert!((v_max - 100.0).abs() < 1e-10);

    let result = intersect_plane_nurbs(&tilted, Vec3::new(0.0, 0.0, 1.0), 0.0, 50).unwrap();

    assert!(
        !result.is_empty(),
        "should find intersection on [0,100] domain surface"
    );

    for curve in &result {
        for pt in &curve.points {
            assert!(
                pt.point.z().abs() < 0.2,
                "intersection point should be near z=0, got z={}",
                pt.point.z()
            );
            // x should be near 5.0 (the midpoint where z crosses 0)
            assert!(
                (pt.point.x() - 5.0).abs() < 1.0,
                "x should be near 5.0, got {}",
                pt.point.x()
            );
        }
    }
}

#[test]
fn ssi_wide_domain_surfaces() {
    // Two surfaces with [0, 100] domains that intersect.
    let s1 = wide_domain_surface(0.0);
    let s2 = wide_domain_tilted();

    // Verify domains.
    assert!((s1.domain_u().1 - 100.0).abs() < 1e-10);
    assert!((s2.domain_u().1 - 100.0).abs() < 1e-10);

    let seeds = find_ssi_seeds_grid(&s1, &s2, 15, 1e-6);
    assert!(
        !seeds.is_empty(),
        "should find seeds between wide-domain surfaces"
    );

    let result = intersect_nurbs_nurbs(&s1, &s2, 15, 0.0).unwrap();
    assert!(
        !result.is_empty(),
        "should find SSI on [0,100] domain surfaces"
    );

    for curve in &result {
        for pt in &curve.points {
            assert!(
                pt.point.z().abs() < 0.5,
                "SSI point should be near z=0, got z={}",
                pt.point.z()
            );
        }
    }
}

#[test]
fn line_nurbs_wide_domain() {
    // Ray intersection with a surface having [0, 100] domain.
    let surface = wide_domain_surface(0.0);

    let result = intersect_line_nurbs(
        &surface,
        Point3::new(5.0, 5.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
        20,
    )
    .unwrap();

    assert!(!result.is_empty(), "ray should hit wide-domain surface");

    let pt = &result[0];
    assert!(
        (pt.point.x() - 5.0).abs() < 0.5,
        "x should be ~5.0, got {}",
        pt.point.x()
    );
    assert!(
        pt.point.z().abs() < 0.1,
        "z should be ~0.0, got {}",
        pt.point.z()
    );
}

/// Create a half-cylinder-like surface with v-domain [0, 2pi].
fn cylinder_nurbs_surface() -> NurbsSurface {
    use std::f64::consts::PI;
    let tau = 2.0 * PI;
    // Approximate a cylinder of radius 1, height 2, with a degree-2
    // NURBS surface in v (angular) and degree-1 in u (height).
    // Use 9 control points in v for a full circle (rational).
    let r = 1.0;
    let w = std::f64::consts::FRAC_1_SQRT_2; // cos(45 deg)

    // v knots for a full circle: [0,0,0, pi/2,pi/2, pi,pi, 3pi/2,3pi/2, 2pi,2pi,2pi]
    let knots_v = vec![
        0.0,
        0.0,
        0.0,
        PI / 2.0,
        PI / 2.0,
        PI,
        PI,
        3.0 * PI / 2.0,
        3.0 * PI / 2.0,
        tau,
        tau,
        tau,
    ];

    // 9 control points around the circle at z=0 and z=2.
    let circle_cps = [
        (r, 0.0, 1.0),
        (r, r, w),
        (0.0, r, 1.0),
        (-r, r, w),
        (-r, 0.0, 1.0),
        (-r, -r, w),
        (0.0, -r, 1.0),
        (r, -r, w),
        (r, 0.0, 1.0),
    ];

    let cps_bottom: Vec<Point3> = circle_cps
        .iter()
        .map(|&(x, y, _)| Point3::new(x, y, 0.0))
        .collect();
    let cps_top: Vec<Point3> = circle_cps
        .iter()
        .map(|&(x, y, _)| Point3::new(x, y, 2.0))
        .collect();

    let weights_row: Vec<f64> = circle_cps.iter().map(|&(_, _, w_)| w_).collect();

    NurbsSurface::new(
        1,
        2,
        vec![0.0, 0.0, 2.0, 2.0], // u: height [0, 2]
        knots_v,
        vec![cps_bottom, cps_top],
        vec![weights_row.clone(), weights_row],
    )
    .unwrap()
}

#[test]
fn plane_nurbs_cylinder_domain() {
    use std::f64::consts::PI;
    let cylinder = cylinder_nurbs_surface();

    // Verify domain is [0,2] x [0, 2pi].
    let (u_min, u_max) = cylinder.domain_u();
    let (v_min, v_max) = cylinder.domain_v();
    assert!((u_min - 0.0).abs() < 1e-10);
    assert!((u_max - 2.0).abs() < 1e-10);
    assert!((v_min - 0.0).abs() < 1e-10);
    assert!((v_max - 2.0 * PI).abs() < 1e-10);

    // Intersect with a plane at z=1 (horizontal slice through cylinder).
    let result = intersect_plane_nurbs(&cylinder, Vec3::new(0.0, 0.0, 1.0), 1.0, 50).unwrap();

    assert!(
        !result.is_empty(),
        "should find intersection of cylinder with z=1 plane"
    );

    // All intersection points should be near z=1 and at radius ~1.
    for curve in &result {
        for pt in &curve.points {
            assert!(
                (pt.point.z() - 1.0).abs() < 0.2,
                "z should be ~1.0, got {}",
                pt.point.z()
            );
            let r = (pt.point.x().powi(2) + pt.point.y().powi(2)).sqrt();
            assert!((r - 1.0).abs() < 0.2, "radius should be ~1.0, got {r}");
        }
    }
}

/// Verify that the tangential touch test still works with the new
/// second-order analysis integrated into the main SSI pipeline.
#[test]
fn ssi_tangential_with_second_order() {
    let dome = dome_surface();
    let peak_z = dome.evaluate(0.5, 0.5).z();
    let plane = flat_plane_at_z(peak_z - 0.3); // Below peak but not extremely close

    // This should find an intersection loop near the peak.
    // Use a large march step since we only care about correctness, not density.
    let result = intersect_nurbs_nurbs(&dome, &plane, 5, 0.2).unwrap();

    // Near-tangential: may or may not find an intersection (depends
    // on numerical precision), but should NOT crash.
    for curve in &result {
        for pt in &curve.points {
            // All points should be close to the plane height.
            assert!(
                (pt.point.z() - (peak_z - 0.3)).abs() < 0.5,
                "intersection point should be near z={:.2}, got z={:.4}",
                peak_z - 0.3,
                pt.point.z()
            );
        }
    }
}

/// Line curve through the flat surface at z=0: from (-1,-1,0.5) to (2,2,-0.5).
/// Should cross the unit square plane at one point.
#[test]
fn curve_surface_line_through_flat_plane() {
    use crate::nurbs::curve::NurbsCurve;

    let surf = flat_surface(); // z=0 plane, (0..1, 0..1)
    // Straight line from (-1,-1,0.5) to (2,2,-0.5) as degree-1 NURBS.
    let curve = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![Point3::new(-1.0, -1.0, 0.5), Point3::new(2.0, 2.0, -0.5)],
        vec![1.0, 1.0],
    )
    .unwrap();

    let hits = intersect_curve_surface(&curve, &surf, 1e-7).unwrap();
    assert_eq!(hits.len(), 1, "expected 1 hit, got {}", hits.len());

    let hit = &hits[0];
    // The line is C(t) = (-1 + 3t, -1 + 3t, 0.5 - t). C(t).z = 0 -> t = 0.5.
    // C(0.5) = (0.5, 0.5, 0.0).
    assert!(
        (hit.point.z()).abs() < 1e-5,
        "z should be ~0, got {}",
        hit.point.z()
    );
    assert!(
        (hit.point.x() - 0.5).abs() < 1e-5,
        "x should be ~0.5, got {}",
        hit.point.x()
    );
    assert!(
        (hit.t - 0.5).abs() < 1e-4,
        "t should be ~0.5, got {}",
        hit.t
    );
}

/// A tall arch crossing a flat patch twice: its middle stands 3 off the
/// patch, more than its derivatives there reach over the span, yet its ends
/// cross the patch at t = (1 -+ sqrt(1/2)) / 2.
#[test]
fn curve_surface_tall_arch_through_flat_plane() {
    use crate::nurbs::curve::NurbsCurve;

    let surf = flat_surface();
    let curve = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            Point3::new(0.0, 0.5, -3.0),
            Point3::new(0.5, 0.5, 9.0),
            Point3::new(1.0, 0.5, -3.0),
        ],
        vec![1.0, 1.0, 1.0],
    )
    .unwrap();

    let hits = intersect_curve_surface(&curve, &surf, 1e-7).unwrap();
    let ts: Vec<f64> = hits.iter().map(|h| h.t).collect();
    let root = 0.5_f64.sqrt();
    assert_eq!(ts.len(), 2, "hits at {ts:?}");
    assert!((ts[0] - (1.0 - root) / 2.0).abs() < 1e-6, "hits at {ts:?}");
    assert!(
        (ts[1] - f64::midpoint(1.0, root)).abs() < 1e-6,
        "hits at {ts:?}"
    );
    for hit in &hits {
        assert!(hit.point.z().abs() < 1e-6, "hit {:?}", hit.point);
    }
}

/// A cubic in `u` whose first and last control points coincide, swept one
/// unit along `y`: its section is a closed teardrop in `x`, `z`. A line along
/// `x` at `y = 0.5`, `z = 0` crosses the teardrop twice.
#[test]
fn curve_surface_line_through_a_closed_cubic_span() {
    use crate::nurbs::curve::NurbsCurve;

    let row = [(0.0, -3.0), (1.0, 9.0), (-1.0, 9.0), (0.0, -3.0)];
    let surf = NurbsSurface::new(
        3,
        1,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        row.iter()
            .map(|&(x, z)| vec![Point3::new(x, 0.0, z), Point3::new(x, 1.0, z)])
            .collect(),
        vec![vec![1.0, 1.0]; 4],
    )
    .unwrap();
    let curve = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![Point3::new(-4.0, 0.5, 0.0), Point3::new(4.0, 0.5, 0.0)],
        vec![1.0, 1.0],
    )
    .unwrap();

    let hits = intersect_curve_surface(&curve, &surf, 1e-7).unwrap();
    assert_eq!(hits.len(), 2, "hits {hits:?}");
    for hit in &hits {
        let on = surf.evaluate(hit.uv.0, hit.uv.1);
        assert!(
            (on - hit.point).length() < 1e-6,
            "hit {hit:?} off the patch"
        );
        assert!(
            hit.point.z().abs() < 1e-6,
            "hit {:?} off the line",
            hit.point
        );
    }
    assert!(
        (hits[0].point.x() + hits[1].point.x()).abs() < 1e-6,
        "the crossings of a symmetric teardrop lie either side of x = 0: {hits:?}"
    );
}

/// A degree-2 curve (parabola) intersecting a flat plane -- should find 2 points.
#[test]
fn curve_surface_parabola_through_flat_plane() {
    use crate::nurbs::curve::NurbsCurve;

    let surf = flat_surface(); // z=0, (0..1, 0..1)
    // Quadratic curve from (0.2, 0.5, -0.3) through control (0.5, 0.5, 1.0)
    // to (0.8, 0.5, -0.3). The z-component is:
    //   z(t) = (1-t)^2(-0.3) + 2t(1-t)(1.0) + t^2(-0.3)
    //        = -0.3 + 2.6t - 2.6t^2
    // z = 0 at t ~ 0.133 and t ~ 0.867 -- two clear crossings.
    let curve = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            Point3::new(0.2, 0.5, -0.3),
            Point3::new(0.5, 0.5, 1.0),
            Point3::new(0.8, 0.5, -0.3),
        ],
        vec![1.0, 1.0, 1.0],
    )
    .unwrap();

    let hits = intersect_curve_surface(&curve, &surf, 1e-7).unwrap();
    assert_eq!(hits.len(), 2, "expected 2 hits, got {}", hits.len());

    // Both hits should be on the z=0 plane.
    for hit in &hits {
        assert!(
            hit.point.z().abs() < 1e-4,
            "z should be ~0, got {}",
            hit.point.z()
        );
    }
    // Parameters should be symmetric around 0.5.
    assert!(hits[0].t < 0.5, "first hit t should be < 0.5");
    assert!(hits[1].t > 0.5, "second hit t should be > 0.5");
}

/// Build a cylinder NURBS surface along z-axis, centered at (cx, cy).
fn cylinder_at(cx: f64, cy: f64, r: f64, z_lo: f64, z_hi: f64) -> NurbsSurface {
    use std::f64::consts::PI;
    let tau = 2.0 * PI;
    let w = std::f64::consts::FRAC_1_SQRT_2;

    let knots_v = vec![
        0.0,
        0.0,
        0.0,
        PI / 2.0,
        PI / 2.0,
        PI,
        PI,
        3.0 * PI / 2.0,
        3.0 * PI / 2.0,
        tau,
        tau,
        tau,
    ];

    let circle_cps = [
        (r, 0.0, 1.0),
        (r, r, w),
        (0.0, r, 1.0),
        (-r, r, w),
        (-r, 0.0, 1.0),
        (-r, -r, w),
        (0.0, -r, 1.0),
        (r, -r, w),
        (r, 0.0, 1.0),
    ];

    let cps_lo: Vec<Point3> = circle_cps
        .iter()
        .map(|&(x, y, _)| Point3::new(cx + x, cy + y, z_lo))
        .collect();
    let cps_hi: Vec<Point3> = circle_cps
        .iter()
        .map(|&(x, y, _)| Point3::new(cx + x, cy + y, z_hi))
        .collect();

    let weights: Vec<f64> = circle_cps.iter().map(|&(_, _, w_)| w_).collect();

    NurbsSurface::new(
        1,
        2,
        vec![z_lo, z_lo, z_hi, z_hi],
        knots_v,
        vec![cps_lo, cps_hi],
        vec![weights.clone(), weights],
    )
    .unwrap()
}

/// Build a cylinder NURBS surface along x-axis, centered at (cy, cz).
fn cylinder_along_x(cy: f64, cz: f64, r: f64, x_lo: f64, x_hi: f64) -> NurbsSurface {
    use std::f64::consts::PI;
    let tau = 2.0 * PI;
    let w = std::f64::consts::FRAC_1_SQRT_2;

    let knots_v = vec![
        0.0,
        0.0,
        0.0,
        PI / 2.0,
        PI / 2.0,
        PI,
        PI,
        3.0 * PI / 2.0,
        3.0 * PI / 2.0,
        tau,
        tau,
        tau,
    ];

    // Circle in YZ plane.
    let circle_cps = [
        (r, 0.0, 1.0),
        (r, r, w),
        (0.0, r, 1.0),
        (-r, r, w),
        (-r, 0.0, 1.0),
        (-r, -r, w),
        (0.0, -r, 1.0),
        (r, -r, w),
        (r, 0.0, 1.0),
    ];

    let cps_lo: Vec<Point3> = circle_cps
        .iter()
        .map(|&(y, z, _)| Point3::new(x_lo, cy + y, cz + z))
        .collect();
    let cps_hi: Vec<Point3> = circle_cps
        .iter()
        .map(|&(y, z, _)| Point3::new(x_hi, cy + y, cz + z))
        .collect();

    let weights: Vec<f64> = circle_cps.iter().map(|&(_, _, w_)| w_).collect();

    NurbsSurface::new(
        1,
        2,
        vec![x_lo, x_lo, x_hi, x_hi],
        knots_v,
        vec![cps_lo, cps_hi],
        vec![weights.clone(), weights],
    )
    .unwrap()
}

#[test]
fn ssi_perpendicular_cylinders_two_loops() {
    // Two perpendicular cylinders of radius 1 centered at the origin:
    // cylinder A along z-axis, cylinder B along x-axis.
    // They produce two distinct closed intersection loops.
    let cyl_z = cylinder_at(0.0, 0.0, 1.0, -2.0, 2.0);
    let cyl_x = cylinder_along_x(0.0, 0.0, 1.0, -2.0, 2.0);

    let result = intersect_nurbs_nurbs(&cyl_z, &cyl_x, 20, 0.0).unwrap();

    // Should find at least 1 curve (ideally 2 for both loops).
    assert!(
        !result.is_empty(),
        "perpendicular cylinders must produce intersection curves"
    );

    // Verify all intersection points lie on both surfaces.
    for curve in &result {
        for pt in &curve.points {
            let on_cyl_z = {
                let x = pt.point.x();
                let y = pt.point.y();
                (x * x + y * y).sqrt()
            };
            let on_cyl_x = {
                let y = pt.point.y();
                let z = pt.point.z();
                (y * y + z * z).sqrt()
            };
            assert!(
                (on_cyl_z - 1.0).abs() < 0.05,
                "point should be on z-cylinder (r={on_cyl_z})"
            );
            assert!(
                (on_cyl_x - 1.0).abs() < 0.05,
                "point should be on x-cylinder (r={on_cyl_x})"
            );
        }
    }
}

#[test]
fn segment_distance_dedup_works() {
    // Verify that near_existing_segment uses segment distance,
    // not just point distance.
    let p0 = IntersectionPoint {
        point: Point3::new(0.0, 0.0, 0.0),
        param1: (0.0, 0.0),
        param2: (0.0, 0.0),
    };
    let p1 = IntersectionPoint {
        point: Point3::new(10.0, 0.0, 0.0),
        param1: (1.0, 0.0),
        param2: (1.0, 0.0),
    };
    let segment = vec![p0, p1];

    // Point near the middle of the segment (y=0.01).
    let near_mid = IntersectionPoint {
        point: Point3::new(5.0, 0.01, 0.0),
        param1: (0.5, 0.0),
        param2: (0.5, 0.0),
    };
    assert!(near_existing_segment(
        std::slice::from_ref(&segment),
        &near_mid,
        0.1
    ));

    // Point far from the segment (y=2.0).
    let far = IntersectionPoint {
        point: Point3::new(5.0, 2.0, 0.0),
        param1: (0.5, 0.0),
        param2: (0.5, 0.0),
    };
    assert!(!near_existing_segment(
        std::slice::from_ref(&segment),
        &far,
        0.1
    ));
}

#[test]
fn dual_surface_validation_passes_for_known_intersection() {
    use crate::nurbs::projection::project_point_to_surface;

    // Two transversely intersecting planar NURBS surfaces: flat (z=0) and
    // tilted (z goes from -0.5 to +0.5 across x). Their intersection is a
    // line at x=0.5 that must lie on both surfaces within tolerance.
    let s1 = flat_surface();
    let s2 = tilted_surface();

    let curves = intersect_nurbs_nurbs(&s1, &s2, 15, 0.02).unwrap();
    assert!(
        !curves.is_empty(),
        "transverse planar surfaces should produce at least one intersection curve"
    );

    let tol = 1e-3;
    for ic in &curves {
        let (t_min, t_max) = ic.curve.domain();
        for i in 0..5 {
            let t = t_min + (t_max - t_min) * i as f64 / 4.0;
            let pt = ic.curve.evaluate(t);

            // Point must be close to surface 1.
            let proj1 = project_point_to_surface(&s1, pt, tol).unwrap();
            assert!(
                proj1.distance < tol,
                "curve point at t={t:.3} deviates {:.2e} from surface 1",
                proj1.distance
            );

            // Point must be close to surface 2.
            let proj2 = project_point_to_surface(&s2, pt, tol).unwrap();
            assert!(
                proj2.distance < tol,
                "curve point at t={t:.3} deviates {:.2e} from surface 2",
                proj2.distance
            );
        }
    }
}

fn flat_at(z: f64) -> NurbsSurface {
    NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![Point3::new(0.0, 0.0, z), Point3::new(0.0, 1.0, z)],
            vec![Point3::new(1.0, 0.0, z), Point3::new(1.0, 1.0, z)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap()
}

#[test]
fn grid_seeder_declares_a_grazing_disjoint_pair_empty() {
    // 0.05 apart: every sample pair sits inside the grid's closeness
    // threshold, so before the failure budget this refined all of them.
    let s1 = flat_at(0.0);
    let s2 = flat_at(0.05);
    let before = REFINE_CALLS.with(std::cell::Cell::get);
    assert!(find_ssi_seeds_grid(&s1, &s2, 32, 1e-6).is_empty());
    let refinements = REFINE_CALLS.with(std::cell::Cell::get) - before;
    // At most one refinement per mutual nearest pair (n*n) plus the bounded
    // closest set; the exhaustive pass refined every one of the ~n^4 pairs.
    assert!(
        refinements <= 32 * 32 + 256,
        "grid seeder refined {refinements} pairs on a disjoint pair"
    );
    assert!(
        intersect_nurbs_nurbs(&s1, &s2, 32, 0.01)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn grid_seeder_keeps_searching_after_its_first_seed() {
    // Two separate crossings, one per opposite corner, with the surfaces
    // grazing above z=0 everywhere else: both must be seeded.
    let s1 = flat_at(0.0);
    let s2 = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![Point3::new(0.0, 0.0, -0.02), Point3::new(0.0, 1.0, 0.08)],
            vec![Point3::new(1.0, 0.0, 0.08), Point3::new(1.0, 1.0, -0.02)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap();
    let seeds = find_ssi_seeds_grid(&s1, &s2, 32, 1e-6);
    let near = |x: f64, y: f64| {
        seeds
            .iter()
            .any(|s| (s.point.x() - x).abs() < 0.3 && (s.point.y() - y).abs() < 0.3)
    };
    assert!(
        near(0.0, 0.0),
        "the (0, 0) crossing was not seeded: {seeds:?}"
    );
    assert!(
        near(1.0, 1.0),
        "the (1, 1) crossing was not seeded: {seeds:?}"
    );
}

#[test]
fn grid_seeder_budget_keeps_a_shallow_crossing() {
    // A 2.3 degree tilt crossing z=0 along x=0.5: the closest sample pairs
    // are on the crossing and must seed it before any budget applies.
    let s1 = flat_at(0.0);
    let s2 = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![Point3::new(0.0, 0.0, -0.02), Point3::new(0.0, 1.0, -0.02)],
            vec![Point3::new(1.0, 0.0, 0.02), Point3::new(1.0, 1.0, 0.02)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap();
    let seeds = find_ssi_seeds_grid(&s1, &s2, 32, 1e-6);
    assert!(!seeds.is_empty(), "the crossing must still be seeded");
    for seed in &seeds {
        assert!(
            seed.point.z().abs() < 1e-5,
            "seed off the plane: {:?}",
            seed.point
        );
        assert!(
            (seed.point.x() - 0.5).abs() < 1e-4,
            "seed off the crossing: {:?}",
            seed.point
        );
    }
    let curves = intersect_nurbs_nurbs(&s1, &s2, 32, 0.01).unwrap();
    assert!(!curves.is_empty(), "the crossing must still be traced");
}

#[test]
fn grid_seeder_budget_keeps_a_crossing_confined_to_one_corner() {
    // s2 dips below z=0 only near the (1, 1) corner: almost every sample pair
    // is close but far from the crossing, so the closest-first order and
    // the failure budget must not give up before reaching it.
    let s1 = flat_at(0.0);
    let s2 = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![Point3::new(0.0, 0.0, 0.08), Point3::new(0.0, 1.0, 0.08)],
            vec![Point3::new(1.0, 0.0, 0.08), Point3::new(1.0, 1.0, -0.02)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap();
    let seeds = find_ssi_seeds_grid(&s1, &s2, 32, 1e-6);
    assert!(!seeds.is_empty(), "the corner crossing must be seeded");
    for seed in &seeds {
        assert!(
            seed.point.z().abs() < 1e-5,
            "seed off the plane: {:?}",
            seed.point
        );
        assert!(
            seed.point.x() > 0.7 && seed.point.y() > 0.7,
            "seed away from the corner: {:?}",
            seed.point
        );
    }
}

/// How many times a section's points turn about their centroid in `xy`.
fn xy_winding(points: &[IntersectionPoint]) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let n = points.len() as f64;
    let (cx, cy) = points.iter().fold((0.0, 0.0), |(x, y), p| {
        (x + p.point.x() / n, y + p.point.y() / n)
    });
    let angle = |p: &IntersectionPoint| (p.point.y() - cy).atan2(p.point.x() - cx);
    let turned: f64 = points
        .windows(2)
        .map(|w| {
            let d = angle(&w[1]) - angle(&w[0]);
            d - (d / std::f64::consts::TAU).round() * std::f64::consts::TAU
        })
        .sum();
    turned.abs() / std::f64::consts::TAU
}

/// A closed section is traced once: a plane through a drilled cylinder cuts
/// one circle, and the forward march closing it onto its seed must not be
/// followed by a backward march tracing it again, nor may a step striding
/// past the seed keep winding it.
#[test]
fn closed_sections_are_traced_once() {
    let hole = intersect_nurbs_nurbs(
        &flat_plane_at_z(0.0),
        &cylinder_at(0.5, 0.5, 0.2, -1.0, 1.0),
        32,
        0.01,
    )
    .unwrap();
    assert_eq!(hole.len(), 1, "one circle");
    let pts = &hole[0].points;
    let length: f64 = pts
        .windows(2)
        .map(|w| (w[1].point - w[0].point).length())
        .sum();
    let circumference = std::f64::consts::TAU * 0.2;
    assert!(
        (length - circumference).abs() < 0.02 * circumference,
        "traced length {length}, circumference {circumference}"
    );
    assert!(
        (xy_winding(pts) - 1.0).abs() < 0.05,
        "winding {}",
        xy_winding(pts)
    );

    let peak = dome_surface().evaluate(0.5, 0.5).z();
    let dome =
        intersect_nurbs_nurbs(&dome_surface(), &flat_plane_at_z(peak - 0.3), 32, 0.01).unwrap();
    assert_eq!(dome.len(), 1, "one loop round the dome");
    let winding = xy_winding(&dome[0].points);
    assert!(
        (winding - 1.0).abs() < 0.05,
        "dome section winds {winding} times"
    );
}

/// An open section whose end lies within the join distance of a closed
/// loop's start stays apart from the loop, whichever of the two was traced
/// first.
#[test]
fn an_open_section_never_absorbs_a_closed_loop() {
    let at = |x: f64, y: f64| IntersectionPoint {
        point: Point3::new(x, y, 0.0),
        param1: (0.0, 0.0),
        param2: (0.0, 0.0),
    };
    let open = vec![at(-1.0, 0.0), at(-0.5, 0.0), at(0.99, 0.0)];
    let loop_: Vec<IntersectionPoint> = (0..=8)
        .map(|k| {
            let a = std::f64::consts::TAU * f64::from(k % 8) / 8.0;
            at(2.0 - a.cos(), a.sin())
        })
        .collect();
    for segments in [vec![open.clone(), loop_.clone()], vec![loop_, open]] {
        let chains = super::chaining::chain_traced_segments(
            segments,
            1e-3,
            Some(0.05),
            &|_, _, _| None,
            &INSIDE,
        );
        assert_eq!(chains.len(), 2, "the loop and the open section stay apart");
    }
}

/// A second trace of an arc lies off the first trace's chords by their sag.
/// A chord twice as long as its neighbours spans twice their arc, but turns
/// against each by only the mean of the two arcs; read as its own arc, its
/// sag came out three quarters of the true one, two points of the re-trace
/// beside it were kept as a run of their own, and that run, within a step of
/// the chain's end, was joined on there running back along the arc.
#[test]
fn a_retrace_beside_a_long_chord_is_dropped() {
    let at = |deg: f64| {
        let a = deg.to_radians();
        IntersectionPoint {
            point: Point3::new(12.0 * a.cos(), 12.0 * a.sin(), 0.0),
            param1: (0.0, 0.0),
            param2: (0.0, 0.0),
        }
    };
    let first: Vec<IntersectionPoint> = [0.0, 6.0, 12.0, 24.0, 30.0].map(at).to_vec();
    let again: Vec<IntersectionPoint> = [0.0, 3.0, 9.0, 17.0, 19.0, 27.0, 30.0].map(at).to_vec();
    let chains = super::chaining::chain_traced_segments(
        vec![first, again],
        5e-3,
        Some(3.0),
        &|_, _, _| None,
        &INSIDE,
    );
    assert_eq!(chains.len(), 1, "one chain");
    assert_eq!(chains[0].len(), 5, "the re-trace is dropped whole");
}

/// The tool's scoop: a cubic profile from the floor lip (y -5.117, z 2.25)
/// up to the back wall (y -18.15, z 15.283), extruded along x over
/// [-44.03, 44.03] (u is x, v runs the profile from the wall down).
fn scoop_surface() -> NurbsSurface {
    let profile = [
        (-18.15, 15.283_333_333_333_331),
        (-21.630_890_664_590_066, 7.697_528_956_612_448),
        (-12.702_471_043_387_55, -1.230_890_664_590_062),
        (-5.116_666_666_666_667, 2.25),
    ];
    let row =
        |x: f64| -> Vec<Point3> { profile.iter().map(|&(y, z)| Point3::new(x, y, z)).collect() };
    NurbsSurface::new(
        1,
        3,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        vec![row(-44.03), row(44.03)],
        vec![vec![1.0; 4]; 2],
    )
    .unwrap()
}

/// A tapered wall leaning out from x 41.03 at z 0 to 44.03 at z 6 cuts the
/// scoop and leaves it through the patch's x = 44.03 edge, where the wall's
/// top edge meets the scoop's end profile. A crossing found on that edge
/// line must stay on it: refined in both parameters it drifted 1e-3 inside,
/// and the section's end missed the corner vertex the edges share.
#[test]
fn plane_section_ends_on_the_patch_edge_it_leaves_through() {
    let surface = scoop_surface();
    let normal = Vec3::new(0.894_427_191, 0.0, -0.447_213_595_5);
    let d = normal.dot(Vec3::new(41.03, 0.0, 0.0));
    let curves = intersect_plane_nurbs(&surface, normal, d, 32).unwrap();
    let ends: Vec<Point3> = curves
        .iter()
        .flat_map(|c| [c.points[0].point, c.points[c.points.len() - 1].point])
        .collect();
    assert!(
        ends.iter().any(|p| (p.x() - 44.03).abs() < 1e-9),
        "no section end on the x = 44.03 edge: {ends:?}"
    );
}

/// The scoop against the corner cylinder at (-41, -17): the section climbs
/// to the scoop's top edge at z 15.283. Steps past that edge were clamped
/// back into the patch, and Newton from the clamped state slid down the
/// curve to points already traced, which the march kept: the chain ran up
/// and down its top half three times and its fitted curve strayed 0.3 off
/// both surfaces.
#[test]
fn a_march_reaching_a_patch_edge_does_not_double_back() {
    let scoop = scoop_surface();
    let cylinder = crate::surfaces::CylindricalSurface::with_ref_dir(
        Point3::new(-41.0, -17.0, 6.0),
        Vec3::new(0.0, 0.0, 1.0),
        3.03,
        Vec3::new(0.0, 1.0, 0.0),
    )
    .unwrap()
    .to_nurbs(0.0, 19.25)
    .unwrap();
    let seed =
        refine_ssi_point(&cylinder, &scoop, 0.3575, 0.3439, 0.007_43, 0.115_58, 1e-6).unwrap();
    let chain = march_intersection(&cylinder, &scoop, &seed, 0.01, 1e-6);
    let z: Vec<f64> = chain.iter().map(|p| p.point.z()).collect();
    assert!(
        z.iter().any(|&z| z > 15.2),
        "the march never reached the top edge: {z:?}"
    );
    let rising = z.windows(2).all(|w| w[1] >= w[0] - 1e-9);
    let falling = z.windows(2).all(|w| w[1] <= w[0] + 1e-9);
    assert!(rising || falling, "the section doubles back: z = {z:?}");
}

/// The scoop against the bin pocket's corner cylinder at (41, -17): the
/// scoop's profile bulges past its top edge's line, so the section swings
/// out round the corner and back. The march steps up to 0.87 along it, and
/// later seeds re-trace it with points up to 0.014 off those chords, which
/// the overlap trim read as a second curve over the bulge.
#[test]
fn a_re_traced_section_comes_back_once() {
    use crate::nurbs::projection::project_point_to_curve;
    let scoop = scoop_surface();
    let cylinder = crate::surfaces::CylindricalSurface::with_ref_dir(
        Point3::new(41.0, -17.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        2.55,
        Vec3::new(1.0, 0.0, 0.0),
    )
    .unwrap()
    .to_nurbs(4.7, 22.55)
    .unwrap();
    let curves = intersect_nurbs_nurbs(&cylinder, &scoop, 32, 0.01).unwrap();
    // The scoop crosses the cylinder once on either side of its axis.
    assert_eq!(curves.len(), 2, "{} sections", curves.len());
    for (i, a) in curves.iter().enumerate() {
        for (j, b) in curves.iter().enumerate() {
            if i == j {
                continue;
            }
            let inner = &b.points[1..b.points.len() - 1];
            let shared = inner
                .iter()
                .filter(|p| {
                    project_point_to_curve(&a.curve, p.point, 1e-9)
                        .is_ok_and(|proj| proj.distance < 1e-4)
                })
                .count();
            assert_eq!(
                shared, 0,
                "curve {j} re-traces curve {i} at {shared} points"
            );
        }
    }
}

/// A trace through three points of a unit circle 60 degrees apart: a point
/// on the arc between two of them, off their chord by its sag, lies on the
/// trace; one as far off on the chord's inner side does not.
#[test]
fn a_chord_takes_its_sag_on_the_side_its_arc_bulges() {
    let on = |deg: f64| {
        let a = deg.to_radians();
        IntersectionPoint {
            point: Point3::new(a.cos(), a.sin(), 0.0),
            param1: (0.0, 0.0),
            param2: (0.0, 0.0),
        }
    };
    let trace = vec![vec![on(-60.0), on(0.0), on(60.0)]];
    assert!(near_existing_segment(&trace, &on(30.0), 0.005));
    let mid = Point3::new(0.75, 0.433_012_701_892_219_3, 0.0);
    let inner = IntersectionPoint {
        point: mid + Vec3::new(-0.866_025_403_784_438_6, -0.5, 0.0) * 0.05,
        param1: (0.0, 0.0),
        param2: (0.0, 0.0),
    };
    assert!(!near_existing_segment(&trace, &inner, 0.005));
}

/// A corner cylinder of radius 2.55 and the two strut facets of a lattice
/// piece that meet at a corner poking 0.001 past it (piece 260 of the
/// mitsukude lattice on dividers).
fn corner_poke() -> (NurbsSurface, NurbsSurface, NurbsSurface) {
    let cylinder = crate::surfaces::CylindricalSurface::with_ref_dir(
        Point3::new(-38.0, 38.0, 1.2),
        Vec3::new(0.0, 0.0, 1.0),
        2.55,
        Vec3::new(0.0, 1.0, 0.0),
    )
    .unwrap()
    .to_nurbs(2.25, 34.65)
    .unwrap();
    let corner = Point3::new(
        -40.550_932_465_140_48,
        38.033_270_787_110_52,
        6.774_488_848_638_517,
    );
    let facet = |cps: [[Point3; 2]; 2]| {
        NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            cps.iter().map(|row| row.to_vec()).collect(),
            vec![vec![1.0, 1.0], vec![1.0, 1.0]],
        )
        .unwrap()
    };
    let near = Point3::new(
        -39.528_148_878_129_32,
        37.991_952_164_664_326,
        7.400_752_775_094_245_5,
    );
    let corner_facet = facet([
        [
            Point3::new(
                -40.347_425_683_831_744,
                38.364_140_220_280_99,
                6.507_244_192_471_161,
            ),
            corner,
        ],
        [
            Point3::new(
                -39.374_137_980_938_84,
                38.242_315_874_207_48,
                7.198_525_521_671_666,
            ),
            near,
        ],
    ]);
    let side_facet = facet([
        [
            corner,
            Point3::new(
                -40.708_292_298_294_65,
                37.657_112_719_831_07,
                7.055_014_719_355_846,
            ),
        ],
        [
            near,
            Point3::new(
                -39.646_445_904_048_82,
                37.709_272_227_529_18,
                7.611_577_043_614_155,
            ),
        ],
    ]);
    (cylinder, corner_facet, side_facet)
}

/// Whether `p` lies on the radius-2.55 cylinder of [`corner_poke`].
fn on_corner_cylinder(p: Point3) -> bool {
    ((p.x() + 38.0).hypot(p.y() - 38.0) - 2.55).abs() < 1e-6
}

/// Distance from `p` to the segment `a b`.
fn off_segment(p: Point3, a: Point3, b: Point3) -> f64 {
    let ab = b - a;
    let f = ((p - a).dot(ab) / ab.dot(ab)).clamp(0.0, 1.0);
    (p - (a + ab * f)).length()
}

/// The corner facet meets the cylinder in a section 0.003 long between its
/// two edges at the corner, closer to it than the march keeps from a patch's
/// edges: neither crossing takes a step, and the curve comes back joining
/// them.
#[test]
fn a_section_within_a_patch_corner_comes_back() {
    let (cylinder, facet, _) = corner_poke();
    let curves = intersect_nurbs_nurbs(&cylinder, &facet, 20, 0.01).unwrap();
    assert_eq!(curves.len(), 1, "{} sections", curves.len());
    let curve = &curves[0].curve;
    let (t0, t1) = curve.domain();
    let cps = facet.control_points();
    let ends = [curve.evaluate(t0), curve.evaluate(t1)];
    for (edge, (a, b)) in [(cps[0][0], cps[0][1]), (cps[0][1], cps[1][1])]
        .into_iter()
        .enumerate()
    {
        assert!(
            ends.iter().any(|&e| off_segment(e, a, b) < 1e-6),
            "no end on edge {edge}: {ends:?}"
        );
    }
    for k in 0..=8 {
        let p = curve.evaluate((t1 - t0).mul_add(f64::from(k) / 8.0, t0));
        assert!(on_corner_cylinder(p), "{p:?} off the cylinder");
        let foot = crate::nurbs::projection::project_point_to_surface(&facet, p, 1e-12).unwrap();
        assert!(
            foot.distance < 1e-6,
            "{p:?} {} off the facet",
            foot.distance
        );
    }
}

/// The side facet's section leaves it 0.0011 from the corner, through its
/// edge along the corner facet: the march stalls a margin inside the patch
/// with both of its parameters near their edges, and the end lies on that
/// one edge rather than 0.0004 inside it.
#[test]
fn a_section_leaving_beside_a_patch_corner_ends_on_its_edge() {
    let (cylinder, _, facet) = corner_poke();
    let curves = intersect_nurbs_nurbs(&cylinder, &facet, 20, 0.01).unwrap();
    assert_eq!(curves.len(), 1, "{} sections", curves.len());
    let curve = &curves[0].curve;
    let (t0, t1) = curve.domain();
    let cps = facet.control_points();
    let (a, b) = (cps[0][0], cps[1][0]);
    let end = [curve.evaluate(t0), curve.evaluate(t1)]
        .into_iter()
        .min_by(|p, q| off_segment(*p, a, b).total_cmp(&off_segment(*q, a, b)))
        .unwrap();
    assert!(
        off_segment(end, a, b) < 1e-7,
        "{end:?} stands {} off the edge",
        off_segment(end, a, b)
    );
    assert!(on_corner_cylinder(end), "{end:?} off the cylinder");
}

/// The farthest a section's curve strays from `off`, sampled densely.
fn farthest(curves: &[IntersectionCurve], off: impl Fn(Point3) -> f64) -> f64 {
    let mut far = 0.0_f64;
    for ic in curves {
        let (t0, t1) = ic.curve.domain();
        for i in 0..=2000 {
            let t = t0 + (t1 - t0) * f64::from(i) / 2000.0;
            far = far.max(off(ic.curve.evaluate(t)));
        }
    }
    far
}

/// A tilted plane cuts the rational cylinder in an ellipse; between its
/// marched points the fitted curve stays on the plane and the cylinder.
#[test]
fn a_plane_section_holds_its_tolerance_between_points() {
    let cylinder = cylinder_nurbs_surface();
    let n = Vec3::new(0.3, 0.1, 1.0);
    let d = n.z();
    let curves = intersect_plane_nurbs(&cylinder, n, d, 64).unwrap();
    assert_eq!(curves.len(), 1);
    let far = farthest(&curves, |p| {
        let plane = (n.dot(Vec3::new(p.x(), p.y(), p.z())) - d).abs() / n.length();
        plane.max((p.x().hypot(p.y()) - 1.0).abs())
    });
    assert!(far < 1e-6, "section strays {far:.2e}");
}

/// Crossing cylinders of radii 1 and 0.6 meet in two loops; between their
/// marched points the fitted curves stay on both cylinders.
#[test]
fn a_marched_section_holds_its_tolerance_between_points() {
    let cyl_z = cylinder_at(0.0, 0.0, 1.0, -2.0, 2.0);
    let cyl_x = cylinder_along_x(0.0, 0.0, 0.6, -2.0, 2.0);
    let curves = intersect_nurbs_nurbs(&cyl_z, &cyl_x, 20, 0.0).unwrap();
    assert_eq!(curves.len(), 2);
    let far = farthest(&curves, |p| {
        (p.x().hypot(p.y()) - 1.0)
            .abs()
            .max((p.y().hypot(p.z()) - 0.6).abs())
    });
    assert!(far < 5e-6, "section strays {far:.2e}");
}

/// The plane `v − u = 0.9` crosses the cubic sheet `z = (x − 0.05)³` from
/// one corner edge to the other, through the sheet's inflection: the line
/// between the two grid crossings meets the section at its middle and
/// strays 4.7e-5 at its quarter marks, which the fit must catch.
#[test]
fn a_plane_section_through_an_inflection_holds_its_tolerance() {
    let a = 0.05_f64;
    let z = [
        -a.powi(3),
        a * a - a.powi(3),
        2.0 * a * a - a.powi(3) - a,
        (1.0 - a).powi(3),
    ];
    let cps = (0..4)
        .map(|i| {
            let x = f64::from(i) / 3.0;
            vec![
                Point3::new(x, 0.0, z[i as usize]),
                Point3::new(x, 1.0, z[i as usize]),
            ]
        })
        .collect();
    let sheet = NurbsSurface::new(
        3,
        1,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        cps,
        vec![vec![1.0; 2]; 4],
    )
    .unwrap();
    let n = Vec3::new(-1.0, 1.0, 0.0);
    let curves = intersect_plane_nurbs(&sheet, n, 0.9, 10).unwrap();
    assert_eq!(curves.len(), 1);
    let far = farthest(&curves, |p| {
        let plane = (n.dot(Vec3::new(p.x(), p.y(), p.z())) - 0.9).abs() / n.length();
        plane.max((p.z() - (p.x() - a).powi(3)).abs())
    });
    assert!(far < 1e-6, "section strays {far:.2e}");
}

/// A level plane cuts the dome in a loop inside its patch, which comes back
/// closed: its curve ends where it starts.
#[test]
fn a_plane_section_loop_comes_back_closed() {
    let dome = dome_surface();
    let curves = intersect_plane_nurbs(&dome, Vec3::new(0.0, 0.0, 1.0), 0.0, 32).unwrap();
    assert_eq!(curves.len(), 1);
    let curve = &curves[0].curve;
    let (t0, t1) = curve.domain();
    let gap = (curve.evaluate(t1) - curve.evaluate(t0)).length();
    assert!(gap < 1e-9, "loop left open by {gap:.2e}");
}

/// Planes at heights 1e-8 and 1e-14 cut the paraboloid `z = x² + y²` in
/// loops of radius 1e-4 and 1e-7 round its vertex, far inside one cell of
/// the sampling grid, which no grid edge crosses. Each comes back closed,
/// on the plane and the paraboloid.
#[test]
fn a_plane_section_loop_inside_one_grid_cell_is_found() {
    let row = |x: f64, z: [f64; 3]| {
        vec![
            Point3::new(x, -1.0, z[0]),
            Point3::new(x, 0.0, z[1]),
            Point3::new(x, 1.0, z[2]),
        ]
    };
    let bowl = NurbsSurface::new(
        2,
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            row(-1.0, [2.0, 0.0, 2.0]),
            row(0.0, [0.0, -2.0, 0.0]),
            row(1.0, [2.0, 0.0, 2.0]),
        ],
        vec![vec![1.0; 3]; 3],
    )
    .unwrap();
    for radius in [1e-4, 1e-7] {
        let height = radius * radius;
        let curves = intersect_plane_nurbs(&bowl, Vec3::new(0.0, 0.0, 1.0), height, 64).unwrap();
        assert_eq!(curves.len(), 1, "radius {radius}");
        let curve = &curves[0].curve;
        let (t0, t1) = curve.domain();
        assert!((curve.evaluate(t1) - curve.evaluate(t0)).length() < 1e-3 * radius);
        let far = farthest(&curves, |p| {
            let rim = (p.x().hypot(p.y()) - radius).abs();
            rim.max((p.z() - height).abs())
        });
        // Evaluating the bowl rounds its height by about 2e-16, which
        // moves where a loop of radius r crosses the plane by 1e-16 / r.
        assert!(
            far < 1e-3 * radius + 1e-16 / radius,
            "radius {radius}: loop strays {far:.2e}"
        );
    }
}

/// The Bézier patch of degree `p` on the unit square whose coordinates are
/// the polynomials with terms `(a, b, c)`, each `c·uᵃvᵇ`.
fn polynomial_patch(p: u32, coords: [&[(u32, u32, f64)]; 3]) -> NurbsSurface {
    let choose = |n: u32, k: u32| {
        if k > n {
            return 0.0;
        }
        (0..k).fold(1.0, |acc, m| acc * f64::from(n - m) / f64::from(m + 1))
    };
    let coefficient = |terms: &[(u32, u32, f64)], i: u32, j: u32| {
        terms
            .iter()
            .map(|&(a, b, c)| c * choose(i, a) / choose(p, a) * choose(j, b) / choose(p, b))
            .sum::<f64>()
    };
    let order = usize::try_from(p).unwrap() + 1;
    let knots = [vec![0.0; order], vec![1.0; order]].concat();
    let control = (0..=p)
        .map(|i| {
            (0..=p)
                .map(|j| {
                    let [x, y, z] = coords.map(|terms| coefficient(terms, i, j));
                    Point3::new(x, y, z)
                })
                .collect()
        })
        .collect();
    NurbsSurface::new(
        order - 1,
        order - 1,
        knots.clone(),
        knots,
        control,
        vec![vec![1.0; order]; order],
    )
    .unwrap()
}

/// A loop inside a cell along the patch's edge, whose least grid distance
/// lies on that edge, is found.
#[test]
fn a_tiny_loop_beside_the_patch_edge_is_found() {
    let a = 0.25_f64 / 63.0;
    let bowl = polynomial_patch(
        2,
        [
            &[(1, 0, 1.0)],
            &[(0, 1, 1.0)],
            &[
                (0, 0, a.mul_add(a, 0.25)),
                (1, 0, -2.0 * a),
                (2, 0, 1.0),
                (0, 1, -1.0),
                (0, 2, 1.0),
            ],
        ],
    );
    let curves = intersect_plane_nurbs(&bowl, Vec3::new(0.0, 0.0, 1.0), 1e-8, 64).unwrap();
    assert_eq!(curves.len(), 1);
    let far = farthest(&curves, |p| {
        let rim = ((p.x() - a).hypot(p.y() - 0.5) - 1e-4).abs();
        rim.max((p.z() - 1e-8).abs())
    });
    assert!(far < 1e-7, "loop strays {far:.2e}");
}

/// A long loop along a valley running across the grid's lines is found
/// from a node far along the valley from its lowest point.
#[test]
fn a_long_tiny_loop_across_the_grid_is_found() {
    // (v − 0.5 − 0.4(u − 0.5))² + 1e-4·(u − 0.5)²
    let valley = polynomial_patch(
        2,
        [
            &[(1, 0, 1.0)],
            &[(0, 1, 1.0)],
            &[
                (0, 0, 0.09 + 0.25e-4),
                (1, 0, 0.24 - 1e-4),
                (2, 0, 0.16 + 1e-4),
                (0, 1, -0.6),
                (0, 2, 1.0),
                (1, 1, -0.8),
            ],
        ],
    );
    let height = (1e-3_f64 / 63.0).powi(2);
    let curves = intersect_plane_nurbs(&valley, Vec3::new(0.0, 0.0, 1.0), height, 64).unwrap();
    assert_eq!(curves.len(), 1);
    // The loop is `q = 1` for `q = (w² + 1e-4·s²) / height`; a point's
    // distance from it is about `|q − 1| / |∇q|`.
    let far = farthest(&curves, |p| {
        let (s, w) = (p.x() - 0.5, p.y() - 0.5 - 0.4 * (p.x() - 0.5));
        let q = (w * w + 1e-4 * s * s) / height;
        let grad = Vec3::new(2e-4 * s - 0.8 * w, 2.0 * w, 0.0) * (1.0 / height);
        ((q - 1.0).abs() / grad.length()).max((p.z() - height).abs())
    });
    assert!(far < 1e-7, "loop strays {far:.2e}");
    for point in &curves[0].points {
        let p = point.point;
        let (s, w) = (p.x() - 0.5, p.y() - 0.5 - 0.4 * (p.x() - 0.5));
        let rim = ((w * w + 1e-4 * s * s) / height).sqrt() - 1.0;
        assert!(
            rim.abs() < 1e-6,
            "a point strays {rim:.2e} of the loop's size"
        );
    }
}

/// A plane just above the flat bottom of `z = x⁴ + y⁴` cuts a loop where
/// the surface runs so nearly along the plane that points twice the loop's
/// size lie within 1e-12 of it; the loop found is the true one.
#[test]
fn a_tiny_loop_on_a_flat_bottom_is_its_true_size() {
    let quartic = polynomial_patch(
        4,
        [
            &[(0, 0, -1.0), (1, 0, 2.0)],
            &[(0, 0, -1.0), (0, 1, 2.0)],
            &[
                (0, 0, 2.0),
                (1, 0, -8.0),
                (2, 0, 24.0),
                (3, 0, -32.0),
                (4, 0, 16.0),
                (0, 1, -8.0),
                (0, 2, 24.0),
                (0, 3, -32.0),
                (0, 4, 16.0),
            ],
        ],
    );
    let curves = intersect_plane_nurbs(&quartic, Vec3::new(0.0, 0.0, 1.0), 1e-14, 10).unwrap();
    assert_eq!(curves.len(), 1);
    // Evaluating the patch rounds its height by about 1e-16, a hundredth
    // of the plane's, which leaves the loop's size good to about 0.25%.
    let far = farthest(&curves, |p| {
        (((p.x().powi(4) + p.y().powi(4)) / 1e-14).powf(0.25) - 1.0).abs()
    });
    assert!(far < 1e-2, "loop strays {far:.2e} of its size");
}

/// Within 1e-12 of a plane just above the flat bottom of `z = x⁴ + y⁴`
/// lie points over twice as far out as the section; refining one of them
/// still finds the section.
#[test]
fn refining_onto_a_nearly_tangent_plane_reaches_the_section() {
    let quartic = polynomial_patch(
        4,
        [
            &[(0, 0, -1.0), (1, 0, 2.0)],
            &[(0, 0, -1.0), (0, 1, 2.0)],
            &[
                (0, 0, 2.0),
                (1, 0, -8.0),
                (2, 0, 24.0),
                (3, 0, -32.0),
                (4, 0, 16.0),
                (0, 1, -8.0),
                (0, 2, 24.0),
                (0, 3, -32.0),
                (0, 4, 16.0),
            ],
        ],
    );
    let guess = 0.5 * (1.0 + 5.6e-4);
    let up = Vec3::new(0.0, 0.0, 1.0);
    let wide = quartic.evaluate(guess, guess);
    assert!((wide.z() - 1e-14).abs() < 1e-12);
    let point =
        plane::refine_plane_surface_point(&quartic, up, 1e-14, (guess, guess), None).unwrap();
    let (x, y) = (point.point.x(), point.point.y());
    let size = ((x.powi(4) + y.powi(4)) / 1e-14).powf(0.25);
    assert!(
        (size - 1.0).abs() < 1e-2,
        "refined to {size:.3} of the section's size"
    );
}

/// The plane `y = 0` cuts the rational cylinder in two lines: `x = 1` on its
/// seam, where both edge columns of the grid lie on the plane, and `x = −1`,
/// along a column of nodes when the grid has one at a half turn. Both come
/// back whole, on the plane and the cylinder.
#[test]
fn a_plane_section_along_the_seam_and_a_column_of_nodes_is_found() {
    let cylinder = cylinder_nurbs_surface();
    for samples in [64, 33] {
        let curves =
            intersect_plane_nurbs(&cylinder, Vec3::new(0.0, 1.0, 0.0), 0.0, samples).unwrap();
        assert_eq!(curves.len(), 2, "{samples} samples");
        let mut sides: Vec<f64> = Vec::new();
        for ic in &curves {
            let (t0, t1) = ic.curve.domain();
            let (a, b) = (ic.curve.evaluate(t0), ic.curve.evaluate(t1));
            assert!(
                (a.z() - b.z()).abs() > 2.0 - 1e-9,
                "{samples} samples: a line cut short"
            );
            let x = a.x();
            let far = farthest(std::slice::from_ref(ic), |p| {
                p.y().abs().max((p.x() - x).abs())
            });
            assert!(far < 1e-9, "{samples} samples: line strays {far:.2e}");
            sides.push(x);
        }
        sides.sort_by(f64::total_cmp);
        assert!((sides[0] + 1.0).abs() < 1e-9 && (sides[1] - 1.0).abs() < 1e-9);
    }
}

/// The plane `z = 0` cuts a rational torus with radii 3 and 1 in its inner
/// and outer equators. The outer lies on the tube's seam, whose last row of
/// control points sits at `sin 2π`, 2.4e-16 below the plane, so that the
/// grid's two edge rows read 0 and −2.4e-16; both circles come back whole.
#[test]
fn a_plane_section_along_a_seam_within_rounding_of_it_is_found() {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let ring = [
        (1.0, 0.0, 1.0),
        (1.0, 1.0, w),
        (0.0, 1.0, 1.0),
        (-1.0, 1.0, w),
        (-1.0, std::f64::consts::PI.sin(), 1.0),
        (-1.0, -1.0, w),
        (0.0, -1.0, 1.0),
        (1.0, -1.0, w),
        (1.0, std::f64::consts::TAU.sin(), 1.0),
    ];
    let cps = ring
        .iter()
        .map(|&(sx, sy, _)| {
            ring.iter()
                .map(|&(a, b, _)| Point3::new((3.0 + a) * sx, (3.0 + a) * sy, b))
                .collect()
        })
        .collect();
    let weights = ring
        .iter()
        .map(|&(_, _, wu)| ring.iter().map(|&(_, _, wv)| wu * wv).collect())
        .collect();
    let knots = vec![
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ];
    let torus = NurbsSurface::new(2, 2, knots.clone(), knots, cps, weights).unwrap();
    let curves = intersect_plane_nurbs(&torus, Vec3::new(0.0, 0.0, 1.0), 0.0, 64).unwrap();
    assert_eq!(curves.len(), 2);
    let mut radii: Vec<f64> = Vec::new();
    for ic in &curves {
        let (t0, t1) = ic.curve.domain();
        let start = ic.curve.evaluate(t0);
        assert!((ic.curve.evaluate(t1) - start).length() < 1e-9);
        let radius = start.x().hypot(start.y()).round();
        let far = farthest(std::slice::from_ref(ic), |p| {
            p.z().abs().max((p.x().hypot(p.y()) - radius).abs())
        });
        assert!(far < 1e-7, "circle of radius {radius} strays {far:.2e}");
        radii.push(radius);
    }
    radii.sort_by(f64::total_cmp);
    assert_eq!(radii, [2.0, 4.0]);
}

/// The plane `z = 0` touches `z = (x² + y² − 1)²` along the unit circle and
/// the trough `z = x²` along the line `x = 0`, where neither surface's
/// height crosses the plane but rounds a few 1e-16 either side of it. Each
/// contact comes back whole: the circle closed, the line from edge to edge.
#[test]
fn a_plane_touching_a_surface_along_a_curve_traces_it() {
    let x = [(0, 0, -2.0), (1, 0, 4.0)];
    let y = [(0, 0, -2.0), (0, 1, 4.0)];
    let quartic = polynomial_patch(
        4,
        [
            &x,
            &y,
            &[
                (0, 0, 49.0),
                (0, 1, -224.0),
                (0, 2, 480.0),
                (0, 3, -512.0),
                (0, 4, 256.0),
                (1, 0, -224.0),
                (1, 1, 512.0),
                (1, 2, -512.0),
                (2, 0, 480.0),
                (2, 1, -512.0),
                (2, 2, 512.0),
                (3, 0, -512.0),
                (4, 0, 256.0),
            ],
        ],
    );
    let trough = polynomial_patch(2, [&x, &y, &[(0, 0, 4.0), (1, 0, -16.0), (2, 0, 16.0)]]);
    let up = Vec3::new(0.0, 0.0, 1.0);
    for samples in [64, 63] {
        let circle = intersect_plane_nurbs(&quartic, up, 0.0, samples).unwrap();
        assert_eq!(circle.len(), 1, "{samples} samples");
        let (t0, t1) = circle[0].curve.domain();
        assert!((circle[0].curve.evaluate(t0) - circle[0].curve.evaluate(t1)).length() < 1e-9);
        let far = farthest(&circle, |p| {
            (p.x().hypot(p.y()) - 1.0).abs().max(p.z().abs())
        });
        assert!(far < 1e-6, "{samples} samples: the circle strays {far:.2e}");
        // From below, the nodes along the floor cross the plane to their
        // neighbours at themselves; their chains are the traced line.
        for normal in [up, -up] {
            let line = intersect_plane_nurbs(&trough, normal, 0.0, samples).unwrap();
            assert_eq!(line.len(), 1, "{samples} samples, normal {normal:?}");
            let (t0, t1) = line[0].curve.domain();
            let (a, b) = (line[0].curve.evaluate(t0), line[0].curve.evaluate(t1));
            assert!((a.y().abs() - 2.0).abs() < 1e-12 && (b.y().abs() - 2.0).abs() < 1e-12);
            let far = farthest(&line, |p| p.x().abs().max(p.z().abs()));
            assert!(far < 1e-9, "{samples} samples: the line strays {far:.2e}");
        }
    }
}

/// The plane `z = 0` touches the paraboloid `z = x² + y²` at its vertex and
/// `z = (x² − 1)² + (y² − 1)²` at `(±1, ±1)`, curving away both ways at
/// each: every touch comes back as a curve that stays on its point, with 64
/// samples and with 33, which puts the touches on grid nodes, and whichever
/// way the plane faces.
#[test]
fn a_plane_touching_a_surface_at_points_returns_them() {
    let x = [(0, 0, -2.0), (1, 0, 4.0)];
    let y = [(0, 0, -2.0), (0, 1, 4.0)];
    let bowl = polynomial_patch(
        2,
        [
            &x,
            &y,
            &[
                (0, 0, 8.0),
                (0, 1, -16.0),
                (0, 2, 16.0),
                (1, 0, -16.0),
                (2, 0, 16.0),
            ],
        ],
    );
    let dimples = polynomial_patch(
        4,
        [
            &x,
            &y,
            &[
                (0, 0, 18.0),
                (0, 1, -96.0),
                (0, 2, 352.0),
                (0, 3, -512.0),
                (0, 4, 256.0),
                (1, 0, -96.0),
                (2, 0, 352.0),
                (3, 0, -512.0),
                (4, 0, 256.0),
            ],
        ],
    );
    let touches = [
        (bowl, vec![(0.0, 0.0)]),
        (
            dimples,
            vec![(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)],
        ),
    ];
    let (up, down) = (Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, -1.0));
    for ((surface, expected), normal, samples) in touches
        .iter()
        .flat_map(|t| [(t, up, 64), (t, up, 33), (t, down, 64), (t, down, 33)])
    {
        let curves = intersect_plane_nurbs(surface, normal, 0.0, samples).unwrap();
        let mut found: Vec<(f64, f64)> = curves
            .iter()
            .map(|ic| {
                assert_eq!(ic.points.len(), 1);
                let (t0, t1) = ic.curve.domain();
                let p = ic.points[0].point;
                assert!((ic.curve.evaluate(t0) - p).length() < 1e-15);
                assert!((ic.curve.evaluate(t1) - p).length() < 1e-15);
                assert!(p.z().abs() < 1e-14);
                (p.x(), p.y())
            })
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        assert_eq!(
            found.len(),
            expected.len(),
            "{samples} samples, normal {normal:?}"
        );
        for (f, e) in found.iter().zip(expected) {
            assert!((f.0 - e.0).hypot(f.1 - e.1) < 1e-9, "{f:?} for {e:?}");
        }
    }
}

/// The plane `z = 0` meets a saddle in two lines that cross, wherever the
/// crossing falls on the grid: inside a cell, on a node, on an edge, off
/// centre, and with the lines along the grid, across it or close together.
/// The section comes back as four curves, each from the crossing out to
/// the patch's edge along a line.
#[test]
fn a_plane_section_crossing_itself_ends_its_curves_at_the_crossing() {
    // A cell's centre with 64 samples, a node and an edge's middle with 33,
    // and nowhere in particular.
    let places = [
        (31.5 / 63.0, 31.5 / 63.0),
        (0.5, 0.5),
        (0.5, 0.537),
        (0.413, 0.587),
    ];
    let slopes = [(0.0, 90.0), (45.0, 135.0), (20.0, 75.0), (10.0, 40.0)];
    for (a, b) in places {
        for (first, second) in slopes {
            // The lines' unit normals, so that each line's value at a point
            // is the point's distance from it.
            let [(s1, c1), (s2, c2)] = [first, second].map(|t: f64| t.to_radians().sin_cos());
            let (puu, puv, pvv) = (s1 * s2, -s1.mul_add(c2, s2 * c1), c1 * c2);
            let z = [
                (2, 0, puu),
                (1, 0, puv.mul_add(-b, -2.0 * a * puu)),
                (1, 1, puv),
                (0, 1, puv.mul_add(-a, -2.0 * b * pvv)),
                (0, 2, pvv),
                (
                    0,
                    0,
                    (puu * a).mul_add(a, (puv * a).mul_add(b, pvv * b * b)),
                ),
            ];
            let saddle = polynomial_patch(2, [&[(1, 0, 1.0)], &[(0, 1, 1.0)], &z]);
            for samples in [33, 64] {
                let curves =
                    intersect_plane_nurbs(&saddle, Vec3::new(0.0, 0.0, 1.0), 0.0, samples).unwrap();
                let case = format!("({a}, {b}) at {first} and {second}, {samples} samples");
                assert_eq!(curves.len(), 4, "{case}");
                for ic in &curves {
                    let (t0, t1) = ic.curve.domain();
                    let ends = [t0, t1].map(|t| {
                        let p = ic.curve.evaluate(t);
                        (p.x() - a).hypot(p.y() - b)
                    });
                    assert_eq!(
                        ends.iter().filter(|&&e| e < 1e-9).count(),
                        1,
                        "{case}: a curve ends {ends:?} from the crossing"
                    );
                    let far = farthest(std::slice::from_ref(ic), |p| {
                        let (x, y) = (p.x() - a, p.y() - b);
                        let off = [(s1, c1), (s2, c2)].map(|(s, c)| c.mul_add(y, -s * x).abs());
                        off[0].min(off[1]).max(p.z().abs())
                    });
                    assert!(far < 1e-7, "{case}: a curve strays {far:.2e} off the lines");
                }
            }
        }
    }
}

/// The trough `z = x²` of the test above, with its parameter across the
/// floor running over a millionth where the one along it runs over one,
/// still touches `z = 0` along the whole line: steps along the floor are
/// measured against the domain, not in its parameters.
#[test]
fn a_plane_touching_a_squeezed_surface_along_a_line_traces_it_whole() {
    let trough = polynomial_patch(
        2,
        [
            &[(0, 0, -2.0), (1, 0, 4.0)],
            &[(0, 0, -2.0), (0, 1, 4.0)],
            &[(0, 0, 4.0), (1, 0, -16.0), (2, 0, 16.0)],
        ],
    );
    let squeezed = NurbsSurface::new(
        2,
        2,
        trough.knots_u().iter().map(|k| k * 1e-6).collect(),
        trough.knots_v().to_vec(),
        trough.control_points().to_vec(),
        trough.weights().to_vec(),
    )
    .unwrap();
    let line = intersect_plane_nurbs(&squeezed, Vec3::new(0.0, 0.0, 1.0), 0.0, 64).unwrap();
    assert_eq!(line.len(), 1);
    let (t0, t1) = line[0].curve.domain();
    let (a, b) = (line[0].curve.evaluate(t0), line[0].curve.evaluate(t1));
    assert!(
        (a.y().abs() - 2.0).abs() < 1e-12 && (b.y().abs() - 2.0).abs() < 1e-12,
        "the line runs from {a:?} to {b:?}"
    );
    let far = farthest(&line, |p| p.x().abs().max(p.z().abs()));
    assert!(far < 1e-9, "the line strays {far:.2e}");
}

/// The plane `z = 0` touches `z = ((x − a)(x − b))²` along two lines a grid
/// step apart at 33 samples, each traced on its own from edge to edge.
#[test]
fn a_plane_touching_a_surface_along_two_close_lines_traces_both() {
    let (a, b) = (0.5, 0.531_249_99);
    let pair = product(&[(1, 0, 1.0), (0, 0, -a)], &[(1, 0, 1.0), (0, 0, -b)]);
    let height = product(&pair, &pair);
    let surface = polynomial_patch(4, [&[(1, 0, 1.0)], &[(0, 1, 1.0)], &height]);
    let curves = intersect_plane_nurbs(&surface, Vec3::new(0.0, 0.0, 1.0), 0.0, 33).unwrap();
    assert_eq!(curves.len(), 2);
    let mut at: Vec<f64> = curves
        .iter()
        .map(|ic| {
            let (t0, t1) = ic.curve.domain();
            let (p, q) = (ic.curve.evaluate(t0), ic.curve.evaluate(t1));
            assert!(p.y().min(q.y()).abs() < 1e-9 && (p.y().max(q.y()) - 1.0).abs() < 1e-9);
            p.x()
        })
        .collect();
    at.sort_by(f64::total_cmp);
    assert!(
        (at[0] - a).abs() < 1e-6 && (at[1] - b).abs() < 1e-6,
        "lines at {at:?}"
    );
}

/// The plane `z = 0` touches `z = (y − x²)²` along the parabola `y = x²`,
/// which leaves the patch at its corners `(0, 0)` and `(1, 1)`, where the
/// traced curve ends: its last step settles along the patch's edge. With
/// `x` running backwards in `u`, the step reaching `(0, 0)` meets the edge
/// `v = 0`, along which the height rises as `x⁴`, and settles all the same.
#[test]
fn a_plane_touching_a_surface_along_a_curve_traces_it_to_the_patch_edge() {
    let forward = polynomial_patch(
        4,
        [
            &[(1, 0, 1.0)],
            &[(0, 1, 1.0)],
            &[(0, 2, 1.0), (2, 1, -2.0), (4, 0, 1.0)],
        ],
    );
    let floor = [(0, 1, 1.0), (0, 0, -1.0), (1, 0, 2.0), (2, 0, -1.0)];
    let backward = polynomial_patch(
        4,
        [
            &[(0, 0, 1.0), (1, 0, -1.0)],
            &[(0, 1, 1.0)],
            &product(&floor, &floor),
        ],
    );
    for gutter in [forward, backward] {
        let curves = intersect_plane_nurbs(&gutter, Vec3::new(0.0, 0.0, 1.0), 0.0, 64).unwrap();
        assert_eq!(curves.len(), 1);
        let (t0, t1) = curves[0].curve.domain();
        let mut ends = [t0, t1].map(|t| curves[0].curve.evaluate(t));
        ends.sort_by(|p, q| p.x().total_cmp(&q.x()));
        assert!(
            (ends[0] - Point3::new(0.0, 0.0, 0.0)).length() < 1e-9
                && (ends[1] - Point3::new(1.0, 1.0, 0.0)).length() < 1e-9,
            "the curve runs from {:?} to {:?}",
            ends[0],
            ends[1]
        );
        let far = farthest(&curves, |p| (p.y() - p.x() * p.x()).abs().max(p.z().abs()));
        assert!(far < 1e-7, "the curve strays {far:.2e}");
    }
}

/// The plane `z = 0` touches `z = ((x − ½)² + (y − ½)² − r²)²` along a circle
/// passing a millionth inside the patch's edges: a step heading off the
/// patch near where it passes them settles back on the circle, which comes
/// back whole and closed.
#[test]
fn a_plane_touching_a_surface_along_a_circle_beside_the_edge_traces_it_whole() {
    let r: f64 = 0.499_999;
    let ring = [
        (2, 0, 1.0),
        (1, 0, -1.0),
        (0, 2, 1.0),
        (0, 1, -1.0),
        (0, 0, r.mul_add(-r, 0.5)),
    ];
    let surface = polynomial_patch(4, [&[(1, 0, 1.0)], &[(0, 1, 1.0)], &product(&ring, &ring)]);
    let curves = intersect_plane_nurbs(&surface, Vec3::new(0.0, 0.0, 1.0), 0.0, 64).unwrap();
    assert_eq!(curves.len(), 1);
    let (t0, t1) = curves[0].curve.domain();
    assert!((curves[0].curve.evaluate(t0) - curves[0].curve.evaluate(t1)).length() < 1e-9);
    let far = farthest(&curves, |p| {
        ((p.x() - 0.5).hypot(p.y() - 0.5) - r)
            .abs()
            .max(p.z().abs())
    });
    assert!(far < 1e-6, "the circle strays {far:.2e}");
}

/// The plane `z = 0` touches `z = ((x − ½)² + (y − ½)² − r²)²` along a
/// The plane `z = 0` touches `z = ((x − ½)² + (y − ½)² − r²)²` along a
/// circle of radius 0.003, smaller across than two of the trace's steps at
/// 64 samples: the steps shorten round it, and the circle comes back once,
/// closed. Off the circle the height rises as the fourth power, so the
/// traced points lie on it and the curve between them within the fit's
/// tolerance of both surfaces.
#[test]
fn a_plane_touching_a_surface_along_a_small_circle_traces_it_once() {
    let r: f64 = 0.003;
    let ring = [
        (2, 0, 1.0),
        (1, 0, -1.0),
        (0, 2, 1.0),
        (0, 1, -1.0),
        (0, 0, r.mul_add(-r, 0.5)),
    ];
    let surface = polynomial_patch(4, [&[(1, 0, 1.0)], &[(0, 1, 1.0)], &product(&ring, &ring)]);
    let curves = intersect_plane_nurbs(&surface, Vec3::new(0.0, 0.0, 1.0), 0.0, 64).unwrap();
    assert_eq!(curves.len(), 1);
    let (t0, t1) = curves[0].curve.domain();
    assert!((curves[0].curve.evaluate(t0) - curves[0].curve.evaluate(t1)).length() < 1e-9);
    assert!(
        curves[0].points.len() < 200,
        "{} points",
        curves[0].points.len()
    );
    for p in &curves[0].points {
        let off = ((p.point.x() - 0.5).hypot(p.point.y() - 0.5) - r).abs();
        assert!(off < 1e-9, "a point lies {off:.2e} off the circle");
    }
    let far = farthest(&curves, |p| {
        let rim = (p.x() - 0.5).mul_add(p.x() - 0.5, (p.y() - 0.5).mul_add(p.y() - 0.5, -r * r));
        (rim * rim).max(p.z().abs())
    });
    assert!(far < 1e-7, "the circle strays {far:.2e}");
}

/// Dips curving far more one way than the other reach just below a plane,
/// in loops a millionth or less as wide as they are long, each found:
/// `z = (x − ½)² + 1e-10·(y − ½)²` under `z = 1e-15` at 64 samples, the
/// fainter `z = (x − ½)² + 5e-13·(y − ½)²` under `z = 3e-16` at 10, and
/// `z = (x − y²)² + 1e-5·(y − ½)²`, whose floor curves along `x = y²`,
/// under `z = 1e-12` at 64.
#[test]
fn a_plane_cutting_a_faintly_curved_dip_finds_its_loop() {
    let flat = |k: f64| {
        polynomial_patch(
            2,
            [
                &[(1, 0, 1.0)],
                &[(0, 1, 1.0)],
                &[
                    (2, 0, 1.0),
                    (1, 0, -1.0),
                    (0, 2, k),
                    (0, 1, -k),
                    (0, 0, 0.25f64.mul_add(k, 0.25)),
                ],
            ],
        )
    };
    let bent = polynomial_patch(
        4,
        [
            &[(1, 0, 1.0)],
            &[(0, 1, 1.0)],
            &[
                (2, 0, 1.0),
                (1, 2, -2.0),
                (0, 4, 1.0),
                (0, 2, 1e-5),
                (0, 1, -1e-5),
                (0, 0, 0.25e-5),
            ],
        ],
    );
    for (dip, level, samples) in [
        (flat(1e-10), 1e-15, 64),
        (flat(5e-13), 3e-16, 10),
        (bent, 1e-12, 64),
    ] {
        let curves = intersect_plane_nurbs(&dip, Vec3::new(0.0, 0.0, 1.0), level, samples).unwrap();
        assert_eq!(curves.len(), 1, "under {level:e} at {samples} samples");
    }
}

/// The product of two polynomials in `u` and `v`, as `(i, j, c)` terms
/// `c·uⁱvʲ`.
fn product(a: &[(u32, u32, f64)], b: &[(u32, u32, f64)]) -> Vec<(u32, u32, f64)> {
    let mut terms: Vec<(u32, u32, f64)> = Vec::new();
    for &(i, j, c) in a {
        for &(k, l, d) in b {
            match terms.iter_mut().find(|t| t.0 == i + k && t.1 == j + l) {
                Some(t) => t.2 = c.mul_add(d, t.2),
                None => terms.push((i + k, j + l, c * d)),
            }
        }
    }
    terms
}

/// The ends of `curves` within 1e-9 of `(x, y)` on `z = 0`.
fn ends_at(curves: &[IntersectionCurve], (x, y): (f64, f64)) -> usize {
    curves
        .iter()
        .flat_map(|ic| {
            let (t0, t1) = ic.curve.domain();
            [t0, t1].map(|t| ic.curve.evaluate(t))
        })
        .filter(|p| (p.x() - x).hypot(p.y() - y) < 1e-9)
        .count()
}

/// Two crossings of `z = 0` with the section of
/// `z = (x − a)(x − b)(y − c)`, three grid steps apart at 33 samples, are
/// each where four curves end, though the larger blocks of cells round
/// them would overlap.
#[test]
fn a_plane_section_crossing_itself_twice_close_by_ends_its_curves_at_both() {
    let (a, b, c) = (0.414_062_5, 0.507_812_5, 0.507_812_5);
    let height = product(
        &product(&[(1, 0, 1.0), (0, 0, -a)], &[(1, 0, 1.0), (0, 0, -b)]),
        &[(0, 1, 1.0), (0, 0, -c)],
    );
    let surface = polynomial_patch(2, [&[(1, 0, 1.0)], &[(0, 1, 1.0)], &height]);
    let curves = intersect_plane_nurbs(&surface, Vec3::new(0.0, 0.0, 1.0), 0.0, 33).unwrap();
    assert_eq!(curves.len(), 7);
    assert_eq!(ends_at(&curves, (a, c)), 4);
    assert_eq!(ends_at(&curves, (b, c)), 4);
    let far = farthest(&curves, |p| {
        (p.x() - a)
            .abs()
            .min((p.x() - b).abs())
            .min((p.y() - c).abs())
            .max(p.z().abs())
    });
    assert!(far < 1e-7, "a curve strays {far:.2e} off the lines");
}

/// `z = (x − a)(y − a)((x − c)² + (y − c)² − r²)` meets `z = 0` in two lines
/// crossing at `(a, a)` and a small circle round `(c, c)`, inside the block
/// of cells round the crossing but apart from its lines: at 33 samples the
/// circle comes back closed with the crossing's four curves, all on both
/// surfaces. Round the circle the surface lies within 3e-8 of the plane,
/// so its curve need only keep to that.
#[test]
fn a_plane_section_keeps_a_loop_beside_where_it_crosses_itself() {
    let (a, c, r) = (125.0 / 256.0, 17.0 / 32.0, 1.0 / 128.0);
    let lines = product(&[(1, 0, 1.0), (0, 0, -a)], &[(0, 1, 1.0), (0, 0, -a)]);
    let circle = [
        (2, 0, 1.0),
        (1, 0, -2.0 * c),
        (0, 2, 1.0),
        (0, 1, -2.0 * c),
        (0, 0, 2.0f64.mul_add(c * c, -r * r)),
    ];
    let height = product(&lines, &circle);
    let surface = polynomial_patch(3, [&[(1, 0, 1.0)], &[(0, 1, 1.0)], &height]);
    let curves = intersect_plane_nurbs(&surface, Vec3::new(0.0, 0.0, 1.0), 0.0, 33).unwrap();
    assert_eq!(curves.len(), 5);
    assert_eq!(ends_at(&curves, (a, a)), 4);
    let ring: Vec<&IntersectionCurve> = curves
        .iter()
        .filter(|ic| {
            ic.points
                .iter()
                .all(|p| (p.point.x() - c).hypot(p.point.y() - c) < 2.0 * r)
        })
        .collect();
    assert_eq!(ring.len(), 1);
    let (t0, t1) = ring[0].curve.domain();
    assert!((ring[0].curve.evaluate(t0) - ring[0].curve.evaluate(t1)).length() < 1e-9);
    for p in &ring[0].points {
        let off = ((p.point.x() - c).hypot(p.point.y() - c) - r).abs();
        assert!(off < 1e-9, "a point of the circle lies {off:.2e} off it");
    }
    let far = farthest(&curves, |p| {
        let (x, y) = (p.x(), p.y());
        let rim = (x - c).mul_add(x - c, (y - c).mul_add(y - c, -r * r));
        ((x - a) * (y - a) * rim).abs().max(p.z().abs())
    });
    assert!(far < 1e-7, "a curve strays {far:.2e}");
}

/// A sheet 1e12 along `x` from the origin, rising from −0.001 to 0.001
/// across it, crosses `z = 0` along its middle, where the section's points
/// lie: coordinates the plane's normal does not weigh leave the plane's
/// distance unrounded.
#[test]
fn a_plane_section_far_from_the_origin_along_the_plane_is_found() {
    let at = |x: f64, y: f64, z: f64| Point3::new(x, y, z);
    let sheet = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![at(1e12, 0.0, -0.001), at(1e12, 1.0, -0.001)],
            vec![at(1e12 + 1.0, 0.0, 0.001), at(1e12 + 1.0, 1.0, 0.001)],
        ],
        vec![vec![1.0; 2]; 2],
    )
    .unwrap();
    let curves = intersect_plane_nurbs(&sheet, Vec3::new(0.0, 0.0, 1.0), 0.0, 32).unwrap();
    assert_eq!(curves.len(), 1);
    for point in &curves[0].points {
        let p = point.point;
        assert!(
            p.z().abs() < 1e-12 && (p.x() - (1e12 + 0.5)).abs() < 1e-3,
            "{p:?}"
        );
    }
}

/// A flat NURBS sheet at `z = 0` reaching from −3 to 3 each way.
fn wide_sheet(z: f64) -> NurbsSurface {
    let at = |x: f64, y: f64| Point3::new(x, y, z);
    NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![at(-3.0, -3.0), at(-3.0, 3.0)],
            vec![at(3.0, -3.0), at(3.0, 3.0)],
        ],
        vec![vec![1.0; 2]; 2],
    )
    .unwrap()
}

/// A rational cylinder of radius 1 along `x`, resting on a flat NURBS sheet,
/// touches it along a line; the sheet lies in a plane, so its section is
/// the plane's, and comes back whole either way round, each point carrying
/// its parameters on both patches.
#[test]
fn a_flat_patch_meets_a_cylinder_resting_on_it_along_the_line() {
    let rod = cylinder_along_x(0.0, 1.0, 1.0, -2.0, 2.0);
    let sheet = wide_sheet(0.0);
    for (first, second, sheet_first) in [(&sheet, &rod, true), (&rod, &sheet, false)] {
        let curves = intersect_nurbs_nurbs(first, second, 32, 0.0).unwrap();
        assert_eq!(curves.len(), 1);
        let (t0, t1) = curves[0].curve.domain();
        let (a, b) = (curves[0].curve.evaluate(t0), curves[0].curve.evaluate(t1));
        assert!((a.x().abs() - 2.0).abs() < 1e-9 && (b.x().abs() - 2.0).abs() < 1e-9);
        let far = farthest(&curves, |p| p.y().abs().max(p.z().abs()));
        assert!(far < 1e-9, "the line strays {far:.2e}");
        for point in &curves[0].points {
            let (on_sheet, on_rod) = if sheet_first {
                (point.param1, point.param2)
            } else {
                (point.param2, point.param1)
            };
            assert!((sheet.evaluate(on_sheet.0, on_sheet.1) - point.point).length() < 1e-9);
            assert!((rod.evaluate(on_rod.0, on_rod.1) - point.point).length() < 1e-9);
        }
    }
}

/// The plane of a small flat patch cuts a cylinder in lines that run past
/// the patch, which is left to the marcher: the section stays on the patch.
#[test]
fn a_flat_patch_whose_plane_cuts_past_it_keeps_its_section_on_it() {
    let rod = cylinder_along_x(0.0, 0.5, 1.0, -2.0, 2.0);
    let patch = flat_surface();
    let curves = intersect_nurbs_nurbs(&patch, &rod, 32, 0.0).unwrap();
    assert!(!curves.is_empty());
    for ic in &curves {
        for point in &ic.points {
            let p = point.point;
            assert!((-1e-6..=1.0 + 1e-6).contains(&p.x()) && (-1e-6..=1.0 + 1e-6).contains(&p.y()));
        }
    }
}

/// A patch arching 0.004 above `z = 0` a million million along `x` from the
/// origin is not flat, though its height is a few ulps of its distance from
/// the origin: a sheet at `z = 0.002` covering it meets it in two lines,
/// which the marcher finds as near as `x`, rounded to 1.2e-4 out there,
/// allows.
#[test]
fn a_curved_patch_far_along_its_plane_is_not_taken_for_flat() {
    let x0 = 1e12;
    let row = |x: f64, z: f64| vec![Point3::new(x, 0.0, z), Point3::new(x, 1.0, z)];
    let arch = NurbsSurface::new(
        2,
        1,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![row(x0, 0.0), row(x0 + 0.5, 0.008), row(x0 + 1.0, 0.0)],
        vec![vec![1.0; 2]; 3],
    )
    .unwrap();
    let at = |x: f64, y: f64| Point3::new(x, y, 0.002);
    let cover = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![at(x0 - 1.0, -1.0), at(x0 - 1.0, 2.0)],
            vec![at(x0 + 2.0, -1.0), at(x0 + 2.0, 2.0)],
        ],
        vec![vec![1.0; 2]; 2],
    )
    .unwrap();
    assert!(plane_of(&arch).is_none());
    assert!(plane_of(&cover).is_some());
    // The arch's height is 0.016·u·(1 − u), at 0.002 where u is ½ ∓ √⅛.
    let across = [0.5 - 0.125_f64.sqrt(), 0.5 + 0.125_f64.sqrt()];
    for (first, second) in [(&arch, &cover), (&cover, &arch)] {
        let curves = intersect_nurbs_nurbs(first, second, 32, 0.0).unwrap();
        assert_eq!(curves.len(), 2);
        for ic in &curves {
            for p in &ic.points {
                assert!((p.point.z() - 0.002).abs() < 1e-5, "a point at {p:?}");
                let x = p.point.x() - x0;
                assert!(
                    across.iter().any(|a| (x - a).abs() < 1e-3),
                    "a point at {p:?}"
                );
            }
        }
    }
}

/// A sheet dipping through `z = 0` in a notch narrower than the grid's
/// step, whose plane section the grid misses, is still searched: the flat
/// sheet's section is not taken as the answer when it comes back empty,
/// and the marcher finds the notch to its own tolerance.
#[test]
fn a_flat_patch_whose_section_the_grid_misses_is_still_searched() {
    let row = |x: f64, z: f64| vec![Point3::new(x, 0.0, z), Point3::new(x, 1.0, z)];
    let notch = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 0.49, 0.5, 0.51, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            row(0.0, 1.0),
            row(0.49, 1.0),
            row(0.5, -1.0),
            row(0.51, 1.0),
            row(1.0, 1.0),
        ],
        vec![vec![1.0; 2]; 5],
    )
    .unwrap();
    let sheet = wide_sheet(0.0);
    for (first, second) in [(&notch, &sheet), (&sheet, &notch)] {
        let curves = intersect_nurbs_nurbs(first, second, 32, 0.0).unwrap();
        assert!(!curves.is_empty());
        let far = farthest(&curves, |p| {
            (p.x() - 0.495)
                .abs()
                .min((p.x() - 0.505).abs())
                .max(p.z().abs())
        });
        assert!(far < 1e-6, "a curve strays {far:.2e}");
    }
}

/// The notched sheet beside a broad crossing, its notch now only reaching
/// down to `z = 0`, touches a flat sheet along `x = ½`, which the plane's
/// 32-sample grid misses: the notch's spans reach the plane, hold none of
/// the section, and the path declines the section of the broad line alone.
#[test]
fn a_flat_patch_whose_section_misses_a_touching_notch_is_declined() {
    let row = |x: f64, z: f64| vec![Point3::new(x, 0.0, z), Point3::new(x, 1.0, z)];
    let notch = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 0.2, 0.49, 0.5, 0.51, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            row(0.0, -1.0),
            row(0.2, 1.0),
            row(0.49, 1.0),
            row(0.5, 0.0),
            row(0.51, 1.0),
            row(1.0, 1.0),
        ],
        vec![vec![1.0; 2]; 6],
    )
    .unwrap();
    assert!(
        planar_patch_sections(&wide_sheet(0.0), &notch, 32, true)
            .unwrap()
            .is_none()
    );
}

/// The flat rectangle `0 ≤ x ≤ 1, −1 ≤ y ≤ 0` at `z = 0` meets the wall
/// `y = 1e-5 − 0.01·(x − ½)²` in two pieces, the wall's section bowing past
/// the rectangle's edge `y = 0` where `x` is within 0.032 of ½. At 10
/// samples every point of the plane's section, and every chord between
/// them, lies on the rectangle, but the fitted curve does not, so the path
/// declines it.
#[test]
fn a_flat_patch_whose_fitted_section_bows_off_it_is_declined() {
    let at = |x: f64, y: f64| Point3::new(x, y, 0.0);
    let rectangle = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![at(0.0, -1.0), at(0.0, 0.0)],
            vec![at(1.0, -1.0), at(1.0, 0.0)],
        ],
        vec![vec![1.0; 2]; 2],
    )
    .unwrap();
    let wall = polynomial_patch(
        2,
        [
            &[(1, 0, 1.0)],
            &[(0, 0, 1e-5 - 0.0025), (1, 0, 0.01), (2, 0, -0.01)],
            &[(0, 0, -1.0), (0, 1, 2.0)],
        ],
    );
    assert!(
        planar_patch_sections(&rectangle, &wall, 10, true)
            .unwrap()
            .is_none()
    );
}

/// The notched sheet of the test above, crossing `z = 0` broadly at
/// `x = 0.1` as well: the plane's grid finds that line, and the notch's
/// span, whose control points lie on both sides of the plane, holds none of
/// the section, so the search looks there too.
#[test]
fn a_flat_patch_whose_section_misses_a_notch_beside_a_found_line_is_still_searched() {
    let row = |x: f64, z: f64| vec![Point3::new(x, 0.0, z), Point3::new(x, 1.0, z)];
    let notch = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 0.2, 0.49, 0.5, 0.51, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            row(0.0, -1.0),
            row(0.2, 1.0),
            row(0.49, 1.0),
            row(0.5, -1.0),
            row(0.51, 1.0),
            row(1.0, 1.0),
        ],
        vec![vec![1.0; 2]; 6],
    )
    .unwrap();
    let sheet = wide_sheet(0.0);
    for (first, second) in [(&notch, &sheet), (&sheet, &notch)] {
        let curves = intersect_nurbs_nurbs(first, second, 32, 0.0).unwrap();
        let near = |x: f64| {
            curves
                .iter()
                .any(|ic| ic.points.iter().all(|p| (p.point.x() - x).abs() < 1e-6))
        };
        assert!(near(0.1), "the broad crossing is missing");
        assert!(near(0.495) || near(0.505), "the notch is missing");
        let far = farthest(&curves, |p| {
            [0.1, 0.495, 0.505]
                .iter()
                .map(|x| (p.x() - x).abs())
                .fold(f64::INFINITY, f64::min)
                .max(p.z().abs())
        });
        assert!(far < 1e-6, "a curve strays {far:.2e}");
    }
}

/// The plane `z = 0` of a flat patch whose lower edge bows up 0.001 into it
/// at `x = ½` cuts the sheet `y = 0` in a line the patch holds at every
/// tenth along it but not across its middle: the line between the points
/// leaves the patch, so the plane's section is not the patches' meeting.
#[test]
fn a_flat_patch_whose_section_leaves_it_between_points_is_declined() {
    let bowed = polynomial_patch(
        2,
        [
            &[(1, 0, 1.0)],
            &[(0, 1, 1.0), (0, 0, -0.249), (1, 0, 1.0), (2, 0, -1.0)],
            &[],
        ],
    );
    let wall = polynomial_patch(1, [&[(1, 0, 1.0)], &[], &[(0, 0, -1.0), (0, 1, 2.0)]]);
    assert!(
        planar_patch_sections(&bowed, &wall, 10, true)
            .unwrap()
            .is_none()
    );
}

// -- Surfaces proved apart --

/// A quarter of a cylinder about the z axis through `(cx, 0)`, of `radius`
/// and height 5: `u` an exact rational arc, `v` running to 100 over that
/// height, so the patch is nine times longer round than up while its `v`
/// range is sixty times its `u` range.
fn quarter_wall(cx: f64, radius: f64) -> NurbsSurface {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let column = |x: f64, y: f64| vec![Point3::new(cx + x, y, 0.0), Point3::new(cx + x, y, 5.0)];
    NurbsSurface::new(
        2,
        1,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 100.0, 100.0],
        vec![
            column(radius, 0.0),
            column(radius, radius),
            column(0.0, radius),
        ],
        vec![vec![1.0, 1.0], vec![w, w], vec![1.0, 1.0]],
    )
    .unwrap()
}

#[test]
fn coaxial_walls_a_unit_apart_are_proved_apart() {
    // Their boxes overlap whole, and halving by parameter range would cut
    // only the short way up: the proof needs the long way round halved.
    let (outer, inner) = (quarter_wall(0.0, 28.0), quarter_wall(0.0, 27.0));
    assert!(surfaces_apart(&outer, &inner, 1e-5));
    assert!(surfaces_apart(&inner, &outer, 1e-5));
    assert!(
        intersect_nurbs_nurbs(&outer, &inner, 20, 0.0)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn walls_that_cross_or_touch_are_not_proved_apart() {
    // A wall of radius 27 about (2, 0) crosses the wall of radius 28 about
    // the origin; one of radius 26 about it touches that wall at (28, 0).
    let outer = quarter_wall(0.0, 28.0);
    assert!(!surfaces_apart(&outer, &quarter_wall(2.0, 27.0), 1e-5));
    assert!(!surfaces_apart(&outer, &quarter_wall(2.0, 26.0), 1e-5));
    assert!(!surfaces_apart(&outer, &outer, 1e-5));
    assert!(
        !intersect_nurbs_nurbs(&outer, &quarter_wall(2.0, 27.0), 20, 0.0)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn walls_nearer_than_the_margin_are_not_proved_apart() {
    let outer = quarter_wall(0.0, 28.0);
    let near = quarter_wall(0.0, 28.0 - 5e-6);
    assert!(!surfaces_apart(&outer, &near, 1e-5));
}

#[test]
fn a_surface_that_can_leave_its_control_points_is_not_proved_apart() {
    // With the middle weight negative the wall bulges the other way, out of
    // its control points' box and through the wall inside it.
    let inner = quarter_wall(0.0, 27.0);
    let mut weights = inner.weights().to_vec();
    weights[1] = vec![-0.5, -0.5];
    let bulging = NurbsSurface::new(
        inner.degree_u(),
        inner.degree_v(),
        inner.knots_u().to_vec(),
        inner.knots_v().to_vec(),
        inner.control_points().to_vec(),
        weights,
    )
    .unwrap();
    assert!(!surfaces_apart(&quarter_wall(0.0, 28.0), &bulging, 1e-5));
    assert!(!surfaces_apart(&bulging, &quarter_wall(0.0, 28.0), 1e-5));
}

#[test]
fn a_surface_with_unclamped_knots_is_not_proved_apart() {
    let outer = quarter_wall(0.0, 28.0);
    let inner = quarter_wall(0.0, 27.0);
    let unclamped = NurbsSurface::new(
        inner.degree_u(),
        inner.degree_v(),
        inner.knots_u().to_vec(),
        vec![-100.0, 0.0, 100.0, 200.0],
        inner.control_points().to_vec(),
        inner.weights().to_vec(),
    )
    .unwrap();
    assert!(!surfaces_apart(&outer, &unclamped, 1e-5));
}

/// `near_existing_segment` as it read before chords far from the point were
/// passed over: every chord's sag test is worked out.
fn near_existing_segment_every_chord(
    segments: &[Vec<IntersectionPoint>],
    point: &IntersectionPoint,
    dist: f64,
) -> bool {
    segments.iter().any(|seg| {
        if seg.len() < 2 {
            return seg
                .first()
                .is_some_and(|p| (p.point - point.point).length() < dist);
        }
        seg.windows(2).enumerate().any(|(i, w)| {
            if point_to_segment_dist(point.point, w[0].point, w[1].point) < dist {
                return true;
            }
            chord_bulge(seg, i).is_some_and(|(outward, sag)| {
                let (a, b) = (w[0].point, w[1].point);
                let ab = b - a;
                let f = ((point.point - a).dot(ab) / ab.dot(ab)).clamp(0.0, 1.0);
                let off = point.point - (a + ab * f);
                let out = off.dot(outward);
                let lateral = (off - outward * out).length();
                out > -dist && out < dist + sag && lateral < dist
            })
        })
    })
}

/// Passing over the chords that stand too far from a point to take it by
/// their sag changes no answer: traces bending gently and sharply, with
/// short and long steps and a repeated point, against points scattered
/// round them at several reaches.
#[test]
fn far_chords_passed_over_change_no_answer() {
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let pt = |x: f64, y: f64, z: f64| IntersectionPoint {
        point: Point3::new(x, y, z),
        param1: (0.0, 0.0),
        param2: (0.0, 0.0),
    };
    let arc = |r: f64, step_deg: f64, n: usize| -> Vec<IntersectionPoint> {
        (0..n)
            .map(|k| {
                let a = (step_deg * k as f64).to_radians();
                pt(r * a.cos(), r * a.sin(), 0.1 * k as f64)
            })
            .collect()
    };
    let mut zigzag = arc(3.0, 70.0, 6);
    zigzag.insert(2, zigzag[2]);
    let traces = vec![
        arc(5.0, 2.0, 60),
        arc(1.0, 25.0, 14),
        zigzag,
        vec![pt(-2.0, -2.0, 0.0)],
        vec![pt(0.0, 0.0, 0.0), pt(10.0, 0.0, 0.0)],
    ];
    let mut checked = 0;
    let mut near = 0;
    for &dist in &[1e-4_f64, 5e-3, 0.05, 0.5] {
        for _ in 0..4000 {
            let p = pt(
                12.0f64.mul_add(rand(), -6.0),
                12.0f64.mul_add(rand(), -6.0),
                3.0f64.mul_add(rand(), -0.5),
            );
            // also points close to a trace, where the answer turns
            let trace = &traces[(rand() * 3.0) as usize];
            let on = &trace[(rand() * (trace.len() - 1) as f64) as usize].point;
            let close = pt(
                (4.0 * dist).mul_add(rand() - 0.5, on.x()),
                (4.0 * dist).mul_add(rand() - 0.5, on.y()),
                (4.0 * dist).mul_add(rand() - 0.5, on.z()),
            );
            for q in [p, close] {
                let want = near_existing_segment_every_chord(&traces, &q, dist);
                assert_eq!(
                    near_existing_segment(&traces, &q, dist),
                    want,
                    "{q:?} at {dist}"
                );
                checked += 1;
                near += usize::from(want);
            }
        }
    }
    assert!(
        near > checked / 20,
        "too few points near a trace ({near} of {checked})"
    );
}

// -- Sections along a parameter curve --

/// A quarter turn about the z axis of a cubic profile that bows out from
/// the axis: `u` runs along the profile and `v` round the turn.
fn quarter_turn_of_a_bowed_profile() -> NurbsSurface {
    let profile = [(2.0, 0.0), (3.5, 1.0), (3.0, 2.5), (2.2, 3.0)];
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let rows = profile
        .iter()
        .map(|&(r, z)| {
            vec![
                Point3::new(r, 0.0, z),
                Point3::new(r, r, z),
                Point3::new(0.0, r, z),
            ]
        })
        .collect();
    NurbsSurface::new(
        3,
        2,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        rows,
        vec![vec![1.0, w, 1.0]; 4],
    )
    .unwrap()
}

#[test]
fn a_plane_through_the_axis_of_a_turned_surface_cuts_its_own_meridian() {
    let surface = quarter_turn_of_a_bowed_profile();
    let angle = 0.4_f64;
    let normal = Vec3::new(-angle.sin(), angle.cos(), 0.0);

    let curves = intersect_plane_nurbs(&surface, normal, 0.0, 32).unwrap();
    assert_eq!(curves.len(), 1);
    let curve = &curves[0].curve;

    // The meridian is the profile turned to the plane: the profile's own
    // degree, knots and count of control points, where a fit through the
    // chain's points has one for each.
    assert_eq!(curve.degree(), 3);
    assert_eq!(curve.control_points().len(), 4);
    for p in curve.control_points() {
        let off = normal.dot(Vec3::new(p.x(), p.y(), p.z()));
        assert!(off.abs() < 1e-9, "control point {off:e} off the plane");
    }
    let v = curves[0].points[0].param1.1;
    let (t0, t1) = curve.domain();
    for k in 0..=20 {
        let t = (t1 - t0).mul_add(f64::from(k) / 20.0, t0);
        let gap = (curve.evaluate(t) - surface.evaluate(t, v)).length();
        assert!(gap < 1e-9, "the curve leaves the surface by {gap:e} at {t}");
    }
    let params: Vec<f64> = curves[0].points.iter().map(|p| p.param1.0).collect();
    assert!(params.windows(2).all(|w| w[1] > w[0]), "{params:?}");
}

#[test]
fn a_plane_across_the_axis_of_a_turned_surface_cuts_its_own_parallel() {
    let surface = quarter_turn_of_a_bowed_profile();
    let height = 1.7;

    let curves = intersect_plane_nurbs(&surface, Vec3::new(0.0, 0.0, 1.0), height, 32).unwrap();
    assert_eq!(curves.len(), 1);
    let curve = &curves[0].curve;

    // The parallel is an exact quarter circle: the turn's own rational
    // quadratic, which no fit through points gives.
    assert_eq!(curve.degree(), 2);
    assert_eq!(curve.control_points().len(), 3);
    let radius = curve.evaluate(curve.domain().0).x();
    let (t0, t1) = curve.domain();
    for k in 0..=20 {
        let p = curve.evaluate((t1 - t0).mul_add(f64::from(k) / 20.0, t0));
        assert!((p.z() - height).abs() < 1e-9);
        assert!((p.x().hypot(p.y()) - radius).abs() < 1e-9);
    }
}

#[test]
fn a_plane_that_holds_no_parameter_curve_of_the_surface_is_fitted_as_before() {
    let surface = quarter_turn_of_a_bowed_profile();
    let normal = Vec3::new(0.3, 0.2, 1.0);
    let d = 2.4;

    let curves = intersect_plane_nurbs(&surface, normal, d, 32).unwrap();
    assert!(!curves.is_empty());
    for section in &curves {
        let (t0, t1) = section.curve.domain();
        for k in 0..=40 {
            let p = section
                .curve
                .evaluate((t1 - t0).mul_add(f64::from(k) / 40.0, t0));
            let off = (normal.dot(Vec3::new(p.x(), p.y(), p.z())) - d) / normal.length();
            assert!(off.abs() < 1e-6, "{off:e} off the plane");
        }
    }
}

#[test]
fn a_surface_whose_control_points_clear_the_plane_has_no_section() {
    let surface = quarter_turn_of_a_bowed_profile();
    for d in [-0.5, 3.6] {
        let curves = intersect_plane_nurbs(&surface, Vec3::new(0.0, 0.0, 1.0), d, 32).unwrap();
        assert!(curves.is_empty(), "z = {d}");
    }
    // The control points reach x = 3.5 where the surface stops short of it.
    let curves = intersect_plane_nurbs(&surface, Vec3::new(1.0, 0.0, 0.0), 3.45, 32).unwrap();
    assert!(curves.is_empty());
}

/// A sheet a million long in `y` and tilted a part in a billion in `x`: the
/// plane `z = 0` cuts it along a line that keeps `v` to within a part in
/// 1e9 of its span, yet drifts 8e-4 in `y` from one end to the other. The
/// curve at one `v` is not that line.
#[test]
fn a_section_that_drifts_across_a_stretched_parameter_ends_where_its_chain_does() {
    let at = |u: f64, v: f64| Point3::new(u, 1e6 * v, 8e-10f64.mul_add(-u, v - 0.25));
    let sheet = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![at(0.0, 0.0), at(0.0, 1.0)],
            vec![at(1.0, 0.0), at(1.0, 1.0)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap();
    let curves = intersect_plane_nurbs(&sheet, Vec3::new(0.0, 0.0, 1.0), 0.0, 32).unwrap();
    assert_eq!(curves.len(), 1);
    let (t0, t1) = curves[0].curve.domain();
    let ends = [curves[0].curve.evaluate(t0), curves[0].curve.evaluate(t1)];
    for chain_end in [curves[0].points.first(), curves[0].points.last()] {
        let p = chain_end.unwrap().point;
        let gap = ends
            .iter()
            .map(|e| (*e - p).length())
            .fold(f64::MAX, f64::min);
        assert!(gap < 1e-6, "the curve ends {gap:e} from the chain's end");
    }
}

/// The sections of the flat and the saddle surface at `samples`, as
/// `intersect_nurbs_nurbs` keeps them: 4 + 9 control points and the curves.
fn kept(samples: usize, march_step: f64) -> KeptSections {
    let (flat, saddle) = (flat_surface(), saddle_surface());
    let curves = intersect_nurbs_nurbs(&flat, &saddle, 12, 0.0).unwrap();
    KeptSections::new((&flat, &saddle), samples, march_step, curves)
}

/// Kept sections come back for the same surfaces, grid and step only, with
/// the bits a fresh run gives.
#[test]
fn kept_sections_come_back_for_the_same_call_only() {
    let (flat, saddle) = (flat_surface(), saddle_surface());
    let fresh = intersect_nurbs_nurbs(&flat, &saddle, 12, 0.0).unwrap();
    assert!(!fresh.is_empty(), "the saddle crosses the flat surface");
    let mut held = Vec::new();
    keep_sections(&mut held, kept(12, 0.0), usize::MAX);

    let wanted = |a: &NurbsSurface, b: &NurbsSurface, samples, step| {
        KeptSections::new((a, b), samples, step, Vec::new())
    };
    let found = sections_kept(&mut held, &wanted(&flat, &saddle, 12, 0.0)).unwrap();
    assert_eq!(found.len(), fresh.len());
    for (a, b) in found.iter().zip(&fresh) {
        assert_eq!(a.points.len(), b.points.len());
        for (p, q) in a.points.iter().zip(&b.points) {
            assert_eq!(
                [p.point.x(), p.point.y(), p.point.z()].map(f64::to_bits),
                [q.point.x(), q.point.y(), q.point.z()].map(f64::to_bits)
            );
        }
    }

    assert!(sections_kept(&mut held, &wanted(&flat, &saddle, 13, 0.0)).is_none());
    assert!(sections_kept(&mut held, &wanted(&flat, &saddle, 12, 0.5)).is_none());
    assert!(sections_kept(&mut held, &wanted(&saddle, &flat, 12, 0.0)).is_none());
    assert!(sections_kept(&mut held, &wanted(&flat, &flat_surface_offset(), 12, 0.0)).is_none());
}

/// The kept sections stay within the limit: the least lately used go first,
/// one over the limit by itself is not kept, and a call is kept once.
#[test]
fn kept_sections_stay_within_their_limit() {
    let size = kept(1, 0.0).size();
    let limit = 2 * size + size / 2;
    let total = |held: &[KeptSections]| held.iter().map(KeptSections::size).sum::<usize>();
    let has =
        |held: &mut Vec<KeptSections>, samples| sections_kept(held, &kept(samples, 0.0)).is_some();
    let mut held = Vec::new();

    keep_sections(&mut held, kept(1, 0.0), limit);
    keep_sections(&mut held, kept(2, 0.0), limit);
    keep_sections(&mut held, kept(2, 0.0), limit);
    assert_eq!(held.len(), 2, "the same call is kept once");

    // The first is used again, so the second is now the least lately used.
    assert!(has(&mut held, 1));
    keep_sections(&mut held, kept(3, 0.0), limit);
    assert!(total(&held) <= limit);
    assert!(has(&mut held, 1) && has(&mut held, 3) && !has(&mut held, 2));

    keep_sections(&mut held, kept(4, 0.0), size - 1);
    assert!(!has(&mut held, 4), "an entry over the limit is not kept");
    assert_eq!(held.len(), 2, "and it pushes nothing out");
}

/// The cells answer as a scan of every kept seed does, also for seeds beside
/// a cell's edge and on both sides of zero.
#[test]
fn seed_cells_answer_as_a_scan_of_every_seed() {
    let distance = 1e-4;
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
        unit
    };
    // Coordinates on a lattice a third of the distance apart, a hair off it,
    // so many seeds fall within the distance of one another and beside the
    // cells' edges, which lie 2 * distance apart.
    let mut coord = || {
        let step = (next() * 40.0).floor() - 20.0;
        step * distance / 3.0 + (next() - 0.5) * distance * 1e-3
    };
    let mut cells = SeedCells::new(distance);
    let mut seeds: Vec<IntersectionPoint> = Vec::new();
    let mut refused = 0;
    for _ in 0..4000 {
        let seed = IntersectionPoint {
            point: Point3::new(coord(), coord(), coord()),
            param1: (0.0, 0.0),
            param2: (0.0, 0.0),
        };
        let new = !seeds
            .iter()
            .any(|s| (s.point - seed.point).length() < distance);
        assert_eq!(cells.insert(&seeds, seed), new);
        if new {
            seeds.push(seed);
        } else {
            refused += 1;
        }
    }
    assert!(
        refused > 100 && seeds.len() > 100,
        "both answers are exercised"
    );
}

/// A seed so far out that its cell index is an end of `i64`'s range is
/// still answered: its neighbours' indices do not overflow.
#[test]
fn seed_cells_take_a_seed_far_out() {
    let mut cells = SeedCells::new(1e-4);
    let mut seeds: Vec<IntersectionPoint> = Vec::new();
    for x in [2e15, -2e15, 2e15] {
        let seed = IntersectionPoint {
            point: Point3::new(x, -x, x),
            param1: (0.0, 0.0),
            param2: (0.0, 0.0),
        };
        if cells.insert(&seeds, seed) {
            seeds.push(seed);
        }
    }
    assert_eq!(seeds.len(), 2, "the third seed repeats the first");
}

/// The grid seeder's last pass gives the same seeds however many close pairs
/// it refines at a time.
#[test]
fn grid_seeds_do_not_depend_on_how_many_pairs_are_refined_at_once() {
    let (s1, s2) = (flat_surface(), tilted_surface());
    let bits = |at_once: usize| -> Vec<[u64; 3]> {
        grid_seeds(&s1, &s2, 10, 1e-6, at_once)
            .iter()
            .map(|s| [s.point.x(), s.point.y(), s.point.z()].map(f64::to_bits))
            .collect()
    };
    let whole = bits(usize::MAX);
    assert!(whole.len() > 1, "the pass past the first seeds is reached");
    for at_once in [1, 7, 64] {
        assert_eq!(bits(at_once), whole, "{at_once} at a time");
    }
}

/// The surface `(u, y(u), v)`, with `y` zero but for a bump of height 1.5 at
/// `u = 0.5` on `[0.45, 0.55]`, cut by the plane `z = 0.5` and kept near the
/// bump's top. Ten samples in `u` fall at 4/9 and 5/9, on either side of
/// the bump, so every sampled point of the section has `y = 0`, and no
/// chord between them comes near the top. The section still passes through
/// it.
#[test]
fn a_plane_section_keeps_a_bump_between_its_samples() {
    let knots = vec![
        0.0,
        0.0,
        0.0,
        0.45,
        0.45 + 0.1 / 3.0,
        0.55 - 0.1 / 3.0,
        0.55,
        1.0,
        1.0,
        1.0,
    ];
    let ys = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0];
    let rows: Vec<Vec<Point3>> = ys
        .iter()
        .enumerate()
        .map(|(i, &y)| {
            let x = f64::midpoint(knots[i + 1], knots[i + 2]);
            vec![Point3::new(x, y, 0.0), Point3::new(x, y, 1.0)]
        })
        .collect();
    let surface = NurbsSurface::new(
        2,
        1,
        knots,
        vec![0.0, 0.0, 1.0, 1.0],
        rows,
        vec![vec![1.0; 2]; 7],
    )
    .unwrap();
    let top = surface.evaluate(0.5, 0.5);
    assert!((top.y() - 1.5).abs() < 1e-12, "{top:?}");
    let region = crate::aabb::Aabb3 {
        min: Point3::new(0.48, 1.0, 0.4),
        max: Point3::new(0.52, 2.0, 0.6),
    };
    let curves = super::plane::intersect_plane_nurbs_in_region(
        &surface,
        Vec3::new(0.0, 0.0, 1.0),
        0.5,
        10,
        Some(region),
    )
    .unwrap();
    let reaches = curves.iter().any(|c| {
        let (t0, t1) = c.curve.domain();
        (0..=200).any(|k| {
            let p = c.curve.evaluate(t0 + (t1 - t0) * f64::from(k) / 200.0);
            p.y() > 1.4
        })
    });
    assert!(reaches, "{} curves, none through the bump", curves.len());
}

/// A flat patch 100 across in one knot span, cut along its diagonal and
/// kept near its middle. The span's control box reaches every cell, so the
/// cells alone would keep the whole diagonal; where chords meet the region
/// the run is theirs, with a sample beyond on either side.
#[test]
fn a_plane_section_kept_in_a_region_runs_one_sample_past_it() {
    let surface = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 100.0, 0.0)],
            vec![Point3::new(100.0, 0.0, 0.0), Point3::new(100.0, 100.0, 0.0)],
        ],
        vec![vec![1.0; 2]; 2],
    )
    .unwrap();
    let region = crate::aabb::Aabb3 {
        min: Point3::new(49.0, 49.0, -1.0),
        max: Point3::new(51.0, 51.0, 1.0),
    };
    let curves = super::plane::intersect_plane_nurbs_in_region(
        &surface,
        Vec3::new(1.0, 1.0, 0.0),
        100.0,
        32,
        Some(region),
    )
    .unwrap();
    assert!(!curves.is_empty(), "the section through the region is kept");
    let middle = Point3::new(50.0, 50.0, 0.0);
    for c in &curves {
        let (t0, t1) = c.curve.domain();
        for t in [t0, t1] {
            let off = (c.curve.evaluate(t) - middle).length();
            assert!(off < 20.0, "an end {off} from the region's middle");
        }
    }
}

/// A loop cut at a seam, marched as two halves whose ends stall just
/// either side of the cut and meet at the far side, chains as one closed
/// loop: the second half's end beside the first's start is trimmed as a
/// re-trace, and the step-wide gap left, running on along both ends, is
/// closed (it was left open, and the section dangled).
#[test]
fn a_loop_marched_in_two_halves_closes_across_its_seam() {
    use super::chaining::chain_traced_segments;
    let at = |angle: f64| {
        let p = Point3::new(angle.cos(), angle.sin(), 0.0);
        IntersectionPoint {
            point: p,
            param1: (angle, 0.0),
            param2: (angle, 0.0),
        }
    };
    let gap = 1e-3;
    let step = 0.1;
    let half = |from: f64, to: f64| -> Vec<IntersectionPoint> {
        let n = ((to - from) / step).ceil() as usize;
        (0..=n)
            .map(|k| at(from + (to - from) * k as f64 / n as f64))
            .collect()
    };
    let pi = std::f64::consts::PI;
    let segments = vec![half(gap, pi), half(pi, 2.0 * pi - gap)];
    let near = 0.005;
    let chains = chain_traced_segments(segments, near, Some(near + step), &|_, _, _| None, &INSIDE);
    assert_eq!(chains.len(), 1, "one chain round the loop");
    let chain = &chains[0];
    let (first, last) = (chain[0].point, chain[chain.len() - 1].point);
    assert!((first - last).length() < 1e-12, "the loop closes");
    let longest = chain
        .windows(2)
        .map(|w| (w[1].point - w[0].point).length())
        .fold(0.0, f64::max);
    assert!(longest < 0.11, "no step-wide gap: {longest}");
}

/// Two marches along one twisting curve, their long steps cut at different
/// points: a point of the second lies off the first's chords sideways to
/// the way each chord's neighbours bend, by more than the reach, so the
/// second was kept in scraps and joined on as a chain running back and
/// forth. Held against the curve itself it is a re-trace, and is dropped.
/// A march along a second curve a tenth to the side is kept.
#[test]
fn a_retrace_of_a_twisting_curve_is_dropped() {
    use super::chaining::chain_traced_segments;
    let beside = |t: f64, off: f64| {
        let p = Point3::new(
            100.0 * t.cos() + off * t.cos(),
            100.0 * t.sin() + off * t.sin(),
            60.0 * (1.5 * t).sin(),
        );
        IntersectionPoint {
            point: p,
            param1: (t, 0.0),
            param2: (t, 0.0),
        }
    };
    let march = |steps: u32, off: f64| -> Vec<IntersectionPoint> {
        (0..=steps)
            .map(|k| beside(3.0 * f64::from(k) / f64::from(steps), off))
            .collect()
    };
    let between = |a: &IntersectionPoint, b: &IntersectionPoint, f: f64| {
        let t = f.mul_add(b.param1.0 - a.param1.0, a.param1.0);
        let off = a.point.x().hypot(a.point.y()) - 100.0;
        Some(beside(t, off).point)
    };
    let (near, join) = (5e-3, Some(60.0));
    let chains = chain_traced_segments(
        vec![march(9, 0.0), march(13, 0.0)],
        near,
        join,
        &between,
        &INSIDE,
    );
    assert_eq!(chains.len(), 1, "one chain");
    assert_eq!(chains[0].len(), 10, "the re-trace is dropped whole");
    let two = chain_traced_segments(
        vec![march(9, 0.0), march(13, 0.1)],
        near,
        Some(0.05),
        &between,
        &INSIDE,
    );
    assert_eq!(two.len(), 2, "a second curve is kept");
}

/// A bent sheet 4 m long crossed by a wall that bends the other way and
/// leans: every seed's march steps along one twisting section, which comes
/// back as one curve, turned and mirrored too.
#[test]
fn a_long_twisting_section_comes_back_once() {
    let poses: [fn(f64, f64, f64) -> Point3; 3] = [
        |x, y, z| Point3::new(x, y, z),
        |x, y, z| Point3::new(0.6 * x - 0.8 * y, 0.8 * x + 0.6 * y, z),
        |x, y, z| Point3::new(-x, y, z),
    ];
    for (pose, at) in poses.iter().enumerate() {
        let knots = || vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let net = |f: &dyn Fn(f64, f64) -> (f64, f64, f64)| -> Vec<Vec<Point3>> {
            (0..4)
                .map(|i| {
                    (0..4)
                        .map(|j| {
                            let (x, y, z) = f(f64::from(i) / 3.0, f64::from(j) / 3.0);
                            at(x, y, z)
                        })
                        .collect()
                })
                .collect()
        };
        let sheet = net(&|s, t| {
            let (x, y) = (4000.0 * s, 3000.0 * t - 1500.0);
            (x, y, 900.0 * s * (1.0 - s) * (1.0 + t) - 500.0 * s * s * t)
        });
        let wall = net(&|s, t| {
            let z = 2000.0 * t - 900.0;
            (
                4000.0 * s,
                2400.0 * s * (1.0 - s) * (1.0 - 1.4 * s) + 0.3 * z,
                z,
            )
        });
        let of = |net| NurbsSurface::new(3, 3, knots(), knots(), net, vec![vec![1.0; 4]; 4]);
        let (sheet, wall) = (of(sheet).unwrap(), of(wall).unwrap());
        let curves = super::intersect_nurbs_nurbs(&sheet, &wall, 32, 0.01).unwrap();
        assert_eq!(curves.len(), 1, "pose {pose}: {} curves", curves.len());
    }
}

/// A section 9 m long on a sheet whose parameter along it is in
/// millimetres comes back whole, in one piece: the march's step is a length
/// in the parameters, so its budget of steps ran out part of the way along,
/// and the section stopped short with nothing to say so. The wall's height
/// at the crossing and the ends are known, turned and mirrored too.
#[test]
fn a_march_along_a_sheet_in_millimetres_reaches_its_end() {
    const LENGTH: f64 = 9000.0;
    let poses: [fn(f64, f64, f64) -> Point3; 3] = [
        |x, y, z| Point3::new(x, y, z),
        |x, y, z| Point3::new(0.6 * x - 0.8 * y, 0.8 * x + 0.6 * y, z),
        |x, y, z| Point3::new(-x, y, z),
    ];
    for (pose, at) in poses.iter().enumerate() {
        // z = 100 - 100 (x / 1000)^2 for |x| <= 1000, ruled along y.
        let sheet = NurbsSurface::new(
            2,
            1,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, LENGTH, LENGTH],
            [(-1000.0, 0.0), (0.0, 200.0), (1000.0, 0.0)]
                .iter()
                .map(|&(x, z)| vec![at(x, 0.0, z), at(x, LENGTH, z)])
                .collect(),
            vec![vec![1.0; 2]; 3],
        )
        .unwrap();
        // An upright wall swinging across the sheet as it runs along it.
        let xs = [-300.0, 600.0, -700.0, 400.0];
        let wall = NurbsSurface::new(
            3,
            1,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            xs.iter()
                .enumerate()
                .map(|(k, &x)| {
                    let y = LENGTH * k as f64 / 3.0;
                    vec![at(x, y, -300.0), at(x, y, 400.0)]
                })
                .collect(),
            vec![vec![1.0; 2]; 4],
        )
        .unwrap();
        for (a, b, order) in [
            (&sheet, &wall, "sheet first"),
            (&wall, &sheet, "wall first"),
        ] {
            let curves = intersect_nurbs_nurbs(a, b, 32, 0.01).unwrap();
            assert_eq!(curves.len(), 1, "pose {pose}, {order}: one section");
            let curve = &curves[0].curve;
            let count = curve.control_points().len();
            assert!(count < 200, "pose {pose}, {order}: {count} points");
            let (t0, t1) = curve.domain();
            let height = |x: f64| 1e-4f64.mul_add(-(x * x), 100.0);
            let ends = [
                at(-300.0, 0.0, height(-300.0)),
                at(400.0, LENGTH, height(400.0)),
            ];
            let (p, q) = (curve.evaluate(t0), curve.evaluate(t1));
            let off = ((p - ends[0]).length() + (q - ends[1]).length())
                .min((p - ends[1]).length() + (q - ends[0]).length());
            assert!(off < 1e-3, "pose {pose}, {order}: ends {off} off");
            for k in 0..=200 {
                let s = k as f64 / 200.0;
                let r = 1.0 - s;
                let x = r * r * r * xs[0]
                    + 3.0 * r * r * s * xs[1]
                    + 3.0 * r * s * s * xs[2]
                    + s * s * s * xs[3];
                let on = at(x, LENGTH * s, height(x));
                let foot = crate::nurbs::projection::project_point_to_curve(curve, on, 1e-9)
                    .unwrap()
                    .distance;
                assert!(foot < 1e-3, "pose {pose}, {order}: {foot} off at {s}");
            }
        }
    }
}

/// A section that leaves a long sheet over its end and comes back a little
/// way beside itself is two sections. A march's longest step there is longer
/// than the gap between the two, and joined by it they came back as one
/// curve that runs across the gap, off the sheet.
#[test]
fn two_sections_that_end_beside_each_other_are_not_joined() {
    const LENGTH: f64 = 9000.0;
    const HALF: f64 = 400.0;
    let sheet = NurbsSurface::new(
        2,
        1,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, LENGTH, LENGTH],
        [(-1000.0, 0.0), (0.0, 200.0), (1000.0, 0.0)]
            .iter()
            .map(|&(x, z)| vec![Point3::new(x, 0.0, z), Point3::new(x, LENGTH, z)])
            .collect(),
        vec![vec![1.0; 2]; 3],
    )
    .unwrap();
    for past in [0.5, 1.0, 2.0, 5.0] {
        // An upright wall over a parabola, its crest `past` over the end.
        let crest = LENGTH + past;
        let wall = NurbsSurface::new(
            2,
            1,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            [(-HALF, 0.0), (0.0, 2.0 * crest), (HALF, 0.0)]
                .iter()
                .map(|&(x, y)| vec![Point3::new(x, y, -300.0), Point3::new(x, y, 400.0)])
                .collect(),
            vec![vec![1.0; 2]; 3],
        )
        .unwrap();
        for (a, b, order) in [
            (&sheet, &wall, "sheet first"),
            (&wall, &sheet, "wall first"),
        ] {
            let case = format!("{past} past the end, {order}");
            let curves = intersect_nurbs_nurbs(a, b, 32, 0.01).unwrap();
            assert_eq!(curves.len(), 2, "{case}: a section on either side");
            for curve in curves.iter().map(|c| &c.curve) {
                let (t0, t1) = curve.domain();
                let ends = [curve.evaluate(t0), curve.evaluate(t1)];
                let side = ends[0].x().signum();
                for (y, x) in [(0.0, HALF), (LENGTH, HALF * (past / crest).sqrt())] {
                    let end = Point3::new(side * x, y, 1e-4f64.mul_add(-(x * x), 100.0));
                    let off = ends.map(|p| (p - end).length());
                    let off = off[0].min(off[1]);
                    assert!(off < 1e-3, "{case}: ends {off} off the sheet's edge");
                }
            }
        }
    }
}

/// Two sections that graze out over one patch edge end there a step apart,
/// each running on along the gap towards the other. The section is off the
/// patch between them, so they stay two. The same two marches stopped inside
/// the patch are one section, and are joined, and so are two that end where
/// the section only touches the edge.
#[test]
fn two_sections_that_graze_out_over_an_edge_stay_two() {
    let march = |from: f64, to: f64| -> Vec<IntersectionPoint> {
        (0..=8)
            .map(|k| {
                let x = from + (to - from) * f64::from(k) / 8.0;
                IntersectionPoint {
                    point: Point3::new(x, 1e-3 * x * x, 0.0),
                    param1: (x, 0.0),
                    param2: (x, 0.0),
                }
            })
            .collect()
    };
    for (join, how) in [(Some(0.2), "even steps"), (None, "steps of any length")] {
        for (on_edge, touches, count) in [(true, false, 2), (true, true, 1), (false, false, 1)] {
            let ends = Ends {
                on_rim: &|p| on_edge && p.point.x().abs() < 0.06,
                straight: &|_, _| touches,
            };
            let chains = super::chaining::chain_traced_segments(
                vec![march(-1.0, -0.05), march(1.0, 0.05)],
                1e-3,
                join,
                &|_, _, _| None,
                &ends,
            );
            assert_eq!(
                chains.len(),
                count,
                "{how}, on an edge: {on_edge}, touches it: {touches}"
            );
        }
    }
}

/// A march shortens its steps up to a tight bend, so its points can lie some
/// micrometres apart there and millimetres apart beside it. A cubic through
/// such points swings out between them by thousands of times their spacing,
/// and the chords between them are taken instead.
#[test]
fn a_chain_crowded_at_a_bend_does_not_swing_out() {
    let on = |t: f64| {
        // Straight along x, then on at 45 degrees from the origin.
        let point = if t < 0.0 {
            Point3::new(t, 0.0, 0.0)
        } else {
            let s = t * std::f64::consts::FRAC_1_SQRT_2;
            Point3::new(s, s, 0.0)
        };
        IntersectionPoint {
            point,
            param1: (t, 0.0),
            param2: (t, 0.0),
        }
    };
    let foot = |p: Point3| {
        let s = ((p.x() + p.y()) * std::f64::consts::FRAC_1_SQRT_2).max(0.0);
        let (before, after) = (on(p.x().min(-f64::MIN_POSITIVE)), on(s));
        if (p - before.point).length() < (p - after.point).length() {
            before
        } else {
            after
        }
    };
    let section = super::chaining::Section {
        off: &|p, _| Some((p - foot(p).point).length()),
        settle: &|p, _| Some(foot(p)),
    };
    let chain: Vec<IntersectionPoint> = [
        -50.0, -40.0, -30.0, -20.0, -10.0, -1.6e-6, 4e-7, 2.4e-6, 10.0, 20.0, 30.0, 40.0, 50.0,
    ]
    .map(on)
    .to_vec();
    let curves = super::chaining::build_curves_from_chains(&[chain], 1e-5, &section, true).unwrap();
    assert_eq!(curves.len(), 1);
    let curve = &curves[0].curve;
    let (t0, t1) = curve.domain();
    let off = (0..=4000)
        .map(|k| {
            let p = curve.evaluate((t1 - t0).mul_add(f64::from(k) / 4000.0, t0));
            (p - foot(p).point).length()
        })
        .fold(0.0, f64::max);
    assert!(off < 1e-5, "the curve swings {off} off its section");
}

/// A curve that enters the clamp margin beside one side of a patch, runs
/// along it without reaching it, and leaves through the next side ends on
/// that side. The march stalled where it entered the margin, up to a tenth
/// of the curve short.
#[test]
fn a_curve_beside_a_side_runs_out_through_the_next() {
    // Two sheets over `x` in `[0, 10]`, each bowed by the same parabola in
    // `x`. The second stands over the first by
    // `5 (v - 1 + OVER + slope w + bend w^2)`, `v = y / 10` and
    // `w = 1 - x / 10`: they meet where that is zero.
    const OVER: f64 = 2e-4;
    let sheet = |ys: [f64; 2], over: [[f64; 2]; 3]| {
        let row = |x: f64, bow: f64, z: [f64; 2]| {
            vec![
                Point3::new(x, ys[0], bow + z[0]),
                Point3::new(x, ys[1], bow + z[1]),
            ]
        };
        NurbsSurface::new(
            2,
            1,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                row(0.0, 0.0, over[0]),
                row(5.0, 1.0, over[1]),
                row(10.0, 0.0, over[2]),
            ],
            vec![vec![1.0; 2]; 3],
        )
        .unwrap()
    };
    let lower = sheet([-5.0, 15.0], [[0.0; 2]; 3]);
    for (slope, bend) in [(0.01, 0.0), (0.01, 0.3), (0.03, 0.05), (0.1, 0.0)] {
        let over = [slope + bend, slope / 2.0, 0.0].map(|c| {
            let z = |v: f64| 5.0 * (v - 1.0 + OVER + c);
            [z(0.0), z(1.0)]
        });
        let upper = sheet([0.0, 10.0], over);
        let y_at = |x: f64| {
            let w = 1.0 - x / 10.0;
            10.0 * (1.0 - OVER - slope * w - bend * w * w)
        };
        for (a, b) in [(&lower, &upper), (&upper, &lower)] {
            let name = format!("slope {slope}, bend {bend}");
            let curves = intersect_nurbs_nurbs(a, b, 32, 0.01).unwrap();
            assert_eq!(curves.len(), 1, "{name}");
            let points = &curves[0].points;
            let mut ends = [points[0].point.x(), points[points.len() - 1].point.x()];
            ends.sort_by(f64::total_cmp);
            assert!(
                ends[0].abs() < 1e-5 && (ends[1] - 10.0).abs() < 1e-5,
                "{name}: runs over x = {ends:?}"
            );
            for p in points {
                let off = p.point.y() - y_at(p.point.x());
                assert!(off.abs() < 1e-5, "{name}: {off} off at {:?}", p.point);
            }
        }
    }
}
