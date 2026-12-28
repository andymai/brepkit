#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::builder::FaceClass;
use crate::ds::Rank;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::builder::{make_face_from_wire, make_polygon_wire};

/// Build a planar rectangular sub-face on the z=0 plane.
fn rect_sub_face(
    topo: &mut Topology,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    rank: Rank,
    interior: Point3,
) -> SubFace {
    let pts = vec![
        Point3::new(min_x, min_y, 0.0),
        Point3::new(max_x, min_y, 0.0),
        Point3::new(max_x, max_y, 0.0),
        Point3::new(min_x, max_y, 0.0),
    ];
    let wire = make_polygon_wire(topo, &pts, 1e-7).unwrap();
    let face_id = make_face_from_wire(topo, wire).unwrap();
    SubFace {
        face_id,
        source_face: face_id,
        classification: FaceClass::Unknown,
        rank,
        interior_point: Some(interior),
        interior_unclear: false,
    }
}

/// Regression test for issue #696: two same-rank planar faces with one
/// fully contained inside the other should be reported as a
/// within-rank duplicate, not as a cross-rank SD pair. The larger face stays,
/// whichever comes first.
#[test]
fn detects_within_rank_planar_containment() {
    // Edge sets differ (different vertex sets), so the edge-set pass
    // skips them — the geometric containment pass catches the dup.
    for (large_first, larger, smaller) in [(true, 0, 1), (false, 1, 0)] {
        let mut topo = Topology::new();
        let large = rect_sub_face(
            &mut topo,
            0.0,
            10.0,
            0.0,
            10.0,
            Rank::A,
            Point3::new(5.0, 5.0, 0.0),
        );
        let small = rect_sub_face(
            &mut topo,
            3.0,
            5.0,
            3.0,
            5.0,
            Rank::A,
            Point3::new(4.0, 4.0, 0.0),
        );
        let sub_faces = if large_first {
            vec![large, small]
        } else {
            vec![small, large]
        };

        let result = detect_same_domain(
            &topo,
            &GfaArena::new(),
            &sub_faces,
            &HashMap::new(),
            Tolerance::new(),
        );

        assert!(result.pairs.is_empty(), "no cross-rank pair expected");
        assert_eq!(
            result.within_rank_dups.len(),
            1,
            "expected exactly one within-rank duplicate"
        );
        let dup = &result.within_rank_dups[0];
        assert_eq!(
            (dup.representative, dup.duplicate),
            (larger, smaller),
            "large first {large_first}: the larger face stands for the smaller"
        );
    }
}

/// Two copies of one small face in one shell, inside a larger face of another
/// shell of the same solid: one copy goes, and the larger face, no copy of
/// either, takes neither with it.
#[test]
fn a_copy_goes_though_a_larger_face_of_another_shell_holds_it() {
    let mut topo = Topology::new();
    let mut square = |(lo, hi): (f64, f64)| {
        let middle = 0.5 * (lo + hi);
        let middle = Point3::new(middle, middle, 0.0);
        rect_sub_face(&mut topo, lo, hi, lo, hi, Rank::A, middle)
    };
    let sub_faces = [(0.0, 10.0), (3.0, 5.0), (3.0, 5.0)].map(&mut square);
    let shells: HashMap<FaceId, usize> = sub_faces
        .iter()
        .zip([1, 0, 0])
        .map(|(face, shell)| (face.source_face, shell))
        .collect();
    let result = detect_same_domain_with_shells(
        &topo,
        &GfaArena::new(),
        &sub_faces,
        &HashMap::new(),
        Tolerance::new(),
        Some(&shells),
    );
    let dups: Vec<_> = result
        .within_rank_dups
        .iter()
        .map(|d| (d.representative, d.duplicate))
        .collect();
    assert_eq!(dups, [(1, 2)]);
}

/// A containment-matched same-rank face whose edges serve a face OUTSIDE
/// the SD group is a structural shim, not #696 residue. The grouped-scoop
/// pinch: a horn-torus corner patch touches the pocket floor tangentially,
/// and the blend closes the tangent arc with a tiny corner face contained
/// in the unsplit floor; its edges pair the torus rim and wall stubs.
/// Dropping it orphans those edges into free boundary edges
/// (`gscoop_pinch_cut_inmem` is the end-to-end pin).
#[test]
fn contained_shim_with_outside_edge_user_is_kept() {
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::Face;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let mut topo = Topology::new();
    let arena = GfaArena::new();
    let face_ranks: HashMap<FaceId, Rank> = HashMap::new();
    let tol = Tolerance::new();

    let large = rect_sub_face(
        &mut topo,
        0.0,
        10.0,
        0.0,
        10.0,
        Rank::A,
        Point3::new(5.0, 5.0, 0.0),
    );
    let small = rect_sub_face(
        &mut topo,
        3.0,
        5.0,
        3.0,
        5.0,
        Rank::A,
        Point3::new(4.0, 4.0, 0.0),
    );

    // Witness: a vertical face sharing the small face's first EDGE entity,
    // the way the torus corner patch shares the shim's tangent arc.
    let small_face = topo.face(small.face_id).unwrap();
    let shared = topo.wire(small_face.outer_wire()).unwrap().edges()[0];
    let shared_edge = topo.edge(shared.edge()).unwrap();
    let (v0, v1) = (shared_edge.start(), shared_edge.end());
    let p0 = topo.vertex(v0).unwrap().point();
    let p1 = topo.vertex(v1).unwrap().point();
    let v2 = topo.add_vertex(Vertex::new(Point3::new(p1.x(), p1.y(), 2.0), 1e-7));
    let v3 = topo.add_vertex(Vertex::new(Point3::new(p0.x(), p0.y(), 2.0), 1e-7));
    let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
    let e2 = topo.add_edge(Edge::new(v2, v3, EdgeCurve::Line));
    let e3 = topo.add_edge(Edge::new(v3, v0, EdgeCurve::Line));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(shared.edge(), true),
            OrientedEdge::new(e1, true),
            OrientedEdge::new(e2, true),
            OrientedEdge::new(e3, true),
        ],
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);
    let witness_fid = topo.add_face(Face::new(
        wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, -1.0, 0.0),
            d: -p0.y(),
        },
    ));
    let witness = SubFace {
        face_id: witness_fid,
        source_face: witness_fid,
        classification: FaceClass::Unknown,
        rank: Rank::A,
        interior_point: Some(Point3::new(f64::midpoint(p0.x(), p1.x()), p0.y(), 1.0)),
        interior_unclear: false,
    };

    let sub_faces = vec![large, small, witness];
    let result = detect_same_domain(&topo, &arena, &sub_faces, &face_ranks, tol);

    assert!(
        result.within_rank_dups.is_empty(),
        "the contained shim's edges serve the witness face; it must not be dropped as residue, got {:?}",
        result
            .within_rank_dups
            .iter()
            .map(|d| (d.representative, d.duplicate))
            .collect::<Vec<_>>()
    );
}

/// Two adjacent non-overlapping coplanar faces should NOT be unioned —
/// regression guard against the over-aggressive interior-only test
/// that broke `fuse_ring_overlapping_shelled_box_height`.
#[test]
fn adjacent_coplanar_faces_not_duplicates() {
    let mut topo = Topology::new();
    let arena = GfaArena::new();
    let face_ranks: HashMap<FaceId, Rank> = HashMap::new();
    let tol = Tolerance::new();

    // Two side-by-side rectangles, sharing one edge but not overlapping.
    let left = rect_sub_face(
        &mut topo,
        0.0,
        5.0,
        0.0,
        10.0,
        Rank::A,
        Point3::new(2.5, 5.0, 0.0),
    );
    let right = rect_sub_face(
        &mut topo,
        5.0,
        10.0,
        0.0,
        10.0,
        Rank::A,
        Point3::new(7.5, 5.0, 0.0),
    );
    let sub_faces = vec![left, right];

    let result = detect_same_domain(&topo, &arena, &sub_faces, &face_ranks, tol);

    assert!(result.pairs.is_empty(), "no cross-rank pair expected");
    assert!(
        result.within_rank_dups.is_empty(),
        "adjacent non-overlapping faces should not be unioned, got {} dup(s)",
        result.within_rank_dups.len()
    );
}

/// Cross-rank geometric containment should set `geometric_overlap=true`,
/// marking the pair as a different-extent overlap so the BOP selector orders
/// it by area. Regression for the P1 review comment on the original PR.
#[test]
fn cross_rank_geometric_containment_marks_overlapping() {
    let mut topo = Topology::new();
    let arena = GfaArena::new();
    let face_ranks: HashMap<FaceId, Rank> = HashMap::new();
    let tol = Tolerance::new();

    // Rank A: large face. Rank B: small face fully inside A's outline,
    // with a different boundary (the edge-set pass misses it).
    let large_a = rect_sub_face(
        &mut topo,
        0.0,
        10.0,
        0.0,
        10.0,
        Rank::A,
        Point3::new(5.0, 5.0, 0.0),
    );
    let small_b = rect_sub_face(
        &mut topo,
        3.0,
        5.0,
        3.0,
        5.0,
        Rank::B,
        Point3::new(4.0, 4.0, 0.0),
    );
    let sub_faces = vec![large_a, small_b];

    let result = detect_same_domain(&topo, &arena, &sub_faces, &face_ranks, tol);

    assert!(
        result.within_rank_dups.is_empty(),
        "cross-rank pair should not be reported as within-rank dup"
    );
    assert_eq!(result.pairs.len(), 1, "expected one cross-rank SD pair");
    assert!(
        result.pairs[0].geometric_overlap,
        "geometric containment must set geometric_overlap=true (different-extent overlap pair)"
    );
}

/// A reversed face's effective normal is opposite its surface normal, so
/// pairing a reversed and an unreversed coplanar face with identical
/// boundaries must report `same_orientation = false`.
#[test]
fn reversed_face_flips_same_orientation() {
    let mut topo = Topology::new();
    let arena = GfaArena::new();
    let face_ranks: HashMap<FaceId, Rank> = HashMap::new();
    let tol = Tolerance::new();

    let face_a = rect_sub_face(
        &mut topo,
        0.0,
        1.0,
        0.0,
        1.0,
        Rank::A,
        Point3::new(0.5, 0.5, 0.0),
    );
    let face_b = rect_sub_face(
        &mut topo,
        0.0,
        1.0,
        0.0,
        1.0,
        Rank::B,
        Point3::new(0.5, 0.5, 0.0),
    );
    topo.face_mut(face_b.face_id).unwrap().set_reversed(true);
    let sub_faces = vec![face_a, face_b];

    let result = detect_same_domain(&topo, &arena, &sub_faces, &face_ranks, tol);

    assert_eq!(result.pairs.len(), 1, "expected one cross-rank SD pair");
    assert!(
        !result.pairs[0].same_orientation,
        "reversed face must flip effective orientation"
    );
}

/// Cross-rank coplanar faces that PARTIALLY overlap — neither fully
/// contained in the other — must still be paired by the geometric pass.
/// Two boxes stacked with a lateral offset share a partially-overlapping
/// coincident planar contact face (a sub-rectangle); the contained-only
/// test misses this, leaving the coincident pieces un-cancelled and the
/// fused result non-manifold. Closes the documented same-domain "detects
/// containment but not overlap" gap.
///
/// Discriminating: without the partial-overlap branch in
/// `planar_faces_overlap`, `pairs` is empty (neither face is contained in
/// the other, so the two containment checks both fail); with it, the
/// intersection-area test pairs them.
#[test]
fn cross_rank_partial_overlap_marks_overlapping() {
    let mut topo = Topology::new();
    let arena = GfaArena::new();
    let face_ranks: HashMap<FaceId, Rank> = HashMap::new();
    let tol = Tolerance::new();

    // A: [0,10]x[0,10] (area 100). B: [3,13]x[0,10] (area 100), shifted +3x.
    // Overlap [3,10]x[0,10] = 70 > 50% of the smaller face. B's x=13 lies
    // outside A and A's x=0 lies outside B, so neither is contained.
    let face_a = rect_sub_face(
        &mut topo,
        0.0,
        10.0,
        0.0,
        10.0,
        Rank::A,
        Point3::new(5.0, 5.0, 0.0),
    );
    let face_b = rect_sub_face(
        &mut topo,
        3.0,
        13.0,
        0.0,
        10.0,
        Rank::B,
        Point3::new(8.0, 5.0, 0.0),
    );
    let sub_faces = vec![face_a, face_b];

    let result = detect_same_domain(&topo, &arena, &sub_faces, &face_ranks, tol);

    assert!(
        result.within_rank_dups.is_empty(),
        "cross-rank pair should not be reported as within-rank dup"
    );
    assert_eq!(
        result.pairs.len(),
        1,
        "partially-overlapping coplanar cross-rank faces must be paired"
    );
    assert!(
        result.pairs[0].geometric_overlap,
        "geometric overlap must set geometric_overlap=true (different-extent overlap pair)"
    );
}

/// The partial-overlap branch is gated at 50% of the smaller face: two
/// coplanar faces sharing only a thin sliver of area must NOT be paired,
/// so a numerical overlap along a shared edge does not annihilate disjoint
/// faces.
#[test]
fn cross_rank_small_overlap_not_paired() {
    let mut topo = Topology::new();
    let arena = GfaArena::new();
    let face_ranks: HashMap<FaceId, Rank> = HashMap::new();
    let tol = Tolerance::new();

    // A: [0,10]x[0,10] (area 100). B: [9,19]x[0,10] (area 100), shifted +9x.
    // Overlap [9,10]x[0,10] = 10 < 50% of the smaller face.
    let face_a = rect_sub_face(
        &mut topo,
        0.0,
        10.0,
        0.0,
        10.0,
        Rank::A,
        Point3::new(5.0, 5.0, 0.0),
    );
    let face_b = rect_sub_face(
        &mut topo,
        9.0,
        19.0,
        0.0,
        10.0,
        Rank::B,
        Point3::new(14.0, 5.0, 0.0),
    );
    let sub_faces = vec![face_a, face_b];

    let result = detect_same_domain(&topo, &arena, &sub_faces, &face_ranks, tol);

    assert!(
        result.pairs.is_empty(),
        "sub-threshold overlap must not pair coplanar faces, got {} pair(s)",
        result.pairs.len()
    );
    assert!(
        result.within_rank_dups.is_empty(),
        "sub-threshold overlap must not produce within-rank dups"
    );
}

#[test]
fn planes_same_domain_same_direction() {
    let tol = Tolerance::new();
    let a = FaceSurface::Plane {
        normal: Vec3::new(0.0, 0.0, 1.0),
        d: 5.0,
    };
    let b = FaceSurface::Plane {
        normal: Vec3::new(0.0, 0.0, 1.0),
        d: 5.0,
    };
    assert_eq!(surfaces_same_domain(&a, &b, tol), Some(true));
}

#[test]
fn planes_same_domain_opposite_direction() {
    let tol = Tolerance::new();
    let a = FaceSurface::Plane {
        normal: Vec3::new(0.0, 0.0, 1.0),
        d: 5.0,
    };
    let b = FaceSurface::Plane {
        normal: Vec3::new(0.0, 0.0, -1.0),
        d: -5.0,
    };
    assert_eq!(surfaces_same_domain(&a, &b, tol), Some(false));
}

#[test]
fn planes_different_distance_not_same_domain() {
    let tol = Tolerance::new();
    let a = FaceSurface::Plane {
        normal: Vec3::new(0.0, 0.0, 1.0),
        d: 5.0,
    };
    let b = FaceSurface::Plane {
        normal: Vec3::new(0.0, 0.0, 1.0),
        d: 10.0,
    };
    assert_eq!(surfaces_same_domain(&a, &b, tol), None);
}

#[test]
fn mixed_surface_types_not_same_domain() {
    let tol = Tolerance::new();
    let a = FaceSurface::Plane {
        normal: Vec3::new(0.0, 0.0, 1.0),
        d: 0.0,
    };
    let b = FaceSurface::Sphere(
        brepkit_math::surfaces::SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 1.0)
            .expect("valid sphere"),
    );
    assert_eq!(surfaces_same_domain(&a, &b, tol), None);
}

#[test]
fn cones_same_domain_same_direction() {
    let tol = Tolerance::new();
    let a = FaceSurface::Cone(
        brepkit_math::surfaces::ConicalSurface::with_ref_dir(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            std::f64::consts::FRAC_PI_6,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .expect("valid cone"),
    );
    let b = FaceSurface::Cone(
        brepkit_math::surfaces::ConicalSurface::with_ref_dir(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            std::f64::consts::FRAC_PI_6,
            Vec3::new(0.0, 1.0, 0.0),
        )
        .expect("valid cone"),
    );
    assert_eq!(surfaces_same_domain(&a, &b, tol), Some(true));
}

#[test]
fn cones_different_half_angle_not_same_domain() {
    let tol = Tolerance::new();
    let a = FaceSurface::Cone(
        brepkit_math::surfaces::ConicalSurface::with_ref_dir(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            std::f64::consts::FRAC_PI_6,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .expect("valid cone"),
    );
    let b = FaceSurface::Cone(
        brepkit_math::surfaces::ConicalSurface::with_ref_dir(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            std::f64::consts::FRAC_PI_4,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .expect("valid cone"),
    );
    assert_eq!(surfaces_same_domain(&a, &b, tol), None);
}

#[test]
fn torus_same_domain_same_direction_ignores_ref_dir() {
    let tol = Tolerance::new();
    let a = FaceSurface::Torus(
        brepkit_math::surfaces::ToroidalSurface::with_axis(
            Point3::new(0.0, 0.0, 0.0),
            3.0,
            1.0,
            Vec3::new(0.0, 0.0, 1.0),
        )
        .expect("valid torus"),
    );
    // Same surface, but constructed with a different ref direction —
    // x_axis/y_axis differ but z_axis matches, so this is the same surface.
    let b = FaceSurface::Torus(
        brepkit_math::surfaces::ToroidalSurface::with_axis_and_ref_dir(
            Point3::new(0.0, 0.0, 0.0),
            3.0,
            1.0,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
        )
        .expect("valid torus"),
    );
    assert_eq!(surfaces_same_domain(&a, &b, tol), Some(true));
}

/// A torus's normal points out of its tube whichever way the axis runs, so
/// two coincident tori built with opposite axes share their normals.
#[test]
fn torus_same_domain_opposite_axis_shares_normals() {
    let tol = Tolerance::new();
    let a = FaceSurface::Torus(
        brepkit_math::surfaces::ToroidalSurface::with_axis(
            Point3::new(1.0, 2.0, 3.0),
            5.0,
            1.0,
            Vec3::new(0.0, 0.0, 1.0),
        )
        .expect("valid torus"),
    );
    let b = FaceSurface::Torus(
        brepkit_math::surfaces::ToroidalSurface::with_axis(
            Point3::new(1.0, 2.0, 3.0),
            5.0,
            1.0,
            Vec3::new(0.0, 0.0, -1.0),
        )
        .expect("valid torus"),
    );
    assert_eq!(surfaces_same_domain(&a, &b, tol), Some(true));
    let (FaceSurface::Torus(ta), FaceSurface::Torus(tb)) = (&a, &b) else {
        unreachable!()
    };
    let p = ta.evaluate(0.4, 1.1);
    let (ub, vb) = tb.project_point(p);
    assert!(ta.normal(0.4, 1.1).dot(tb.normal(ub, vb)) > 0.999);
}

/// A cylinder's normal is the outward radial direction whichever way the
/// axis runs (an upward extrusion against a downward loft of the same
/// outline), so coaxial equal-radius cylinders always share their normals
/// and only the faces' reversal flags decide the pair's orientation.
#[test]
fn cylinders_same_domain_opposite_axis_shares_normals() {
    let tol = Tolerance::new();
    let up = brepkit_math::surfaces::CylindricalSurface::new(
        Point3::new(37.75, -16.75, -0.01),
        Vec3::new(0.0, 0.0, 1.0),
        4.0,
    )
    .expect("valid cylinder");
    let down = brepkit_math::surfaces::CylindricalSurface::new(
        Point3::new(37.75, -16.75, 0.0),
        Vec3::new(0.0, 0.0, -1.0),
        4.0,
    )
    .expect("valid cylinder");
    let p = up.evaluate(0.4, 0.5);
    let (ud, vd) = down.project_point(p);
    assert!(up.normal(0.4, 0.5).dot(down.normal(ud, vd)) > 0.999);
    let a = FaceSurface::Cylinder(up);
    let b = FaceSurface::Cylinder(down);
    assert_eq!(surfaces_same_domain(&a, &b, tol), Some(true));
    assert_eq!(surfaces_same_domain(&b, &a, tol), Some(true));
}

#[test]
fn cylinders_same_domain_same_axis() {
    let tol = Tolerance::new();
    let a = FaceSurface::Cylinder(
        brepkit_math::surfaces::CylindricalSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            3.75,
        )
        .expect("valid cylinder"),
    );
    let b = FaceSurface::Cylinder(
        brepkit_math::surfaces::CylindricalSurface::new(
            Point3::new(0.0, 0.0, 13.3),
            Vec3::new(0.0, 0.0, 1.0),
            3.75,
        )
        .expect("valid cylinder"),
    );
    assert_eq!(surfaces_same_domain(&a, &b, tol), Some(true));
}

#[test]
fn cylinders_off_axis_not_same_domain() {
    let tol = Tolerance::new();
    let a = FaceSurface::Cylinder(
        brepkit_math::surfaces::CylindricalSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            3.75,
        )
        .expect("valid cylinder"),
    );
    let b = FaceSurface::Cylinder(
        brepkit_math::surfaces::CylindricalSurface::new(
            Point3::new(0.001, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            3.75,
        )
        .expect("valid cylinder"),
    );
    assert_eq!(surfaces_same_domain(&a, &b, tol), None);
}

#[test]
fn torus_different_major_radius_not_same_domain() {
    let tol = Tolerance::new();
    let a = FaceSurface::Torus(
        brepkit_math::surfaces::ToroidalSurface::with_axis(
            Point3::new(0.0, 0.0, 0.0),
            3.0,
            1.0,
            Vec3::new(0.0, 0.0, 1.0),
        )
        .expect("valid torus"),
    );
    let b = FaceSurface::Torus(
        brepkit_math::surfaces::ToroidalSurface::with_axis(
            Point3::new(0.0, 0.0, 0.0),
            4.0,
            1.0,
            Vec3::new(0.0, 0.0, 1.0),
        )
        .expect("valid torus"),
    );
    assert_eq!(surfaces_same_domain(&a, &b, tol), None);
}

#[test]
fn torus_different_minor_radius_not_same_domain() {
    let tol = Tolerance::new();
    let a = FaceSurface::Torus(
        brepkit_math::surfaces::ToroidalSurface::with_axis(
            Point3::new(0.0, 0.0, 0.0),
            3.0,
            1.0,
            Vec3::new(0.0, 0.0, 1.0),
        )
        .expect("valid torus"),
    );
    let b = FaceSurface::Torus(
        brepkit_math::surfaces::ToroidalSurface::with_axis(
            Point3::new(0.0, 0.0, 0.0),
            3.0,
            0.5,
            Vec3::new(0.0, 0.0, 1.0),
        )
        .expect("valid torus"),
    );
    assert_eq!(surfaces_same_domain(&a, &b, tol), None);
}

#[test]
fn torus_different_center_not_same_domain() {
    let tol = Tolerance::new();
    let a = FaceSurface::Torus(
        brepkit_math::surfaces::ToroidalSurface::with_axis(
            Point3::new(0.0, 0.0, 0.0),
            3.0,
            1.0,
            Vec3::new(0.0, 0.0, 1.0),
        )
        .expect("valid torus"),
    );
    let b = FaceSurface::Torus(
        brepkit_math::surfaces::ToroidalSurface::with_axis(
            Point3::new(1.0, 0.0, 0.0),
            3.0,
            1.0,
            Vec3::new(0.0, 0.0, 1.0),
        )
        .expect("valid torus"),
    );
    assert_eq!(surfaces_same_domain(&a, &b, tol), None);
}

#[test]
fn torus_skew_axes_not_same_domain() {
    let tol = Tolerance::new();
    let a = FaceSurface::Torus(
        brepkit_math::surfaces::ToroidalSurface::with_axis(
            Point3::new(0.0, 0.0, 0.0),
            3.0,
            1.0,
            Vec3::new(0.0, 0.0, 1.0),
        )
        .expect("valid torus"),
    );
    let b = FaceSurface::Torus(
        brepkit_math::surfaces::ToroidalSurface::with_axis(
            Point3::new(0.0, 0.0, 0.0),
            3.0,
            1.0,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .expect("valid torus"),
    );
    assert_eq!(surfaces_same_domain(&a, &b, tol), None);
}

#[test]
fn quantize_point_deterministic() {
    let scale = 1.0 / 1e-7; // default tolerance
    let p = Point3::new(1.0, 2.0, 3.0);
    let q1 = quantize_point(p, scale);
    let q2 = quantize_point(p, scale);
    assert_eq!(q1, q2, "quantization should be deterministic");
}

#[test]
fn quantize_nearby_points_collapse() {
    let tol = Tolerance::new();
    let scale = 1.0 / tol.linear;
    let p1 = Point3::new(1.0, 2.0, 3.0);
    let p2 = Point3::new(1.0 + tol.linear * 0.4, 2.0, 3.0);
    let q1 = quantize_point(p1, scale);
    let q2 = quantize_point(p2, scale);
    assert_eq!(q1, q2, "nearby points should collapse to same grid cell");
}

#[test]
fn quantize_distant_points_differ() {
    let tol = Tolerance::new();
    let scale = 1.0 / tol.linear;
    let p1 = Point3::new(1.0, 2.0, 3.0);
    let p2 = Point3::new(1.0 + tol.linear * 2.0, 2.0, 3.0);
    let q1 = quantize_point(p1, scale);
    let q2 = quantize_point(p2, scale);
    assert_ne!(
        q1, q2,
        "points separated by 2x tolerance should be in different cells"
    );
}

#[test]
fn union_find_basic_groups() {
    let mut uf = UnionFind::new(5);
    uf.union(0, 1);
    uf.union(2, 3);
    assert_eq!(uf.find(0), uf.find(1));
    assert_eq!(uf.find(2), uf.find(3));
    assert_ne!(uf.find(0), uf.find(2));
    // Transitive closure
    uf.union(1, 3);
    assert_eq!(uf.find(0), uf.find(3));
}

/// Build an angular patch of an axis-aligned (Z-axis) cylinder centred at
/// `(cx, cy)` with radius `r`, spanning angle `[u0, u1]` and height `[z0, z1]`.
/// The wire is two line seams (at u0 and u1) and two circular arcs (at z0, z1).
#[allow(clippy::too_many_arguments)]
fn cylinder_patch(
    topo: &mut Topology,
    cx: f64,
    cy: f64,
    r: f64,
    u0: f64,
    u1: f64,
    z0: f64,
    z1: f64,
    rank: Rank,
) -> SubFace {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::CylindricalSurface;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let center = Point3::new(cx, cy, 0.0);
    let axis = Vec3::new(0.0, 0.0, 1.0);
    let pt = |u: f64, z: f64| Point3::new(cx + r * u.cos(), cy + r * u.sin(), z);

    let v00 = topo.add_vertex(Vertex::new(pt(u0, z0), 1e-7));
    let v10 = topo.add_vertex(Vertex::new(pt(u1, z0), 1e-7));
    let v11 = topo.add_vertex(Vertex::new(pt(u1, z1), 1e-7));
    let v01 = topo.add_vertex(Vertex::new(pt(u0, z1), 1e-7));

    let circ_bot = Circle3D::new(Point3::new(cx, cy, z0), axis, r).unwrap();
    let circ_top = Circle3D::new(Point3::new(cx, cy, z1), axis, r).unwrap();

    // bottom arc v00 -> v10, right seam v10 -> v11, top arc v11 -> v01, left seam v01 -> v00
    let e_bot = topo.add_edge(Edge::new(v00, v10, EdgeCurve::Circle(circ_bot)));
    let e_right = topo.add_edge(Edge::new(v10, v11, EdgeCurve::Line));
    // Stored natively (counter-clockwise from u0 to u1) and traversed reversed.
    let e_top = topo.add_edge(Edge::new(v01, v11, EdgeCurve::Circle(circ_top)));
    let e_left = topo.add_edge(Edge::new(v01, v00, EdgeCurve::Line));

    let wire = Wire::new(
        vec![
            OrientedEdge::new(e_bot, true),
            OrientedEdge::new(e_right, true),
            OrientedEdge::new(e_top, false),
            OrientedEdge::new(e_left, true),
        ],
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);
    let surf = CylindricalSurface::new(center, axis, r).unwrap();
    let face_id = topo.add_face(Face::new(wid, vec![], FaceSurface::Cylinder(surf)));

    // Interior sample at the patch's parametric centre.
    let um = 0.5 * (u0 + u1);
    let zm = 0.5 * (z0 + z1);
    SubFace {
        face_id,
        source_face: face_id,
        classification: FaceClass::Unknown,
        rank,
        interior_point: Some(pt(um, zm)),
        interior_unclear: false,
    }
}

/// Build an angular patch of an axis-aligned (Z-axis) cone with `apex` at
/// `(0, 0, apex_z)`, given `half_angle`, spanning `[u0, u1]` over heights
/// `[z0, z1]` ABOVE the apex. The bottom/top rims are circles at the cone's
/// radius for each height.
#[allow(clippy::too_many_arguments)]
fn cone_patch(
    topo: &mut Topology,
    apex_z: f64,
    half_angle: f64,
    u0: f64,
    u1: f64,
    z0: f64,
    z1: f64,
    rank: Rank,
) -> SubFace {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::ConicalSurface;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let apex = Point3::new(0.0, 0.0, apex_z);
    let axis = Vec3::new(0.0, 0.0, 1.0);
    // Radius at height z above the apex: z * tan(half_angle) is wrong for this
    // parameterization; here radius = (axial distance) * cos(a)/sin(a) where the
    // axial distance from apex is (z - apex_z). cos/sin = cot(a).
    let cot = half_angle.cos() / half_angle.sin();
    let radius_at_z = |z: f64| (z - apex_z) * cot;
    let pt = |u: f64, z: f64| {
        let r = radius_at_z(z);
        Point3::new(r * u.cos(), r * u.sin(), z)
    };

    let v00 = topo.add_vertex(Vertex::new(pt(u0, z0), 1e-7));
    let v10 = topo.add_vertex(Vertex::new(pt(u1, z0), 1e-7));
    let v11 = topo.add_vertex(Vertex::new(pt(u1, z1), 1e-7));
    let v01 = topo.add_vertex(Vertex::new(pt(u0, z1), 1e-7));

    let circ_bot = Circle3D::new(Point3::new(0.0, 0.0, z0), axis, radius_at_z(z0)).unwrap();
    let circ_top = Circle3D::new(Point3::new(0.0, 0.0, z1), axis, radius_at_z(z1)).unwrap();

    let e_bot = topo.add_edge(Edge::new(v00, v10, EdgeCurve::Circle(circ_bot)));
    let e_right = topo.add_edge(Edge::new(v10, v11, EdgeCurve::Line));
    // Stored natively (counter-clockwise from u0 to u1) and traversed reversed.
    let e_top = topo.add_edge(Edge::new(v01, v11, EdgeCurve::Circle(circ_top)));
    let e_left = topo.add_edge(Edge::new(v01, v00, EdgeCurve::Line));

    let wire = Wire::new(
        vec![
            OrientedEdge::new(e_bot, true),
            OrientedEdge::new(e_right, true),
            OrientedEdge::new(e_top, false),
            OrientedEdge::new(e_left, true),
        ],
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);
    let surf = ConicalSurface::new(apex, axis, half_angle).unwrap();
    let face_id = topo.add_face(Face::new(wid, vec![], FaceSurface::Cone(surf)));

    let um = 0.5 * (u0 + u1);
    let zm = 0.5 * (z0 + z1);
    SubFace {
        face_id,
        source_face: face_id,
        classification: FaceClass::Unknown,
        rank,
        interior_point: Some(pt(um, zm)),
        interior_unclear: false,
    }
}

/// Two coaxial cone patches with the same apex and half-angle, an EIGHTH
/// contained in a QUARTER over the same height band, pair as a cross-rank SD
/// overlap (the cone analogue of the cylinder corner case) and keep the larger
/// quarter as the representative.
#[test]
fn coaxial_cone_eighth_in_quarter_pairs() {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
    let mut topo = Topology::new();
    let arena = GfaArena::new();
    let face_ranks: HashMap<FaceId, Rank> = HashMap::new();
    let tol = Tolerance::new();

    let half_angle = std::f64::consts::FRAC_PI_6; // 30°
    // Eighth and quarter on the same cone, same height band z in [2, 4].
    let eighth = cone_patch(
        &mut topo,
        0.0,
        half_angle,
        0.0,
        FRAC_PI_4,
        2.0,
        4.0,
        Rank::A,
    );
    let quarter = cone_patch(
        &mut topo,
        0.0,
        half_angle,
        0.0,
        FRAC_PI_2,
        2.0,
        4.0,
        Rank::B,
    );
    let sub_faces = vec![eighth, quarter];

    let result = detect_same_domain(&topo, &arena, &sub_faces, &face_ranks, tol);
    assert_eq!(
        result.pairs.len(),
        1,
        "coaxial cone eighth-in-quarter must form one cross-rank SD pair"
    );
    assert!(result.pairs[0].geometric_overlap);
    assert_eq!(
        result.pairs[0].representative, 1,
        "the larger quarter cone patch must be the representative"
    );
}

/// Two coaxial cone patches on disjoint height bands must NOT pair (the cone
/// analogue of the stacked-cylinder guard).
#[test]
fn coaxial_cone_disjoint_z_bands_do_not_pair() {
    use std::f64::consts::FRAC_PI_2;
    let mut topo = Topology::new();
    let arena = GfaArena::new();
    let face_ranks: HashMap<FaceId, Rank> = HashMap::new();
    let tol = Tolerance::new();

    let half_angle = std::f64::consts::FRAC_PI_6;
    let lower = cone_patch(
        &mut topo,
        0.0,
        half_angle,
        0.0,
        FRAC_PI_2,
        2.0,
        4.0,
        Rank::A,
    );
    let upper = cone_patch(
        &mut topo,
        0.0,
        half_angle,
        0.0,
        FRAC_PI_2,
        4.0,
        6.0,
        Rank::B,
    );
    let sub_faces = vec![lower, upper];

    let result = detect_same_domain(&topo, &arena, &sub_faces, &face_ranks, tol);
    assert!(
        result.pairs.is_empty() && result.within_rank_dups.is_empty(),
        "stacked cone patches on disjoint bands must not pair (got {} pairs)",
        result.pairs.len()
    );
}

/// Two coaxial same-radius cylinder patches that overlap in (θ, z) — a body's
/// angular EIGHTH contained in a lip's QUARTER over the same height band — are
/// paired as a cross-rank same-domain overlap, with the larger (quarter) kept
/// as the representative. This is the 3×3 stacking-lip corner case: the GFA
/// builder splits both operands at the shared rim (z = 16 here) so the body's
/// upper eighth and the lip's lower quarter share the SAME z-band, making the
/// eighth's (θ, z) rectangle a strict subset of the quarter's.
#[test]
fn coaxial_cylinder_eighth_in_quarter_pairs() {
    use std::f64::consts::FRAC_PI_4;
    let mut topo = Topology::new();
    let arena = GfaArena::new();
    let face_ranks: HashMap<FaceId, Rank> = HashMap::new();
    let tol = Tolerance::new();

    // Body upper eighth: u in [0, π/4], z in [13.3, 16].
    let eighth = cylinder_patch(
        &mut topo,
        0.0,
        0.0,
        3.75,
        0.0,
        FRAC_PI_4,
        13.3,
        16.0,
        Rank::A,
    );
    // Lip lower quarter: u in [0, π/2], z in [13.3, 16] (same band, wider arc).
    let quarter = cylinder_patch(
        &mut topo,
        0.0,
        0.0,
        3.75,
        0.0,
        2.0 * FRAC_PI_4,
        13.3,
        16.0,
        Rank::B,
    );
    let sub_faces = vec![eighth, quarter];

    let result = detect_same_domain(&topo, &arena, &sub_faces, &face_ranks, tol);
    assert_eq!(
        result.pairs.len(),
        1,
        "coaxial eighth-in-quarter must form one cross-rank SD pair"
    );
    let p = &result.pairs[0];
    assert!(
        p.geometric_overlap,
        "an overlap (not edge-set) pair must be flagged as a containment/overlap"
    );
    // The quarter (idx 1, rank B) is larger and must be the representative.
    assert_eq!(
        p.representative, 1,
        "the larger quarter patch must be the kept representative"
    );
}

/// A genuine PARTIAL overlap where the patches are offset in BOTH θ and z, so
/// their shared region is a small fraction of either, must NOT pair — the same
/// area-fraction guard the planar path uses against pairing faces that merely
/// abut along a sliver.
#[test]
fn coaxial_cylinder_thin_partial_overlap_does_not_pair() {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_8};
    let mut topo = Topology::new();
    let arena = GfaArena::new();
    let face_ranks: HashMap<FaceId, Rank> = HashMap::new();
    let tol = Tolerance::new();

    // Patch A: u in [0, π/4], z in [13.3, 16].
    let a = cylinder_patch(
        &mut topo,
        0.0,
        0.0,
        3.75,
        0.0,
        FRAC_PI_4,
        13.3,
        16.0,
        Rank::A,
    );
    // Patch B: u in [π/8, π/8+π/2], z in [14.85, 17.55] — offset in both axes,
    // so the shared region u∈[π/8,π/4] × z∈[14.85,16] is ~20% of A.
    let b = cylinder_patch(
        &mut topo,
        0.0,
        0.0,
        3.75,
        FRAC_PI_8,
        FRAC_PI_8 + FRAC_PI_2,
        14.85,
        17.55,
        Rank::B,
    );
    let sub_faces = vec![a, b];

    let result = detect_same_domain(&topo, &arena, &sub_faces, &face_ranks, tol);
    assert!(
        result.pairs.is_empty(),
        "a thin partial overlap (< 50% of the smaller patch) must not pair (got {} pairs)",
        result.pairs.len()
    );
}

/// Two coaxial same-radius cylinder patches on DISJOINT height bands (stacked,
/// touching only at one ring) must NOT be paired — they share a parametric
/// projection only at the touching z, not a 2D area. Guards the axial-reference
/// mis-pairing the (θ, axial) projection must avoid.
#[test]
fn coaxial_cylinder_disjoint_z_bands_do_not_pair() {
    use std::f64::consts::FRAC_PI_2;
    let mut topo = Topology::new();
    let arena = GfaArena::new();
    let face_ranks: HashMap<FaceId, Rank> = HashMap::new();
    let tol = Tolerance::new();

    // Lower patch z in [0, 10] and upper patch z in [10, 20], same angular span.
    let lower = cylinder_patch(
        &mut topo,
        0.0,
        0.0,
        3.75,
        0.0,
        FRAC_PI_2,
        0.0,
        10.0,
        Rank::A,
    );
    let upper = cylinder_patch(
        &mut topo,
        0.0,
        0.0,
        3.75,
        0.0,
        FRAC_PI_2,
        10.0,
        20.0,
        Rank::B,
    );
    let sub_faces = vec![lower, upper];

    let result = detect_same_domain(&topo, &arena, &sub_faces, &face_ranks, tol);
    assert!(
        result.pairs.is_empty() && result.within_rank_dups.is_empty(),
        "stacked patches on disjoint z-bands must not be same-domain (got {} pairs)",
        result.pairs.len()
    );
}

/// Two coaxial same-radius cylinder patches on OPPOSITE angular sides over the
/// same height band must NOT be paired — disjoint in θ, so no genuine 3D
/// overlap. Guards against the seam-wraparound shift aligning opposite sides.
#[test]
fn coaxial_cylinder_opposite_sides_do_not_pair() {
    use std::f64::consts::{FRAC_PI_4, PI};
    let mut topo = Topology::new();
    let arena = GfaArena::new();
    let face_ranks: HashMap<FaceId, Rank> = HashMap::new();
    let tol = Tolerance::new();

    // +X side: u in [0, π/4]; opposite (−X) side: u in [π, π + π/4].
    let near = cylinder_patch(
        &mut topo,
        0.0,
        0.0,
        3.75,
        0.0,
        FRAC_PI_4,
        0.0,
        10.0,
        Rank::A,
    );
    let far = cylinder_patch(
        &mut topo,
        0.0,
        0.0,
        3.75,
        PI,
        PI + FRAC_PI_4,
        0.0,
        10.0,
        Rank::B,
    );
    let sub_faces = vec![near, far];

    let result = detect_same_domain(&topo, &arena, &sub_faces, &face_ranks, tol);
    assert!(
        result.pairs.is_empty(),
        "opposite-side patches must not be same-domain (got {} pairs)",
        result.pairs.len()
    );
}

/// The two halves of a chord-split disc share BOTH vertices (chord + arc per
/// half): with endpoint-only edge sets they hash identically and one half was
/// silently marked a within-rank duplicate of the other (the mid-wall pad's
/// outside cap half dropped from the fuse). The curve-midpoint discriminator
/// must keep them distinct.
#[test]
fn chord_split_disc_halves_are_not_duplicates() {
    use brepkit_math::curves::Circle3D;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let mut topo = Topology::new();
    let circle =
        Circle3D::new(Point3::new(10.0, 10.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
    let plane = FaceSurface::Plane {
        normal: Vec3::new(0.0, 0.0, 1.0),
        d: 0.0,
    };
    let va = topo.add_vertex(Vertex::new(Point3::new(7.0, 10.0, 0.0), 1e-7));
    let vb = topo.add_vertex(Vertex::new(Point3::new(13.0, 10.0, 0.0), 1e-7));

    let half = |topo: &mut Topology, arc_fwd: bool| {
        let chord = topo.add_edge(Edge::new(va, vb, EdgeCurve::Line));
        let (s, e) = if arc_fwd { (vb, va) } else { (va, vb) };
        let arc = topo.add_edge(Edge::new(s, e, EdgeCurve::Circle(circle.clone())));
        let wire = topo.add_wire(
            Wire::new(
                vec![OrientedEdge::new(chord, true), OrientedEdge::new(arc, true)],
                true,
            )
            .unwrap(),
        );
        topo.add_face(Face::new(wire, vec![], plane.clone()))
    };
    let inside = half(&mut topo, true);
    let outside = half(&mut topo, false);

    let sub_faces = vec![
        SubFace {
            face_id: inside,
            source_face: inside,
            classification: FaceClass::Unknown,
            rank: Rank::B,
            interior_point: Some(Point3::new(10.0, 8.5, 0.0)),
            interior_unclear: false,
        },
        SubFace {
            face_id: outside,
            source_face: outside,
            classification: FaceClass::Unknown,
            rank: Rank::B,
            interior_point: Some(Point3::new(10.0, 11.5, 0.0)),
            interior_unclear: false,
        },
    ];
    let arena = GfaArena::new();
    let ranks: HashMap<FaceId, Rank> = HashMap::new();
    let result = detect_same_domain(&topo, &arena, &sub_faces, &ranks, Tolerance::new());
    assert!(
        result.within_rank_dups.is_empty(),
        "chord/arc co-endpoint halves must not conflate: {:?}",
        result
            .within_rank_dups
            .iter()
            .map(|d| (d.representative, d.duplicate))
            .collect::<Vec<_>>()
    );
    assert!(result.pairs.is_empty());
}

/// Outlines as the overlap test samples them: each edge's start and seven
/// more points along it.
fn sampled(corners: &[(f64, f64)]) -> Vec<brepkit_math::vec::Point2> {
    let n = corners.len();
    (0..n)
        .flat_map(|k| {
            let (a, b) = (corners[k], corners[(k + 1) % n]);
            (0..SD_EDGE_SAMPLES).map(move |s| {
                #[allow(clippy::cast_precision_loss)]
                let t = s as f64 / SD_EDGE_SAMPLES as f64;
                brepkit_math::vec::Point2::new(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
            })
        })
        .collect()
}

#[test]
fn convex_outlines_apart_reads_through_sampled_edges() {
    let tol = Tolerance::new().linear;
    let tri = sampled(&[(0.0, 0.0), (2.0, 0.0), (0.0, 2.0)]);
    // A neighbour across the hypotenuse touches only along it.
    let across = sampled(&[(2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]);
    assert!(convex_outlines_apart(&tri, &across, tol));
    // One sharing only a corner.
    let corner = sampled(&[(2.0, 0.0), (4.0, 0.0), (3.0, 1.0)]);
    assert!(convex_outlines_apart(&tri, &corner, tol));
    // Overlapping, or one inside the other, is never apart.
    let overlap = sampled(&[(0.5, 0.5), (3.0, 0.5), (0.5, 3.0)]);
    assert!(!convex_outlines_apart(&tri, &overlap, tol));
    let inside = sampled(&[(0.2, 0.2), (0.6, 0.2), (0.2, 0.6)]);
    assert!(!convex_outlines_apart(&tri, &inside, tol));
    // A sliver no wider than the tolerance lying on the shared edge could sit
    // inside its neighbour by the boundary-tolerant test, so it is left to it.
    let sliver = sampled(&[(0.0, 0.0), (2.0, 0.0), (1.0, tol * 0.5)]);
    assert!(!convex_outlines_apart(&tri, &sliver, tol));
    // A non-convex outline is left to the full test.
    let notch = sampled(&[(2.0, 0.0), (4.0, 0.0), (4.0, 2.0), (3.0, 0.5), (2.0, 2.0)]);
    assert!(!convex_outlines_apart(&tri, &notch, tol));
}

#[test]
fn convex_outlines_apart_keeps_a_shallow_apex() {
    // The apex sits 1e-6 above a 10000-long edge: an angle cutoff would drop
    // it, turning the outline into a rectangle that the thin slab inside the
    // apex's bump appears to clear.
    let tol = Tolerance::new().linear;
    let roof = sampled(&[
        (0.0, 0.0),
        (10000.0, 0.0),
        (10000.0, 1.0),
        (5000.0, 1.0 + 1e-6),
        (0.0, 1.0),
    ]);
    let slab = sampled(&[
        (4950.0, 1.0 + 4e-7),
        (5050.0, 1.0 + 4e-7),
        (5050.0, 1.0 + 6e-7),
        (4950.0, 1.0 + 6e-7),
    ]);
    assert!(!convex_outlines_apart(&roof, &slab, tol));
}

/// Squares side by side share no area; squares overlapping by a quarter of
/// their area, one inside the other, or two copies of a thin frame do,
/// whichever points of them are read. A thin frame among other tiles of one
/// cap is still apart from them.
#[test]
fn planar_regions_apart_reads_area_not_a_point() {
    use brepkit_topology::builder::make_planar_face;
    let square = |topo: &mut Topology, x: f64, y: f64, s: f64| {
        let p = |u: f64, v: f64| brepkit_math::vec::Point3::new(u, v, 0.0);
        make_planar_face(
            topo,
            &[p(x, y), p(x + s, y), p(x + s, y + s), p(x, y + s)],
            1e-7,
        )
        .unwrap()
    };
    let mut topo = Topology::new();
    let a = square(&mut topo, 0.0, 0.0, 2.0);
    let beside = square(&mut topo, 2.0, 0.0, 2.0);
    let overlapping = square(&mut topo, 1.0, 1.0, 2.0);
    let inside = square(&mut topo, 0.5, 0.5, 1.0);
    assert!(super::planar_regions_apart(&topo, a, beside));
    assert!(!super::planar_regions_apart(&topo, a, overlapping));
    assert!(!super::planar_regions_apart(&topo, a, inside));
    assert!(!super::planar_regions_apart(&topo, inside, a));
    // Two copies of a thin frame round a wide hole: no grid point lands on
    // the frame, so the copies are not read as apart.
    let frame = |topo: &mut Topology| {
        let p = |u: f64, v: f64| brepkit_math::vec::Point3::new(u, v, 0.0);
        let outer = make_polygon_wire(
            topo,
            &[p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0), p(0.0, 1.0)],
            1e-7,
        )
        .unwrap();
        let hole = make_polygon_wire(
            topo,
            &[p(0.01, 0.01), p(0.01, 0.99), p(0.99, 0.99), p(0.99, 0.01)],
            1e-7,
        )
        .unwrap();
        topo.add_face(brepkit_topology::face::Face::new(
            outer,
            vec![hole],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ))
    };
    let (f1, f2) = (frame(&mut topo), frame(&mut topo));
    assert!(!super::planar_regions_apart(&topo, f1, f2));
    // That thin frame as a tile of a cap split into a centre square, the
    // frame, and a frame round it: apart from both neighbours.
    let centre = square(&mut topo, 0.01, 0.01, 0.98);
    let surround = {
        let p = |u: f64, v: f64| brepkit_math::vec::Point3::new(u, v, 0.0);
        let outer = make_polygon_wire(
            &mut topo,
            &[p(-1.0, -1.0), p(2.0, -1.0), p(2.0, 2.0), p(-1.0, 2.0)],
            1e-7,
        )
        .unwrap();
        let hole = make_polygon_wire(
            &mut topo,
            &[p(0.0, 0.0), p(0.0, 1.0), p(1.0, 1.0), p(1.0, 0.0)],
            1e-7,
        )
        .unwrap();
        topo.add_face(brepkit_topology::face::Face::new(
            outer,
            vec![hole],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ))
    };
    assert!(super::planar_regions_apart(&topo, f1, centre));
    assert!(super::planar_regions_apart(&topo, centre, f1));
    assert!(super::planar_regions_apart(&topo, f1, surround));
    assert!(super::planar_regions_apart(&topo, surround, f1));
}

/// Two tiles sharing a curved boundary split differently: a half disc whose
/// arc is two edges, and the half annulus round it whose inner arc is one. The
/// coarser side's chords bulge over the finer side's, so only outlines dense
/// along the arc read the two as apart.
#[test]
fn planar_regions_apart_reads_a_shared_arc_split_differently() {
    use brepkit_math::curves::Circle3D;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::Face;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let mut topo = Topology::new();
    let up = Vec3::new(0.0, 0.0, 1.0);
    let o = Point3::new(0.0, 0.0, 0.0);
    let ring = |r: f64| EdgeCurve::Circle(Circle3D::new(o, up, r).unwrap());
    let v = |topo: &mut Topology, x: f64, y: f64| {
        topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7))
    };
    let (e1, w1, n1) = (
        v(&mut topo, 1.0, 0.0),
        v(&mut topo, -1.0, 0.0),
        v(&mut topo, 0.0, 1.0),
    );
    let (e2, w2) = (v(&mut topo, 2.0, 0.0), v(&mut topo, -2.0, 0.0));
    let half_a = topo.add_edge(Edge::new(e1, n1, ring(1.0)));
    let half_b = topo.add_edge(Edge::new(n1, w1, ring(1.0)));
    let diameter = topo.add_edge(Edge::new(w1, e1, EdgeCurve::Line));
    let inner = topo.add_edge(Edge::new(e1, w1, ring(1.0)));
    let outer = topo.add_edge(Edge::new(e2, w2, ring(2.0)));
    let right = topo.add_edge(Edge::new(e1, e2, EdgeCurve::Line));
    let left = topo.add_edge(Edge::new(w2, w1, EdgeCurve::Line));
    let plane = FaceSurface::Plane { normal: up, d: 0.0 };
    let disc_wire = Wire::new(
        vec![
            OrientedEdge::new(half_a, true),
            OrientedEdge::new(half_b, true),
            OrientedEdge::new(diameter, true),
        ],
        true,
    )
    .unwrap();
    let ring_wire = Wire::new(
        vec![
            OrientedEdge::new(right, true),
            OrientedEdge::new(outer, true),
            OrientedEdge::new(left, true),
            OrientedEdge::new(inner, false),
        ],
        true,
    )
    .unwrap();
    let disc_w = topo.add_wire(disc_wire);
    let ring_w = topo.add_wire(ring_wire);
    let disc = topo.add_face(Face::new(disc_w, vec![], plane.clone()));
    let annulus = topo.add_face(Face::new(ring_w, vec![], plane));
    assert!(super::planar_regions_apart(&topo, disc, annulus));
    assert!(super::planar_regions_apart(&topo, annulus, disc));
}

/// Two long narrow strips crossing in an X away from every probe: their
/// boundaries cross where both strips' material meets, so they overlap.
#[test]
fn planar_regions_apart_sees_strips_crossing_between_probes() {
    use brepkit_topology::builder::make_planar_face;
    let rect = |topo: &mut Topology, (x0, y0): (f64, f64), (x1, y1): (f64, f64)| {
        let p = |u: f64, v: f64| Point3::new(u, v, 0.0);
        make_planar_face(topo, &[p(x0, y0), p(x1, y0), p(x1, y1), p(x0, y1)], 1e-7).unwrap()
    };
    let mut topo = Topology::new();
    let along = rect(&mut topo, (-5.0, -0.05), (3.0, 0.05));
    let across = rect(&mut topo, (1.95, -5.0), (2.05, 3.0));
    assert!(!super::planar_regions_apart(&topo, along, across));
    assert!(!super::planar_regions_apart(&topo, across, along));
}

/// Two halves of a split cylinder meeting along a ruling are apart; a patch
/// overlapping another by a fifth of its area is not, though that overlap is
/// too thin for the pass to pair them.
#[test]
fn coaxial_patches_read_apart_only_when_they_share_no_area() {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_8};
    let mut topo = Topology::new();
    let tol = Tolerance::new();
    let a = cylinder_patch(
        &mut topo,
        0.0,
        0.0,
        3.75,
        0.0,
        FRAC_PI_4,
        13.3,
        16.0,
        Rank::A,
    );
    let half = cylinder_patch(
        &mut topo,
        0.0,
        0.0,
        3.75,
        FRAC_PI_4,
        FRAC_PI_2,
        13.3,
        16.0,
        Rank::A,
    );
    let partial = cylinder_patch(
        &mut topo,
        0.0,
        0.0,
        3.75,
        FRAC_PI_8,
        FRAC_PI_8 + FRAC_PI_2,
        14.85,
        17.55,
        Rank::A,
    );
    assert!(super::analytic_regions_apart(
        &topo,
        a.face_id,
        half.face_id,
        tol
    ));
    assert!(!super::analytic_regions_apart(
        &topo,
        a.face_id,
        partial.face_id,
        tol
    ));
}

/// A whole cylinder band between circle rims reads its axial interval; with
/// one rim an exact rational circle stored as NURBS, which samples cannot
/// prove level, it reads none.
#[test]
fn a_level_band_takes_circle_rims_only() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let z = Vec3::new(0.0, 0.0, 1.0);
    let cyl = brepkit_math::surfaces::CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z, 1.0)
        .unwrap();
    let band = |nurbs_rim: bool| {
        let mut topo = Topology::new();
        let (p0, p1) = (Point3::new(1.0, 0.0, 0.0), Point3::new(1.0, 0.0, 1.0));
        let (v0, v1) = (
            topo.add_vertex(Vertex::new(p0, 1e-7)),
            topo.add_vertex(Vertex::new(p1, 1e-7)),
        );
        let bottom = if nurbs_rim {
            let w = std::f64::consts::FRAC_1_SQRT_2;
            let corners = [
                (1.0, 0.0),
                (1.0, 1.0),
                (0.0, 1.0),
                (-1.0, 1.0),
                (-1.0, 0.0),
                (-1.0, -1.0),
                (0.0, -1.0),
                (1.0, -1.0),
                (1.0, 0.0),
            ];
            EdgeCurve::NurbsCurve(
                NurbsCurve::new(
                    2,
                    vec![
                        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
                    ],
                    corners
                        .iter()
                        .map(|&(x, y)| Point3::new(x, y, 0.0))
                        .collect(),
                    vec![1.0, w, 1.0, w, 1.0, w, 1.0, w, 1.0],
                )
                .unwrap(),
            )
        } else {
            EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, 0.0), z, 1.0).unwrap())
        };
        let top = EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, 1.0), z, 1.0).unwrap());
        let rim0 = topo.add_edge(Edge::new(v0, v0, bottom));
        let rim1 = topo.add_edge(Edge::new(v1, v1, top));
        let seam = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(rim0, true),
                    OrientedEdge::new(seam, true),
                    OrientedEdge::new(rim1, false),
                    OrientedEdge::new(seam, false),
                ],
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(cyl.clone())));
        level_band(
            &topo,
            face,
            &FaceSurface::Cylinder(cyl.clone()),
            Tolerance::new(),
        )
    };
    let (lo, hi) = band(false).expect("circle rims read level");
    assert!(
        lo.abs() < 1e-9 && (hi - 1.0).abs() < 1e-9,
        "interval {lo}..{hi}"
    );
    assert!(band(true).is_none());
}

/// A wall swept up `UP` from a cubic in the plane z = `z0`, `height` tall
/// (negative: swept down), the cubic run backwards when `backwards`, and
/// pushed `off` along y.
fn swept_wall(z0: f64, height: f64, backwards: bool, off: f64) -> FaceSurface {
    let mut row = [(0.0, 0.0), (10.0, -30.0), (50.0, -30.0), (60.0, 0.0)];
    if backwards {
        row.reverse();
    }
    let control_points = row
        .iter()
        .map(|&(x, y)| {
            vec![
                Point3::new(x, y + off, z0),
                Point3::new(x, y + off, z0 + height),
            ]
        })
        .collect();
    FaceSurface::Nurbs(
        brepkit_math::nurbs::surface::NurbsSurface::new(
            3,
            1,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            control_points,
            vec![vec![1.0, 1.0]; 4],
        )
        .unwrap(),
    )
}

#[test]
fn spline_walls_of_one_surface_are_same_domain() {
    let tol = Tolerance::new();
    let wall = swept_wall(0.0, 10.0, false, 0.0);
    // The same wall, taller and swept down from its top with its cubic run
    // the other way: another net, the same normal (both flips cancel).
    let down = swept_wall(12.0, -14.0, true, 0.0);
    assert_eq!(surfaces_same_domain(&wall, &down, tol), Some(true));
    // Swept up with the cubic backwards: the normal turns over.
    let back = swept_wall(-1.0, 12.0, true, 0.0);
    assert_eq!(surfaces_same_domain(&wall, &back, tol), Some(false));
    // A wall beside it, 1e-3 off, is another surface.
    let beside = swept_wall(0.0, 10.0, false, 1e-3);
    assert_eq!(surfaces_same_domain(&wall, &beside, tol), None);
}

/// The flat patch `(u, v, 0)` over the unit square.
fn flat_patch(x0: f64, x1: f64) -> brepkit_math::nurbs::surface::NurbsSurface {
    brepkit_math::nurbs::surface::NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![Point3::new(x0, 0.0, 0.0), Point3::new(x0, 1.0, 0.0)],
            vec![Point3::new(x1, 0.0, 0.0), Point3::new(x1, 1.0, 0.0)],
        ],
        vec![vec![1.0; 2]; 2],
    )
    .unwrap()
}

/// A wave `(u, v, u² - u + 3/16)` crosses the flat patch along `u = 1/4`
/// and `u = 3/4`, two lines of the test's sample grid. Its samples off the
/// flat patch lie outside the two patches' common box and are passed over,
/// so every sample left lies on the flat patch: the patches cross, they do
/// not lie on each other. A flat patch over part of the other does.
#[test]
fn a_patch_crossing_another_along_sample_lines_does_not_lie_on_it() {
    let flat = flat_patch(0.0, 1.0);
    let z = [3.0 / 16.0, -5.0 / 16.0, 3.0 / 16.0];
    let wave = brepkit_math::nurbs::surface::NurbsSurface::new(
        2,
        1,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        (0..3)
            .map(|i| {
                let x = 0.5 * f64::from(i);
                vec![
                    Point3::new(x, 0.0, z[i as usize]),
                    Point3::new(x, 1.0, z[i as usize]),
                ]
            })
            .collect(),
        vec![vec![1.0; 2]; 3],
    )
    .unwrap();
    for u in [0.25, 0.75] {
        assert!(wave.evaluate(u, 0.5).z().abs() < 1e-12);
    }
    let (bf, bw) = (flat.aabb(), wave.aabb());
    assert!(!nurbs_patch_lies_on(&flat, &wave, &bf, &bw));
    assert!(!nurbs_patch_lies_on(&wave, &flat, &bw, &bf));
    let part = flat_patch(0.2, 0.7);
    assert!(nurbs_patch_lies_on(&flat, &part, &bf, &part.aabb()));
}

/// A half of the unit circle's cylinder, `side` 1 the upper and -1 the
/// lower, one unit tall: the two halves of one closed wall.
fn half_cylinder(side: f64) -> brepkit_math::nurbs::surface::NurbsSurface {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let profile = [
        (1.0, 0.0, 1.0),
        (1.0, side, w),
        (0.0, side, 1.0),
        (-1.0, side, w),
        (-1.0, 0.0, 1.0),
    ];
    brepkit_math::nurbs::surface::NurbsSurface::new(
        2,
        1,
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        profile
            .iter()
            .map(|&(x, y, _)| vec![Point3::new(x, y, 0.0), Point3::new(x, y, 1.0)])
            .collect(),
        profile.iter().map(|&(_, _, w)| vec![w, w]).collect(),
    )
    .unwrap()
}

/// The two halves of a closed wall meet only along their two edges, where
/// the surfaces run on into each other: each holds the other's edge rows
/// and no cell of the grid, and the two lie on one surface.
#[test]
fn the_halves_of_a_closed_wall_lie_on_one_surface() {
    let (upper, lower) = (half_cylinder(1.0), half_cylinder(-1.0));
    let (bu, bl) = (upper.aabb(), lower.aabb());
    assert!(nurbs_patch_lies_on(&upper, &lower, &bu, &bl));
    assert!(nurbs_patch_lies_on(&lower, &upper, &bl, &bu));
}

/// Half of the wall over the ellipse of semi-axes 1 along x and `ry` along
/// y, one unit tall, `side` as in [`half_cylinder`]; `turned` runs its
/// section the other way round.
fn half_ellipse_wall(
    side: f64,
    ry: f64,
    turned: bool,
) -> brepkit_math::nurbs::surface::NurbsSurface {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let mut profile = [
        (1.0, 0.0, 1.0),
        (1.0, side * ry, w),
        (0.0, side * ry, 1.0),
        (-1.0, side * ry, w),
        (-1.0, 0.0, 1.0),
    ];
    if turned {
        profile.reverse();
    }
    brepkit_math::nurbs::surface::NurbsSurface::new(
        2,
        1,
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        profile
            .iter()
            .map(|&(x, y, _)| vec![Point3::new(x, y, 0.0), Point3::new(x, y, 1.0)])
            .collect(),
        profile.iter().map(|&(_, _, w)| vec![w, w]).collect(),
    )
    .unwrap()
}

/// The upper half of a circle's wall and the lower half of an ellipse's,
/// both through (±1, 0) and tangent there: they meet only along those two
/// lines, as the two halves of one wall do, but the ellipse curves four
/// times as tightly across them. They are two surfaces.
#[test]
fn halves_of_two_walls_tangent_along_their_seams_lie_on_no_one_surface() {
    let (upper, lower) = (half_cylinder(1.0), half_ellipse_wall(-1.0, 0.5, false));
    let (bu, bl) = (upper.aabb(), lower.aabb());
    assert!(!nurbs_patch_lies_on(&upper, &lower, &bu, &bl));
    assert!(!nurbs_patch_lies_on(&lower, &upper, &bl, &bu));
}

/// The polynomial with these roots, as its coefficients from the constant up.
fn from_roots(roots: &[f64]) -> Vec<f64> {
    let mut c = vec![1.0];
    for &r in roots {
        let mut next = vec![0.0; c.len() + 1];
        for (i, &a) in c.iter().enumerate() {
            next[i + 1] += a;
            next[i] -= r * a;
        }
        c = next;
    }
    c
}

fn binomial(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |acc, i| {
        #[allow(clippy::cast_precision_loss)]
        let (n, i) = (n as f64, i as f64);
        acc * (n - i) / (i + 1.0)
    })
}

/// The sheet `(x, y, f(x))` over `x` in `[0, x1]` and `y` in `[0, 1]`, `f`
/// given by its coefficients from the constant up: one Bezier span across,
/// straight along `y`.
fn polynomial_sheet(f: &[f64], x1: f64) -> brepkit_math::nurbs::surface::NurbsSurface {
    let d = f.len() - 1;
    // f(x1 s) in powers of s, then in the Bernstein basis of degree d.
    let c: Vec<f64> = f
        .iter()
        .enumerate()
        .map(|(i, &a)| a * x1.powi(i32::try_from(i).unwrap()))
        .collect();
    let z: Vec<f64> = (0..=d)
        .map(|k| {
            (0..=k)
                .map(|i| binomial(k, i) / binomial(d, i) * c[i])
                .sum()
        })
        .collect();
    let mut knots = vec![0.0; d + 1];
    knots.extend(vec![1.0; d + 1]);
    brepkit_math::nurbs::surface::NurbsSurface::new(
        d,
        1,
        knots,
        vec![0.0, 0.0, 1.0, 1.0],
        (0..=d)
            .map(|k| {
                #[allow(clippy::cast_precision_loss)]
                let x = x1 * k as f64 / d as f64;
                vec![Point3::new(x, 0.0, z[k]), Point3::new(x, 1.0, z[k])]
            })
            .collect(),
        vec![vec![1.0; 2]; d + 1],
    )
    .unwrap()
}

/// A flat patch and a sheet tangent to it along both of its edges that
/// crosses it in between, off the sample grid's lines: the sheet
/// `u²(1 - u)²(u - 0.3)(u - 0.7)` over the unit square, and
/// `x²(x - 1.1)(x - 2)²` over `[0, 2]`. Each holds only the other's edge
/// rows, yet they cross: neither lies on the other.
#[test]
fn a_sheet_tangent_along_its_edges_and_crossing_between_does_not_lie_on_a_flat_patch() {
    let cases: [(&[f64], f64); 2] = [
        (&[0.0, 0.0, 1.0, 1.0, 0.3, 0.7], 1.0),
        (&[0.0, 0.0, 1.1, 2.0, 2.0], 2.0),
    ];
    for (roots, x1) in cases {
        let flat = flat_patch(0.0, x1);
        let sheet = polynomial_sheet(&from_roots(roots), x1);
        for &r in roots {
            assert!(sheet.evaluate(r / x1, 0.5).z().abs() < 1e-12);
        }
        assert!(sheet.evaluate(0.5, 0.5).z().abs() > 1e-3);
        let (bf, bs) = (flat.aabb(), sheet.aabb());
        assert!(!nurbs_patch_lies_on(&flat, &sheet, &bf, &bs), "{roots:?}");
        assert!(!nurbs_patch_lies_on(&sheet, &flat, &bs, &bf), "{roots:?}");
    }
}

/// The two halves of a closed wall meet only along their two edges and
/// share no area: whichever way each one's normal runs, they are no
/// same-domain pair.
#[test]
fn the_halves_of_a_closed_wall_are_no_same_domain_pair() {
    let tol = Tolerance::new();
    let upper = FaceSurface::Nurbs(half_cylinder(1.0));
    for lower in [half_cylinder(-1.0), half_ellipse_wall(-1.0, 1.0, true)] {
        let lower = FaceSurface::Nurbs(lower);
        assert_eq!(surfaces_same_domain(&upper, &lower, tol), None);
        assert_eq!(surfaces_same_domain(&lower, &upper, tol), None);
    }
}

/// Four coplanar plates in a row, each overlapping only the next, alternate
/// between the operands. The pair stands for the first and the last, which no
/// overlap compared: their orientation is read on the faces themselves.
#[test]
fn a_pair_joined_through_a_chain_reads_its_own_orientation() {
    for (flipped, expected) in [(false, true), (true, false)] {
        let mut topo = Topology::new();
        let mut plate = |k: u32, rank: Rank| {
            let x = f64::from(k) * 2.0;
            let centre = Point3::new(x + 2.5, 2.0, 0.0);
            let sf = rect_sub_face(&mut topo, x, x + 5.0, 0.0, 4.0, rank, centre);
            let turned = flipped && rank == Rank::B;
            topo.face_mut(sf.face_id).unwrap().set_reversed(turned);
            sf
        };
        let sub_faces = vec![
            plate(0, Rank::A),
            plate(2, Rank::A),
            plate(3, Rank::B),
            plate(1, Rank::B),
        ];
        let result = detect_same_domain(
            &topo,
            &GfaArena::new(),
            &sub_faces,
            &HashMap::new(),
            Tolerance::new(),
        );
        assert_eq!(result.pairs.len(), 1, "flipped {flipped}");
        let pair = &result.pairs[0];
        assert_eq!((pair.idx_a, pair.idx_b), (0, 2), "flipped {flipped}");
        assert_eq!(pair.same_orientation, expected, "flipped {flipped}");
    }
}
