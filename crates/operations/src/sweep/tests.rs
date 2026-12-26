#![allow(clippy::unwrap_used)]

use brepkit_math::madd::Madd;
use std::collections::HashMap;

use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::edge::Edge;
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::test_utils::make_unit_square_face;
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire};

use super::*;

/// Helper: create a straight-line NURBS path from origin along +Z by `length`.
fn straight_z_path(length: f64) -> NurbsCurve {
    NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, length)],
        vec![1.0, 1.0],
    )
    .unwrap()
}

/// Helper: create a quarter-circle NURBS path in the XZ plane.
fn quarter_circle_xz_path(radius: f64) -> NurbsCurve {
    let w = std::f64::consts::FRAC_1_SQRT_2;
    NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(radius, 0.0, 0.0),
            Point3::new(radius, 0.0, radius),
        ],
        vec![1.0, w, 1.0],
    )
    .unwrap()
}

/// Helper: a `size`×`size` square profile face centered at the origin in
/// the XY plane (normal +Z).
fn make_square(topo: &mut Topology, size: f64) -> FaceId {
    let hs = size / 2.0;
    let t = 1e-7;
    let v0 = topo.add_vertex(Vertex::new(Point3::new(-hs, -hs, 0.0), t));
    let v1 = topo.add_vertex(Vertex::new(Point3::new(hs, -hs, 0.0), t));
    let v2 = topo.add_vertex(Vertex::new(Point3::new(hs, hs, 0.0), t));
    let v3 = topo.add_vertex(Vertex::new(Point3::new(-hs, hs, 0.0), t));
    let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
    let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
    let e2 = topo.add_edge(Edge::new(v2, v3, EdgeCurve::Line));
    let e3 = topo.add_edge(Edge::new(v3, v0, EdgeCurve::Line));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(e0, true),
            OrientedEdge::new(e1, true),
            OrientedEdge::new(e2, true),
            OrientedEdge::new(e3, true),
        ],
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);
    topo.add_face(Face::new(
        wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ))
}

#[test]
fn multi_section_sweep_line_spine_tapered_volume() {
    let mut topo = Topology::new();
    let big = make_square(&mut topo, 10.0);
    let small = make_square(&mut topo, 6.0);
    let spine = straight_z_path(20.0);

    let solid = multi_section_sweep(&mut topo, &spine, &[(big, 0.0), (small, 1.0)], true).unwrap();
    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();

    // Frustum between a 10×10 and 6×6 square over height 20 lies strictly
    // between the two straight-prism volumes (6²·20 = 720 and 10²·20 = 2000).
    assert!(
        vol > 720.0 && vol < 2000.0,
        "expected tapered volume, got {vol}"
    );
}

#[test]
fn multi_section_sweep_curved_spine_positive_volume() {
    let mut topo = Topology::new();
    // Three sections so the loft follows the quarter-circle spine; the RMF
    // keeps each profile perpendicular and twist-free.
    let a = make_square(&mut topo, 4.0);
    let b = make_square(&mut topo, 4.0);
    let c = make_square(&mut topo, 4.0);
    let spine = quarter_circle_xz_path(20.0);

    let solid =
        multi_section_sweep(&mut topo, &spine, &[(a, 0.0), (b, 0.5), (c, 1.0)], true).unwrap();
    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        vol > 0.0,
        "curved-spine multi-section sweep volume, got {vol}"
    );
}

#[test]
fn multi_section_sweep_rejects_single_section() {
    let mut topo = Topology::new();
    let only = make_square(&mut topo, 4.0);
    let spine = straight_z_path(10.0);
    assert!(multi_section_sweep(&mut topo, &spine, &[(only, 0.0)], true).is_err());
}

#[test]
fn multi_section_sweep_rejects_out_of_range_param() {
    let mut topo = Topology::new();
    let a = make_square(&mut topo, 4.0);
    let b = make_square(&mut topo, 4.0);
    let spine = straight_z_path(10.0);
    assert!(multi_section_sweep(&mut topo, &spine, &[(a, 0.0), (b, 1.5)], true).is_err());
}

#[test]
fn multi_section_sweep_unsorted_params_match_sorted() {
    // Placement sorts by parameter, so input order must not change the result.
    let mut t1 = Topology::new();
    let (a1, b1) = (make_square(&mut t1, 10.0), make_square(&mut t1, 4.0));
    let s1 = multi_section_sweep(
        &mut t1,
        &straight_z_path(20.0),
        &[(a1, 0.0), (b1, 1.0)],
        true,
    )
    .unwrap();
    let v_sorted = crate::measure::solid_volume(&t1, s1, 0.1).unwrap();

    let mut t2 = Topology::new();
    let (a2, b2) = (make_square(&mut t2, 10.0), make_square(&mut t2, 4.0));
    let s2 = multi_section_sweep(
        &mut t2,
        &straight_z_path(20.0),
        &[(b2, 1.0), (a2, 0.0)],
        true,
    )
    .unwrap();
    let v_unsorted = crate::measure::solid_volume(&t2, s2, 0.1).unwrap();

    assert!(
        (v_sorted - v_unsorted).abs() < 1e-6,
        "{v_sorted} vs {v_unsorted}"
    );
}

#[test]
fn profile_to_frame_matrix_is_proper_rotation() {
    // The placement must be a proper rotation (det +1), never a reflection,
    // or asymmetric profiles would be mirrored.
    let mut topo = Topology::new();
    let face = make_square(&mut topo, 4.0);
    let tangent = Vec3::new(1.0, 1.0, 1.0).normalize().unwrap();
    let up = orthogonalize(Vec3::new(0.0, 0.0, 1.0), tangent);
    let frame = Frame {
        origin: Point3::new(5.0, 6.0, 7.0),
        tangent,
        up,
        right: tangent.cross(up),
    };
    let m = profile_to_frame_matrix(&topo, face, &frame).unwrap();
    let r = &m.0;
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    assert!(
        (det - 1.0).abs() < 1e-9,
        "rotation det should be +1, got {det}"
    );
}

/// Helper: a `2*hx`×`2*hy` rectangle profile at the origin in the XY plane.
fn make_rect(topo: &mut Topology, hx: f64, hy: f64) -> FaceId {
    let t = 1e-7;
    let v0 = topo.add_vertex(Vertex::new(Point3::new(-hx, -hy, 0.0), t));
    let v1 = topo.add_vertex(Vertex::new(Point3::new(hx, -hy, 0.0), t));
    let v2 = topo.add_vertex(Vertex::new(Point3::new(hx, hy, 0.0), t));
    let v3 = topo.add_vertex(Vertex::new(Point3::new(-hx, hy, 0.0), t));
    let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
    let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
    let e2 = topo.add_edge(Edge::new(v2, v3, EdgeCurve::Line));
    let e3 = topo.add_edge(Edge::new(v3, v0, EdgeCurve::Line));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(e0, true),
            OrientedEdge::new(e1, true),
            OrientedEdge::new(e2, true),
            OrientedEdge::new(e3, true),
        ],
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);
    topo.add_face(Face::new(
        wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ))
}

/// Helper: a degree-1 guide curve from `(x0,y0,0)` to `(x1,y1,10)`.
fn guide_line(x0: f64, y0: f64, x1: f64, y1: f64) -> NurbsCurve {
    NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![Point3::new(x0, y0, 0.0), Point3::new(x1, y1, 10.0)],
        vec![1.0, 1.0],
    )
    .unwrap()
}

#[test]
fn sweep_guided_produces_valid_solid() {
    let mut topo = Topology::new();
    let profile = make_square(&mut topo, 4.0);
    let spine = straight_z_path(10.0);
    let aux = guide_line(10.0, 0.0, 10.0, 0.0);
    let solid = sweep_guided(&mut topo, profile, &spine, aux).unwrap();
    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(vol > 0.0, "guided sweep volume, got {vol}");
}

#[test]
fn sweep_guided_rotating_aux_rolls_profile() {
    // A wide rectangle swept straight stays flat in Y. A guide that rotates
    // from +X to +Y over the sweep rolls the rectangle 90°, sweeping its
    // wide axis into Y — so the Y-extent grows far beyond the flat case.
    let mut t_plain = Topology::new();
    let p_plain = make_rect(&mut t_plain, 8.0, 1.0);
    let s_plain = sweep_with_options(
        &mut t_plain,
        p_plain,
        &straight_z_path(10.0),
        &SweepOptions::default(),
    )
    .unwrap();
    let bb_plain = crate::measure::solid_bounding_box(&t_plain, s_plain).unwrap();
    let y_plain = bb_plain.max.y() - bb_plain.min.y();

    let mut t_guided = Topology::new();
    let p_guided = make_rect(&mut t_guided, 8.0, 1.0);
    let aux = guide_line(30.0, 0.0, 0.0, 30.0);
    let s_guided = sweep_guided(&mut t_guided, p_guided, &straight_z_path(10.0), aux).unwrap();
    let bb_guided = crate::measure::solid_bounding_box(&t_guided, s_guided).unwrap();
    let y_guided = bb_guided.max.y() - bb_guided.min.y();

    assert!(
        y_plain < 4.0,
        "plain sweep keeps the rectangle flat in Y, got {y_plain}"
    );
    assert!(
        y_guided > 8.0,
        "the rotating guide should roll the wide axis into Y, got {y_guided}"
    );
}

#[test]
fn sweep_guided_handles_guide_meeting_spine() {
    // The guide starts coincident with the spine (up undefined at t=0) then
    // diverges — frame continuity must still yield a valid finite solid.
    let mut topo = Topology::new();
    let profile = make_square(&mut topo, 3.0);
    let spine = straight_z_path(10.0);
    let aux = guide_line(0.0, 0.0, 10.0, 0.0);
    let solid = sweep_guided(&mut topo, profile, &spine, aux).unwrap();
    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        vol > 0.0 && vol.is_finite(),
        "guide-meets-spine should still yield a valid solid, got {vol}"
    );
}

#[test]
fn sweep_circle_along_straight_line_is_exact_cylinder() {
    // gh #965: sweeping a circle along a straight spine must produce an exact
    // cylinder (π·r²·L), not an inscribed polygonal prism (~2% low). The
    // straight-sweep fast path delegates to extrude, which builds a true
    // cylinder side face.
    use brepkit_math::vec::Vec3;
    use brepkit_topology::builder::make_circle_edge;
    use brepkit_topology::face::Face;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let tol = 1e-7;
    let mut topo = Topology::new();
    let circle = make_circle_edge(
        &mut topo,
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        2.0,
        tol,
    )
    .unwrap();
    let wid = topo.add_wire(Wire::new(vec![OrientedEdge::new(circle, true)], true).unwrap());
    let profile = topo.add_face(Face::new(
        wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let path = straight_z_path(20.0);

    let solid = sweep(&mut topo, profile, &path).unwrap();

    let vol = crate::measure::solid_volume(&topo, solid, 0.01).unwrap();
    let expected = std::f64::consts::PI * 4.0 * 20.0;
    assert!(
        (vol - expected).abs() / expected < 1e-6,
        "expected exact cylinder volume {expected}, got {vol}"
    );
    assert!(
        crate::validate::validate_solid(&topo, solid)
            .unwrap()
            .is_valid()
    );
}

#[test]
fn sweep_square_along_line() {
    // A straight perpendicular sweep is a prism: a unit square swept along a
    // length-2 line is a 1×1×2 box — 6 planar faces, volume 2 — built exactly
    // via the extrude fast path (not a faceted multi-ring solid).
    let mut topo = Topology::new();
    let face = make_unit_square_face(&mut topo);
    let path = straight_z_path(2.0);

    let solid = sweep(&mut topo, face, &path).unwrap();

    let solid_data = topo.solid(solid).unwrap();
    let shell = topo.shell(solid_data.outer_shell()).unwrap();

    assert_eq!(shell.faces().len(), 6, "a straight square sweep is a box");

    for &fid in shell.faces() {
        let f = topo.face(fid).unwrap();
        assert!(
            matches!(f.surface(), FaceSurface::Plane { .. }),
            "all box faces should be planar"
        );
    }

    let vol = crate::measure::solid_volume(&topo, solid, 0.01).unwrap();
    assert!(
        (vol - 2.0).abs() < 1e-9,
        "expected box volume 2.0, got {vol}"
    );
}

#[test]
fn sweep_square_along_quarter_circle() {
    let mut topo = Topology::new();
    let face = make_unit_square_face(&mut topo);
    let path = quarter_circle_xz_path(5.0);

    let solid = sweep(&mut topo, face, &path).unwrap();

    let solid_data = topo.solid(solid).unwrap();
    let shell = topo.shell(solid_data.outer_shell()).unwrap();

    // A side per edge on the edge's own curve, and two caps.
    assert_eq!(shell.faces().len(), 6);
    // Carried perpendicular to the path, the unit square holds its area
    // times the quarter circle's length.
    let volume = brepkit_check::properties::exact_solid_volume(&topo, solid)
        .unwrap()
        .unwrap();
    let want = 2.5 * std::f64::consts::PI;
    assert!(((volume - want) / want).abs() < 1e-6, "volume {volume}");

    // Verify manifold: every edge shared by exactly 2 faces.
    let mut edge_counts: HashMap<usize, usize> = HashMap::new();
    for &fid in shell.faces() {
        let f = topo.face(fid).unwrap();
        let wire = topo.wire(f.outer_wire()).unwrap();
        for oe in wire.edges() {
            *edge_counts.entry(oe.edge().index()).or_insert(0) += 1;
        }
    }
    for (&edge_idx, &count) in &edge_counts {
        assert_eq!(
            count, 2,
            "edge {edge_idx} shared by {count} faces, expected 2"
        );
    }
}

#[test]
fn sweep_insufficient_control_points_error() {
    let mut topo = Topology::new();
    let face = make_unit_square_face(&mut topo);

    // A path with only 1 control point is invalid.
    let path = NurbsCurve::new(
        0,
        vec![0.0, 1.0],
        vec![Point3::new(0.0, 0.0, 0.0)],
        vec![1.0],
    )
    .unwrap();

    let result = sweep(&mut topo, face, &path);
    assert!(result.is_err());
}

#[test]
fn sweep_zero_path_error() {
    let mut topo = Topology::new();
    let face = make_unit_square_face(&mut topo);

    // A path where start == end (zero length).
    let path = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![Point3::new(1.0, 2.0, 3.0), Point3::new(1.0, 2.0, 3.0)],
        vec![1.0, 1.0],
    )
    .unwrap();

    let result = sweep(&mut topo, face, &path);
    assert!(result.is_err());
}

#[test]
fn sweep_and_tessellate_roundtrip() {
    use crate::tessellate::tessellate;

    let mut topo = Topology::new();
    let face = make_unit_square_face(&mut topo);
    let path = quarter_circle_xz_path(5.0);

    let solid = sweep(&mut topo, face, &path).unwrap();

    let solid_data = topo.solid(solid).unwrap();
    let shell = topo.shell(solid_data.outer_shell()).unwrap();
    let tol = Tolerance::new();

    for &fid in shell.faces() {
        let mesh = tessellate(&topo, fid, 0.25).unwrap();
        assert!(!mesh.positions.is_empty());
        assert!(!mesh.indices.is_empty());
        assert_eq!(mesh.positions.len(), mesh.normals.len());

        for normal in &mesh.normals {
            let len = normal.length();
            assert!(
                tol.approx_eq(len, 1.0) || tol.approx_eq(len, 0.0),
                "normal length should be ~1.0, got {len}"
            );
        }
    }
}

#[test]
fn sweep_with_default_options_matches_basic() {
    let mut topo = Topology::new();
    let face = crate::primitives::make_box(&mut topo, 0.5, 0.5, 0.01).unwrap();
    let solid = topo.solid(face).unwrap();
    let shell = topo.shell(solid.outer_shell()).unwrap();
    let profile = shell.faces()[0];

    let path = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 5.0)],
        vec![1.0, 1.0],
    )
    .unwrap();

    let options = SweepOptions::default();
    let result = sweep_with_options(&mut topo, profile, &path, &options);
    assert!(result.is_ok());
}

#[test]
fn sweep_with_linear_scale() {
    let mut topo = Topology::new();
    let profile = make_unit_square_face(&mut topo);

    let path = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 5.0)],
        vec![1.0, 1.0],
    )
    .unwrap();

    let options = SweepOptions {
        scale_law: Some(Box::new(|t| 0.5f64.madd(-t, 1.0))), // taper from 1.0 to 0.5
        segments: 8,
        ..Default::default()
    };

    let result = sweep_with_options(&mut topo, profile, &path, &options).unwrap();

    let vol = crate::measure::solid_volume(&topo, result, 0.5).unwrap();
    assert!(vol > 0.0, "tapered sweep should have positive volume");
}

#[test]
fn sweep_fixed_contact_mode() {
    let mut topo = Topology::new();
    let profile = make_unit_square_face(&mut topo);

    let path = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 5.0)],
        vec![1.0, 1.0],
    )
    .unwrap();

    let options = SweepOptions {
        contact_mode: SweepContactMode::Fixed,
        ..Default::default()
    };

    let result = sweep_with_options(&mut topo, profile, &path, &options);
    assert!(result.is_ok());
}

#[test]
fn sweep_constant_normal_mode() {
    let mut topo = Topology::new();
    let profile = make_unit_square_face(&mut topo);

    let path = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 5.0)],
        vec![1.0, 1.0],
    )
    .unwrap();

    let options = SweepOptions {
        contact_mode: SweepContactMode::ConstantNormal(Vec3::new(0.0, 1.0, 0.0)),
        ..Default::default()
    };

    let result = sweep_with_options(&mut topo, profile, &path, &options);
    assert!(result.is_ok());
}

// ── Smooth sweep tests ──────────────────────────

#[test]
fn sweep_smooth_produces_nurbs_sides() {
    let mut topo = Topology::new();
    let profile = make_unit_square_face(&mut topo);
    let path = straight_z_path(2.0);

    let solid = sweep_smooth(&mut topo, profile, &path).unwrap();

    let s = topo.solid(solid).unwrap();
    let sh = topo.shell(s.outer_shell()).unwrap();

    // Should have N NURBS sides + 2 planar caps.
    let nurbs_count = sh
        .faces()
        .iter()
        .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Nurbs(_)))
        .count();

    assert!(
        nurbs_count > 0,
        "smooth sweep should produce NURBS side faces"
    );

    // Fewer faces than the basic sweep (N sides vs N*segments sides).
    let profile_edge_count = 4; // square has 4 edges
    let expected_face_count = profile_edge_count + 2; // N sides + 2 caps
    assert_eq!(
        sh.faces().len(),
        expected_face_count,
        "smooth sweep should have {expected_face_count} faces, got {}",
        sh.faces().len()
    );
}

#[test]
fn sweep_smooth_positive_volume() {
    let mut topo = Topology::new();
    let profile = make_unit_square_face(&mut topo);
    let path = straight_z_path(3.0);

    let solid = sweep_smooth(&mut topo, profile, &path).unwrap();

    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        vol > 0.0,
        "smooth sweep should have positive volume, got {vol}"
    );
}

#[test]
fn sweep_smooth_curved_path() {
    let mut topo = Topology::new();
    let profile = make_unit_square_face(&mut topo);
    let path = quarter_circle_xz_path(5.0);

    let solid = sweep_smooth(&mut topo, profile, &path).unwrap();

    let s = topo.solid(solid).unwrap();
    let sh = topo.shell(s.outer_shell()).unwrap();

    assert_eq!(
        sh.faces().len(),
        6,
        "smooth curved sweep should have 6 faces"
    );

    // A unit square swept along a quarter circle of radius 5: the swept volume
    // is ~ profile area (1) × arc length (π/2 × 5 ≈ 7.85). Before profile
    // auto-orientation the XY-plane profile was edge-on to the +X start tangent
    // and collapsed to a ~zero-volume ribbon that still satisfied `vol > 0`.
    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        vol > 7.0 && vol < 8.5,
        "curved smooth sweep volume should be ~7.85, got {vol}"
    );
}

/// Each rail is an iso-line of both side faces that share it, so every edge
/// of the smooth sweep lies on its faces, the solid is valid and closed, and
/// its volume is the profile area times the quarter arc (Pappus), to the
/// rails' interpolation.
#[test]
fn sweep_smooth_rails_lie_on_their_faces() {
    use brepkit_math::nurbs::projection::project_point_to_surface;
    use brepkit_topology::explorer::solid_faces;

    let mut topo = Topology::new();
    let profile = make_unit_square_face(&mut topo);
    let solid = sweep_smooth(&mut topo, profile, &quarter_circle_xz_path(5.0)).unwrap();
    let report = crate::validate::validate_solid(&topo, solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);

    for face_id in solid_faces(&topo, solid).unwrap() {
        let face = topo.face(face_id).unwrap();
        let FaceSurface::Nurbs(surface) = face.surface() else {
            continue;
        };
        for oe in topo.wire(face.outer_wire()).unwrap().edges() {
            let edge = topo.edge(oe.edge()).unwrap();
            let (start, end) = (
                topo.vertex(edge.start()).unwrap().point(),
                topo.vertex(edge.end()).unwrap().point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
            for k in 0..=16 {
                let t = t0 + (t1 - t0) * f64::from(k) / 16.0;
                let p = edge.curve().evaluate_with_endpoints(t, start, end);
                let on = project_point_to_surface(surface, p, 1e-12).unwrap();
                assert!(
                    on.distance < 1e-7,
                    "edge point {p:?} is {} off its face",
                    on.distance
                );
            }
        }
    }

    let pappus = std::f64::consts::FRAC_PI_2 * 5.0;
    let mesh = crate::tessellate::tessellate_solid(&topo, solid, 0.001).unwrap();
    assert!(crate::tessellate::is_watertight(&mesh));
    for volume in [
        crate::measure::solid_volume(&topo, solid, 0.001).unwrap(),
        crate::measure::oriented_solid_volume(&topo, solid, 0.001).unwrap(),
    ] {
        assert!(
            (volume - pappus).abs() < 1e-3 * pappus,
            "volume {volume}, Pappus {pappus}"
        );
    }
}

/// Helper: create a closed circular NURBS path (full circle in XZ plane).
///
/// Uses the XZ plane so that a profile in XY sweeps with full 3D extent
/// (the path tangent at t=0 is +Z, giving the profile extent in both
/// right(Y) and up(X) directions relative to the frame).
fn closed_circle_path(radius: f64) -> NurbsCurve {
    // Full circle as a rational quadratic NURBS with 9 control points.
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let r = radius;
    NurbsCurve::new(
        2,
        vec![
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ],
        vec![
            Point3::new(r, 0.0, 0.0),
            Point3::new(r, 0.0, r),
            Point3::new(0.0, 0.0, r),
            Point3::new(-r, 0.0, r),
            Point3::new(-r, 0.0, 0.0),
            Point3::new(-r, 0.0, -r),
            Point3::new(0.0, 0.0, -r),
            Point3::new(r, 0.0, -r),
            Point3::new(r, 0.0, 0.0),
        ],
        vec![1.0, w, 1.0, w, 1.0, w, 1.0, w, 1.0],
    )
    .unwrap()
}

#[test]
fn sweep_closed_circular_path() {
    // A square with one side on the axis of the circle turns into a
    // cylinder, whose top and bottom discs meet the axis at one vertex each.
    let mut topo = Topology::new();
    let profile = make_unit_square_face(&mut topo);
    let path = closed_circle_path(5.0);

    let solid = sweep(&mut topo, profile, &path).unwrap();

    let solid_data = topo.solid(solid).unwrap();
    let shell = topo.shell(solid_data.outer_shell()).unwrap();

    // No caps, and four walls along the path to each profile edge but the one
    // on the axis the path turns about, which sweeps none.
    assert_eq!(shell.faces().len(), 4 * 3);

    // Verify manifold: every edge shared by exactly 2 faces.
    let mut edge_counts: HashMap<usize, usize> = HashMap::new();
    for &fid in shell.faces() {
        let f = topo.face(fid).unwrap();
        let wire = topo.wire(f.outer_wire()).unwrap();
        for oe in wire.edges() {
            *edge_counts.entry(oe.edge().index()).or_insert(0) += 1;
        }
    }
    for (&edge_idx, &count) in &edge_counts {
        assert_eq!(
            count, 2,
            "edge {edge_idx} shared by {count} faces, expected 2 (manifold)"
        );
    }

    let report = crate::validate::validate_solid(&topo, solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!((vol - std::f64::consts::PI).abs() < 1e-6, "{vol}");
}

/// Helper: create a square face with a smaller square hole (inner wire).
fn make_square_face_with_hole(topo: &mut Topology) -> FaceId {
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let lin = Tolerance::new().linear;

    // Outer square: 2x2 centered at origin in XY plane
    let ov0 = topo.add_vertex(Vertex::new(Point3::new(-1.0, -1.0, 0.0), lin));
    let ov1 = topo.add_vertex(Vertex::new(Point3::new(1.0, -1.0, 0.0), lin));
    let ov2 = topo.add_vertex(Vertex::new(Point3::new(1.0, 1.0, 0.0), lin));
    let ov3 = topo.add_vertex(Vertex::new(Point3::new(-1.0, 1.0, 0.0), lin));

    let oe0 = topo.add_edge(Edge::new(ov0, ov1, EdgeCurve::Line));
    let oe1 = topo.add_edge(Edge::new(ov1, ov2, EdgeCurve::Line));
    let oe2 = topo.add_edge(Edge::new(ov2, ov3, EdgeCurve::Line));
    let oe3 = topo.add_edge(Edge::new(ov3, ov0, EdgeCurve::Line));

    let outer_wire = topo.add_wire(
        Wire::new(
            vec![
                OrientedEdge::new(oe0, true),
                OrientedEdge::new(oe1, true),
                OrientedEdge::new(oe2, true),
                OrientedEdge::new(oe3, true),
            ],
            true,
        )
        .unwrap(),
    );

    // Inner square: 0.5x0.5 centered at origin (hole)
    let iv0 = topo.add_vertex(Vertex::new(Point3::new(-0.25, -0.25, 0.0), lin));
    let iv1 = topo.add_vertex(Vertex::new(Point3::new(0.25, -0.25, 0.0), lin));
    let iv2 = topo.add_vertex(Vertex::new(Point3::new(0.25, 0.25, 0.0), lin));
    let iv3 = topo.add_vertex(Vertex::new(Point3::new(-0.25, 0.25, 0.0), lin));

    let ie0 = topo.add_edge(Edge::new(iv0, iv1, EdgeCurve::Line));
    let ie1 = topo.add_edge(Edge::new(iv1, iv2, EdgeCurve::Line));
    let ie2 = topo.add_edge(Edge::new(iv2, iv3, EdgeCurve::Line));
    let ie3 = topo.add_edge(Edge::new(iv3, iv0, EdgeCurve::Line));

    let inner_wire = topo.add_wire(
        Wire::new(
            vec![
                OrientedEdge::new(ie0, true),
                OrientedEdge::new(ie1, true),
                OrientedEdge::new(ie2, true),
                OrientedEdge::new(ie3, true),
            ],
            true,
        )
        .unwrap(),
    );

    topo.add_face(Face::new(
        outer_wire,
        vec![inner_wire],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ))
}

#[test]
fn sweep_closed_path_with_inner_hole() {
    // Sweeping a profile with inner holes along a closed path should not panic.
    let mut topo = Topology::new();
    let profile = make_square_face_with_hole(&mut topo);
    let path = closed_circle_path(5.0);

    let solid = sweep(&mut topo, profile, &path).unwrap();

    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        vol > 0.0,
        "closed sweep with inner hole should have positive volume, got {vol}"
    );
}

#[test]
fn sweep_smooth_closed_path() {
    let mut topo = Topology::new();
    let profile = make_unit_square_face(&mut topo);
    let path = closed_circle_path(5.0);

    let solid = sweep_smooth(&mut topo, profile, &path).unwrap();

    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        vol > 0.0,
        "smooth closed sweep should have positive volume, got {vol}"
    );
}

#[test]
fn sweep_cw_profile_produces_correct_solid() {
    let path = straight_z_path(3.0);
    crate::test_helpers::assert_cw_profile_produces_valid_solid(
        |topo, face| sweep(topo, face, &path).unwrap(),
        3.0,
        0.05,
    );
}

/// Translation invariance for CW-wound sweep.
#[test]
fn sweep_cw_profile_translation_invariant() {
    use brepkit_topology::test_utils::make_cw_unit_square_face;

    let mut topo1 = Topology::new();
    let face1 = make_cw_unit_square_face(&mut topo1);
    let path1 = straight_z_path(3.0);
    let solid1 = sweep(&mut topo1, face1, &path1).unwrap();
    let vol1 = crate::measure::solid_volume(&topo1, solid1, 0.1).unwrap();

    let mut topo2 = Topology::new();
    let face2 = make_cw_unit_square_face(&mut topo2);
    let path2 = straight_z_path(3.0);
    let solid2 = sweep(&mut topo2, face2, &path2).unwrap();
    crate::transform::transform_solid(
        &mut topo2,
        solid2,
        &brepkit_math::mat::Mat4::translation(1000.0, 1000.0, 1000.0),
    )
    .unwrap();
    let vol2 = crate::measure::solid_volume(&topo2, solid2, 0.1).unwrap();

    let rel_err = (vol1 - vol2).abs() / vol1.max(1e-12);
    assert!(
        rel_err < 0.01,
        "CW sweep volumes should match: origin={vol1}, translated={vol2}, \
             rel_err={rel_err:.2e}"
    );
}

/// Sweep a CW-wound profile along a NON-PARALLEL axis (X path, XY profile).
/// This exercises the `input_normal` negation fix — without it, the
/// `orthogonalize(input_normal, path_tangent)` up-hint is wrong and
/// the profile is flipped upside-down.
#[test]
fn sweep_cw_profile_nonparallel_axis() {
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::Face;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let mut topo = Topology::new();
    let tol_val = 1e-7;

    // CW rectangle 1×2 on XY plane: (0,0)→(0,2)→(1,2)→(1,0)
    let v0 = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), tol_val));
    let v1 = topo.add_vertex(Vertex::new(Point3::new(0.0, 2.0, 0.0), tol_val));
    let v2 = topo.add_vertex(Vertex::new(Point3::new(1.0, 2.0, 0.0), tol_val));
    let v3 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), tol_val));

    let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
    let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
    let e2 = topo.add_edge(Edge::new(v2, v3, EdgeCurve::Line));
    let e3 = topo.add_edge(Edge::new(v3, v0, EdgeCurve::Line));

    let wire = Wire::new(
        vec![
            OrientedEdge::new(e0, true),
            OrientedEdge::new(e1, true),
            OrientedEdge::new(e2, true),
            OrientedEdge::new(e3, true),
        ],
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);

    // CW winding → Newell normal = -Z
    let face = topo.add_face(Face::new(
        wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, -1.0),
            d: 0.0,
        },
    ));

    // Sweep along +Z (profile normal is perpendicular to path → up-hint matters)
    let path = straight_z_path(5.0);
    let solid = sweep(&mut topo, face, &path).unwrap();

    // Expected: 1×2×5 = 10.0
    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        (vol - 10.0).abs() < 0.5,
        "CW 1×2 rectangle swept along Z should produce volume ~10.0, got {vol}"
    );
}

// ── Miter sweep tests ──────────────────────────

/// Helper: create an L-shaped polyline path (two line segments with
/// a 90-degree turn).
fn l_shaped_path() -> NurbsCurve {
    // Degree-1 NURBS: (0,0,0)→(0,0,5)→(5,0,5). Path goes along +Z
    // then turns +X — perpendicular to the XY-plane unit square
    // profile so the swept cross-section has nonzero area.
    // Internal knot at t=0.5 creates a C0 kink.
    NurbsCurve::new(
        1,
        vec![0.0, 0.0, 0.5, 1.0, 1.0],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 5.0),
            Point3::new(5.0, 0.0, 5.0),
        ],
        vec![1.0, 1.0, 1.0],
    )
    .unwrap()
}

#[test]
fn detect_kinks_l_shaped_path() {
    let path = l_shaped_path();
    let kinks = detect_kinks(&path);
    assert_eq!(kinks.len(), 1, "L-shaped path should have one kink");
    assert!((kinks[0] - 0.5).abs() < 1e-6, "kink should be at t=0.5");
}

#[test]
fn detect_kinks_no_kinks_for_smooth_path() {
    // A smooth cubic NURBS with no internal knot multiplicity.
    let path = quarter_circle_xz_path(5.0);
    let kinks = detect_kinks(&path);
    assert!(kinks.is_empty(), "smooth path should have no kinks");
}

#[test]
fn detect_kinks_straight_line_no_kinks() {
    let path = straight_z_path(5.0);
    let kinks = detect_kinks(&path);
    assert!(kinks.is_empty(), "straight line should have no kinks");
}

#[test]
fn detect_kinks_collinear_polyline_no_kinks() {
    // A polyline with 3 collinear points — no tangent change.
    let path = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 0.5, 1.0, 1.0],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(5.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
        ],
        vec![1.0, 1.0, 1.0],
    )
    .unwrap();
    let kinks = detect_kinks(&path);
    assert!(kinks.is_empty(), "collinear polyline should have no kinks");
}

#[test]
fn sweep_miter_l_shaped_path() {
    let mut topo = Topology::new();
    let profile = make_unit_square_face(&mut topo);
    let path = l_shaped_path();

    let options = SweepOptions {
        corner_mode: SweepCornerMode::Miter,
        ..Default::default()
    };
    let solid = sweep_with_options(&mut topo, profile, &path, &options).unwrap();

    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        vol > 0.0,
        "miter sweep should have positive volume, got {vol}"
    );

    // Verify manifold: every edge shared by exactly 2 faces.
    let solid_data = topo.solid(solid).unwrap();
    let shell = topo.shell(solid_data.outer_shell()).unwrap();

    let mut edge_counts: HashMap<usize, usize> = HashMap::new();
    for &fid in shell.faces() {
        let f = topo.face(fid).unwrap();
        let wire = topo.wire(f.outer_wire()).unwrap();
        for oe in wire.edges() {
            *edge_counts.entry(oe.edge().index()).or_insert(0) += 1;
        }
    }
    for (&edge_idx, &count) in &edge_counts {
        assert_eq!(
            count, 2,
            "edge {edge_idx} shared by {count} faces, expected 2 (manifold)"
        );
    }
}

#[test]
fn sweep_miter_l_shaped_volume_correct() {
    // L-shaped path: (0,0,0)→(0,0,5)→(5,0,5) with 1×1 square profile.
    // With miter, the volume is two rectangular prisms joined at a 45-degree
    // miter plane. Each leg has length ~5, profile area ~1, so total is
    // roughly 10 (minus/plus the miter overlap which approximately cancels).
    let mut topo = Topology::new();
    let profile = make_unit_square_face(&mut topo);
    let path = l_shaped_path();

    let options = SweepOptions {
        corner_mode: SweepCornerMode::Miter,
        ..Default::default()
    };
    let solid = sweep_with_options(&mut topo, profile, &path, &options).unwrap();

    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();

    // Exact mitered volume: each leg is a prism cut by the bisector plane
    // x + z = 5 at the kink. The as-positioned profile (x, y in [0,1],
    // centroid offset 0.5 toward the inside of the bend) shortens each leg
    // by (centroid . n)/(n . t) = 0.5, so V = 10 - 2*0.5 = 9.
    let expected = 9.0;
    assert!(
        (vol - expected).abs() < 1e-6,
        "L-sweep mitered volume should be exactly {expected}, got {vol}"
    );
}

#[test]
fn sweep_miter_u_shaped_path() {
    // U-shaped path: 3 segments with 2 kinks, in ZX plane so
    // the XY-plane profile has nonzero cross-section area.
    let path = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 5.0),
            Point3::new(5.0, 0.0, 5.0),
            Point3::new(5.0, 0.0, 0.0),
        ],
        vec![1.0, 1.0, 1.0, 1.0],
    )
    .unwrap();

    let mut topo = Topology::new();
    let profile = make_unit_square_face(&mut topo);

    let options = SweepOptions {
        corner_mode: SweepCornerMode::Miter,
        ..Default::default()
    };
    let solid = sweep_with_options(&mut topo, profile, &path, &options).unwrap();

    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        vol > 0.0,
        "U-shaped miter sweep should have positive volume, got {vol}"
    );
}

#[test]
fn sweep_miter_fallback_smooth_on_no_kinks() {
    // Smooth path has no kinks — miter mode should fall back to smooth.
    let mut topo = Topology::new();
    let profile = make_unit_square_face(&mut topo);
    let path = straight_z_path(5.0);

    let options = SweepOptions {
        corner_mode: SweepCornerMode::Miter,
        ..Default::default()
    };
    let solid = sweep_with_options(&mut topo, profile, &path, &options).unwrap();

    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        (vol - 5.0).abs() < 1.0,
        "straight-path miter fallback should produce volume ~5.0, got {vol}"
    );
}

// ── densify_path_points (rectLipSweep non-square overshoot regression) ──

/// Sample a rounded-rectangle boundary the way `sweepAlongEdges` does: line
/// edges contribute only endpoints; corner arcs contribute interior samples.
/// This reproduces the under-sampled long-edge condition that made the global
/// interpolating path fit overshoot on non-square spines.
fn sparse_rounded_rect(half_x: f64, half_y: f64, r: f64) -> Vec<Point3> {
    let (cx, cy) = (half_x - r, half_y - r);
    let hp = std::f64::consts::FRAC_PI_2;
    let corners = [
        (cx, -cy, -hp, 0.0),
        (cx, cy, 0.0, hp),
        (-cx, cy, hp, std::f64::consts::PI),
        (-cx, -cy, std::f64::consts::PI, 3.0 * hp),
    ];
    let mut pts: Vec<Point3> = Vec::new();
    let push = |p: Point3, pts: &mut Vec<Point3>| {
        if pts.last().is_none_or(|l: &Point3| (*l - p).length() > 1e-7) {
            pts.push(p);
        }
    };
    for &(ccx, ccy, a0, a1) in &corners {
        for k in 0..=8 {
            let a = a0 + (a1 - a0) * f64::from(k) / 8.0;
            push(
                Point3::new(ccx + r * a.cos(), ccy + r * a.sin(), 0.0),
                &mut pts,
            );
        }
    }
    if let Some(first) = pts.first().copied() {
        push(first, &mut pts);
    }
    pts
}

fn path_x_extent(path: &NurbsCurve) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for k in 0..=400 {
        let x = path.evaluate(f64::from(k) / 400.0).x();
        lo = lo.min(x);
        hi = hi.max(x);
    }
    (lo, hi)
}

#[test]
fn densify_fixes_nonsquare_spine_overshoot() {
    use brepkit_math::nurbs::fitting::interpolate;

    // 42 x 126 rounded rect → half 21 x 63, r 3.75. Long edges (~118mm) are
    // sampled only at endpoints, so the raw fit overshoots far past x = ±21.
    let pts = sparse_rounded_rect(21.0, 63.0, 3.75);

    let raw = interpolate(&pts, 3).unwrap();
    let (_, raw_hi) = path_x_extent(&raw);
    assert!(
        raw_hi > 50.0,
        "expected the un-densified fit to overshoot (got x_max {raw_hi}); \
         if this no longer overshoots the regression guard is moot"
    );

    let dense = densify_path_points(&pts);
    let fixed = interpolate(&dense, 3).unwrap();
    let (fixed_lo, fixed_hi) = path_x_extent(&fixed);
    assert!(
        fixed_hi < 22.0 && fixed_lo > -22.0,
        "densified fit must stay near the true ±21 bound, got x[{fixed_lo:.2},{fixed_hi:.2}]"
    );
}

#[test]
fn densify_leaves_uniform_polyline_unchanged() {
    // Evenly spaced points: no gap exceeds the median multiple, so no inserts.
    let pts: Vec<Point3> = (0..10)
        .map(|i| Point3::new(f64::from(i), 0.0, 0.0))
        .collect();
    assert_eq!(densify_path_points(&pts).len(), pts.len());
}

#[test]
fn densify_short_input_is_identity() {
    let pts = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(10.0, 0.0, 0.0)];
    assert_eq!(densify_path_points(&pts), pts);
}

#[test]
fn sweep_planar_profile_caps_are_planar() {
    // Regression: a planar profile must still produce flat `Plane` caps. The
    // path is curved (but starts tangent +Z) so the general sweep runs — a
    // straight path short-circuits to extrude and skips the cap code under test.
    let mut topo = Topology::new();
    let profile = make_square(&mut topo, 2.0);
    let path = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 3.0),
            Point3::new(2.0, 0.0, 5.0),
        ],
        vec![1.0, 1.0, 1.0],
    )
    .unwrap();
    let solid = sweep(&mut topo, profile, &path).unwrap();
    let sh = topo
        .shell(topo.solid(solid).unwrap().outer_shell())
        .unwrap();
    // Each cap is the end section's plane, through the path's end and
    // normal to its tangent there.
    for t in [0.0, 1.0] {
        let end = path.evaluate(t);
        let tangent = path.tangent(t).unwrap();
        let capped = sh.faces().iter().any(|&fid| {
            matches!(topo.face(fid).unwrap().surface(), FaceSurface::Plane { normal, d }
                if (normal.dot(tangent).abs() - 1.0).abs() < 1e-9
                    && (normal.dot(Vec3::new(end.x(), end.y(), end.z())) - d).abs() < 1e-9)
        });
        assert!(capped, "no plane cap at t = {t}");
    }
}

#[test]
fn sweep_nonplanar_saddle_profile_is_valid_solid() {
    // A non-planar (saddle) profile swept along a straight path: previously
    // rejected by the planar-only gate, now closed with bilinear caps.
    let mut topo = Topology::new();
    let profile = crate::test_helpers::make_saddle_profile(&mut topo, 2.0);
    assert!(
        !topo.face(profile).unwrap().surface().is_planar(),
        "saddle profile must be a non-planar face"
    );
    let path = straight_z_path(6.0);
    let solid = sweep(&mut topo, profile, &path).unwrap();

    let sh = topo
        .shell(topo.solid(solid).unwrap().outer_shell())
        .unwrap();
    let nurbs_caps = sh
        .faces()
        .iter()
        .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Nurbs(_)))
        .count();
    assert_eq!(
        nurbs_caps, 2,
        "non-planar ring caps are bilinear NURBS fills"
    );

    assert!(
        crate::validate::validate_solid(&topo, solid)
            .unwrap()
            .is_valid(),
        "non-planar sweep must be a valid solid"
    );
    // ~4×4 cross-section over a length-6 path → ≈96; bilinear caps don't overfill.
    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        vol > 85.0 && vol < 110.0,
        "non-planar sweep volume out of expected range, got {vol}"
    );
}

#[test]
fn sweep_smooth_straight_path_exact_volume() {
    // Regression for the rail bug: sweep_smooth built per-face (duplicated)
    // straight rails and left the NURBS side faces with inward normals, giving a
    // non-manifold shell whose volume integrated to 1/3 of the true value. A
    // 2×2 square swept 6 along +Z is an exact 24-volume prism.
    let mut topo = Topology::new();
    let profile = make_square(&mut topo, 2.0);
    let solid = sweep_smooth(&mut topo, profile, &straight_z_path(6.0)).unwrap();

    assert!(
        crate::validate::validate_solid(&topo, solid)
            .unwrap()
            .is_valid(),
        "smooth sweep must be a valid (manifold) solid"
    );
    let vol = crate::measure::solid_volume(&topo, solid, 0.05).unwrap();
    assert!(
        (vol - 24.0).abs() / 24.0 < 0.01,
        "straight smooth-sweep prism volume should be 24, got {vol}"
    );
}

#[test]
fn sweep_smooth_gentle_curve_is_valid_with_sane_volume() {
    // A gently curved path (initial tangent +Z, bending toward +X): the shared
    // rails keep the shell manifold and the volume near the swept prism
    // (~profile area 4 × arc length ~6.3 ≈ 25), not 1/3 of it.
    let mut topo = Topology::new();
    let profile = make_square(&mut topo, 2.0);
    let path = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 3.0),
            Point3::new(1.5, 0.0, 6.0),
        ],
        vec![1.0, 1.0, 1.0],
    )
    .unwrap();
    let solid = sweep_smooth(&mut topo, profile, &path).unwrap();

    assert!(
        crate::validate::validate_solid(&topo, solid)
            .unwrap()
            .is_valid(),
        "curved smooth sweep must be a valid solid"
    );
    let vol = crate::measure::solid_volume(&topo, solid, 0.05).unwrap();
    assert!(
        vol > 24.0 && vol < 26.0,
        "gently curved smooth-sweep volume should be ~25, got {vol}"
    );
}

#[test]
fn sweep_edge_on_profile_is_auto_oriented() {
    // An XY-plane square (normal +Z) swept along a +X path is "edge-on": its
    // plane contains the path tangent. Before profile auto-orientation this
    // collapsed to a flat, zero-volume ribbon; now the profile's 2D shape is
    // placed perpendicular to the path, giving a proper 1×1×5 prism (volume 5).
    let mut topo = Topology::new();
    let profile = make_square(&mut topo, 1.0);
    let path = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(5.0, 0.0, 0.0)],
        vec![1.0, 1.0],
    )
    .unwrap();
    let solid = sweep(&mut topo, profile, &path).unwrap();
    assert!(
        crate::validate::validate_solid(&topo, solid)
            .unwrap()
            .is_valid(),
        "edge-on sweep must be a valid solid"
    );
    let vol = crate::measure::solid_volume(&topo, solid, 0.05).unwrap();
    assert!(
        (vol - 5.0).abs() / 5.0 < 0.02,
        "edge-on profile should sweep to a 1×1×5 prism (volume 5), got {vol}"
    );
}

#[test]
fn sweep_smooth_nonplanar_saddle_is_valid_solid() {
    // sweep_smooth previously gated non-planar profiles; with the rail fix,
    // auto-orientation, and boundary-fill caps it now sweeps them. A saddle
    // (~4×4) swept 6 along +Z is a prism of volume ~96 (the bilinear caps fill
    // the non-planar end rings).
    let mut topo = Topology::new();
    let profile = crate::test_helpers::make_saddle_profile(&mut topo, 2.0);
    assert!(!topo.face(profile).unwrap().surface().is_planar());
    let solid = sweep_smooth(&mut topo, profile, &straight_z_path(6.0)).unwrap();
    assert!(
        crate::validate::validate_solid(&topo, solid)
            .unwrap()
            .is_valid(),
        "non-planar smooth sweep must be a valid solid"
    );
    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        (vol - 96.0).abs() / 96.0 < 0.05,
        "non-planar smooth sweep volume should be ~96, got {vol}"
    );
}

#[test]
fn sweep_with_options_nonplanar_saddle_is_valid_solid() {
    let mut topo = Topology::new();
    let profile = crate::test_helpers::make_saddle_profile(&mut topo, 2.0);
    let solid = sweep_with_options(
        &mut topo,
        profile,
        &straight_z_path(6.0),
        &SweepOptions::default(),
    )
    .unwrap();
    assert!(
        crate::validate::validate_solid(&topo, solid)
            .unwrap()
            .is_valid(),
        "non-planar sweep_with_options must be a valid solid"
    );
    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        (vol - 96.0).abs() / 96.0 < 0.05,
        "non-planar sweep_with_options volume should be ~96, got {vol}"
    );
}

#[test]
fn multi_section_sweep_nonplanar_sections_is_valid_solid() {
    // multi_section places each section perpendicular to the spine and lofts
    // them; loft handles non-planar sections, so saddle sections now work
    // (previously gated by "multi-section sweep profiles must be planar").
    let mut topo = Topology::new();
    let a = crate::test_helpers::make_saddle_profile(&mut topo, 2.0);
    let b = crate::test_helpers::make_saddle_profile(&mut topo, 2.0);
    let solid = multi_section_sweep(
        &mut topo,
        &straight_z_path(6.0),
        &[(a, 0.0), (b, 1.0)],
        true,
    )
    .unwrap();
    assert!(
        crate::validate::validate_solid(&topo, solid)
            .unwrap()
            .is_valid(),
        "non-planar multi-section sweep must be a valid solid"
    );
    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(
        vol > 80.0 && vol < 110.0,
        "non-planar multi-section sweep volume should be ~96, got {vol}"
    );
}

/// Helper: an L-ish lip profile positioned AT a path point, the way brepjs
/// sketches a sweep profile on the plane through the spine start: 2D (u, v)
/// maps to `start + u*x_dir + v*z`, with `x_dir` pointing radially outward.
fn make_positioned_lip_profile(topo: &mut Topology, start: Point3, x_dir: Vec3) -> FaceId {
    let uv = [
        (-2.6, 0.0),
        (-1.9, 0.7),
        (-1.9, 2.5),
        (0.0, 4.4),
        (0.0, 0.0),
    ];
    let t = 1e-7;
    let z = Vec3::new(0.0, 0.0, 1.0);
    let verts: Vec<VertexId> = uv
        .iter()
        .map(|&(u, v)| topo.add_vertex(Vertex::new(start + x_dir * u + z * v, t)))
        .collect();
    let n = verts.len();
    let edges: Vec<_> = (0..n)
        .map(|i| topo.add_edge(Edge::new(verts[i], verts[(i + 1) % n], EdgeCurve::Line)))
        .collect();
    let wire = Wire::new(
        edges.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);
    let normal = x_dir.cross(z).normalize().unwrap();
    let d = normal.dot(Vec3::new(start.x(), start.y(), start.z()));
    topo.add_face(Face::new(wid, vec![], FaceSurface::Plane { normal, d }))
}

#[test]
fn sweep_keeps_offset_profile_position_on_straight_path() {
    // A profile away from the path must be swept from where it lies (the
    // reference-kernel pipe semantic), not re-centered onto the path start.
    let mut topo = Topology::new();
    let t = 1e-7;
    let v0 = topo.add_vertex(Vertex::new(Point3::new(5.0, 5.0, 0.0), t));
    let v1 = topo.add_vertex(Vertex::new(Point3::new(6.0, 5.0, 0.0), t));
    let v2 = topo.add_vertex(Vertex::new(Point3::new(6.0, 6.0, 0.0), t));
    let v3 = topo.add_vertex(Vertex::new(Point3::new(5.0, 6.0, 0.0), t));
    let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
    let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
    let e2 = topo.add_edge(Edge::new(v2, v3, EdgeCurve::Line));
    let e3 = topo.add_edge(Edge::new(v3, v0, EdgeCurve::Line));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(e0, true),
            OrientedEdge::new(e1, true),
            OrientedEdge::new(e2, true),
            OrientedEdge::new(e3, true),
        ],
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);
    let profile = topo.add_face(Face::new(
        wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let path = straight_z_path(2.0);

    let solid = sweep(&mut topo, profile, &path).unwrap();

    let bb = crate::measure::solid_bounding_box(&topo, solid).unwrap();
    assert!(
        (bb.min.x() - 5.0).abs() < 1e-9
            && (bb.max.x() - 6.0).abs() < 1e-9
            && (bb.min.y() - 5.0).abs() < 1e-9
            && (bb.max.y() - 6.0).abs() < 1e-9,
        "offset profile must stay at x,y in [5,6], got {bb:?}"
    );
    assert!(
        bb.min.z().abs() < 1e-9 && (bb.max.z() - 2.0).abs() < 1e-9,
        "prism must span z in [0,2], got {bb:?}"
    );
}

#[test]
fn sweep_closed_path_keeps_profile_position() {
    // The gridfinity stacking-lip construction: a profile sketched on the
    // plane through the spine start (v=0 at the spine's z, u extending
    // inward from the spine) swept along a closed loop. Re-centering the
    // profile's centroid onto the path start shifted the lip down by the
    // centroid height (~2.88) and pushed it radially outward; as-positioned
    // placement keeps the solid spanning exactly v in [0, 4.4].
    let mut topo = Topology::new();
    let radius = 42.0;

    // Closed circular-ish path through interpolated samples, starting at
    // (42, 0, 0) with tangent +Y, matching the sweepAlongEdges fitting path.
    let n_pts = 32;
    let mut pts: Vec<Point3> = (0..=n_pts)
        .map(|i| {
            let theta = std::f64::consts::TAU * f64::from(i) / f64::from(n_pts);
            Point3::new(radius * theta.cos(), radius * theta.sin(), 0.0)
        })
        .collect();
    // Exact closure.
    let last = pts.len() - 1;
    pts[last] = pts[0];
    let path = brepkit_math::nurbs::fitting::interpolate(&pts, 3).unwrap();

    let profile = make_positioned_lip_profile(
        &mut topo,
        Point3::new(radius, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
    );

    let solid = sweep(&mut topo, profile, &path).unwrap();

    let bb = crate::measure::solid_bounding_box(&topo, solid).unwrap();
    assert!(
        bb.min.z() > -0.05 && bb.min.z() < 0.05,
        "lip bottom must stay at the sketch plane z=0, got {}",
        bb.min.z()
    );
    assert!(
        (bb.max.z() - 4.4).abs() < 0.05,
        "lip top must reach the profile height 4.4, got {}",
        bb.max.z()
    );
    assert!(
        bb.max.x() < radius + 0.05,
        "profile extends inward from the spine, so x must not exceed the spine radius, got {}",
        bb.max.x()
    );
    assert!(
        crate::validate::validate_solid(&topo, solid)
            .unwrap()
            .is_valid(),
        "closed-path as-positioned sweep must be a valid solid"
    );
    // Pappus: profile area 6.8 × centroid circumference 2π·(42 − 1.41) ≈ 1735.
    let vol = crate::measure::solid_volume(&topo, solid, 0.05).unwrap();
    assert!(
        vol > 1500.0 && vol < 2000.0,
        "lip ring volume should be ~1735, got {vol}"
    );
}

/// Helper: rounded-rectangle spine edges (width x depth, corner radius r) in
/// the XY plane, CCW, starting mid-right-edge like brepjs's rounded rect.
/// Returns the ordered edge ids (4 lines + 4 arcs).
fn make_rounded_rect_spine(
    topo: &mut Topology,
    w: f64,
    d: f64,
    r: f64,
) -> Vec<brepkit_topology::edge::EdgeId> {
    use brepkit_math::curves::Circle3D;
    let hw = w / 2.0;
    let hd = d / 2.0;
    let cx = hw - r;
    let cy = hd - r;
    let t = 1e-7;
    let z = Vec3::new(0.0, 0.0, 1.0);
    let v = |topo: &mut Topology, x: f64, y: f64| {
        topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), t))
    };
    let v0 = v(topo, hw, -cy);
    let v1 = v(topo, hw, cy);
    let v2 = v(topo, cx, hd);
    let v3 = v(topo, -cx, hd);
    let v4 = v(topo, -hw, cy);
    let v5 = v(topo, -hw, -cy);
    let v6 = v(topo, -cx, -hd);
    let v7 = v(topo, cx, -hd);
    let arc = |topo: &mut Topology, a, b, ccx: f64, ccy: f64| {
        let circle = Circle3D::new(Point3::new(ccx, ccy, 0.0), z, r).unwrap();
        topo.add_edge(Edge::new(a, b, EdgeCurve::Circle(circle)))
    };
    vec![
        topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line)),
        arc(topo, v1, v2, cx, cy),
        topo.add_edge(Edge::new(v2, v3, EdgeCurve::Line)),
        arc(topo, v3, v4, -cx, cy),
        topo.add_edge(Edge::new(v4, v5, EdgeCurve::Line)),
        arc(topo, v5, v6, -cx, -cy),
        topo.add_edge(Edge::new(v6, v7, EdgeCurve::Line)),
        arc(topo, v7, v0, cx, -cy),
    ]
}

#[test]
fn analytic_spine_sweep_lip_ring_is_exact() {
    // The gridfinity stacking-lip: rounded-rect spine, all-line profile at the
    // spine start. The analytic path emits one exact face per profile edge per
    // segment: 5 edges x 8 segments = 40 faces (24 planes from the straight
    // runs and horizontal corner annuli, 8 cylinders, 8 cones), instead of the
    // fitted path's thousands of facet quads.
    let mut topo = Topology::new();
    let spine = make_rounded_rect_spine(&mut topo, 84.0, 84.0, 3.75);
    let profile = make_positioned_lip_profile(
        &mut topo,
        Point3::new(42.0, -38.25, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
    );

    let solid = crate::sweep::sweep_along_edges(&mut topo, profile, &spine).unwrap();

    let solid_data = topo.solid(solid).unwrap();
    let shell = topo.shell(solid_data.outer_shell()).unwrap();
    assert_eq!(
        shell.faces().len(),
        40,
        "5 profile edges x 8 spine segments"
    );

    let mut planes = 0;
    let mut cylinders = 0;
    let mut cones = 0;
    let mut other = 0;
    for &fid in shell.faces() {
        match topo.face(fid).unwrap().surface() {
            FaceSurface::Plane { .. } => planes += 1,
            FaceSurface::Cylinder(_) => cylinders += 1,
            FaceSurface::Cone(_) => cones += 1,
            _ => other += 1,
        }
    }
    assert_eq!(
        (planes, cylinders, cones, other),
        (24, 8, 8, 0),
        "surface mix must be exact analytic"
    );

    // Watertight: every edge used by exactly two faces.
    let mut edge_uses: HashMap<usize, usize> = HashMap::new();
    for &fid in shell.faces() {
        let f = topo.face(fid).unwrap();
        for oe in topo.wire(f.outer_wire()).unwrap().edges() {
            *edge_uses.entry(oe.edge().index()).or_insert(0) += 1;
        }
    }
    for (&e, &c) in &edge_uses {
        assert_eq!(c, 2, "edge {e} used {c} times");
    }

    assert!(
        crate::validate::validate_solid(&topo, solid)
            .unwrap()
            .is_valid(),
        "lip ring must be a valid solid"
    );

    // Pappus: straights contribute area x run length; each 90-degree corner
    // contributes area x arc length of the centroid path about its center.
    let uv = [
        (-2.6, 0.0),
        (-1.9, 0.7),
        (-1.9, 2.5),
        (0.0, 4.4),
        (0.0, 0.0),
    ];
    let n = uv.len();
    let mut a2: f64 = 0.0;
    let mut cx6: f64 = 0.0;
    for i in 0..n {
        let (x0, y0) = uv[i];
        let (x1, y1) = uv[(i + 1) % n];
        let cross = x0 * y1 - x1 * y0;
        a2 += cross;
        cx6 += (x0 + x1) * cross;
    }
    let area = (a2 / 2.0).abs();
    let centroid_u = cx6 / (3.0 * a2);
    let run = 84.0 - 2.0 * 3.75;
    let corner_radius_of_centroid = 3.75 + centroid_u;
    let expected =
        4.0 * area * run + 4.0 * area * (std::f64::consts::FRAC_PI_2 * corner_radius_of_centroid);

    let vol = crate::measure::solid_volume(&topo, solid, 0.01).unwrap();
    assert!(
        (vol - expected).abs() / expected < 1e-3,
        "lip ring volume: expected ~{expected}, got {vol}"
    );
}

#[test]
fn analytic_spine_sweep_handles_flipped_chain_edges() {
    // Edges stored end-to-start must be re-oriented by the chain extraction;
    // an unflipped line direction transports the ring backwards and silently
    // loses the analytic path.
    let mut topo = Topology::new();
    let spine = make_rounded_rect_spine(&mut topo, 84.0, 84.0, 3.75);
    // Flip the third segment (a line edge) in place: rebuild it end-to-start.
    let flipped = {
        let e = topo.edge(spine[2]).unwrap();
        let (a, b) = (e.start(), e.end());
        topo.add_edge(Edge::new(b, a, EdgeCurve::Line))
    };
    let mut edges = spine;
    edges[2] = flipped;
    let profile = make_positioned_lip_profile(
        &mut topo,
        Point3::new(42.0, -38.25, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
    );
    let solid = crate::sweep::sweep_along_edges(&mut topo, profile, &edges).unwrap();
    let solid_data = topo.solid(solid).unwrap();
    let shell = topo.shell(solid_data.outer_shell()).unwrap();
    assert_eq!(
        shell.faces().len(),
        40,
        "the analytic path must still fire with a flipped chain edge"
    );
}

#[test]
fn sweep_along_edges_open_chain_falls_back() {
    // An open chain is outside the analytic gate and must still sweep via the
    // fitted path.
    let mut topo = Topology::new();
    let t = 1e-7;
    let a = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), t));
    let b = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 10.0), t));
    let c = topo.add_vertex(Vertex::new(Point3::new(5.0, 0.0, 20.0), t));
    let e0 = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
    let e1 = topo.add_edge(Edge::new(b, c, EdgeCurve::Line));
    let profile = make_unit_square_face(&mut topo);
    let solid = crate::sweep::sweep_along_edges(&mut topo, profile, &[e0, e1]).unwrap();
    let vol = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    assert!(vol > 0.0, "fallback sweep must produce volume, got {vol}");
}

#[test]
fn analytic_lip_ring_fuses_onto_hollow_box() {
    // The full gridfinity-smoke chain, native: hollow rounded box + analytic
    // swept lip sitting on the rim (coincident-plane contact). With the
    // analytic sweep the fuse sees ~40 typed faces instead of ~2730 facet
    // quads. Volume must be the exact sum (contact, no overlap).
    let mut topo = Topology::new();

    // Hollow box: extrude the rounded rect, shell open at the top.
    let spine_for_face = make_rounded_rect_spine(&mut topo, 84.0, 84.0, 3.75);
    let base_wire = Wire::new(
        spine_for_face
            .iter()
            .map(|&e| OrientedEdge::new(e, true))
            .collect(),
        true,
    )
    .unwrap();
    let base_wid = topo.add_wire(base_wire);
    let base_face = topo.add_face(Face::new(
        base_wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let box_solid =
        crate::extrude::extrude(&mut topo, base_face, Vec3::new(0.0, 0.0, 1.0), 21.0).unwrap();
    let top_faces: Vec<FaceId> = {
        let s = topo.solid(box_solid).unwrap();
        let sh = topo.shell(s.outer_shell()).unwrap();
        sh.faces()
            .iter()
            .copied()
            .filter(|&fid| {
                matches!(
                    topo.face(fid).unwrap().surface(),
                    FaceSurface::Plane { normal, d }
                        if normal.z() > 0.99 && (*d - 21.0).abs() < 1e-6
                )
            })
            .collect()
    };
    assert_eq!(top_faces.len(), 1, "one top cap expected");
    let hollow = crate::shell_op::shell(&mut topo, box_solid, 1.2, &top_faces).unwrap();
    let hollow_vol = crate::measure::solid_volume(&topo, hollow, 0.01).unwrap();

    // Analytic lip on the rim: spine at z=0, profile sketched at z=21. The
    // profile is inset 0.25 from the outer wall so the fuse's coincidences are
    // limited to the coplanar bottom-on-rim contact: the EXACT configuration
    // (outer walls and corner cylinders coincident too) nondeterministically
    // falls to the mesh fallback and is pinned as an ignored ready-repro
    // below.
    let spine = make_rounded_rect_spine(&mut topo, 84.0, 84.0, 3.75);
    let profile = make_positioned_lip_profile(
        &mut topo,
        Point3::new(41.75, -38.25, 21.0),
        Vec3::new(1.0, 0.0, 0.0),
    );
    let lip = crate::sweep::sweep_along_edges(&mut topo, profile, &spine).unwrap();
    {
        let s = topo.solid(lip).unwrap();
        let sh = topo.shell(s.outer_shell()).unwrap();
        assert_eq!(sh.faces().len(), 40, "lip must be the analytic ring");
    }
    let lip_vol = crate::measure::solid_volume(&topo, lip, 0.01).unwrap();

    let fused =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Fuse, hollow, lip).unwrap();

    let faces = brepkit_topology::explorer::solid_faces(&topo, fused).unwrap();
    let mut planar = 0;
    let mut curved = 0;
    for &fid in &faces {
        match topo.face(fid).unwrap().surface() {
            FaceSurface::Plane { .. } => planar += 1,
            _ => curved += 1,
        }
    }
    assert!(
        faces.len() < 200,
        "analytic fuse expected (tens of faces), got {} ({planar} planar, {curved} curved) — a \
         hundreds-planar result is the mesh-fallback tell",
        faces.len()
    );
    assert!(curved > 0, "corner cylinders/cones must survive the fuse");

    let fused_vol = crate::measure::solid_volume(&topo, fused, 0.01).unwrap();
    let expected = hollow_vol + lip_vol;
    assert!(
        (fused_vol - expected).abs() / expected < 1e-3,
        "contact fuse volume must be the sum: expected ~{expected}, got {fused_vol}"
    );

    let report = crate::validate::validate_solid(&topo, fused).unwrap();
    assert!(
        report.is_valid(),
        "fused lip+box must be a valid solid: {report:?}"
    );
}

#[test]
fn exact_coincident_lip_fuse_stays_analytic() {
    let mut topo = Topology::new();
    let spine_for_face = make_rounded_rect_spine(&mut topo, 84.0, 84.0, 3.75);
    let base_wire = Wire::new(
        spine_for_face
            .iter()
            .map(|&e| OrientedEdge::new(e, true))
            .collect(),
        true,
    )
    .unwrap();
    let base_wid = topo.add_wire(base_wire);
    let base_face = topo.add_face(Face::new(
        base_wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let box_solid =
        crate::extrude::extrude(&mut topo, base_face, Vec3::new(0.0, 0.0, 1.0), 21.0).unwrap();
    let top_faces: Vec<FaceId> = {
        let s = topo.solid(box_solid).unwrap();
        let sh = topo.shell(s.outer_shell()).unwrap();
        sh.faces()
            .iter()
            .copied()
            .filter(|&fid| {
                matches!(
                    topo.face(fid).unwrap().surface(),
                    FaceSurface::Plane { normal, d }
                        if normal.z() > 0.99 && (*d - 21.0).abs() < 1e-6
                )
            })
            .collect()
    };
    let hollow = crate::shell_op::shell(&mut topo, box_solid, 1.2, &top_faces).unwrap();
    let spine = make_rounded_rect_spine(&mut topo, 84.0, 84.0, 3.75);
    let profile = make_positioned_lip_profile(
        &mut topo,
        Point3::new(42.0, -38.25, 21.0),
        Vec3::new(1.0, 0.0, 0.0),
    );
    let lip = crate::sweep::sweep_along_edges(&mut topo, profile, &spine).unwrap();
    let fused =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Fuse, hollow, lip).unwrap();
    let faces = brepkit_topology::explorer::solid_faces(&topo, fused).unwrap();
    let curved = faces
        .iter()
        .filter(|&&fid| !matches!(topo.face(fid).unwrap().surface(), FaceSurface::Plane { .. }))
        .count();
    assert!(
        faces.len() < 200 && curved > 0,
        "exact-coincidence fuse must stay analytic, got {} faces ({curved} curved)",
        faces.len()
    );
}

#[test]
fn shelled_rounded_box_is_orientation_clean() {
    let mut topo = Topology::new();
    let spine_for_face = make_rounded_rect_spine(&mut topo, 84.0, 84.0, 3.75);
    let base_wire = Wire::new(
        spine_for_face
            .iter()
            .map(|&e| OrientedEdge::new(e, true))
            .collect(),
        true,
    )
    .unwrap();
    let base_wid = topo.add_wire(base_wire);
    let base_face = topo.add_face(Face::new(
        base_wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let box_solid =
        crate::extrude::extrude(&mut topo, base_face, Vec3::new(0.0, 0.0, 1.0), 21.0).unwrap();
    let top_faces: Vec<FaceId> = {
        let s = topo.solid(box_solid).unwrap();
        let sh = topo.shell(s.outer_shell()).unwrap();
        sh.faces()
            .iter()
            .copied()
            .filter(|&fid| {
                matches!(
                    topo.face(fid).unwrap().surface(),
                    FaceSurface::Plane { normal, d }
                        if normal.z() > 0.99 && (*d - 21.0).abs() < 1e-6
                )
            })
            .collect()
    };
    let hollow = crate::shell_op::shell(&mut topo, box_solid, 1.2, &top_faces).unwrap();
    let report = crate::validate::validate_solid(&topo, hollow).unwrap();
    assert!(report.is_valid(), "shelled rounded box: {report:?}");
}

#[test]
fn pipe_keeps_offset_profile_position() {
    // A perpendicular profile away from the path must pipe from where it
    // lies, not be translated onto the path start.
    let mut topo = Topology::new();
    let t = 1e-7;
    let v0 = topo.add_vertex(Vertex::new(Point3::new(5.0, 5.0, 0.0), t));
    let v1 = topo.add_vertex(Vertex::new(Point3::new(6.0, 5.0, 0.0), t));
    let v2 = topo.add_vertex(Vertex::new(Point3::new(6.0, 6.0, 0.0), t));
    let v3 = topo.add_vertex(Vertex::new(Point3::new(5.0, 6.0, 0.0), t));
    let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
    let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
    let e2 = topo.add_edge(Edge::new(v2, v3, EdgeCurve::Line));
    let e3 = topo.add_edge(Edge::new(v3, v0, EdgeCurve::Line));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(e0, true),
            OrientedEdge::new(e1, true),
            OrientedEdge::new(e2, true),
            OrientedEdge::new(e3, true),
        ],
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);
    let profile = topo.add_face(Face::new(
        wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    // A gently curved path so the pipe's general ring machinery runs.
    let path = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.1, 0.0, 5.0),
            Point3::new(0.0, 0.0, 10.0),
        ],
        vec![1.0, 1.0, 1.0],
    )
    .unwrap();

    let solid = crate::pipe::pipe(&mut topo, profile, &path, None).unwrap();
    let bb = crate::measure::solid_bounding_box(&topo, solid).unwrap();
    assert!(
        bb.min.x() > 4.5 && bb.max.x() < 6.7 && bb.min.y() > 4.5 && bb.max.y() < 6.5,
        "offset profile must stay near x,y in [5,6], got {bb:?}"
    );
}

#[test]
fn sweep_with_options_keeps_offset_profile_position() {
    // Same contract for the options family (scale law absent, curved path).
    let mut topo = Topology::new();
    let t = 1e-7;
    let v0 = topo.add_vertex(Vertex::new(Point3::new(5.0, 5.0, 0.0), t));
    let v1 = topo.add_vertex(Vertex::new(Point3::new(6.0, 5.0, 0.0), t));
    let v2 = topo.add_vertex(Vertex::new(Point3::new(6.0, 6.0, 0.0), t));
    let v3 = topo.add_vertex(Vertex::new(Point3::new(5.0, 6.0, 0.0), t));
    let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
    let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
    let e2 = topo.add_edge(Edge::new(v2, v3, EdgeCurve::Line));
    let e3 = topo.add_edge(Edge::new(v3, v0, EdgeCurve::Line));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(e0, true),
            OrientedEdge::new(e1, true),
            OrientedEdge::new(e2, true),
            OrientedEdge::new(e3, true),
        ],
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);
    let profile = topo.add_face(Face::new(
        wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let path = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.1, 0.0, 5.0),
            Point3::new(0.0, 0.0, 10.0),
        ],
        vec![1.0, 1.0, 1.0],
    )
    .unwrap();

    let solid = sweep_with_options(&mut topo, profile, &path, &SweepOptions::default()).unwrap();
    let bb = crate::measure::solid_bounding_box(&topo, solid).unwrap();
    assert!(
        bb.min.x() > 4.5 && bb.max.x() < 6.7 && bb.min.y() > 4.5 && bb.max.y() < 6.5,
        "offset profile must stay near x,y in [5,6], got {bb:?}"
    );
}

#[test]
fn miter_sweep_keeps_offset_profile_position() {
    // The miter family joins the as-positioned contract: a perpendicular
    // offset profile swept along a kinked path keeps its lateral placement,
    // and both legs share one exact kink ring on the bisector plane.
    let mut topo = Topology::new();
    let t = 1e-7;
    let v0 = topo.add_vertex(Vertex::new(Point3::new(5.0, 5.0, 0.0), t));
    let v1 = topo.add_vertex(Vertex::new(Point3::new(6.0, 5.0, 0.0), t));
    let v2 = topo.add_vertex(Vertex::new(Point3::new(6.0, 6.0, 0.0), t));
    let v3 = topo.add_vertex(Vertex::new(Point3::new(5.0, 6.0, 0.0), t));
    let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
    let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
    let e2 = topo.add_edge(Edge::new(v2, v3, EdgeCurve::Line));
    let e3 = topo.add_edge(Edge::new(v3, v0, EdgeCurve::Line));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(e0, true),
            OrientedEdge::new(e1, true),
            OrientedEdge::new(e2, true),
            OrientedEdge::new(e3, true),
        ],
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);
    let profile = topo.add_face(Face::new(
        wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    // Polyline path with one kink: up 5, then slanted up 5.
    let path = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 0.5, 1.0, 1.0],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 5.0),
            Point3::new(2.0, 0.0, 10.0),
        ],
        vec![1.0, 1.0, 1.0],
    )
    .unwrap();

    let solid = sweep_with_options(
        &mut topo,
        profile,
        &path,
        &SweepOptions {
            corner_mode: SweepCornerMode::Miter,
            ..Default::default()
        },
    )
    .unwrap();
    let bb = crate::measure::solid_bounding_box(&topo, solid).unwrap();
    // The tube rides the kinked path in x/z; the y placement is the
    // discriminating pin (centroid placement would center it on y=0).
    assert!(
        (bb.min.y() - 5.0).abs() < 0.1 && (bb.max.y() - 6.0).abs() < 0.1,
        "offset profile must keep its y placement, got {bb:?}"
    );
    let vol = crate::measure::solid_volume(&topo, solid, 0.05).unwrap();
    // Exact mitered volume, NOT area x path length: each leg is a prism cut
    // by the bisector plane at the kink, and a profile offset toward the
    // inside of the bend shortens BOTH legs by (centroid . n)/(n . t1) with
    // n = t1 + t2 (the offset's component against the miter normal).
    let t2 = Vec3::new(2.0, 0.0, 5.0).normalize().unwrap();
    let n = Vec3::new(0.0, 0.0, 1.0) + t2;
    let deficit = 5.5 * n.x() / n.z();
    let expected = 5.0 + 29.0_f64.sqrt() - 2.0 * deficit;
    assert!(
        (vol - expected).abs() < 1e-6,
        "miter tube volume should be exactly {expected}, got {vol}"
    );
}
#[test]
#[ignore = "diagnostic — face inventory, watertightness, and volume for the offset miter elbow"]
#[allow(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::print_stderr
)]
fn miter_offset_elbow_dissect() {
    let mut topo = Topology::new();
    let t = 1e-7;
    let v0 = topo.add_vertex(Vertex::new(Point3::new(5.0, 5.0, 0.0), t));
    let v1 = topo.add_vertex(Vertex::new(Point3::new(6.0, 5.0, 0.0), t));
    let v2 = topo.add_vertex(Vertex::new(Point3::new(6.0, 6.0, 0.0), t));
    let v3 = topo.add_vertex(Vertex::new(Point3::new(5.0, 6.0, 0.0), t));
    let e0 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
    let e1 = topo.add_edge(Edge::new(v1, v2, EdgeCurve::Line));
    let e2 = topo.add_edge(Edge::new(v2, v3, EdgeCurve::Line));
    let e3 = topo.add_edge(Edge::new(v3, v0, EdgeCurve::Line));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(e0, true),
            OrientedEdge::new(e1, true),
            OrientedEdge::new(e2, true),
            OrientedEdge::new(e3, true),
        ],
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);
    let profile = topo.add_face(Face::new(
        wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let path = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 0.5, 1.0, 1.0],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 5.0),
            Point3::new(2.0, 0.0, 10.0),
        ],
        vec![1.0, 1.0, 1.0],
    )
    .unwrap();
    let solid = sweep_with_options(
        &mut topo,
        profile,
        &path,
        &SweepOptions {
            corner_mode: SweepCornerMode::Miter,
            ..Default::default()
        },
    )
    .unwrap();

    let report = crate::validate::validate_solid(&topo, solid).unwrap();
    eprintln!("VALID: {:?}", report.is_valid());
    for defl in [0.1, 0.01, 0.001] {
        let vol = crate::measure::solid_volume(&topo, solid, defl).unwrap();
        eprintln!("VOL defl={defl}: {vol:.4}");
    }
    let ovol = crate::measure::oriented_solid_volume(&topo, solid, 0.01).unwrap();
    eprintln!("ORIENTED VOL: {ovol:.4}");
    let mesh = crate::tessellate::tessellate_solid(&topo, solid, 0.01).unwrap();
    let mut edge_count: HashMap<(u64, u64), usize> = HashMap::new();
    let q = |p: Point3| -> u64 {
        let s = 1.0e4_f64;
        let xi = (p.x() * s).round() as i64;
        let yi = (p.y() * s).round() as i64;
        let zi = (p.z() * s).round() as i64;
        ((xi as u64) & 0x001F_FFFF)
            | (((yi as u64) & 0x001F_FFFF) << 21)
            | (((zi as u64) & 0x001F_FFFF) << 42)
    };
    for tri in mesh.indices.chunks(3) {
        for k in 0..3 {
            let a = mesh.positions[tri[k] as usize];
            let b = mesh.positions[tri[(k + 1) % 3] as usize];
            let (qa, qb) = (q(a), q(b));
            let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
            *edge_count.entry(key).or_insert(0) += 1;
        }
    }
    let bnd = edge_count.values().filter(|&&c| c == 1).count();
    let nm = edge_count.values().filter(|&&c| c > 2).count();
    eprintln!(
        "MESH boundary={bnd} nonmanifold={nm} tris={}",
        mesh.indices.len() / 3
    );

    // Per-face inventory: normal/plane + area-ish via bbox
    let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
    eprintln!("FACES: {}", faces.len());
    for &fid in &faces {
        let f = topo.face(fid).unwrap();
        let w = topo.wire(f.outer_wire()).unwrap();
        let pts: Vec<Point3> = w
            .edges()
            .iter()
            .map(|oe| {
                let e = topo.edge(oe.edge()).unwrap();
                topo.vertex(oe.oriented_start(e)).unwrap().point()
            })
            .collect();
        let zs: Vec<f64> = pts.iter().map(|p| p.z()).collect();
        let zmin = zs.iter().copied().fold(f64::MAX, f64::min);
        let zmax = zs.iter().copied().fold(f64::MIN, f64::max);
        if let FaceSurface::Plane { normal, d } = f.surface() {
            eprintln!(
                "  F{:?} n=({:.2},{:.2},{:.2}) d={:.2} z=[{:.2},{:.2}] nv={}",
                fid,
                normal.x(),
                normal.y(),
                normal.z(),
                d,
                zmin,
                zmax,
                pts.len()
            );
        }
    }
}

/// A three-turn helix of radius 20 and pitch 8, interpolated through 16
/// points a turn, as one spine edge or as two halves of it: sweeping a
/// circle of radius 2 along the chain follows the curve. One edge gives the
/// solid sweeping along the curve itself does; two are refit through eight
/// points a knot span, whose path takes more rings, within 1%. Reading four
/// points from each curved edge drew the path through five and gave 1489.1.
#[test]
fn sweep_along_curved_edges_follows_them() {
    use brepkit_topology::edge::Edge;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let (pitch, height, radius) = (8.0_f64, 24.0_f64, 20.0_f64);
    let n = 48;
    let points: Vec<Point3> = (0..=n)
        .map(|i| {
            let t = f64::from(i) / f64::from(n);
            let a = std::f64::consts::TAU * height / pitch * t;
            Point3::new(radius * a.cos(), radius * a.sin(), height * t)
        })
        .collect();
    let helix = brepkit_math::nurbs::fitting::interpolate(&points, 3).unwrap();
    let mut topo = Topology::new();
    let disc = |topo: &mut Topology| {
        let rim = brepkit_topology::builder::make_circle_edge(
            topo,
            Point3::new(20.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            2.0,
            1e-7,
        )
        .unwrap();
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap());
        brepkit_topology::builder::make_face_from_wire(topo, wire).unwrap()
    };
    let profile = disc(&mut topo);
    let along_curve = sweep(&mut topo, profile, &helix).unwrap();
    let truth = crate::measure::solid_volume(&topo, along_curve, 1e-3).unwrap();

    let (d0, d1) = helix.domain();
    let middle = f64::midpoint(d0, d1);
    let [a, m, b] = [d0, middle, d1].map(|t| topo.add_vertex(Vertex::new(helix.evaluate(t), 1e-7)));
    let whole = topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(helix.clone())));
    let first = topo.add_edge(Edge::new(a, m, EdgeCurve::NurbsCurve(helix.clone())));
    let second = topo.add_edge(Edge::new(m, b, EdgeCurve::NurbsCurve(helix.clone())));
    for (chain, within) in [(vec![whole], 1e-9), (vec![first, second], 1e-2)] {
        let profile = disc(&mut topo);
        let swept = sweep_along_edges(&mut topo, profile, &chain).unwrap();
        let volume = crate::measure::solid_volume(&topo, swept, 1e-3).unwrap();
        assert!(
            (volume - truth).abs() < within * truth,
            "{} edges: {volume} where the curve gives {truth}",
            chain.len()
        );
    }
}

/// A line from z = 0 to z = 10 as a degree-1 NURBS whose knots run over 1
/// or over 1e-13, its edge running from z = 5 to 10: a 2 x 2 square at
/// z = 5 sweeps along the edge's own span to a 20 block, not along the
/// whole curve.
#[test]
fn a_trimmed_curved_edge_sweeps_over_its_own_span() {
    use brepkit_topology::edge::Edge;
    use brepkit_topology::vertex::Vertex;

    for width in [1.0, 1e-13] {
        let mut topo = Topology::new();
        let line = NurbsCurve::new(
            1,
            vec![0.0, 0.0, width, width],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 10.0)],
            vec![1.0, 1.0],
        )
        .unwrap();
        let [a, b] =
            [5.0, 10.0].map(|z| topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, z), 1e-7)));
        let edge = topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(line)));
        let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .map(|(x, y)| Point3::new(x, y, 5.0));
        let wire = brepkit_topology::builder::make_polygon_wire(&mut topo, &corners, 1e-7).unwrap();
        let square = brepkit_topology::builder::make_face_from_wire(&mut topo, wire).unwrap();
        let swept = sweep_along_edges(&mut topo, square, &[edge]).unwrap();
        let volume = crate::measure::solid_volume(&topo, swept, 1e-3).unwrap();
        assert!((volume - 20.0).abs() < 1e-6, "knots over {width}: {volume}");
    }
}

/// A chain of a line and a cubic whose interior knots crowd into
/// 0.5001..0.5005, where the cubic bends up 1 through its middle control
/// point: a thin tube swept along the chain holds the cubic's peak, read
/// through each of those knot spans rather than stepped over them.
#[test]
fn a_chain_follows_a_bend_inside_narrow_knot_spans() {
    use brepkit_topology::edge::Edge;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let mut topo = Topology::new();
    let mut knots = vec![0.0; 4];
    knots.extend((1..=5).map(|k| 0.5 + 1e-4 * f64::from(k)));
    knots.extend([1.0; 4]);
    let points: Vec<Point3> = (0..9)
        .map(|k| Point3::new(f64::from(k), if k == 4 { 1.0 } else { 0.0 }, 0.0))
        .collect();
    let bend = NurbsCurve::new(3, knots, points, vec![1.0; 9]).unwrap();
    let peak = bend.evaluate(0.5003);
    let [start, a, b] = [
        Point3::new(-5.0, 0.0, 0.0),
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(8.0, 0.0, 0.0),
    ]
    .map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let chain = [
        topo.add_edge(Edge::new(start, a, EdgeCurve::Line)),
        topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(bend))),
    ];
    let rim = brepkit_topology::builder::make_circle_edge(
        &mut topo,
        Point3::new(-5.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        0.1,
        1e-7,
    )
    .unwrap();
    let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap());
    let disc = brepkit_topology::builder::make_face_from_wire(&mut topo, wire).unwrap();
    let tube = sweep_along_edges(&mut topo, disc, &chain).unwrap();
    let at_peak = crate::classify::classify_point(&topo, tube, peak, 1e-3, 1e-7).unwrap();
    assert_eq!(
        at_peak,
        crate::classify::PointClassification::Inside,
        "peak {peak:?}"
    );
}

/// The cubic of the chain above swept alone, its bend inside knot spans
/// 1e-4 or 1e-13 wide after 0.5: even steps along it and even samples of
/// its straightness both pass over the bend, which the tube must still
/// hold. Spans 1e-13 wide sit closer in parameter than a twelfth power of
/// ten of the domain, yet the bend in them spans the curve's height.
#[test]
fn a_single_edge_follows_a_bend_inside_narrow_knot_spans() {
    use brepkit_topology::edge::Edge;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    for width in [1e-4_f64, 1e-13] {
        let mut topo = Topology::new();
        let mut knots = vec![0.0; 4];
        knots.extend((1..=5).map(|k| width.madd(f64::from(k), 0.5)));
        knots.extend([1.0; 4]);
        let points: Vec<Point3> = (0..9)
            .map(|k| Point3::new(f64::from(k), if k == 4 { 1.0 } else { 0.0 }, 0.0))
            .collect();
        let bend = NurbsCurve::new(3, knots, points, vec![1.0; 9]).unwrap();
        let peak = bend.evaluate(width.madd(3.0, 0.5));
        assert!(peak.y() > 0.5, "width {width}: peak {peak:?}");
        let [a, b] = [Point3::new(0.0, 0.0, 0.0), Point3::new(8.0, 0.0, 0.0)]
            .map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
        let edge = topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(bend)));
        let rim = brepkit_topology::builder::make_circle_edge(
            &mut topo,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            0.1,
            1e-7,
        )
        .unwrap();
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap());
        let disc = brepkit_topology::builder::make_face_from_wire(&mut topo, wire).unwrap();
        let tube = sweep_along_edges(&mut topo, disc, &[edge]).unwrap();
        let at_peak = crate::classify::classify_point(&topo, tube, peak, 1e-3, 1e-7).unwrap();
        assert_eq!(
            at_peak,
            crate::classify::PointClassification::Inside,
            "width {width}: peak {peak:?}"
        );
    }
}

/// A disc of radius 0.1 at the origin facing +z, and the quadratic NURBS
/// from the origin through (5, 5, 0) to (10, 0, 0).
fn disc_and_bow(topo: &mut Topology) -> (brepkit_topology::face::FaceId, NurbsCurve) {
    use brepkit_topology::wire::{OrientedEdge, Wire};
    let rim = brepkit_topology::builder::make_circle_edge(
        topo,
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        0.1,
        1e-7,
    )
    .unwrap();
    let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap());
    let disc = brepkit_topology::builder::make_face_from_wire(topo, wire).unwrap();
    let bow = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(5.0, 5.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
        ],
        vec![1.0; 3],
    )
    .unwrap();
    (disc, bow)
}

/// An edge on the open quadratic whose ends meet at the origin runs
/// nowhere along it: alone it is refused, rather than read as the whole
/// curve; leading a chain into a line 8 up z, it adds nothing, and the
/// chain sweeps the disc into the tube along the line alone.
#[test]
fn an_edge_running_nowhere_on_an_open_curve_adds_no_path() {
    use brepkit_topology::edge::Edge;
    use brepkit_topology::vertex::Vertex;
    let mut topo = Topology::new();
    let (disc, bow) = disc_and_bow(&mut topo);
    let [a, b, c] = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.0, 0.0, 8.0),
    ]
    .map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let nowhere = topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(bow)));
    let up = topo.add_edge(Edge::new(b, c, EdgeCurve::Line));
    assert!(sweep_along_edges(&mut topo, disc, &[nowhere]).is_err());
    let tube = sweep_along_edges(&mut topo, disc, &[nowhere, up]).unwrap();
    let volume = crate::measure::solid_volume(&topo, tube, 1e-4).unwrap();
    let exact = std::f64::consts::PI * 0.01 * 8.0;
    assert!((volume - exact).abs() < 1e-3 * exact, "{volume} of {exact}");
}

/// A quadratic NURBS with two knots 1e-14 apart, and a line on from its
/// end: the knots' span gives eight samples at one point, which once made
/// the path's fit singular. The chain sweeps the disc into a valid solid.
#[test]
fn a_chain_through_crowded_knots_sweeps() {
    use brepkit_topology::edge::Edge;
    use brepkit_topology::vertex::Vertex;
    let mut topo = Topology::new();
    let (disc, _) = disc_and_bow(&mut topo);
    let crowded = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 0.25, 0.25 + 1e-14, 1.0, 1.0, 1.0],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.0, 3.0, 0.0),
            Point3::new(4.0, 4.0, 0.0),
            Point3::new(6.0, 3.0, 0.0),
            Point3::new(8.0, 0.0, 0.0),
        ],
        vec![1.0; 5],
    )
    .unwrap();
    let end = crowded.evaluate(1.0);
    let [a, b, c] = [
        Point3::new(0.0, 0.0, 0.0),
        end,
        end + Vec3::new(0.0, 0.0, 5.0),
    ]
    .map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let first = topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(crowded)));
    let up = topo.add_edge(Edge::new(b, c, EdgeCurve::Line));
    let solid = sweep_along_edges(&mut topo, disc, &[first, up]).unwrap();
    assert!(
        crate::validate::validate_solid(&topo, solid)
            .unwrap()
            .is_valid()
    );
}

/// The saddle profile, which leaves any plane, swept one turn round a helix
/// with its centre on the path: its wire read from its first corner or from
/// its second, the coil lands in one place. A centroid taken in a plane
/// through the wire's first point would carry that point's height off it.
#[test]
fn a_saddle_profiles_centre_on_a_helix_does_not_hang_on_where_its_wire_starts() {
    let coil = |turn: usize| {
        let mut topo = Topology::new();
        let saddle = crate::test_helpers::make_saddle_profile(&mut topo, 2.0);
        let face = topo.face(saddle).unwrap();
        let surface = face.surface().clone();
        let mut edges = topo.wire(face.outer_wire()).unwrap().edges().to_vec();
        edges.rotate_left(turn);
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let profile = topo.add_face(Face::new(wire, vec![], surface));
        let solid = crate::helix::helical_sweep(
            &mut topo,
            profile,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            20.0,
            8.0,
            1.0,
            8,
        )
        .unwrap();
        crate::measure::solid_bounding_box(&topo, solid).unwrap()
    };
    let (first, second) = (coil(0), coil(1));
    let off = (first.min - second.min)
        .length()
        .max((first.max - second.max).length());
    assert!(off < 1e-9, "the coils' boxes differ by {off}");
}

/// Three lines that each run back by less than the tolerance run back by more
/// than it in all.
#[test]
fn small_steps_back_add_up() {
    let step = 2.0f64.powi(-24);
    let mut points = vec![Point3::new(0.0, 0.0, 0.0)];
    for (x, z) in [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)] {
        points.push(Point3::new(x, 0.0, z));
        points.push(Point3::new(x + 0.5, 0.0, z - step));
    }
    let mut knots = vec![0.0];
    knots.extend((0..7).map(|k| f64::from(k) / 6.0));
    knots.push(1.0);
    let path = NurbsCurve::new(1, knots, points, vec![1.0; 7]).unwrap();
    let back = exact::travel_against(&path, Vec3::new(0.0, 0.0, 1.0)).unwrap();
    assert!((back - 3.0 * step).abs() < 1e-3 * step, "{back}");
}
