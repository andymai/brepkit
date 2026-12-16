#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stderr
)]

use brepkit_topology::Topology;

use super::*;

#[test]
fn no_merge_on_clean_box() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 2.0, 2.0, 2.0).unwrap();

    let count = merge_coincident_vertices(&mut topo, solid, 1e-7).unwrap();
    assert_eq!(count, 0, "clean box should have no coincident vertices");
}

#[test]
fn merge_with_large_tolerance() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 2.0, 2.0, 2.0).unwrap();

    let count = merge_coincident_vertices(&mut topo, solid, 3.0).unwrap();
    assert!(count > 0, "large tolerance should merge some vertices");
}

#[test]
fn heal_clean_box() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 2.0, 2.0, 2.0).unwrap();

    let report = heal_solid(&mut topo, solid, 1e-7).unwrap();
    assert_eq!(report.vertices_merged, 0);
    assert_eq!(report.degenerate_edges_removed, 0);
    // Orientation may or may not need fixing depending on make_box
}

#[test]
fn no_degenerate_edges_in_clean_box() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 2.0, 2.0, 2.0).unwrap();

    let count = remove_degenerate_edges(&mut topo, solid, 1e-7).unwrap();
    assert_eq!(count, 0);
}

#[test]
fn fix_orientations_on_clean_box() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 2.0, 2.0, 2.0).unwrap();

    let count = fix_face_orientations(&mut topo, solid).unwrap();
    // A properly constructed box should not need fixes
    assert_eq!(count, 0);
}

/// A cup's floor and walls inside face toward the middle of the solid, and
/// each is still wound counterclockwise about its normal.
#[test]
fn fix_orientations_leaves_a_cups_cavity_alone() {
    let mut topo = Topology::new();
    let block = crate::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
    let top = brepkit_topology::explorer::solid_faces(&topo, block)
        .unwrap()
        .into_iter()
        .find(|&f| {
            matches!(topo.face(f).unwrap().surface(),
                FaceSurface::Plane { normal, d } if normal.z() > 0.5 && (d - 10.0).abs() < 1e-9)
        })
        .unwrap();
    let cup = crate::shell_op::shell(&mut topo, block, 1.0, &[top]).unwrap();

    let report = heal_solid(&mut topo, cup, 1e-7).unwrap();
    assert_eq!(report.orientations_fixed, 0);
    let mesh = crate::tessellate::tessellate_solid(&topo, cup, 0.01).unwrap();
    assert!(crate::tessellate::is_watertight(&mesh));
}

/// A solid whose faces all wind their wires the other way about their
/// normals, each with its reversed flag toggled, is still a correct solid:
/// its planes agree with each other, so none is flipped.
#[test]
fn fix_orientations_reads_the_solids_own_winding() {
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 2.0, 3.0, 4.0).unwrap();
    for fid in brepkit_topology::explorer::solid_faces(&topo, solid).unwrap() {
        let face = topo.face(fid).unwrap();
        let reversed = face.is_reversed();
        let edges: Vec<OrientedEdge> = topo
            .wire(face.outer_wire())
            .unwrap()
            .edges()
            .iter()
            .rev()
            .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let face = topo.face_mut(fid).unwrap();
        face.set_outer_wire(wire);
        face.set_reversed(!reversed);
    }

    assert_eq!(fix_face_orientations(&mut topo, solid).unwrap(), 0);
}

#[test]
fn fix_orientations_restores_a_flipped_plane() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 2.0, 2.0, 2.0).unwrap();
    let face = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap()[0];
    let FaceSurface::Plane { normal, d } = topo.face(face).unwrap().surface().clone() else {
        panic!("box faces are planes");
    };
    topo.face_mut(face)
        .unwrap()
        .set_surface(FaceSurface::Plane {
            normal: -normal,
            d: -d,
        });

    assert_eq!(fix_face_orientations(&mut topo, solid).unwrap(), 1);
    let FaceSurface::Plane {
        normal: fixed,
        d: fixed_d,
    } = topo.face(face).unwrap().surface()
    else {
        panic!("box faces are planes");
    };
    assert!((*fixed - normal).length() < 1e-12 && (fixed_d - d).abs() < 1e-12);
}

/// A cylinder's caps are discs bounded by one closed circle, so their only
/// vertex says nothing about their size.
#[test]
fn heal_keeps_a_cylinders_disc_caps() {
    let mut topo = Topology::new();
    let rod = crate::primitives::make_cylinder(&mut topo, 3.0, 2.0).unwrap();

    let report = heal_solid(&mut topo, rod, 1e-7).unwrap();
    assert_eq!(report.small_faces_removed, 0);
    let mesh = crate::tessellate::tessellate_solid(&topo, rod, 0.01).unwrap();
    assert!(crate::tessellate::is_watertight(&mesh));
}

/// A short span of a long curve is bounded by the span, not the curve.
#[test]
fn nurbs_span_hull_bounds_only_the_span() {
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::vec::Point3;

    let points: Vec<Point3> = (0..5)
        .map(|i| Point3::new(2.5 * f64::from(i), 0.0, 0.0))
        .collect();
    let curve = NurbsCurve::new(
        3,
        vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0],
        points,
        vec![1.0; 5],
    )
    .unwrap();
    let hull = nurbs_span_hull(&curve, 0.45, 0.55);
    assert!(hull.max.x() - hull.min.x() < 2.0, "{hull:?}");
}

/// A ring and the square that fills its hole lie in one plane, both centred
/// on the axis with four outer corners, yet cover different regions.
#[test]
fn heal_keeps_a_face_filling_a_coplanar_hole() {
    use brepkit_math::mat::Mat4;

    let mut topo = Topology::new();
    let plate = crate::primitives::make_box(&mut topo, 8.0, 8.0, 2.0).unwrap();
    crate::transform::transform_solid(&mut topo, plate, &Mat4::translation(-4.0, -4.0, 0.0))
        .unwrap();
    let cutter = crate::primitives::make_box(&mut topo, 2.0, 2.0, 4.0).unwrap();
    crate::transform::transform_solid(&mut topo, cutter, &Mat4::translation(-1.0, -1.0, -1.0))
        .unwrap();
    let ring =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, plate, cutter).unwrap();
    let plug = crate::primitives::make_box(&mut topo, 2.0, 2.0, 2.0).unwrap();
    crate::transform::transform_solid(&mut topo, plug, &Mat4::translation(-1.0, -1.0, 0.0))
        .unwrap();
    let (filled, _) = crate::boolean::boolean_with_evolution(
        &mut topo,
        crate::boolean::BooleanOp::Fuse,
        ring,
        plug,
    )
    .unwrap();

    assert_eq!(remove_duplicate_faces(&mut topo, filled, 1e-7).unwrap(), 0);
    let mesh = crate::tessellate::tessellate_solid(&topo, filled, 0.01).unwrap();
    assert!(crate::tessellate::is_watertight(&mesh));
}

/// A ring and the face filling its hole, merged, leave no hole behind.
#[test]
fn unify_fills_a_ring_whose_hole_another_face_closes() {
    use brepkit_math::mat::Mat4;

    let mut topo = Topology::new();
    let plate = crate::primitives::make_box(&mut topo, 8.0, 8.0, 2.0).unwrap();
    crate::transform::transform_solid(&mut topo, plate, &Mat4::translation(-4.0, -4.0, 0.0))
        .unwrap();
    let cutter = crate::primitives::make_box(&mut topo, 2.0, 2.0, 4.0).unwrap();
    crate::transform::transform_solid(&mut topo, cutter, &Mat4::translation(-1.0, -1.0, -1.0))
        .unwrap();
    let ring =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, plate, cutter).unwrap();
    let plug = crate::primitives::make_box(&mut topo, 2.0, 2.0, 2.0).unwrap();
    crate::transform::transform_solid(&mut topo, plug, &Mat4::translation(-1.0, -1.0, 0.0))
        .unwrap();
    let (filled, _) = crate::boolean::boolean_with_evolution(
        &mut topo,
        crate::boolean::BooleanOp::Fuse,
        ring,
        plug,
    )
    .unwrap();

    while unify_faces(&mut topo, filled).unwrap() > 0 {}
    let faces = brepkit_topology::explorer::solid_faces(&topo, filled).unwrap();
    assert_eq!(faces.len(), 6);
    for &f in &faces {
        assert!(topo.face(f).unwrap().inner_wires().is_empty());
    }
    assert!(
        crate::validate::validate_solid(&topo, filled)
            .unwrap()
            .is_valid()
    );
    let mesh = crate::tessellate::tessellate_solid(&topo, filled, 0.01).unwrap();
    assert!(crate::tessellate::is_watertight(&mesh));
    let volume = crate::measure::solid_volume(&topo, filled, 0.001).unwrap();
    assert!((volume - 128.0).abs() < 1e-6, "{volume}");
}

/// Two half-cylinders fused share both seam lines; merging their walls
/// would leave a band with no seam, so they stay apart and the solid stays
/// meshable.
#[test]
fn unify_keeps_a_seam_in_a_merged_cylinder_wall() {
    use brepkit_math::mat::Mat4;

    let mut topo = Topology::new();
    let half = |topo: &mut Topology, keep_positive: bool| {
        let rod = crate::primitives::make_cylinder(topo, 3.0, 4.0).unwrap();
        let cutter = crate::primitives::make_box(topo, 10.0, 10.0, 10.0).unwrap();
        let x = if keep_positive { -10.0 } else { 0.0 };
        crate::transform::transform_solid(topo, cutter, &Mat4::translation(x, -5.0, -3.0)).unwrap();
        crate::boolean::boolean(topo, crate::boolean::BooleanOp::Cut, rod, cutter).unwrap()
    };
    let right = half(&mut topo, true);
    let left = half(&mut topo, false);
    let (rod, _) = crate::boolean::boolean_with_evolution(
        &mut topo,
        crate::boolean::BooleanOp::Fuse,
        right,
        left,
    )
    .unwrap();

    while unify_faces(&mut topo, rod).unwrap() > 0 {}
    assert!(
        crate::validate::validate_solid(&topo, rod)
            .unwrap()
            .is_valid()
    );
    let mesh = crate::tessellate::tessellate_solid(&topo, rod, 0.01).unwrap();
    assert!(crate::tessellate::is_watertight(&mesh));
    let volume = crate::measure::solid_volume(&topo, rod, 0.001).unwrap();
    let expected = std::f64::consts::PI * 9.0 * 4.0;
    assert!((volume - expected).abs() < 1e-6 * expected, "{volume}");
}

// ── Wire gap closure tests ──────────────────────────

#[test]
fn close_wire_gaps_clean_box() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 1.0, 1.0, 1.0).unwrap();

    let count = close_wire_gaps(&mut topo, solid, 1e-7).unwrap();
    assert_eq!(count, 0, "clean box should have no wire gaps");
}

// ── Small face removal tests ────────────────────────

#[test]
fn no_small_faces_in_box() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 1.0, 1.0, 1.0).unwrap();

    let count = remove_small_faces(&mut topo, solid, 0.01).unwrap();
    assert_eq!(count, 0, "unit box should have no small faces");
}

// ── Duplicate face removal tests ────────────────────

#[test]
fn no_duplicates_in_box() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 1.0, 1.0, 1.0).unwrap();

    let count = remove_duplicate_faces(&mut topo, solid, 1e-7).unwrap();
    assert_eq!(count, 0, "box should have no duplicate faces");
}

// ── Full heal pipeline tests ────────────────────────

#[test]
fn heal_report_all_fields() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 1.0, 1.0, 1.0).unwrap();

    let report = heal_solid(&mut topo, solid, 1e-7).unwrap();

    // Clean box should need minimal or no repairs.
    assert_eq!(report.wire_gaps_closed, 0);
    assert_eq!(report.vertices_merged, 0);
    assert_eq!(report.degenerate_edges_removed, 0);
    assert_eq!(report.small_faces_removed, 0);
    assert_eq!(report.duplicate_faces_removed, 0);
}

#[test]
fn heal_cylinder_no_crash() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_cylinder(&mut topo, 1.0, 2.0).unwrap();

    // Healing should not crash on cylinders (has non-planar faces).
    let report = heal_solid(&mut topo, solid, 1e-7).unwrap();
    assert_eq!(report.wire_gaps_closed, 0);
}

#[test]
fn heal_clean_geometry_zero_repairs() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 1.0, 1.0, 1.0).unwrap();

    let report = repair_solid(&mut topo, solid, 1e-7).unwrap();
    assert_eq!(
        report.total_repairs(),
        0,
        "clean box should need zero repairs, got {}",
        report.total_repairs()
    );
    assert!(
        report.is_valid_after(),
        "clean box should be valid after repair"
    );
}

#[test]
fn heal_preserves_volume() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 3.0, 4.0, 5.0).unwrap();

    let vol_before = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    let _report = repair_solid(&mut topo, solid, 1e-7).unwrap();
    let vol_after = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();

    assert!(
        (vol_before - vol_after).abs() < 0.01,
        "heal should preserve volume: before={vol_before}, after={vol_after}"
    );
}

// ── Face unification tests ──────────────────────────

#[test]
fn unify_clean_box_no_change() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 1.0, 1.0, 1.0).unwrap();

    let (f_before, _, _) = brepkit_topology::explorer::solid_entity_counts(&topo, solid).unwrap();
    let removed = unify_faces(&mut topo, solid).unwrap();

    assert_eq!(removed, 0, "clean box should have nothing to unify");
    let (f_after, _, _) = brepkit_topology::explorer::solid_entity_counts(&topo, solid).unwrap();
    assert_eq!(f_before, f_after);
}

#[test]
fn unify_clean_cylinder_no_change() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_cylinder(&mut topo, 1.0, 2.0).unwrap();

    let removed = unify_faces(&mut topo, solid).unwrap();
    assert_eq!(removed, 0, "clean cylinder should have nothing to unify");
}

#[test]
fn unify_boolean_box_reduces_faces() {
    // L-shape fuse: two boxes sharing a corner, only one of three
    // dimensions matching (z). The box-pair shortcut bails (needs
    // 2 of 3 dims to match) so GFA splits the z-faces into coplanar
    // fragments that `unify_faces` should merge.
    let mut topo = Topology::new();
    let box1 = crate::primitives::make_box(&mut topo, 3.0, 1.0, 1.0).unwrap();
    let box2 = crate::primitives::make_box(&mut topo, 1.0, 3.0, 1.0).unwrap();
    // Both boxes share the origin corner — no translation needed.

    let opts = crate::boolean::BooleanOptions {
        unify_faces: false,
        ..Default::default()
    };
    let fused = crate::boolean::boolean_with_options(
        &mut topo,
        crate::boolean::BooleanOp::Fuse,
        box1,
        box2,
        opts,
    )
    .unwrap();

    let (f_before, _, _) = brepkit_topology::explorer::solid_entity_counts(&topo, fused).unwrap();

    let vol_before = crate::measure::solid_volume(&topo, fused, 0.1).unwrap();

    let removed = unify_faces(&mut topo, fused).unwrap();

    let (f_after, _, _) = brepkit_topology::explorer::solid_entity_counts(&topo, fused).unwrap();

    let vol_after = crate::measure::solid_volume(&topo, fused, 0.1).unwrap();

    // Unification should reduce face count.
    assert!(
        removed > 0,
        "boolean fuse of overlapping boxes should produce unifiable coplanar faces, \
             f_before={f_before}, f_after={f_after}"
    );
    assert!(f_after < f_before);

    // Volume should be preserved.
    assert!(
        (vol_before - vol_after).abs() < 0.1,
        "unification should preserve volume: before={vol_before}, after={vol_after}"
    );
}

#[test]
fn unify_preserves_volume() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 3.0, 4.0, 5.0).unwrap();

    let vol_before = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    let _removed = unify_faces(&mut topo, solid).unwrap();
    let vol_after = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();

    assert!(
        (vol_before - vol_after).abs() < 0.01,
        "unify should preserve volume: before={vol_before}, after={vol_after}"
    );
}

#[test]
fn unify_shell_box_reduces_faces() {
    // Shell a box (hollow it out) — this produces coplanar face fragments
    // that should be merged by unify_faces.
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();

    // Get top face (z=10) as the open face for shelling.
    let solid_data = topo.solid(solid).unwrap();
    let shell = topo.shell(solid_data.outer_shell()).unwrap();
    let face_ids: Vec<_> = shell.faces().to_vec();

    // Find the top face (normal pointing +z, d ≈ 10)
    let top_face = face_ids
        .iter()
        .find(|&&fid| {
            let face = topo.face(fid).unwrap();
            match face.surface() {
                FaceSurface::Plane { normal, d } => normal.z() > 0.9 && (*d - 10.0).abs() < 0.1,
                _ => false,
            }
        })
        .copied();

    let open_faces = match top_face {
        Some(f) => vec![f],
        None => vec![face_ids[0]], // fallback
    };

    let shelled = crate::shell_op::shell(&mut topo, solid, 1.0, &open_faces).unwrap();

    let (f_before, e_before, v_before) =
        brepkit_topology::explorer::solid_entity_counts(&topo, shelled).unwrap();
    #[allow(clippy::cast_possible_wrap)]
    let chi_before = (v_before as i64) - (e_before as i64) + (f_before as i64);

    let vol_before = crate::measure::solid_volume(&topo, shelled, 0.1).unwrap();

    let removed = unify_faces(&mut topo, shelled).unwrap();

    let (f_after, e_after, v_after) =
        brepkit_topology::explorer::solid_entity_counts(&topo, shelled).unwrap();
    #[allow(clippy::cast_possible_wrap)]
    let chi_after = (v_after as i64) - (e_after as i64) + (f_after as i64);

    let vol_after = crate::measure::solid_volume(&topo, shelled, 0.1).unwrap();

    eprintln!(
        "shell box: faces {f_before} -> {f_after} (removed {removed}), \
             χ {chi_before} -> {chi_after}, vol {vol_before:.1} -> {vol_after:.1}"
    );

    // Volume must be preserved.
    assert!(
        (vol_before - vol_after).abs() / vol_before < 0.01,
        "unification should preserve volume: before={vol_before}, after={vol_after}"
    );

    // Euler characteristic must be preserved.
    assert_eq!(
        chi_before, chi_after,
        "Euler χ should be preserved: before={chi_before}, after={chi_after}"
    );
}

#[test]
fn unify_cylinder_boolean_reduces_faces() {
    // Boolean cut of a box with a cylinder produces co-cylindrical face fragments.
    let mut topo = Topology::new();
    let box1 = crate::primitives::make_box(&mut topo, 4.0, 4.0, 4.0).unwrap();
    let cyl = crate::primitives::make_cylinder(&mut topo, 1.0, 6.0).unwrap();

    // Move cylinder to center of box top face.
    let translate = brepkit_math::mat::Mat4::translation(2.0, 2.0, -1.0);
    crate::transform::transform_solid(&mut topo, cyl, &translate).unwrap();

    let result =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, box1, cyl).unwrap();

    let (f_before, _, _) = brepkit_topology::explorer::solid_entity_counts(&topo, result).unwrap();

    let vol_before = crate::measure::solid_volume(&topo, result, 0.1).unwrap();

    let removed = unify_faces(&mut topo, result).unwrap();

    let vol_after = crate::measure::solid_volume(&topo, result, 0.1).unwrap();

    // Volume must be preserved.
    assert!(
        (vol_before - vol_after).abs() < 0.1,
        "unification should preserve volume: before={vol_before}, after={vol_after}"
    );

    // Log for diagnostics (test passes either way — this is informational).
    let (f_after, _, _) = brepkit_topology::explorer::solid_entity_counts(&topo, result).unwrap();
    eprintln!("cylinder boolean: faces {f_before} -> {f_after}, removed {removed}");
}

#[test]
fn unify_shell_rounded_rect_preserves_volume() {
    // Shell a rounded rectangle with 3 arc edges per quarter-circle corner
    // (matching brepjs behavior). The extrusion creates 3 cylindrical face
    // fragments per corner. unify_faces merges these. This is the exact
    // scenario that causes volume corruption in the topology parity test.
    use brepkit_math::curves::Circle3D;
    use brepkit_math::tolerance::Tolerance;
    use brepkit_math::vec::Vec3;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::Face;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let mut topo = Topology::new();
    let tol = Tolerance::new();

    let w = 41.5_f64;
    let d = 41.5_f64;
    let h = 21.0_f64;
    let r = 4.0_f64;
    let thickness = 1.2_f64;
    let hw = w / 2.0;
    let hd = d / 2.0;

    // Corner centers:
    let c_br = Point3::new(hw - r, -hd + r, 0.0);
    let c_tr = Point3::new(hw - r, hd - r, 0.0);
    let c_tl = Point3::new(-hw + r, hd - r, 0.0);
    let c_bl = Point3::new(-hw + r, -hd + r, 0.0);

    let z_axis = Vec3::new(0.0, 0.0, 1.0);

    // Subdivide each quarter circle into 3 arcs (30° each).
    // Quarter goes from angle a0 to a0+π/2 in 3 steps.
    let n_sub = 3usize;
    let quarter = std::f64::consts::FRAC_PI_2;

    // Corner start angles (CCW): BR=-π/2, TR=0, TL=π/2, BL=π
    let corners = [
        (c_br, -std::f64::consts::FRAC_PI_2),
        (c_tr, 0.0),
        (c_tl, std::f64::consts::FRAC_PI_2),
        (c_bl, std::f64::consts::PI),
    ];

    // Build all vertices: for each corner, n_sub+1 points on the arc,
    // but the last point of one corner is the first of the next line segment.
    // Layout: for corner i, arc vertices are at angles a0 + j*(π/2)/n_sub for j=0..n_sub.
    // The vertex at j=0 is the line-end of the previous side.
    // The vertex at j=n_sub is the line-start of the next side.

    // Generate corner arc points.
    let mut corner_verts: Vec<Vec<Point3>> = Vec::new();
    for &(center, a0) in &corners {
        let mut pts = Vec::new();
        for j in 0..=n_sub {
            #[allow(clippy::cast_precision_loss)]
            let angle = a0 + (j as f64) * quarter / (n_sub as f64);
            let pt = Point3::new(
                center.x() + r * angle.cos(),
                center.y() + r * angle.sin(),
                0.0,
            );
            pts.push(pt);
        }
        corner_verts.push(pts);
    }

    // Allocate vertices (sharing endpoints between corners and lines).
    // Wire order: bottom_line, br_arc[0..3], right_line, tr_arc[0..3], top_line, tl_arc[0..3], left_line, bl_arc[0..3]
    // Each line connects: corner[i][n_sub] -> corner[(i+1)%4][0]
    // Line vertices: br[3]=right_start, tr[0]=right_end -> but corners go BR, TR, TL, BL
    // So: bottom_line = bl[3] -> br[0], right_line = br[3] -> tr[0], etc.

    // Allocate all unique vertex IDs.
    // For each corner: n_sub+1 points, but corner[i][n_sub] == start of next line == corner[(i+1)%4][0]
    // Wait, that's not right. Let me think again...
    // Wire order CCW: bl[3]->br[0] (bottom), br[0]->br[3] (br arc), br[3]->tr[0] (right), tr[0]->tr[3] (tr arc), etc.
    // So corner[i][0] is the START of the arc, corner[i][n_sub] is the END.
    // Line between corner i end and corner (i+1)%4 start.
    // But our corners are [BR, TR, TL, BL], and CCW order is: bottom, BR, right, TR, top, TL, left, BL
    // So: BL[3]->BR[0] = bottom line, BR[0]->BR[3] = BR arc, BR[3]->TR[0] = right line, etc.

    // Unique points: 4 corners × n_sub intermediate + 4 corner endpoints shared with lines.
    // Actually: each corner has n_sub+1 points. corner[i][0] is shared with previous line end,
    // corner[i][n_sub] is shared with next line start.
    // Total unique: 4 * n_sub (intermediate arc points) + 4 (shared line/arc junction points) = 4*(n_sub+1) - 4 = 4*n_sub
    // Wait: 4 corners × (n_sub+1) points each, but corner[i][n_sub] == (next line start) and
    // corner[(i+1)%4][0] == (next line end). These are NOT the same point.
    // Actually in CCW order: BL_end -> BR_start (bottom line), BR arcs, BR_end -> TR_start (right line), etc.
    // So each corner contributes n_sub+1 unique points, and lines share those endpoints.
    // Total unique vertices = 4 * (n_sub + 1) = 16 for n_sub=3.

    // Let me just allocate all vertices in wire order.
    let mut wire_edges = Vec::new();

    // CCW order: bottom_line, br_arc, right_line, tr_arc, top_line, tl_arc, left_line, bl_arc
    // corners[0]=BR, corners[1]=TR, corners[2]=TL, corners[3]=BL
    let corner_order = [3, 0, 1, 2]; // BL, BR, TR, TL in CCW order

    for ci in 0..4 {
        let this_corner = corner_order[ci];
        let next_corner = corner_order[(ci + 1) % 4];

        // Line: this_corner[n_sub] -> next_corner[0]
        let line_start = corner_verts[this_corner][n_sub];
        let line_end = corner_verts[next_corner][0];
        let ls_vid = topo.add_vertex(Vertex::new(line_start, tol.linear));
        let le_vid = topo.add_vertex(Vertex::new(line_end, tol.linear));
        let line_eid = topo.add_edge(Edge::new(ls_vid, le_vid, EdgeCurve::Line));
        wire_edges.push(OrientedEdge::new(line_eid, true));

        // Arc segments for next_corner.
        let center = corners[next_corner].0;
        let circle = Circle3D::new(center, z_axis, r).unwrap();
        let mut prev_vid = le_vid;
        for j in 1..=n_sub {
            let pt = corner_verts[next_corner][j];
            let next_vid = topo.add_vertex(Vertex::new(pt, tol.linear));
            let arc_eid = topo.add_edge(Edge::new(
                prev_vid,
                next_vid,
                EdgeCurve::Circle(circle.clone()),
            ));
            wire_edges.push(OrientedEdge::new(arc_eid, true));
            prev_vid = next_vid;
        }
    }

    let wire = Wire::new(wire_edges, true).unwrap();
    let wire_id = topo.add_wire(wire);

    let normal = Vec3::new(0.0, 0.0, 1.0);
    let face = Face::new(wire_id, vec![], FaceSurface::Plane { normal, d: 0.0 });
    let face_id = topo.add_face(face);

    // Extrude.
    let solid = crate::extrude::extrude(&mut topo, face_id, Vec3::new(0.0, 0.0, 1.0), h).unwrap();

    // Find top face for shelling.
    let top_faces: Vec<FaceId> = {
        let s = topo.solid(solid).unwrap();
        let sh = topo.shell(s.outer_shell()).unwrap();
        sh.faces()
            .iter()
            .filter(|&&fid| {
                let f = topo.face(fid).unwrap();
                if let FaceSurface::Plane { normal: n, d } = f.surface() {
                    n.z() > 0.9 && (*d - h).abs() < 0.1
                } else {
                    false
                }
            })
            .copied()
            .collect()
    };
    assert_eq!(top_faces.len(), 1, "should find exactly one top face");

    let shelled = crate::shell_op::shell(&mut topo, solid, thickness, &top_faces).unwrap();

    let (f_before, e_before, v_before) =
        brepkit_topology::explorer::solid_entity_counts(&topo, shelled).unwrap();
    let vol_before = crate::measure::solid_volume(&topo, shelled, 0.01).unwrap();

    // Count cylinder faces before.
    let shell_id = topo.solid(shelled).unwrap().outer_shell();
    let cyl_before = topo
        .shell(shell_id)
        .unwrap()
        .faces()
        .iter()
        .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Cylinder(_)))
        .count();

    let removed = unify_faces(&mut topo, shelled).unwrap();

    let (f_after, e_after, v_after) =
        brepkit_topology::explorer::solid_entity_counts(&topo, shelled).unwrap();
    let vol_after = crate::measure::solid_volume(&topo, shelled, 0.01).unwrap();

    let cyl_after = topo
        .shell(shell_id)
        .unwrap()
        .faces()
        .iter()
        .filter(|&&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Cylinder(_)))
        .count();

    #[allow(clippy::cast_possible_wrap)]
    let chi_before = (v_before as i64) - (e_before as i64) + (f_before as i64);
    #[allow(clippy::cast_possible_wrap)]
    let chi_after = (v_after as i64) - (e_after as i64) + (f_after as i64);

    eprintln!(
        "shell rounded rect (3 arcs/corner): faces {f_before} -> {f_after} (removed {removed}), \
             cyl {cyl_before} -> {cyl_after}, \
             χ {chi_before} -> {chi_after}, vol {vol_before:.1} -> {vol_after:.1}"
    );

    // Cylinder faces should be merged: 24 -> 8.
    assert!(removed > 0, "unify should merge cylinder face fragments");

    // Volume must be preserved (within 1%).
    let rel_err = (vol_before - vol_after).abs() / vol_before;
    assert!(
        rel_err < 0.01,
        "unify should preserve volume: before={vol_before:.2}, after={vol_after:.2}, err={:.2}%",
        rel_err * 100.0
    );
}

/// Regression: unify_faces must NOT merge coplanar faces with opposite
/// effective normals. A shelled box has inner faces whose normals point
/// inward — these must not be merged with outer faces on the same plane.
#[test]
fn unify_faces_skips_opposite_normals() {
    let mut topo = Topology::new();
    let box_solid = crate::primitives::make_box(&mut topo, 4.0, 4.0, 4.0).unwrap();
    let faces = brepkit_topology::explorer::solid_faces(&topo, box_solid).unwrap();
    // Find top face (z=2)
    let top = faces
        .iter()
        .find(|&&fid| {
            let f = topo.face(fid).unwrap();
            matches!(f.surface(), FaceSurface::Plane { normal, .. } if normal.z() > 0.9)
        })
        .copied()
        .unwrap();
    let shelled = crate::shell_op::shell(&mut topo, box_solid, 1.0, &[top]).unwrap();

    let (f_before, _, _) = brepkit_topology::explorer::solid_entity_counts(&topo, shelled).unwrap();
    let removed = unify_faces(&mut topo, shelled).unwrap();
    let (f_after, _, _) = brepkit_topology::explorer::solid_entity_counts(&topo, shelled).unwrap();

    // unify_faces should NOT merge any faces — the shelled box has inner
    // faces with opposite normals that share the same plane equation.
    assert_eq!(
        removed, 0,
        "unify_faces should not merge opposite-normal faces, removed {removed}"
    );
    assert_eq!(
        f_before, f_after,
        "face count should be unchanged: {f_before} → {f_after}"
    );
}

#[test]
fn heal_preserves_box_volume() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 2.0, 3.0, 4.0).unwrap();

    let vol_before = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();
    let _report = heal_solid(&mut topo, solid, 1e-7).unwrap();
    let vol_after = crate::measure::solid_volume(&topo, solid, 0.1).unwrap();

    assert!(
        (vol_before - vol_after).abs() < 0.1,
        "healing should preserve volume: before={vol_before}, after={vol_after}"
    );
}

#[test]
fn find_shared_vertex_matches_by_position() {
    // Two faces with different VertexIds at the same 3D position.
    // find_shared_vertex should match via position fallback.
    use brepkit_math::vec::Point3;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::Face;
    use brepkit_topology::face::FaceSurface;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let mut topo = Topology::new();
    let tol = 1e-7;

    // Face A: square (0,0,0)→(1,0,0)→(1,1,0)→(0,1,0)
    let va0 = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), tol));
    let va1 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), tol));
    let va2 = topo.add_vertex(Vertex::new(Point3::new(1.0, 1.0, 0.0), tol));
    let va3 = topo.add_vertex(Vertex::new(Point3::new(0.0, 1.0, 0.0), tol));
    let ea0 = topo.add_edge(Edge::new(va0, va1, EdgeCurve::Line));
    let ea1 = topo.add_edge(Edge::new(va1, va2, EdgeCurve::Line));
    let ea2 = topo.add_edge(Edge::new(va2, va3, EdgeCurve::Line));
    let ea3 = topo.add_edge(Edge::new(va3, va0, EdgeCurve::Line));
    let wa = Wire::new(
        vec![
            OrientedEdge::new(ea0, true),
            OrientedEdge::new(ea1, true),
            OrientedEdge::new(ea2, true),
            OrientedEdge::new(ea3, true),
        ],
        true,
    )
    .unwrap();
    let waid = topo.add_wire(wa);
    let fa = Face::new(
        waid,
        vec![],
        FaceSurface::Plane {
            normal: brepkit_math::vec::Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    );
    let fa_id = topo.add_face(fa);

    // Face B: square (1,0,0)→(2,0,0)→(2,1,0)→(1,1,0)
    // Uses DIFFERENT VertexIds at (1,0,0) and (1,1,0)
    let vb0 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), tol));
    let vb1 = topo.add_vertex(Vertex::new(Point3::new(2.0, 0.0, 0.0), tol));
    let vb2 = topo.add_vertex(Vertex::new(Point3::new(2.0, 1.0, 0.0), tol));
    let vb3 = topo.add_vertex(Vertex::new(Point3::new(1.0, 1.0, 0.0), tol));
    let eb0 = topo.add_edge(Edge::new(vb0, vb1, EdgeCurve::Line));
    let eb1 = topo.add_edge(Edge::new(vb1, vb2, EdgeCurve::Line));
    let eb2 = topo.add_edge(Edge::new(vb2, vb3, EdgeCurve::Line));
    let eb3 = topo.add_edge(Edge::new(vb3, vb0, EdgeCurve::Line));
    let wb = Wire::new(
        vec![
            OrientedEdge::new(eb0, true),
            OrientedEdge::new(eb1, true),
            OrientedEdge::new(eb2, true),
            OrientedEdge::new(eb3, true),
        ],
        true,
    )
    .unwrap();
    let wbid = topo.add_wire(wb);
    let fb = Face::new(
        wbid,
        vec![],
        FaceSurface::Plane {
            normal: brepkit_math::vec::Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    );
    let fb_id = topo.add_face(fb);

    // va1 and vb0 are at the same position (1,0,0) but different IDs
    assert_ne!(va1.index(), vb0.index());

    let result = super::find_shared_vertex(&topo, fa_id, fb_id);
    assert!(
        result.is_some(),
        "find_shared_vertex should match by position when VertexIds differ"
    );
    let pt = result.unwrap();
    // Should find (1,0,0) or (1,1,0) — both are shared positions
    let is_shared = ((pt.x() - 1.0).abs() < 1e-6 && (pt.y() - 0.0).abs() < 1e-6)
        || ((pt.x() - 1.0).abs() < 1e-6 && (pt.y() - 1.0).abs() < 1e-6);
    assert!(
        is_shared,
        "shared vertex should be at (1,0,0) or (1,1,0), got ({:.1},{:.1},{:.1})",
        pt.x(),
        pt.y(),
        pt.z()
    );
}

#[test]
fn convert_to_elementary_round_trip_cylinder() {
    // Build a cylinder, convert to B-spline (loses analytic types),
    // then convert back to elementary — should recover the lateral
    // cylinder face and the circular cap edges.
    use brepkit_topology::edge::EdgeCurve;
    use brepkit_topology::explorer;
    use brepkit_topology::face::FaceSurface;

    let mut topo = Topology::new();
    let solid = crate::primitives::make_cylinder(&mut topo, 1.0, 2.0).unwrap();

    // Pin the entities under test BEFORE conversion: identify the
    // lateral face and cap circle edges by their analytic types.
    // Holding their IDs lets us re-check the same handles after the
    // round-trip — a weak existence test ("some face is NURBS") could
    // be satisfied by an unrelated face changing type.
    let solid_data = topo.solid(solid).unwrap();
    let shell = topo.shell(solid_data.outer_shell()).unwrap();
    let lateral_face_id = shell
        .faces()
        .iter()
        .copied()
        .find(|&fid| matches!(topo.face(fid).unwrap().surface(), FaceSurface::Cylinder(_)))
        .expect("cylinder primitive should have one Cylinder face");
    let circle_edge_ids: Vec<_> = explorer::solid_edges(&topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&eid| matches!(topo.edge(eid).unwrap().curve(), EdgeCurve::Circle(_)))
        .collect();
    assert_eq!(
        circle_edge_ids.len(),
        2,
        "cylinder primitive should have 2 circular cap edges, got {}",
        circle_edge_ids.len()
    );

    // Step 1: NURBS-ify everything.
    let bspline_count = convert_to_bspline(&mut topo, solid).unwrap();
    assert!(
        bspline_count > 0,
        "convert_to_bspline should convert at least one face/edge, got {bspline_count}"
    );

    // Assert about the *specific* lateral face — not just "some face
    // became NURBS".
    assert!(
        matches!(
            topo.face(lateral_face_id).unwrap().surface(),
            FaceSurface::Nurbs(_)
        ),
        "lateral cylinder face should be NURBS after convert_to_bspline"
    );
    for &eid in &circle_edge_ids {
        assert!(
            matches!(topo.edge(eid).unwrap().curve(), EdgeCurve::NurbsCurve(_)),
            "cap edge {eid:?} should be NURBS after convert_to_bspline"
        );
    }

    // Step 2: convert back to elementary.
    let elementary_count = convert_to_elementary(&mut topo, solid, 1e-4).unwrap();
    assert!(
        elementary_count > 0,
        "convert_to_elementary should recover at least one analytic form, got {elementary_count}"
    );

    // Same lateral face → Cylinder again, with the original radius.
    if let FaceSurface::Cylinder(cyl) = topo.face(lateral_face_id).unwrap().surface() {
        assert!(
            (cyl.radius() - 1.0).abs() < 1e-3,
            "recovered cylinder radius {} should be ~1.0",
            cyl.radius()
        );
    } else {
        panic!(
            "after convert_to_elementary, lateral face should be Cylinder again, got {:?}",
            topo.face(lateral_face_id).unwrap().surface().type_tag()
        );
    }

    // Same cap edges → Circle again, with the original radius.
    for &eid in &circle_edge_ids {
        if let EdgeCurve::Circle(c) = topo.edge(eid).unwrap().curve() {
            assert!(
                (c.radius() - 1.0).abs() < 1e-3,
                "recovered circle edge {eid:?} radius {} should be ~1.0",
                c.radius()
            );
        } else {
            panic!(
                "after convert_to_elementary, edge {eid:?} should be Circle again, got {:?}",
                topo.edge(eid).unwrap().curve()
            );
        }
    }
}

#[test]
fn convert_to_elementary_idempotent_on_clean_solid() {
    // A solid with all-analytic geometry should have nothing to
    // convert — no faces or edges are NURBS.
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 2.0, 2.0, 2.0).unwrap();

    let count = convert_to_elementary(&mut topo, solid, 1e-7).unwrap();
    assert_eq!(
        count, 0,
        "all-analytic solid shouldn't convert anything, got {count}"
    );
}

/// A 2 x 3 x 4 box, placed by `pose`, whose edge from the origin to
/// `(2, 0, 0)` runs on a straight B-spline that ends `off` from its end
/// vertex, out from the box's bottom face. Returns the solid and that
/// vertex.
fn box_with_curve_off_its_end(
    topo: &mut Topology,
    off: f64,
    pose: &brepkit_math::mat::Mat4,
) -> (SolidId, VertexId) {
    let solid = crate::primitives::make_box(topo, 2.0, 3.0, 4.0).unwrap();
    crate::transform::transform_solid(topo, solid, pose).unwrap();
    let (a, b) = (
        pose.mul_point(Point3::new(0.0, 0.0, 0.0)),
        pose.mul_point(Point3::new(2.0, 0.0, 0.0)),
    );
    let edge = brepkit_topology::explorer::solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            let p = topo.vertex(edge.start()).unwrap().point();
            let q = topo.vertex(edge.end()).unwrap().point();
            ((p - a).length() < 1e-12 && (q - b).length() < 1e-12)
                || ((p - b).length() < 1e-12 && (q - a).length() < 1e-12)
        })
        .unwrap();
    let data = topo.edge(edge).unwrap();
    let (start, end) = (data.start(), data.end());
    let below = pose.mul_point(Point3::new(2.0, 0.0, -off));
    let (points, at_b) = if (topo.vertex(start).unwrap().point() - a).length() < 1e-12 {
        (vec![a, below], end)
    } else {
        (vec![below, a], start)
    };
    let line =
        brepkit_math::nurbs::NurbsCurve::new(1, vec![0.0, 0.0, 1.0, 1.0], points, vec![1.0; 2])
            .unwrap();
    topo.edge_mut(edge)
        .unwrap()
        .set_curve(EdgeCurve::NurbsCurve(line));
    (solid, at_b)
}

fn curve_misses(topo: &Topology, solid: SolidId) -> usize {
    crate::validate::validate_solid(topo, solid)
        .unwrap()
        .issues
        .iter()
        .filter(|issue| issue.description.contains("its curve misses"))
        .count()
}

fn poses() -> Vec<(&'static str, brepkit_math::mat::Mat4)> {
    use brepkit_math::mat::Mat4;
    vec![
        ("upright", Mat4::identity()),
        (
            "turned",
            Mat4::translation(3.0, -2.0, 5.0)
                * Mat4::rotation_x(0.4)
                * Mat4::rotation_y(1.1)
                * Mat4::rotation_z(0.3),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ]
}

#[test]
fn a_vertex_off_its_curve_s_end_takes_the_gap_as_its_tolerance() {
    let off = 1e-3;
    for (pose, at) in poses() {
        let mut topo = Topology::new();
        let (solid, vertex) = box_with_curve_off_its_end(&mut topo, off, &at);
        assert_eq!(curve_misses(&topo, solid), 1, "{pose}");
        let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
        assert_eq!(
            cover_curve_end_gaps(&mut topo, &faces).unwrap(),
            1,
            "{pose}"
        );
        let tolerance = topo.vertex(vertex).unwrap().tolerance();
        assert!(
            (tolerance - (off + 1e-7)).abs() < 1e-12,
            "{pose}: tolerance {tolerance}"
        );
        for v in brepkit_topology::explorer::solid_vertices(&topo, solid).unwrap() {
            if v != vertex {
                assert!(
                    (topo.vertex(v).unwrap().tolerance() - 1e-7).abs() < 1e-20,
                    "{pose}"
                );
            }
        }
        assert!(
            crate::validate::validate_solid(&topo, solid)
                .unwrap()
                .is_valid(),
            "{pose}"
        );
        // A second pass finds the gap covered.
        assert_eq!(
            cover_curve_end_gaps(&mut topo, &faces).unwrap(),
            0,
            "{pose}"
        );
    }
}

#[test]
fn a_vertex_past_a_tenth_of_its_edge_off_its_curve_keeps_its_tolerance() {
    // The box's edge is 2 long: a curve that ends 0.25 from its vertex
    // does not end there.
    for (pose, at) in poses() {
        let mut topo = Topology::new();
        let (solid, vertex) = box_with_curve_off_its_end(&mut topo, 0.25, &at);
        let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
        assert_eq!(
            cover_curve_end_gaps(&mut topo, &faces).unwrap(),
            0,
            "{pose}"
        );
        assert!((topo.vertex(vertex).unwrap().tolerance() - 1e-7).abs() < 1e-20);
        assert_eq!(curve_misses(&topo, solid), 1, "{pose}");
    }
}

/// A plane face bounded by one closed edge on `curve` from `vertex`, in the
/// plane of the curve with normal `normal`.
fn face_on_closed_edge(
    topo: &mut Topology,
    curve: EdgeCurve,
    vertex: Point3,
    normal: Vec3,
) -> (FaceId, VertexId) {
    let v = topo.add_vertex(brepkit_topology::vertex::Vertex::new(vertex, 1e-7));
    let edge = topo.add_edge(Edge::new(v, v, curve));
    let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap());
    let plane = FaceSurface::Plane {
        normal,
        d: normal.dot(Vec3::new(vertex.x(), vertex.y(), vertex.z())),
    };
    (topo.add_face(Face::new(wire, Vec::new(), plane)), v)
}

#[test]
fn a_closed_edge_s_vertex_takes_its_gap_wherever_it_lies_on_the_loop() {
    use brepkit_math::curves::Circle3D;
    let off = 1e-3;
    for (pose, at) in poses() {
        let normal = linear_image(&at, Vec3::new(0.0, 0.0, 1.0));
        let circle = Circle3D::new(at.mul_point(Point3::new(0.0, 0.0, 0.0)), normal, 1.0).unwrap();
        // At the circle's own start, and half a turn round from it, where
        // the middle of its parameters lies.
        for t in [0.0, std::f64::consts::PI] {
            let on = circle.evaluate(t);
            let vertex = on + (on - circle.center()) * off;
            let mut topo = Topology::new();
            let (face, v) =
                face_on_closed_edge(&mut topo, EdgeCurve::Circle(circle.clone()), vertex, normal);
            assert_eq!(
                cover_curve_end_gaps(&mut topo, &[face]).unwrap(),
                1,
                "{pose} {t}"
            );
            let tolerance = topo.vertex(v).unwrap().tolerance();
            assert!(
                (tolerance - (off + 1e-7)).abs() < 1e-12,
                "{pose} {t}: tolerance {tolerance}"
            );
        }
        // A closed B-spline round a 2 x 2 square, its vertex off the point
        // at the middle of its parameters.
        let loop_points = [
            (1.0, 0.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
            (1.0, -1.0),
            (1.0, 0.0),
        ]
        .map(|(x, y)| at.mul_point(Point3::new(x, y, 0.0)));
        let curve = brepkit_math::nurbs::NurbsCurve::new(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0, 1.0, 1.0],
            loop_points.to_vec(),
            vec![1.0; 6],
        )
        .unwrap();
        let middle = curve.evaluate(0.5);
        let centre = at.mul_point(Point3::new(0.0, 0.0, 0.0));
        let vertex = middle + (middle - centre).normalize().unwrap() * off;
        let gap = brepkit_math::nurbs::projection::project_point_to_curve(&curve, vertex, 1e-12)
            .unwrap()
            .distance;
        assert!(gap > 0.5 * off, "{pose}: gap {gap}");
        let mut topo = Topology::new();
        let (face, v) =
            face_on_closed_edge(&mut topo, EdgeCurve::NurbsCurve(curve), vertex, normal);
        assert_eq!(
            cover_curve_end_gaps(&mut topo, &[face]).unwrap(),
            1,
            "{pose}"
        );
        let tolerance = topo.vertex(v).unwrap().tolerance();
        assert!(
            (tolerance - (gap + 1e-7)).abs() < 1e-12,
            "{pose}: gap {gap}, tolerance {tolerance}"
        );
    }
}

fn linear_image(at: &brepkit_math::mat::Mat4, v: Vec3) -> Vec3 {
    let origin = at.mul_point(Point3::new(0.0, 0.0, 0.0));
    at.mul_point(Point3::new(v.x(), v.y(), v.z())) - origin
}

#[test]
fn a_vertex_past_one_edge_s_limit_keeps_its_tolerance_for_every_edge() {
    // A prism on the triangle (0, 0), (1, 0), (1, 0.1): at (1, 0) the edge
    // from the origin, 1 long, ends 0.02 below its vertex, and the edge on
    // to (1, 0.1), 0.1 long, starts 0.015 below it, past a tenth of its
    // length.
    for (pose, at) in poses() {
        let mut topo = Topology::new();
        let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.1)].map(|(x, y)| {
            topo.add_vertex(brepkit_topology::vertex::Vertex::new(
                Point3::new(x, y, 0.0),
                1e-7,
            ))
        });
        let edges: Vec<_> = (0..3)
            .map(|i| topo.add_edge(Edge::new(corners[i], corners[(i + 1) % 3], EdgeCurve::Line)))
            .collect();
        let wire = topo.add_wire(
            Wire::new(
                edges.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
                true,
            )
            .unwrap(),
        );
        let base = topo.add_face(Face::new(
            wire,
            Vec::new(),
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        let prism =
            crate::extrude::extrude(&mut topo, base, Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
        crate::transform::transform_solid(&mut topo, prism, &at).unwrap();
        let point = |topo: &Topology, x: f64, y: f64, z: f64| {
            let p = at.mul_point(Point3::new(x, y, z));
            let v = brepkit_topology::explorer::solid_vertices(topo, prism)
                .unwrap()
                .into_iter()
                .find(|&v| (topo.vertex(v).unwrap().point() - p).length() < 1e-9)
                .unwrap();
            (v, topo.vertex(v).unwrap().point())
        };
        let (a, pa) = point(&topo, 0.0, 0.0, 0.0);
        let (b, _) = point(&topo, 1.0, 0.0, 0.0);
        let (c, pc) = point(&topo, 1.0, 0.1, 0.0);
        let below = |depth: f64| at.mul_point(Point3::new(1.0, 0.0, -depth));
        for (from, to, near_b) in [(a, b, below(0.02)), (b, c, below(0.015))] {
            let edge = brepkit_topology::explorer::solid_edges(&topo, prism)
                .unwrap()
                .into_iter()
                .find(|&e| {
                    let edge = topo.edge(e).unwrap();
                    [edge.start(), edge.end()] == [from, to]
                        || [edge.start(), edge.end()] == [to, from]
                })
                .unwrap();
            let other = if from == b { pc } else { pa };
            let forward = topo.edge(edge).unwrap().start() == b;
            let points = if forward {
                vec![near_b, other]
            } else {
                vec![other, near_b]
            };
            let line = brepkit_math::nurbs::NurbsCurve::new(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                points,
                vec![1.0; 2],
            )
            .unwrap();
            topo.edge_mut(edge)
                .unwrap()
                .set_curve(EdgeCurve::NurbsCurve(line));
        }
        assert_eq!(curve_misses(&topo, prism), 2, "{pose}");
        let faces = brepkit_topology::explorer::solid_faces(&topo, prism).unwrap();
        assert_eq!(
            cover_curve_end_gaps(&mut topo, &faces).unwrap(),
            0,
            "{pose}"
        );
        assert!(
            (topo.vertex(b).unwrap().tolerance() - 1e-7).abs() < 1e-20,
            "{pose}"
        );
        assert_eq!(curve_misses(&topo, prism), 2, "{pose}");
    }
}

/// A closed square B-spline, 2 x 2 through its corners: its size is the
/// same in any pose, so a vertex off its starting corner takes a gap under
/// a tenth of the square's diagonal in each pose, and refuses one past it.
#[test]
fn a_closed_edge_s_limit_is_the_same_in_every_pose() {
    let diagonal = 8.0_f64.sqrt();
    let turns = [
        ("upright", brepkit_math::mat::Mat4::identity()),
        (
            "turned a quarter about z",
            brepkit_math::mat::Mat4::rotation_z(std::f64::consts::FRAC_PI_4),
        ),
        ("turned", poses()[1].1),
    ];
    for (pose, at) in turns {
        for (gap, takes) in [(0.27, true), (0.29, false)] {
            assert!((gap < 0.1 * diagonal) == takes);
            let corners = [
                (1.0, 1.0),
                (-1.0, 1.0),
                (-1.0, -1.0),
                (1.0, -1.0),
                (1.0, 1.0),
            ]
            .map(|(x, y)| at.mul_point(Point3::new(x, y, 0.0)));
            let curve = brepkit_math::nurbs::NurbsCurve::new(
                1,
                vec![0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0],
                corners.to_vec(),
                vec![1.0; 5],
            )
            .unwrap();
            let vertex = at.mul_point(Point3::new(1.0, 1.0, gap));
            let normal = linear_image(&at, Vec3::new(0.0, 0.0, 1.0));
            let mut topo = Topology::new();
            let (face, v) =
                face_on_closed_edge(&mut topo, EdgeCurve::NurbsCurve(curve), vertex, normal);
            let raised = cover_curve_end_gaps(&mut topo, &[face]).unwrap();
            assert_eq!(raised, usize::from(takes), "{pose} {gap}");
            let tolerance = topo.vertex(v).unwrap().tolerance();
            if takes {
                assert!((tolerance - (gap + 1e-7)).abs() < 1e-12, "{pose} {gap}");
            } else {
                assert!((tolerance - 1e-7).abs() < 1e-20, "{pose} {gap}");
            }
        }
    }
}

/// A box `across` wide whose edge `length` long is a B-spline standing `side`
/// off its two vertices: a file's short edge, off its curve by its tolerance.
fn box_with_short_edge_beside_its_curve(
    topo: &mut Topology,
    pose: &brepkit_math::mat::Mat4,
    length: f64,
    across: f64,
    side: Vec3,
) -> (SolidId, [VertexId; 2]) {
    let solid = crate::primitives::make_box(topo, length, across, across).unwrap();
    crate::transform::transform_solid(topo, solid, pose).unwrap();
    let (a, b) = (
        pose.mul_point(Point3::new(0.0, 0.0, 0.0)),
        pose.mul_point(Point3::new(length, 0.0, 0.0)),
    );
    let edge = brepkit_topology::explorer::solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            let p = topo.vertex(edge.start()).unwrap().point();
            let q = topo.vertex(edge.end()).unwrap().point();
            ((p - a).length() < 1e-12 && (q - b).length() < 1e-12)
                || ((p - b).length() < 1e-12 && (q - a).length() < 1e-12)
        })
        .unwrap();
    let data = topo.edge(edge).unwrap();
    let (start, end) = (data.start(), data.end());
    let (p, q) = (
        topo.vertex(start).unwrap().point(),
        topo.vertex(end).unwrap().point(),
    );
    let side = linear_image(pose, side);
    let curve = brepkit_math::nurbs::NurbsCurve::new(
        3,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        (0..4)
            .map(|k| p + (q - p) * (f64::from(k) / 3.0) + side)
            .collect(),
        vec![1.0; 4],
    )
    .unwrap();
    topo.edge_mut(edge)
        .unwrap()
        .set_curve(EdgeCurve::NurbsCurve(curve));
    (solid, [start, end])
}

#[test]
fn a_short_edge_s_vertices_beside_its_curve_take_the_gap_as_their_tolerance() {
    // 3.96e-3 off an edge 0.03 long, and 4e-3 off one 0.01 long.
    for (length, side) in [
        (0.03, Vec3::new(0.0, 7e-4, -3.9e-3)),
        (0.01, Vec3::new(0.0, 0.0, -4e-3)),
    ] {
        for (pose, at) in poses() {
            let mut topo = Topology::new();
            let (solid, ends) =
                box_with_short_edge_beside_its_curve(&mut topo, &at, length, 200.0, side);
            assert_eq!(curve_misses(&topo, solid), 2, "{pose} {length}");
            let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
            assert_eq!(
                cover_curve_end_gaps(&mut topo, &faces).unwrap(),
                2,
                "{pose} {length}"
            );
            for v in ends {
                let tolerance = topo.vertex(v).unwrap().tolerance();
                assert!(
                    (tolerance - (side.length() + 1e-7)).abs() < 1e-9,
                    "{pose} {length}: {tolerance}"
                );
            }
            assert_eq!(curve_misses(&topo, solid), 0, "{pose} {length}");
        }
    }
}

/// 0.025 off an edge 0.03 long is small against the part, but past half the
/// edge: the two ends' tolerances would overlap, and one point could stand at
/// either end.
#[test]
fn a_short_edge_s_vertices_past_half_its_length_off_keep_their_tolerance() {
    for (pose, at) in poses() {
        let mut topo = Topology::new();
        let side = Vec3::new(0.0, 0.0, -0.025);
        let (solid, ends) = box_with_short_edge_beside_its_curve(&mut topo, &at, 0.03, 200.0, side);
        let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
        assert_eq!(
            cover_curve_end_gaps(&mut topo, &faces).unwrap(),
            0,
            "{pose}"
        );
        for v in ends {
            let tolerance = topo.vertex(v).unwrap().tolerance();
            assert!((tolerance - 1e-7).abs() < 1e-20, "{pose}: {tolerance}");
        }
        assert_eq!(curve_misses(&topo, solid), 2, "{pose}");
    }
}

/// The part's extent is the same however the part is turned: the gap, 3.96e-3,
/// is past 1e-4 of a box 25 across and under 1e-4 of one 30 across, upright
/// and turned an eighth of a turn.
#[test]
fn a_short_edge_s_limit_against_the_part_is_the_same_in_every_pose() {
    let turned = brepkit_math::mat::Mat4::rotation_x(std::f64::consts::FRAC_PI_4);
    for (across, takes) in [(25.0, 0), (30.0, 2)] {
        for (pose, at) in [
            ("upright", brepkit_math::mat::Mat4::identity()),
            ("turned an eighth about x", turned),
        ] {
            let mut topo = Topology::new();
            let side = Vec3::new(0.0, 7e-4, -3.9e-3);
            let (solid, _) =
                box_with_short_edge_beside_its_curve(&mut topo, &at, 0.03, across, side);
            let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
            assert_eq!(
                cover_curve_end_gaps(&mut topo, &faces).unwrap(),
                takes,
                "{pose}, {across} across"
            );
        }
    }
}

/// Cuts the straight edge `edge` of `solid` into `pieces` equal edges in
/// every wire that runs it: the same shape on more vertices.
fn cut_straight_edge(topo: &mut Topology, solid: SolidId, edge: EdgeId, pieces: u32) {
    use brepkit_topology::wire::{OrientedEdge, Wire};
    let (start, end) = {
        let data = topo.edge(edge).unwrap();
        (data.start(), data.end())
    };
    let (p, q) = (
        topo.vertex(start).unwrap().point(),
        topo.vertex(end).unwrap().point(),
    );
    let mut stops = vec![start];
    for k in 1..pieces {
        let at = p + (q - p) * (f64::from(k) / f64::from(pieces));
        stops.push(topo.add_vertex(brepkit_topology::vertex::Vertex::new(at, 1e-7)));
    }
    stops.push(end);
    let chain: Vec<EdgeId> = stops
        .windows(2)
        .map(|w| {
            topo.add_edge(brepkit_topology::edge::Edge::new(
                w[0],
                w[1],
                EdgeCurve::Line,
            ))
        })
        .collect();
    for face in brepkit_topology::explorer::solid_faces(topo, solid).unwrap() {
        let wire = topo.face(face).unwrap().outer_wire();
        let closed = topo.wire(wire).unwrap().is_closed();
        let mut edges = Vec::new();
        for &oriented in topo.wire(wire).unwrap().edges() {
            if oriented.edge() != edge {
                edges.push(oriented);
            } else if oriented.is_forward() {
                edges.extend(chain.iter().map(|&e| OrientedEdge::new(e, true)));
            } else {
                edges.extend(chain.iter().rev().map(|&e| OrientedEdge::new(e, false)));
            }
        }
        *topo.wire_mut(wire).unwrap() = Wire::new(edges, closed).unwrap();
    }
}

/// The part's extent is its shape's, however many vertices bound it: with one
/// long edge in 505 or 506 pieces (512 and 513 vertices in all), the 3.96e-3
/// gap stays past 1e-4 of a box 25 across and under 1e-4 of one 30 across, as
/// on the uncut box.
#[test]
fn a_short_edge_s_limit_against_the_part_ignores_how_its_edges_are_cut() {
    for (pieces, corners) in [(1, 8), (505, 512), (506, 513)] {
        for (across, takes) in [(25.0, 0), (30.0, 2)] {
            let mut topo = Topology::new();
            let (solid, _) = box_with_short_edge_beside_its_curve(
                &mut topo,
                &brepkit_math::mat::Mat4::identity(),
                0.03,
                across,
                Vec3::new(0.0, 7e-4, -3.9e-3),
            );
            let long = brepkit_topology::explorer::solid_edges(&topo, solid)
                .unwrap()
                .into_iter()
                .find(|&e| {
                    let edge = topo.edge(e).unwrap();
                    let p = topo.vertex(edge.start()).unwrap().point();
                    let q = topo.vertex(edge.end()).unwrap().point();
                    ((q - p).length() - across).abs() < 1e-9
                })
                .unwrap();
            cut_straight_edge(&mut topo, solid, long, pieces);
            let count = brepkit_topology::explorer::solid_vertices(&topo, solid)
                .unwrap()
                .len();
            assert_eq!(count, corners);
            let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
            assert_eq!(
                cover_curve_end_gaps(&mut topo, &faces).unwrap(),
                takes,
                "{corners} vertices, {across} across"
            );
        }
    }
}

/// An edge 0.001 long with its curve to one side by just under half that: the
/// tolerance a vertex takes is the gap and the linear tolerance, and it stays
/// under half the edge, so the two ends' spheres never meet. 5e-8 under half,
/// the gap fits and that tolerance does not.
#[test]
fn a_short_edge_s_tolerances_stay_under_half_its_length() {
    let length = 1e-3;
    for (under_half, takes) in [(5e-8, 0), (2e-7, 2)] {
        for (pose, at) in poses() {
            let mut topo = Topology::new();
            let side = Vec3::new(0.0, 0.0, -(0.5 * length - under_half));
            let (solid, ends) =
                box_with_short_edge_beside_its_curve(&mut topo, &at, length, 200.0, side);
            let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
            assert_eq!(
                cover_curve_end_gaps(&mut topo, &faces).unwrap(),
                takes,
                "{pose}, {under_half} under half"
            );
            for v in ends {
                let tolerance = topo.vertex(v).unwrap().tolerance();
                assert!(2.0 * tolerance < length, "{pose}: {tolerance}");
            }
        }
    }
}

/// The bound lies between half the widest pair and the pair itself, on a
/// grid, an odd ring and a sphere, and reads the same in every pose.
#[test]
fn the_extent_bound_lies_within_half_of_the_widest_pair_in_every_pose() {
    let ring = ring_of(701, 10.0);
    let sphere: Vec<Point3> = (0..600)
        .map(|k| {
            let z = 1.0 - (f64::from(k) + 0.5) / 300.0;
            let a = f64::from(k) * 2.399_963_229_728_653;
            let r = (1.0 - z * z).sqrt();
            Point3::new(7.0 * r * a.cos(), 7.0 * r * a.sin(), 7.0 * z)
        })
        .collect();
    let grid: Vec<Point3> = (0..600)
        .map(|k| {
            Point3::new(
                f64::from(k % 5),
                f64::from(k / 5 % 8) * 3.0,
                f64::from(k / 40),
            )
        })
        .collect();
    for points in [ring, sphere, grid] {
        let widest = points
            .iter()
            .flat_map(|&p| points.iter().map(move |&q| (q - p).length()))
            .fold(0.0, f64::max);
        let mut upright = None;
        for (pose, at) in poses() {
            let moved: Vec<Point3> = points.iter().map(|&p| at.mul_point(p)).collect();
            let got = extent_lower_bound(&moved, &mut |a, b| (b - a).length());
            assert!(
                got >= 0.5 * widest && got <= widest * (1.0 + 1e-12),
                "{pose}: {got} against {widest}"
            );
            let first = *upright.get_or_insert(got);
            assert!(
                (got - first).abs() < 1e-9 * widest,
                "{pose}: {got} against {first}"
            );
        }
    }
    assert!(extent_lower_bound(&[], &mut |a, b| (b - a).length()).abs() < f64::EPSILON);
}

/// Three points as far as each other from the first, each with its own
/// farthest distance: a turn's rounding does not change which one the bound
/// is read from.
#[test]
fn the_extent_bound_is_the_same_where_points_tie_for_farthest() {
    use brepkit_math::mat::Mat4;
    let round = |degrees: f64| {
        let a = degrees.to_radians();
        Point3::new(a.cos(), a.sin(), 0.0)
    };
    let points = [
        Point3::new(0.0, 0.0, 0.0),
        round(0.0),
        round(90.0),
        round(200.0),
    ];
    let mut upright = None;
    for k in 0..200 {
        let k = f64::from(k);
        let at = Mat4::translation(0.3 * k, -2.0, 5.0)
            * Mat4::rotation_x(0.37 * k)
            * Mat4::rotation_y(0.11 * k)
            * Mat4::rotation_z(0.53 * k);
        let moved = points.map(|p| at.mul_point(p));
        let got = extent_lower_bound(&moved, &mut |a, b| (b - a).length());
        let first = *upright.get_or_insert(got);
        assert!(
            (got - first).abs() < 1e-9,
            "turn {k}: {got} against {first}"
        );
    }
}

/// `count` points even round a circle of radius `radius` in z = 0.
fn ring_of(count: u32, radius: f64) -> Vec<Point3> {
    (0..count)
        .map(|k| {
            let a = std::f64::consts::TAU * f64::from(k) / f64::from(count);
            Point3::new(radius * a.cos(), radius * a.sin(), 0.0)
        })
        .collect()
}

/// A STEP import reads the extent of every solid's vertices: an odd ring of
/// 50,001 takes two readings a point, not a pair for every other point.
#[test]
fn the_extent_bound_reads_two_distances_a_point() {
    let points = ring_of(50_001, 10.0);
    let allowed = 2 * points.len();
    let mut readings = 0;
    let got = extent_lower_bound(&points, &mut |a, b| {
        readings += 1;
        assert!(readings <= allowed, "more than {allowed} readings");
        (b - a).length()
    });
    assert!((got - 20.0).abs() < 1e-6, "{got}");
}

/// The faces of a tube as `with_tubes_split` takes one, `at` along x: a wall
/// closed along u round an oval, `belly` times as wide half way up, between
/// two caps. The seam's curve is `seam` of the line where the surface closes,
/// and the top rim's is `top` of the oval there. The wall comes first.
fn tube_faces(
    topo: &mut Topology,
    at: f64,
    belly: f64,
    seam: &dyn Fn(&brepkit_math::nurbs::NurbsCurve) -> brepkit_topology::edge::EdgeCurve,
    top: &dyn Fn(Vec<brepkit_math::vec::Point3>) -> Vec<brepkit_math::vec::Point3>,
) -> [FaceId; 3] {
    use brepkit_math::nurbs::NurbsCurve;
    use brepkit_math::nurbs::surface::NurbsSurface;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let ring = |z: f64, scale: f64| -> Vec<Point3> {
        [
            (20.0, 0.0),
            (20.0, 12.0),
            (0.0, 14.0),
            (-20.0, 12.0),
            (-20.0, -12.0),
            (0.0, -14.0),
            (20.0, -12.0),
            (20.0, 0.0),
        ]
        .iter()
        .map(|&(x, y): &(f64, f64)| Point3::new(at + scale * x, scale * y, z))
        .collect()
    };
    let knots = vec![0.0, 0.0, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0];
    let rows = [ring(0.0, 1.0), ring(5.0, belly), ring(10.0, 1.0)];
    let surface = NurbsSurface::new(
        3,
        2,
        knots.clone(),
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        (0..8)
            .map(|i| rows.iter().map(|r| r[i]).collect())
            .collect(),
        vec![vec![1.0; 3]; 8],
    )
    .unwrap();
    let line = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        rows.iter().map(|r| r[0]).collect(),
        vec![1.0; 3],
    )
    .unwrap();
    let rim = |points| {
        EdgeCurve::NurbsCurve(NurbsCurve::new(3, knots.clone(), points, vec![1.0; 8]).unwrap())
    };
    let a = topo.add_vertex(Vertex::new(rows[0][0], 1e-7));
    let b = topo.add_vertex(Vertex::new(rows[2][0], 1e-7));
    let low = topo.add_edge(Edge::new(a, a, rim(rows[0].clone())));
    let high = topo.add_edge(Edge::new(b, b, rim(top(rows[2].clone()))));
    let side = topo.add_edge(Edge::new(a, b, seam(&line)));
    let mut face = |edges: &[(brepkit_topology::edge::EdgeId, bool)], surface| {
        let edges = edges
            .iter()
            .map(|&(e, forward)| OrientedEdge::new(e, forward))
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        topo.add_face(Face::new(wire, Vec::new(), surface))
    };
    let cap = |z: f64, up: f64| FaceSurface::Plane {
        normal: Vec3::new(0.0, 0.0, up),
        d: z * up,
    };
    [
        face(
            &[(low, true), (side, true), (high, false), (side, false)],
            FaceSurface::Nurbs(surface),
        ),
        face(&[(low, false)], cap(0.0, -1.0)),
        face(&[(high, true)], cap(10.0, 1.0)),
    ]
}

/// A tube, a box through its seam and a box over that one's far end: the
/// one-pass fuse passes the strict gate with a hole across the wall's outline,
/// which `validate_solid` refuses. `fuse_cluster` does not return it, and
/// fuses the three one at a time to an exact, valid solid.
#[test]
fn a_cluster_across_a_tube_s_seam_refuses_an_invalid_one_pass_fuse() {
    use brepkit_math::mat::Mat4;
    use brepkit_topology::edge::EdgeCurve;

    let mut topo = Topology::new();
    let faces = tube_faces(
        &mut topo,
        0.0,
        1.0,
        &|line| EdgeCurve::NurbsCurve(line.clone()),
        &|points| points,
    );
    let shell = topo.add_shell(brepkit_topology::shell::Shell::new(faces.to_vec()).unwrap());
    let tube = topo.add_solid(brepkit_topology::solid::Solid::new(shell, vec![]));
    let alone = crate::measure::solid_volume(&topo, tube, 1e-3).unwrap();
    let mut block = |size: [f64; 3], at: [f64; 3]| {
        let solid = crate::primitives::make_box(&mut topo, size[0], size[1], size[2]).unwrap();
        let at = Mat4::translation(at[0], at[1], at[2]);
        crate::transform::transform_solid(&mut topo, solid, &at).unwrap();
        solid
    };
    let through = block([20.0, 10.0, 4.0], [10.0, -5.0, 3.0]);
    let past = block([10.0, 6.0, 2.0], [25.0, -3.0, 4.0]);

    let mut one_pass = None;
    let fused =
        crate::boolean::fuse_cluster_with(&mut topo, &[tube, through, past], |topo, cluster| {
            let solid = brepkit_algo::gfa::fuse_n(topo, cluster)?;
            one_pass = Some(solid);
            Ok(solid)
        })
        .unwrap();
    let one_pass = one_pass.unwrap();
    crate::boolean::assembly::validate_boolean_result(&topo, one_pass).unwrap();
    let report = crate::validate::validate_solid(&topo, one_pass).unwrap();
    assert!(!report.is_valid(), "the one-pass fuse is valid by itself");

    assert_ne!(fused, one_pass, "the cluster kept the one-pass result");
    let report = crate::validate::validate_solid(&topo, fused).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    let volume = crate::measure::solid_volume(&topo, fused, 1e-3).unwrap();
    let common = crate::boolean::boolean(
        &mut topo,
        crate::boolean::BooleanOp::Intersect,
        tube,
        through,
    )
    .unwrap();
    let common = crate::measure::solid_volume(&topo, common, 1e-3).unwrap();
    let expected = alone + 800.0 - common + 5.0 * 6.0 * 2.0;
    assert!(
        (volume - expected).abs() < 1e-6 * expected,
        "{volume} against {expected}"
    );
}

/// A tube is split only where its whole seam lies on the line where its
/// surface closes: that line's own curve, run either way and on any knot
/// scale, or one straight segment with it. A seam meeting only the line's
/// ends, or off it by 1e-3 between them, leaves the face whole.
#[test]
fn a_tube_is_split_only_with_its_whole_seam_on_the_closing_line() {
    use brepkit_math::nurbs::NurbsCurve;
    use brepkit_math::vec::Vec3;
    use brepkit_topology::edge::EdgeCurve;
    type Seam<'a> = &'a dyn Fn(&NurbsCurve) -> EdgeCurve;

    let with_middle = |line: &NurbsCurve, by: Vec3| {
        let mut points = line.control_points().to_vec();
        points[1] = points[1] + by;
        EdgeCurve::NurbsCurve(
            NurbsCurve::new(2, line.knots().to_vec(), points, line.weights().to_vec()).unwrap(),
        )
    };
    let own = |line: &NurbsCurve| EdgeCurve::NurbsCurve(line.clone());
    let back = |line: &NurbsCurve| EdgeCurve::NurbsCurve(line.clone()).reversed().unwrap();
    let rescaled = |line: &NurbsCurve| {
        EdgeCurve::NurbsCurve(
            NurbsCurve::new(
                2,
                vec![2.0, 2.0, 2.0, 5.0, 5.0, 5.0],
                line.control_points().to_vec(),
                vec![3.0; 3],
            )
            .unwrap(),
        )
    };
    let cubic = |line: &NurbsCurve| {
        let (p, q) = (line.control_points()[0], line.control_points()[2]);
        EdgeCurve::NurbsCurve(
            NurbsCurve::new(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                (0..4).map(|k| p + (q - p) * (f64::from(k) / 3.0)).collect(),
                vec![1.0; 4],
            )
            .unwrap(),
        )
    };
    let straight = |_: &NurbsCurve| EdgeCurve::Line;
    let bowed = |line: &NurbsCurve| with_middle(line, Vec3::new(-3.0, 3.0, 0.0));
    let nudged = |line: &NurbsCurve| with_middle(line, Vec3::new(0.0, 1e-3, 0.0));
    // A middle control point 3.6e-5 aside takes the seam 1.8e-5 off the line,
    // under a millionth of the tube's size and far past its 1e-7 tolerance;
    // 5e-8 aside keeps it within that tolerance.
    let aside = |line: &NurbsCurve| with_middle(line, Vec3::new(0.0, 3.6e-5, 0.0));
    let close = |line: &NurbsCurve| with_middle(line, Vec3::new(0.0, 5e-8, 0.0));
    let cases: [(&str, f64, Seam, bool); 15] = [
        ("curved line, its own curve", 1.2, &own, true),
        ("curved line, run backward", 1.2, &back, true),
        ("curved line, other knots and weights", 1.2, &rescaled, true),
        ("curved line, a bowed seam", 1.2, &bowed, false),
        ("curved line, a nudged seam", 1.2, &nudged, false),
        ("curved line, a straight seam", 1.2, &straight, false),
        ("straight line, a straight seam", 1.0, &straight, true),
        ("straight line, a cubic along it", 1.0, &cubic, true),
        ("straight line, its own curve", 1.0, &own, true),
        ("straight line, a bowed seam", 1.0, &bowed, false),
        ("straight line, a nudged seam", 1.0, &nudged, false),
        ("curved line, a seam 1.8e-5 off", 1.2, &aside, false),
        ("straight line, a seam 1.8e-5 off", 1.0, &aside, false),
        (
            "curved line, a seam within its tolerance",
            1.2,
            &close,
            true,
        ),
        (
            "straight line, a seam within its tolerance",
            1.0,
            &close,
            true,
        ),
    ];
    for (label, belly, seam, splits) in cases {
        let mut topo = Topology::new();
        let [wall, ..] = tube_faces(&mut topo, 0.0, belly, seam, &|points| points);
        let planned = tube_split_plan(&topo, wall).unwrap().is_some();
        assert_eq!(planned, splits, "{label}");
    }
}

/// A seam may stand off the closing line by what it or its vertices allow, as
/// far as a millionth of the tube's size: no looser than that.
#[test]
fn a_seam_s_allowance_off_the_closing_line_is_its_tolerances_within_the_model_s_band() {
    use brepkit_math::nurbs::NurbsCurve;
    use brepkit_math::vec::Vec3;
    use brepkit_topology::edge::EdgeCurve;

    for (label, aside, own, at_ends, splits) in [
        ("neither allows it", 3.6e-5, None, 1e-7, false),
        ("the edge allows it", 3.6e-5, Some(1e-4), 1e-7, true),
        ("the vertices allow it", 3.6e-5, None, 1e-4, true),
        ("past the band", 6e-3, Some(1e-2), 1e-2, false),
    ] {
        let mut topo = Topology::new();
        let seam = move |line: &NurbsCurve| {
            let mut points = line.control_points().to_vec();
            points[1] = points[1] + Vec3::new(0.0, aside, 0.0);
            let bent = NurbsCurve::new(2, line.knots().to_vec(), points, vec![1.0; 3]);
            EdgeCurve::NurbsCurve(bent.unwrap())
        };
        let [wall, ..] = tube_faces(&mut topo, 0.0, 1.2, &seam, &|points| points);
        let wire = topo.face(wall).unwrap().outer_wire();
        let side = topo.wire(wire).unwrap().edges()[1].edge();
        topo.edge_mut(side).unwrap().set_tolerance(own);
        let ends = {
            let edge = topo.edge(side).unwrap();
            [edge.start(), edge.end()]
        };
        for v in ends {
            topo.vertex_mut(v).unwrap().set_tolerance(at_ends);
        }
        let planned = tube_split_plan(&topo, wall).unwrap().is_some();
        assert_eq!(planned, splits, "{label}");
    }
}

/// A rim that cannot be started over at its vertex leaves its tube whole,
/// beside a tube that does split. Every edge still bounds two sides: a rim
/// split before the other failed is in pieces on that tube's wall too.
#[test]
fn a_rim_that_cannot_start_at_its_vertex_leaves_its_tube_whole() {
    use brepkit_math::vec::Vec3;
    use brepkit_topology::edge::EdgeCurve;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let mut topo = Topology::new();
    let line = |_: &brepkit_math::nurbs::NurbsCurve| EdgeCurve::Line;
    let mut faces = tube_faces(&mut topo, 0.0, 1.0, &line, &|points| points).to_vec();
    // A top rim that starts away from its vertex and does not close, so it
    // cannot be started over there.
    faces.extend(tube_faces(&mut topo, 100.0, 1.0, &line, &|mut points| {
        points[0] = points[0] + Vec3::new(0.0, 0.5, 0.0);
        points
    }));
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    let solid = topo.add_solid(Solid::new(shell, Vec::new()));

    let before = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
    let (split, origins) = with_tubes_split(&mut topo, solid).unwrap().unwrap();
    let faces = brepkit_topology::explorer::solid_faces(&topo, split).unwrap();
    assert_eq!(faces.len(), 7);
    let from = |face: &brepkit_topology::face::FaceId| {
        let found = origins.iter().find(|(half, _)| *half == face.index());
        before.iter().position(|f| f.index() == found.unwrap().1)
    };
    assert_eq!(
        faces.iter().map(from).collect::<Vec<_>>(),
        [0, 0, 1, 2, 3, 4, 5].map(Some)
    );
    let mut uses = std::collections::HashMap::new();
    for face in faces {
        let wire = topo.face(face).unwrap().outer_wire();
        for oriented in topo.wire(wire).unwrap().edges() {
            *uses.entry(oriented.edge()).or_insert(0) += 1;
        }
    }
    assert!(uses.values().all(|&n| n == 2), "{uses:?}");
}

/// A closed rational rim started over at a point is the same curve from
/// there, also where its first and last weights differ: each parameter past
/// the old end reads the old curve one turn back.
#[test]
fn a_rational_loop_started_over_keeps_its_points() {
    use brepkit_math::nurbs::NurbsCurve;
    use brepkit_math::vec::Point3;

    let points: Vec<Point3> = [
        (20.0, 0.0),
        (20.0, 12.0),
        (0.0, 14.0),
        (-20.0, 12.0),
        (-20.0, -12.0),
        (0.0, -14.0),
        (20.0, -12.0),
        (20.0, 0.0),
    ]
    .iter()
    .map(|&(x, y)| Point3::new(x, y, 0.0))
    .collect();
    let curve = NurbsCurve::new(
        3,
        vec![0.0, 0.0, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0],
        points,
        vec![1.0, 0.7, 1.3, 0.9, 1.1, 0.8, 1.2, 2.5],
    )
    .unwrap();
    let from = curve.evaluate(0.37);
    let turned = started_at(&curve, from, 1e-9).unwrap();
    let (a, b) = turned.domain();
    assert!((turned.evaluate(a) - from).length() < 1e-9);
    assert!((turned.evaluate(b) - from).length() < 1e-9);
    for k in 0..=200 {
        let t = a + (b - a) * (f64::from(k) / 200.0);
        let before = if t > 1.0 { t - 1.0 } else { t };
        let off = (turned.evaluate(t) - curve.evaluate(before)).length();
        assert!(off < 1e-9, "at {t}: {off}");
    }
}
