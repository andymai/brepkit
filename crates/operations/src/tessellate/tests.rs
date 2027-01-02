//! Tests for tessellation.

#![allow(clippy::unwrap_used, deprecated)]

use brepkit_math::det_hash::{DetHashMap, DetHashSet};
use brepkit_math::madd::Madd;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::test_utils::{make_unit_square_face, make_unit_triangle_face};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

use super::nurbs::tessellate_nurbs;
use super::*;

/// A deflection of zero (or below, or not a number) asks for endless
/// refinement: the meshers refuse it rather than spin.
#[test]
fn a_deflection_that_is_not_positive_is_refused() {
    let mut topo = Topology::new();
    let cyl = crate::primitives::make_cylinder(&mut topo, 1.0, 2.0).unwrap();
    let faces = brepkit_topology::explorer::solid_faces(&topo, cyl).unwrap();
    for d in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        for &face in &faces {
            assert!(tessellate(&topo, face, d).is_err(), "face at {d}");
        }
        assert!(tessellate_solid(&topo, cyl, d).is_err(), "solid at {d}");
    }
}

#[test]
fn tessellate_square() {
    let mut topo = Topology::new();
    let face = make_unit_square_face(&mut topo);

    let mesh = tessellate(&topo, face, 0.1).unwrap();

    assert_eq!(mesh.positions.len(), 4);
    assert_eq!(mesh.normals.len(), 4);
    assert_eq!(mesh.indices.len(), 6);
}

#[test]
fn tessellate_triangle() {
    let mut topo = Topology::new();
    let face = make_unit_triangle_face(&mut topo);

    let mesh = tessellate(&topo, face, 0.1).unwrap();

    assert_eq!(mesh.positions.len(), 3);
    assert_eq!(mesh.normals.len(), 3);
    assert_eq!(mesh.indices.len(), 3);
}

/// Tessellate a simple bilinear NURBS surface (a flat quad as NURBS).
#[test]
fn tessellate_nurbs_surface() {
    let mut topo = Topology::new();

    let surface = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
            vec![Point3::new(0.0, 1.0, 0.0), Point3::new(1.0, 1.0, 0.0)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap();

    let v0 = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
    let v1 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), 1e-7));
    let v2 = topo.add_vertex(Vertex::new(Point3::new(1.0, 1.0, 0.0), 1e-7));
    let v3 = topo.add_vertex(Vertex::new(Point3::new(0.0, 1.0, 0.0), 1e-7));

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

    let face = topo.add_face(Face::new(wid, vec![], FaceSurface::Nurbs(surface)));

    let mesh = tessellate(&topo, face, 0.25).unwrap();

    assert_eq!(mesh.positions.len(), 25);
    assert_eq!(mesh.normals.len(), 25);
    assert_eq!(mesh.indices.len(), 96);

    for pos in &mesh.positions {
        assert!(pos.x() >= -1e-10 && pos.x() <= 1.0 + 1e-10);
        assert!(pos.y() >= -1e-10 && pos.y() <= 1.0 + 1e-10);
        assert!((pos.z()).abs() < 1e-10);
    }
}

#[test]
fn tessellate_l_shape_nonconvex() {
    let mut topo = Topology::new();

    let points = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(2.0, 0.0, 0.0),
        Point3::new(2.0, 1.0, 0.0),
        Point3::new(1.0, 1.0, 0.0),
        Point3::new(1.0, 2.0, 0.0),
        Point3::new(0.0, 2.0, 0.0),
    ];

    let verts: Vec<_> = points
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();

    let n = verts.len();
    let edges: Vec<_> = (0..n)
        .map(|i| {
            let next = (i + 1) % n;
            topo.add_edge(Edge::new(verts[i], verts[next], EdgeCurve::Line))
        })
        .collect();

    let wire = Wire::new(
        edges.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);

    let face = topo.add_face(Face::new(
        wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));

    let mesh = tessellate(&topo, face, 0.1).unwrap();

    assert_eq!(mesh.positions.len(), 6, "should have 6 vertices");
    assert_eq!(
        mesh.indices.len(),
        12,
        "L-shape should have 4 triangles (12 indices)"
    );

    let mut total_area = 0.0;
    for t in 0..mesh.indices.len() / 3 {
        let i0 = mesh.indices[t * 3] as usize;
        let i1 = mesh.indices[t * 3 + 1] as usize;
        let i2 = mesh.indices[t * 3 + 2] as usize;
        let a = mesh.positions[i1] - mesh.positions[i0];
        let b = mesh.positions[i2] - mesh.positions[i0];
        total_area += 0.5 * a.cross(b).length();
    }
    assert!(
        (total_area - 3.0).abs() < 0.01,
        "L-shape area should be ~3.0, got {total_area}"
    );
}

#[test]
fn tessellate_flat_surface_few_triangles() {
    let surface = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
            vec![Point3::new(0.0, 1.0, 0.0), Point3::new(1.0, 1.0, 0.0)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap();

    let mesh = tessellate_nurbs(&surface, 0.1, 0.0).unwrap().mesh;

    assert_eq!(
        mesh.indices.len() / 3,
        32,
        "flat surface should have exactly 32 triangles, got {}",
        mesh.indices.len() / 3
    );
}

#[test]
fn tessellate_curved_surface_more_at_curves() {
    let mut cps = Vec::new();
    let mut ws = Vec::new();
    for i in 0..4 {
        let mut row = Vec::new();
        let mut wrow = Vec::new();
        for j in 0..4 {
            #[allow(clippy::cast_precision_loss)]
            let z = ((i + j) as f64 * 0.8).sin() * 2.0;
            #[allow(clippy::cast_precision_loss)]
            row.push(Point3::new(j as f64, i as f64, z));
            wrow.push(1.0);
        }
        cps.push(row);
        ws.push(wrow);
    }
    let curved = NurbsSurface::new(
        3,
        3,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        cps,
        ws,
    )
    .unwrap();

    let flat = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
            vec![Point3::new(0.0, 1.0, 0.0), Point3::new(1.0, 1.0, 0.0)],
        ],
        vec![vec![1.0, 1.0], vec![1.0, 1.0]],
    )
    .unwrap();

    let deflection = 0.05;
    let flat_mesh = tessellate_nurbs(&flat, deflection, 0.0).unwrap().mesh;
    let curved_mesh = tessellate_nurbs(&curved, deflection, 0.0).unwrap().mesh;

    let flat_tris = flat_mesh.indices.len() / 3;
    let curved_tris = curved_mesh.indices.len() / 3;

    assert!(
        curved_tris > flat_tris,
        "curved surface should have more triangles ({curved_tris}) than flat ({flat_tris})"
    );
}

// -- Watertight tessellation tests --

#[test]
fn tessellate_solid_box_watertight() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 1.0, 1.0, 1.0).unwrap();

    let mesh = tessellate_solid(&topo, solid, 0.1).unwrap();

    let tri_count = mesh.indices.len() / 3;
    assert_eq!(
        tri_count, 12,
        "box should have 12 triangles, got {tri_count}"
    );

    let boundary = boundary_edge_count(&mesh);
    assert_eq!(
        boundary, 0,
        "box mesh should be watertight (0 boundary edges), got {boundary}"
    );
    assert!(is_watertight(&mesh), "box mesh should be watertight");
}

#[test]
fn tessellate_plain_cylinder_watertight() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_cylinder(&mut topo, 1.0, 2.0).unwrap();

    let mesh = tessellate_solid(&topo, solid, 0.1).unwrap();
    let boundary = boundary_edge_count(&mesh);
    assert_eq!(
        boundary, 0,
        "plain cylinder should be watertight (0 boundary edges), got {boundary}"
    );
}

/// Regression for issue #696: dovetail-style fuse where a small tongue protrudes
/// into two adjacent slabs. The downstream consumer (gridfinity-layout-tool)
/// adds a TONGUE_PROTRUSION specifically to avoid coplanar fuse residue, but
/// brepkit's pipeline produced non-manifold tessellation output. This
/// minimal case exercises the same topological pattern.
#[test]
fn tessellate_dovetail_fuse_manifold_issue_696() {
    use brepkit_math::mat::Mat4;

    let mut topo = Topology::new();
    let slab_a = crate::primitives::make_box(&mut topo, 10.0, 10.0, 1.0).unwrap();
    let slab_b = crate::primitives::make_box(&mut topo, 10.0, 10.0, 1.0).unwrap();
    crate::transform::transform_solid(&mut topo, slab_b, &Mat4::translation(10.0, 0.0, 0.0))
        .unwrap();
    // Tongue from x=8 to x=12 — 2mm protrusion into each slab. Centered on
    // the y axis at y=4..6, full slab height z=0..1.
    let tongue = crate::primitives::make_box(&mut topo, 4.0, 2.0, 1.0).unwrap();
    crate::transform::transform_solid(&mut topo, tongue, &Mat4::translation(8.0, 4.0, 0.0))
        .unwrap();

    let ab = crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Fuse, slab_a, slab_b)
        .unwrap();
    let result =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Fuse, ab, tongue).unwrap();

    let mesh = tessellate_solid(&topo, result, 0.1).unwrap();
    let nm = non_manifold_edge_count(&mesh);
    let boundary = boundary_edge_count(&mesh);
    assert_eq!(
        nm, 0,
        "dovetail fuse should produce a 2-manifold mesh (0 non-manifold edges), got {nm}"
    );
    assert_eq!(
        boundary, 0,
        "dovetail fuse should produce a watertight mesh (0 boundary edges), got {boundary}"
    );
}

/// Extension of #696 repro: multi-tile chain (3 slabs, 2 tongues) plus a hollow
/// cut. Approximates the lightweight-floor + multi-join-edge pattern from the
/// failing 4x4 / 5x4 dovetail baseplates.
#[test]
fn tessellate_dovetail_multi_tile_hollow_issue_696() {
    use brepkit_math::mat::Mat4;

    let mut topo = Topology::new();
    let slab_a = crate::primitives::make_box(&mut topo, 10.0, 10.0, 1.0).unwrap();
    let slab_b = crate::primitives::make_box(&mut topo, 10.0, 10.0, 1.0).unwrap();
    crate::transform::transform_solid(&mut topo, slab_b, &Mat4::translation(10.0, 0.0, 0.0))
        .unwrap();
    let slab_c = crate::primitives::make_box(&mut topo, 10.0, 10.0, 1.0).unwrap();
    crate::transform::transform_solid(&mut topo, slab_c, &Mat4::translation(20.0, 0.0, 0.0))
        .unwrap();

    let tongue_ab = crate::primitives::make_box(&mut topo, 4.0, 2.0, 1.0).unwrap();
    crate::transform::transform_solid(&mut topo, tongue_ab, &Mat4::translation(8.0, 4.0, 0.0))
        .unwrap();
    let tongue_bc = crate::primitives::make_box(&mut topo, 4.0, 2.0, 1.0).unwrap();
    crate::transform::transform_solid(&mut topo, tongue_bc, &Mat4::translation(18.0, 4.0, 0.0))
        .unwrap();

    let ab = crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Fuse, slab_a, slab_b)
        .unwrap();
    let ab2 =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Fuse, ab, tongue_ab).unwrap();
    let abc =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Fuse, ab2, slab_c).unwrap();
    let fused = crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Fuse, abc, tongue_bc)
        .unwrap();

    // Hollow out the floor: cut a thin interior pocket.
    let pocket = crate::primitives::make_box(&mut topo, 28.0, 8.0, 0.6).unwrap();
    crate::transform::transform_solid(&mut topo, pocket, &Mat4::translation(1.0, 1.0, 0.2))
        .unwrap();
    let result =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, fused, pocket).unwrap();

    let mesh = tessellate_solid(&topo, result, 0.1).unwrap();
    let nm = non_manifold_edge_count(&mesh);
    let boundary = boundary_edge_count(&mesh);
    assert_eq!(
        nm, 0,
        "multi-tile dovetail+hollow should be 2-manifold (0 non-manifold edges), got {nm}"
    );
    assert_eq!(
        boundary, 0,
        "multi-tile dovetail+hollow should be watertight (0 boundary edges), got {boundary}"
    );
}

/// Trapezoidal tongue (real dovetail profile — narrow at tip, wider at base)
/// joining two slabs. The trapezoid creates 45-degree edges where the tongue
/// meets the slabs, which is where coplanar fuse residue tends to appear.
#[test]
fn tessellate_dovetail_trapezoidal_tongue_issue_696() {
    use brepkit_math::mat::Mat4;
    use brepkit_topology::builder::{make_face_from_wire, make_polygon_wire};

    let mut topo = Topology::new();
    let slab_a = crate::primitives::make_box(&mut topo, 10.0, 10.0, 1.0).unwrap();
    let slab_b = crate::primitives::make_box(&mut topo, 10.0, 10.0, 1.0).unwrap();
    crate::transform::transform_solid(&mut topo, slab_b, &Mat4::translation(10.0, 0.0, 0.0))
        .unwrap();

    // Trapezoidal tongue extruded in +Z. Wide bases at x=8 and x=12 (each
    // 2mm inside its slab); narrow waist at x=9.8 / x=10.2. CCW order so
    // the face normal points up.
    let pts = vec![
        Point3::new(8.0, 4.0, 0.0),
        Point3::new(9.8, 4.8, 0.0),
        Point3::new(10.2, 4.8, 0.0),
        Point3::new(12.0, 4.0, 0.0),
        Point3::new(12.0, 6.0, 0.0),
        Point3::new(10.2, 5.2, 0.0),
        Point3::new(9.8, 5.2, 0.0),
        Point3::new(8.0, 6.0, 0.0),
    ];
    let wire_id = make_polygon_wire(&mut topo, &pts, 1e-7).unwrap();
    let face_id = make_face_from_wire(&mut topo, wire_id).unwrap();
    let tongue =
        crate::extrude::extrude(&mut topo, face_id, Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();

    let ab = crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Fuse, slab_a, slab_b)
        .unwrap();
    let result =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Fuse, ab, tongue).unwrap();

    let mesh = tessellate_solid(&topo, result, 0.1).unwrap();
    let nm = non_manifold_edge_count(&mesh);
    let boundary = boundary_edge_count(&mesh);
    assert_eq!(
        nm, 0,
        "trapezoidal-tongue fuse should produce a 2-manifold mesh, got {nm} non-manifold edges"
    );
    assert_eq!(
        boundary, 0,
        "trapezoidal-tongue fuse should produce a watertight mesh, got {boundary} boundary edges"
    );
}

/// Direct unit tests for `dedupe_coincident_triangles` — the synthetic
/// dovetail tests above don't reproduce the upstream symptom and so leave the
/// new Phase-7 pass untested by itself.
#[test]
fn dedupe_cancels_opposing_winding_pair() {
    let mut mesh = TriangleMesh {
        positions: vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        ],
        normals: vec![Vec3::new(0.0, 0.0, 1.0); 3],
        indices: vec![0, 1, 2, 0, 2, 1],
    };
    let mut tri_faces = vec![0_u32; mesh.indices.len() / 3];
    super::mesh_ops::dedupe_coincident_triangles(&mut mesh, Some(&mut tri_faces));
    assert_eq!(
        mesh.indices.len(),
        0,
        "opposing-winding triangle pair should cancel"
    );
    assert_eq!(
        mesh.positions.len(),
        0,
        "unreferenced positions should be dropped after cancel"
    );
}

#[test]
fn dedupe_collapses_same_winding_duplicate() {
    let mut mesh = TriangleMesh {
        positions: vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        ],
        normals: vec![Vec3::new(0.0, 0.0, 1.0); 3],
        indices: vec![0, 1, 2, 0, 1, 2],
    };
    let mut tri_faces = vec![0_u32; mesh.indices.len() / 3];
    super::mesh_ops::dedupe_coincident_triangles(&mut mesh, Some(&mut tri_faces));
    assert_eq!(
        mesh.indices.len(),
        3,
        "same-winding duplicate should collapse to one triangle"
    );
    assert_eq!(mesh.positions.len(), 3, "all 3 vertices still referenced");
}

#[test]
fn dedupe_matches_position_coincidence_not_index() {
    // Two triangles at the same positions but with distinct vertex IDs —
    // the case where boundary-vertex welding didn't catch them. Same
    // winding, so dedup keeps one.
    let p = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
    ];
    let mut mesh = TriangleMesh {
        positions: vec![p[0], p[1], p[2], p[0], p[1], p[2]],
        normals: vec![Vec3::new(0.0, 0.0, 1.0); 6],
        indices: vec![0, 1, 2, 3, 4, 5],
    };
    let mut tri_faces = vec![0_u32; mesh.indices.len() / 3];
    super::mesh_ops::dedupe_coincident_triangles(&mut mesh, Some(&mut tri_faces));
    assert_eq!(
        mesh.indices.len(),
        3,
        "position-coincident triangle should collapse even with distinct IDs"
    );
    assert_eq!(
        mesh.positions.len(),
        3,
        "duplicate positions should be compacted"
    );
}

#[test]
fn dedupe_cancels_pairs_then_keeps_the_last_of_one_winding() {
    // Five triangles on the grid points a, b, c, two of them on copies of
    // the points with other ids, and one more triangle on a, d, b between
    // them. Copies are listed before the points they copy, so the ids do
    // not sort as the points do. Three triangles wind one way and two the
    // other: two pairs cancel, and the last of the three stays.
    let [a, b, c, d] = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
        Point3::new(1.0, -1.0, 0.0),
    ];
    let mut mesh = TriangleMesh {
        positions: vec![c, b, a, a, b, c, d],
        normals: vec![Vec3::new(0.0, 0.0, 1.0); 7],
        indices: vec![
            3, 4, 5, // a b c
            2, 0, 1, // a c b
            3, 4, 5, // a b c
            3, 6, 4, // a d b
            0, 1, 2, // c b a
            4, 5, 3, // b c a
        ],
    };
    let mut tri_faces = vec![10, 11, 12, 13, 14, 15];
    super::mesh_ops::dedupe_coincident_triangles(&mut mesh, Some(&mut tri_faces));
    assert_eq!(tri_faces, vec![13, 15]);
    assert_eq!(mesh.indices, vec![0, 1, 2, 2, 3, 0]);
    assert_eq!(mesh.positions.len(), 4);
    for (p, q) in mesh.positions.iter().zip([a, d, b, c]) {
        assert!((*p - q).length() < 1e-12, "{p:?} should be {q:?}");
    }
}

#[test]
fn dedupe_preserves_thin_plate_geometry() {
    // 1e-4mm-thick plate: front face (z=0) and back face (z=1e-4) tessellate
    // to disjoint triangle pairs that share x/y. The quantization grid must
    // be tight enough to keep them distinct.
    let mut mesh = TriangleMesh {
        positions: vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
            Point3::new(0.0, 0.0, 1e-4),
            Point3::new(1.0, 0.0, 1e-4),
            Point3::new(0.0, 1.0, 1e-4),
        ],
        normals: vec![Vec3::new(0.0, 0.0, 1.0); 6],
        indices: vec![0, 1, 2, 3, 5, 4],
    };
    let mut tri_faces = vec![0_u32; mesh.indices.len() / 3];
    super::mesh_ops::dedupe_coincident_triangles(&mut mesh, Some(&mut tri_faces));
    assert_eq!(
        mesh.indices.len(),
        6,
        "1e-4mm-apart triangles should NOT collapse"
    );
}

#[test]
fn tessellate_boolean_cut_cylinder_watertight() {
    use brepkit_math::mat::Mat4;

    let mut topo = Topology::new();
    let cyl = crate::primitives::make_cylinder(&mut topo, 1.0, 4.0).unwrap();
    let box_s = crate::primitives::make_box(&mut topo, 3.0, 3.0, 1.0).unwrap();
    crate::transform::transform_solid(&mut topo, box_s, &Mat4::translation(-1.5, -1.5, 1.5))
        .unwrap();

    let result =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, cyl, box_s).unwrap();

    let mesh = tessellate_solid(&topo, result, 0.1).unwrap();
    let boundary = boundary_edge_count(&mesh);
    assert_eq!(
        boundary, 0,
        "boolean cut cylinder should be watertight (0 boundary edges), got {boundary}"
    );
}

/// Issue #696: a cylindrical hole drilled through a box must tessellate
/// watertight across radii and deflections.
///
/// Previously a drilled-hole cylinder lateral face took the snap path, which
/// tessellated the cylinder independently and reconciled its rim vertices to
/// the shared edge pool by 1e-6 proximity. At radius/deflection combinations
/// where the independent rim sampling and the shared-edge sampling diverged by
/// one segment (e.g. r=3.25, deflection=0.05), the rim vertices landed at
/// different angles, failed the snap, and became near-coincident duplicates —
/// cracking the mesh (up to 252 boundary edges). The fix tessellates such bands
/// directly from the shared rim vertices (`tessellate_revolution_band_shared`),
/// making them watertight by construction.
#[test]
fn tessellate_drilled_hole_watertight_across_radii() {
    use brepkit_math::mat::Mat4;

    for &r in &[2.5_f64, 3.0, 3.25, 3.5, 4.0, 5.0] {
        for &defl in &[0.05_f64, 0.1] {
            let mut topo = Topology::new();
            let box_s = crate::primitives::make_box(&mut topo, 20.0, 20.0, 10.0).unwrap();
            let cyl = crate::primitives::make_cylinder(&mut topo, r, 20.0).unwrap();
            crate::transform::transform_solid(&mut topo, cyl, &Mat4::translation(10.0, 10.0, -5.0))
                .unwrap();
            let result =
                crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, box_s, cyl)
                    .unwrap();
            let mesh = tessellate_solid(&topo, result, defl).unwrap();
            let boundary = boundary_edge_count(&mesh);
            let nm = non_manifold_edge_count(&mesh);
            assert_eq!(
                (boundary, nm),
                (0, 0),
                "drilled hole r={r} defl={defl} must be watertight, got bd={boundary} nm={nm}"
            );
        }
    }
}

/// Issue #696 end-to-end: a gridfinity-style tile (pocketed slab + four magnet
/// holes drilled through the floor into the pocket cavity) must tessellate
/// watertight. This is the multi-feature scenario the consumer hit; the magnet
/// cylinders are drilled holes that exercise the shared-rim band path.
#[test]
fn tessellate_gridfinity_magnet_tile_watertight() {
    use crate::boolean::{BooleanOp, boolean};
    use brepkit_math::mat::Mat4;

    let mut topo = Topology::new();
    let slab = crate::primitives::make_box(&mut topo, 42.0, 42.0, 8.0).unwrap();
    crate::transform::transform_solid(&mut topo, slab, &Mat4::translation(0.0, 0.0, -8.0)).unwrap();
    let pocket = crate::primitives::make_box(&mut topo, 35.0, 35.0, 6.5).unwrap();
    crate::transform::transform_solid(&mut topo, pocket, &Mat4::translation(3.5, 3.5, -6.0))
        .unwrap();
    let mut tile = boolean(&mut topo, BooleanOp::Cut, slab, pocket).unwrap();
    for (cx, cy) in [(7.0, 7.0), (35.0, 7.0), (7.0, 35.0), (35.0, 35.0)] {
        let cyl = crate::primitives::make_cylinder(&mut topo, 3.25, 4.0).unwrap();
        crate::transform::transform_solid(&mut topo, cyl, &Mat4::translation(cx, cy, -8.5))
            .unwrap();
        tile = boolean(&mut topo, BooleanOp::Cut, tile, cyl).unwrap();
    }
    for &defl in &[0.05_f64, 0.1] {
        let mesh = tessellate_solid(&topo, tile, defl).unwrap();
        assert_eq!(
            (boundary_edge_count(&mesh), non_manifold_edge_count(&mesh)),
            (0, 0),
            "magnet tile must tessellate watertight at deflection {defl}"
        );
    }
}

#[test]
fn tessellate_boolean_cut_cone_watertight() {
    use brepkit_math::mat::Mat4;

    let mut topo = Topology::new();
    let cone = crate::primitives::make_cone(&mut topo, 1.5, 0.5, 4.0).unwrap();
    let box_s = crate::primitives::make_box(&mut topo, 4.0, 4.0, 1.0).unwrap();
    crate::transform::transform_solid(&mut topo, box_s, &Mat4::translation(-2.0, -2.0, 1.5))
        .unwrap();

    let result =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, cone, box_s).unwrap();

    let mesh = tessellate_solid(&topo, result, 0.1).unwrap();
    let boundary = position_based_boundary_count(&mesh);
    assert_eq!(
        boundary, 0,
        "boolean cut cone should be watertight (0 position-based boundary edges), got {boundary}"
    );
}

/// A cylinder bored through a sphere yields two spherical latitude bands (each a
/// `Sphere` face whose only inner wire is the tunnel rim, bounded by the equator)
/// plus an inner cylinder wall. Those bands degenerate in UV (each constant-v
/// latitude projects to a zero-area segment), so the CDT path used to fill the
/// removed polar cap — skinning over the tunnel mouth and inflating the mesh area
/// to ~648 vs the analytic band area ~587.67. The structured latitude-band path
/// must instead leave the mouth open: area must approach the analytic value from
/// below (inscribed), the mesh must be watertight, and no vertex may reach the
/// sphere pole (|z| stays at the rim's z, ~5.196, well below the radius 6).
#[test]
fn bored_sphere_band_area_and_watertight() {
    use brepkit_math::mat::Mat4;

    let mut topo = Topology::new();
    let sphere = crate::primitives::make_sphere(&mut topo, 6.0, 24).unwrap();
    let cyl = crate::primitives::make_cylinder(&mut topo, 3.0, 30.0).unwrap();
    crate::transform::transform_solid(&mut topo, cyl, &Mat4::translation(0.0, 0.0, -15.0)).unwrap();
    let result =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, sphere, cyl).unwrap();

    // Analytic surface area: two spherical zones from the equator (z=0) to the
    // rim (z=±sqrt(R²−r²)) plus the inner cylinder wall.
    let r_sphere = 6.0_f64;
    let z_rim = (r_sphere * r_sphere - 9.0).sqrt();
    let zone = 2.0 * std::f64::consts::PI * r_sphere * z_rim; // one band
    let cyl_wall = 2.0 * std::f64::consts::PI * 3.0 * (2.0 * z_rim);
    let analytic = 2.0 * zone + cyl_wall;

    // Area converges to the analytic value from below as deflection tightens.
    let mut prev_area = 0.0_f64;
    for &defl in &[0.1_f64, 0.02, 0.01] {
        let mesh = tessellate_solid(&topo, result, defl).unwrap();

        let mut area = 0.0;
        for t in 0..mesh.indices.len() / 3 {
            let a = mesh.positions[mesh.indices[t * 3 + 1] as usize]
                - mesh.positions[mesh.indices[t * 3] as usize];
            let b = mesh.positions[mesh.indices[t * 3 + 2] as usize]
                - mesh.positions[mesh.indices[t * 3] as usize];
            area += 0.5 * a.cross(b).length();
        }

        assert!(
            is_watertight(&mesh),
            "bored sphere must tessellate watertight at deflection {defl}: bd={} nm={}",
            boundary_edge_count(&mesh),
            non_manifold_edge_count(&mesh)
        );

        // The polar cap must be open: no vertex may approach the sphere pole.
        let max_abs_z = mesh
            .positions
            .iter()
            .map(|p| p.z().abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_abs_z < z_rim + 1e-6,
            "tunnel mouth is filled: a vertex reached |z|={max_abs_z} (rim is {z_rim}, pole would be {r_sphere})"
        );

        // Inscribed band: area is below analytic and within deflection-scaled
        // tolerance, and never below the previous (coarser) deflection.
        assert!(
            area <= analytic + 1.0,
            "mesh area {area} exceeds analytic band area {analytic} (cap fill?) at deflection {defl}"
        );
        assert!(
            area >= prev_area,
            "area should not regress as deflection tightens: {area} < {prev_area}"
        );
        prev_area = area;
    }

    // At the default display deflection the area is close to analytic (and far
    // from the ~648 cap-filled value the CDT path produced).
    let mesh = tessellate_solid(&topo, result, 0.1).unwrap();
    let mut area = 0.0;
    for t in 0..mesh.indices.len() / 3 {
        let a = mesh.positions[mesh.indices[t * 3 + 1] as usize]
            - mesh.positions[mesh.indices[t * 3] as usize];
        let b = mesh.positions[mesh.indices[t * 3 + 2] as usize]
            - mesh.positions[mesh.indices[t * 3] as usize];
        area += 0.5 * a.cross(b).length();
    }
    assert!(
        (area - analytic).abs() < 5.0,
        "default-deflection bored-sphere area {area} should be ~{analytic} (band), not ~648 (cap-filled)"
    );

    // The per-face mesher behind the exports must keep every band, with its
    // tunnel mouth open, too.
    for fid in brepkit_topology::explorer::solid_faces(&topo, result).unwrap() {
        let face_mesh = tessellate(&topo, fid, 0.1).unwrap();
        assert!(
            !face_mesh.indices.is_empty(),
            "face {fid:?} meshes to nothing"
        );
        let reach = face_mesh
            .positions
            .iter()
            .map(|p| p.z().abs())
            .fold(0.0_f64, f64::max);
        assert!(
            reach < z_rim + 1e-6,
            "face {fid:?} fills its tunnel mouth: |z| reaches {reach}"
        );
    }
}

/// A box ∩ centered-sphere produces two annular sphere "collar" patches whose
/// outer wire varies in v (a scalloped great-circle/equator floor) plus a
/// latitude-cap hole. This is the varying-v generalization of the bored-sphere
/// band: the collar must tessellate watertight (the CDT path leaves 98+ free
/// edges) and its area must match the analytic box∩sphere boundary.
#[test]
fn box_centered_sphere_collar_tessellates_watertight() {
    use brepkit_math::mat::Mat4;

    let mut topo = Topology::new();
    let bx = crate::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
    let sp = crate::primitives::make_sphere(&mut topo, 6.0, 24).unwrap();
    crate::transform::transform_solid(&mut topo, sp, &Mat4::translation(5.0, 5.0, 5.0)).unwrap();
    let result =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Intersect, bx, sp).unwrap();

    // Analytic boundary area: 6 plane discs (radius² = R²−5² = 11) + the sphere
    // minus 6 spherical caps (each cap zone area = 2πRh, h=1).
    let r: f64 = 6.0;
    let disc_area = 6.0 * std::f64::consts::PI * 11.0;
    let cap_zone = 2.0 * std::f64::consts::PI * r * 1.0;
    let sphere_patch = 4.0 * std::f64::consts::PI * r * r - 6.0 * cap_zone;
    let analytic_area = disc_area + sphere_patch;

    for &defl in &[0.05_f64, 0.005] {
        let mesh = tessellate_solid(&topo, result, defl).unwrap();
        assert!(
            is_watertight(&mesh),
            "box∩sphere collar must tessellate watertight at deflection {defl}: bd={} nm={}",
            boundary_edge_count(&mesh),
            non_manifold_edge_count(&mesh)
        );
        let mut area = 0.0;
        for t in 0..mesh.indices.len() / 3 {
            let a = mesh.positions[mesh.indices[t * 3 + 1] as usize]
                - mesh.positions[mesh.indices[t * 3] as usize];
            let b = mesh.positions[mesh.indices[t * 3 + 2] as usize]
                - mesh.positions[mesh.indices[t * 3] as usize];
            area += 0.5 * a.cross(b).length();
        }
        // Inscribed mesh area is below analytic; within ~3% at these deflections.
        assert!(
            area <= analytic_area + 1.0 && area > analytic_area * 0.97,
            "collar mesh area {area} should be ~{analytic_area} (no cap-fill) at deflection {defl}"
        );
    }
}

#[test]
fn torus_box_notch_band_tessellates_watertight() {
    use brepkit_math::mat::Mat4;

    let mut topo = Topology::new();
    let tor = crate::primitives::make_torus(&mut topo, 10.0, 3.0, 32).unwrap();
    let bx = crate::primitives::make_box(&mut topo, 8.0, 8.0, 8.0).unwrap();
    crate::transform::transform_solid(&mut topo, bx, &Mat4::translation(6.0, -4.0, -4.0)).unwrap();
    let result =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, tor, bx).unwrap();

    // The kept toroidal notch band must tessellate watertight (shared seam
    // vertices with the notch walls — no cracks), STABLE across deflections.
    for &defl in &[0.1_f64, 0.05, 0.02] {
        let mesh = tessellate_solid(&topo, result, defl).unwrap();
        assert!(
            is_watertight(&mesh),
            "torus−box notch band must tessellate watertight at deflection {defl}: bd={} nm={}",
            boundary_edge_count(&mesh),
            non_manifold_edge_count(&mesh)
        );
    }
}

#[test]
fn tessellate_solid_box_correct_area() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 2.0, 3.0, 4.0).unwrap();

    let mesh = tessellate_solid(&topo, solid, 0.1).unwrap();

    let mut total_area = 0.0;
    for t in 0..mesh.indices.len() / 3 {
        let i0 = mesh.indices[t * 3] as usize;
        let i1 = mesh.indices[t * 3 + 1] as usize;
        let i2 = mesh.indices[t * 3 + 2] as usize;
        let a = mesh.positions[i1] - mesh.positions[i0];
        let b = mesh.positions[i2] - mesh.positions[i0];
        total_area += 0.5 * a.cross(b).length();
    }
    assert!(
        (total_area - 52.0).abs() < 0.1,
        "box surface area should be ~52.0, got {total_area}"
    );
}

#[test]
fn tessellate_solid_box_shared_vertices() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 1.0, 1.0, 1.0).unwrap();

    let mesh = tessellate_solid(&topo, solid, 0.1).unwrap();

    assert_eq!(
        mesh.positions.len(),
        8,
        "unit box should have exactly 8 shared vertices, got {}",
        mesh.positions.len()
    );
}

#[test]
fn tessellate_solid_cylinder_shared_topology() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_cylinder(&mut topo, 1.0, 2.0).unwrap();

    let edge_map = brepkit_topology::explorer::edge_to_face_map(&topo, solid).unwrap();
    let shared_count = edge_map.values().filter(|faces| faces.len() >= 2).count();
    assert!(
        shared_count >= 2,
        "cylinder should have at least 2 shared edges, got {shared_count}"
    );

    let mesh = tessellate_solid(&topo, solid, 0.1).unwrap();
    assert!(mesh.indices.len() >= 3, "cylinder should have triangles");
    assert!(!mesh.positions.is_empty(), "cylinder should have vertices");
}

#[test]
fn tessellate_solid_sphere_produces_mesh() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_sphere(&mut topo, 1.0, 16).unwrap();

    let mesh = tessellate_solid(&topo, solid, 0.1).unwrap();

    assert!(mesh.indices.len() >= 3, "sphere should have triangles");
    assert!(!mesh.positions.is_empty(), "sphere should have vertices");
}

#[test]
fn is_watertight_basic() {
    let mesh = TriangleMesh {
        positions: vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.5, 1.0, 0.0),
            Point3::new(0.5, 0.5, 1.0),
        ],
        normals: vec![Vec3::new(0.0, 0.0, 1.0); 4],
        indices: vec![0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2],
    };
    assert!(is_watertight(&mesh));
    assert_eq!(boundary_edge_count(&mesh), 0);
}

#[test]
fn is_watertight_open_mesh() {
    let mesh = TriangleMesh {
        positions: vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.5, 1.0, 0.0),
        ],
        normals: vec![Vec3::new(0.0, 0.0, 1.0); 3],
        indices: vec![0, 1, 2],
    };
    assert!(!is_watertight(&mesh));
    assert_eq!(boundary_edge_count(&mesh), 3);
}

#[test]
fn tessellate_solid_normals_unit_length() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 1.0, 1.0, 1.0).unwrap();

    let mesh = tessellate_solid(&topo, solid, 0.1).unwrap();

    for (i, n) in mesh.normals.iter().enumerate() {
        let len = n.length();
        assert!(
            (len - 1.0).abs() < 0.01,
            "normal {i} should be unit length, got {len}"
        );
    }
}

// -- Curvature-adaptive tessellation tests --

#[test]
fn curvature_adaptive_refines_high_curvature() {
    let mut cps = Vec::new();
    let mut ws = Vec::new();
    for i in 0..4 {
        let mut row = Vec::new();
        let mut wrow = Vec::new();
        for j in 0..4 {
            #[allow(clippy::cast_precision_loss)]
            let x = (j as f64) / 3.0;
            #[allow(clippy::cast_precision_loss)]
            let y = (i as f64) / 3.0;
            let z = 2.0 * (1.0 - (x - 0.5).powi(2) - (y - 0.5).powi(2));
            #[allow(clippy::cast_precision_loss)]
            row.push(Point3::new(j as f64, i as f64, z));
            wrow.push(1.0);
        }
        cps.push(row);
        ws.push(wrow);
    }
    let dome = NurbsSurface::new(
        3,
        3,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        cps,
        ws,
    )
    .unwrap();

    let fine_mesh = tessellate_nurbs(&dome, 0.01, 0.0).unwrap().mesh;
    let coarse_mesh = tessellate_nurbs(&dome, 0.5, 0.0).unwrap().mesh;

    assert!(
        fine_mesh.indices.len() / 3 > coarse_mesh.indices.len() / 3,
        "finer deflection should produce more triangles: fine={}, coarse={}",
        fine_mesh.indices.len() / 3,
        coarse_mesh.indices.len() / 3
    );
}

#[test]
fn curvature_adaptive_midpoint_sag_check() {
    let mut cps = Vec::new();
    let mut ws = Vec::new();
    for i in 0..4 {
        let mut row = Vec::new();
        let mut wrow = Vec::new();
        for j in 0..4 {
            #[allow(clippy::cast_precision_loss)]
            let z = ((i + j) as f64 * 0.5).sin() * 1.5;
            #[allow(clippy::cast_precision_loss)]
            row.push(Point3::new(j as f64, i as f64, z));
            wrow.push(1.0);
        }
        cps.push(row);
        ws.push(wrow);
    }
    let surface = NurbsSurface::new(
        3,
        3,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        cps,
        ws,
    )
    .unwrap();

    let deflection = 0.05;
    let mesh = tessellate_nurbs(&surface, deflection, 0.0).unwrap().mesh;

    let tri_count = mesh.indices.len() / 3;
    assert!(
        tri_count > 32,
        "curved surface should have more than base 32 triangles, got {tri_count}"
    );

    for t in 0..tri_count {
        let i0 = mesh.indices[t * 3] as usize;
        let i1 = mesh.indices[t * 3 + 1] as usize;
        let i2 = mesh.indices[t * 3 + 2] as usize;
        let a = mesh.positions[i1] - mesh.positions[i0];
        let b = mesh.positions[i2] - mesh.positions[i0];
        let area = 0.5 * a.cross(b).length();
        assert!(area > 0.0, "triangle {t} has zero area");
    }
}

#[test]
fn sample_solid_edges_box() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 1.0, 2.0, 3.0).unwrap();

    let edge_lines = sample_solid_edges(&topo, solid, 0.1).unwrap();

    assert_eq!(edge_lines.offsets.len(), 12, "box should have 12 edges");
    assert_eq!(
        edge_lines.positions.len(),
        24,
        "12 line edges x 2 points = 24 points"
    );
}

#[test]
fn sample_solid_edges_cylinder() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_cylinder(&mut topo, 1.0, 3.0).unwrap();

    let edge_lines = sample_solid_edges(&topo, solid, 0.1).unwrap();
    assert_eq!(
        edge_lines.offsets.len(),
        2,
        "filtered cylinder should have 2 circle edges, got {}",
        edge_lines.offsets.len()
    );
    assert!(
        edge_lines.positions.len() > 10,
        "cylinder edges should have many sample points, got {}",
        edge_lines.positions.len()
    );

    let all_edges = sample_solid_edges_filtered(
        &topo,
        solid,
        0.1,
        brepkit_math::chord::DEFAULT_ANGULAR_TOL,
        false,
    )
    .unwrap();
    assert!(
        all_edges.offsets.len() >= 3,
        "unfiltered cylinder should have at least 3 edges, got {}",
        all_edges.offsets.len()
    );
}

#[test]
fn sample_solid_edges_angular_tolerance_densifies_curves() {
    // A tighter angular tolerance must refine curved edges (the cylinder's two
    // circle rims) even with the linear deflection held fixed. Regression guard:
    // meshEdges() previously hardcoded DEFAULT_ANGULAR_TOL, so the caller's
    // angular tolerance had no effect (brepkit#952).
    let mut topo = Topology::new();
    let solid = crate::primitives::make_cylinder(&mut topo, 1.0, 3.0).unwrap();

    // Loose linear deflection so the angular criterion governs sample density.
    let deflection = 1.0;
    let coarse = sample_solid_edges_filtered(&topo, solid, deflection, 0.5, false).unwrap();
    let fine = sample_solid_edges_filtered(&topo, solid, deflection, 0.05, false).unwrap();

    assert!(
        fine.positions.len() > coarse.positions.len(),
        "finer angular tolerance must add edge samples: coarse={}, fine={}",
        coarse.positions.len(),
        fine.positions.len()
    );
}

#[test]
fn sample_solid_edges_boolean_filters_coplanar() {
    // Fuse two boxes flush along x=10 with the second narrower in y (0..6 vs 0..10).
    // The shared x=10 strip (y 0..6) becomes internal, but the top (z=10), bottom
    // (z=0), and front (y=0) faces of the two boxes stay as coplanar adjacent
    // fragments when unify_faces is off (make_box puts y=0 at the front). The seams
    // between those three same-plane fragment pairs are exactly the smooth edges
    // sample_solid_edges should drop.
    use brepkit_math::mat::Mat4;
    let mut topo = Topology::new();
    let a = crate::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
    let b = crate::primitives::make_box(&mut topo, 10.0, 6.0, 10.0).unwrap();
    crate::transform::transform_solid(&mut topo, b, &Mat4::translation(10.0, 0.0, 0.0)).unwrap();
    let opts = crate::boolean::BooleanOptions {
        unify_faces: false,
        ..Default::default()
    };
    let fused = crate::boolean::boolean_with_options(
        &mut topo,
        crate::boolean::BooleanOp::Fuse,
        a,
        b,
        opts,
    )
    .unwrap();

    let filtered = sample_solid_edges(&topo, fused, 0.1).unwrap();
    let all = sample_solid_edges_filtered(
        &topo,
        fused,
        0.1,
        brepkit_math::chord::DEFAULT_ANGULAR_TOL,
        false,
    )
    .unwrap();

    // Exactly the three coplanar seams (top, bottom, front) must be dropped — a bare
    // `filtered < unfiltered` would still pass if the boolean output drifted to a
    // single removed seam, defeating the point of the test.
    assert_eq!(
        filtered.offsets.len() + 3,
        all.offsets.len(),
        "exactly 3 coplanar seams should be filtered: filtered={}, unfiltered={}",
        filtered.offsets.len(),
        all.offsets.len()
    );
}

#[test]
fn tessellate_solid_filleted_box_nurbs_boundary() {
    let mut topo = Topology::new();
    let bx = crate::primitives::make_box(&mut topo, 4.0, 4.0, 4.0).unwrap();
    let edges = {
        let s = topo.solid(bx).unwrap();
        let sh = topo.shell(s.outer_shell()).unwrap();
        let face_id = sh.faces()[0];
        let face = topo.face(face_id).unwrap();
        let wire = topo.wire(face.outer_wire()).unwrap();
        vec![wire.edges()[0].edge()]
    };
    let filleted = crate::fillet::fillet_rolling_ball(&mut topo, bx, &edges, 0.5).unwrap();
    let mesh = tessellate_solid(&topo, filleted, 0.1).unwrap();

    assert!(
        mesh.indices.len() >= 3,
        "filleted box should have triangles"
    );
    assert!(
        !mesh.positions.is_empty(),
        "filleted box should have vertices"
    );

    let boundary = boundary_edge_count(&mesh);
    assert!(
        boundary < mesh.indices.len() / 3,
        "filleted box should have few boundary edges, got {boundary}"
    );
}

// -- P3: Tessellation Quality tests --

#[test]
fn test_no_degenerate_triangles() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_sphere(&mut topo, 1.0, 16).unwrap();
    let mesh = tessellate_solid(&topo, solid, 0.1).unwrap();

    let tri_count = mesh.indices.len() / 3;
    assert!(tri_count > 0, "sphere should produce triangles");

    for t in 0..tri_count {
        let i0 = mesh.indices[t * 3] as usize;
        let i1 = mesh.indices[t * 3 + 1] as usize;
        let i2 = mesh.indices[t * 3 + 2] as usize;
        let a = mesh.positions[i1] - mesh.positions[i0];
        let b = mesh.positions[i2] - mesh.positions[i0];
        let area = 0.5 * a.cross(b).length();
        assert!(area > 0.0, "triangle {t} is degenerate (area = {area})");
    }
}

#[test]
fn test_min_angle_above_threshold() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_cylinder(&mut topo, 1.0, 2.0).unwrap();
    let mesh = tessellate_solid(&topo, solid, 0.1).unwrap();

    let tri_count = mesh.indices.len() / 3;
    assert!(tri_count > 0, "cylinder should produce triangles");

    let min_angle_threshold = 0.0175;

    for t in 0..tri_count {
        let i0 = mesh.indices[t * 3] as usize;
        let i1 = mesh.indices[t * 3 + 1] as usize;
        let i2 = mesh.indices[t * 3 + 2] as usize;
        let p0 = mesh.positions[i0];
        let p1 = mesh.positions[i1];
        let p2 = mesh.positions[i2];

        let edges_arr = [(p1 - p0, p2 - p0), (p0 - p1, p2 - p1), (p0 - p2, p1 - p2)];

        for (j, (ea, eb)) in edges_arr.iter().enumerate() {
            let len_a = ea.length();
            let len_b = eb.length();
            if len_a < 1e-15 || len_b < 1e-15 {
                continue;
            }
            let cos_angle = ea.dot(*eb) / (len_a * len_b);
            let angle = cos_angle.clamp(-1.0, 1.0).acos();
            assert!(
                angle > min_angle_threshold,
                "triangle {t} vertex {j} has angle {:.4} rad ({:.2} deg), below threshold",
                angle,
                angle.to_degrees()
            );
        }
    }
}

#[test]
fn test_max_sag_within_deflection() {
    let radius = 1.0;
    let deflection = 0.05;
    let mut topo = Topology::new();
    let solid = crate::primitives::make_sphere(&mut topo, radius, 16).unwrap();
    let mesh = tessellate_solid(&topo, solid, deflection).unwrap();

    let tri_count = mesh.indices.len() / 3;
    assert!(tri_count > 0);

    let mut max_sag = 0.0_f64;
    for t in 0..tri_count {
        let i0 = mesh.indices[t * 3] as usize;
        let i1 = mesh.indices[t * 3 + 1] as usize;
        let i2 = mesh.indices[t * 3 + 2] as usize;
        let centroid = Point3::new(
            (mesh.positions[i0].x() + mesh.positions[i1].x() + mesh.positions[i2].x()) / 3.0,
            (mesh.positions[i0].y() + mesh.positions[i1].y() + mesh.positions[i2].y()) / 3.0,
            (mesh.positions[i0].z() + mesh.positions[i1].z() + mesh.positions[i2].z()) / 3.0,
        );
        let dist_from_origin =
            (centroid.x().powi(2) + centroid.y().powi(2) + centroid.z().powi(2)).sqrt();
        let sag = (dist_from_origin - radius).abs();
        max_sag = max_sag.max(sag);
    }

    assert!(
        max_sag < 2.0 * deflection,
        "max sag {max_sag} exceeds 2*deflection ({})",
        2.0 * deflection
    );
}

#[test]
fn test_watertight_solid_mesh() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 1.0, 2.0, 3.0).unwrap();
    let mesh = tessellate_solid(&topo, solid, 0.1).unwrap();

    let snap = |v: f64| -> i64 { (v * 1_000_000.0).round() as i64 };
    let snap_pt = |p: Point3| -> (i64, i64, i64) { (snap(p.x()), snap(p.y()), snap(p.z())) };

    let mut pos_map: DetHashMap<(i64, i64, i64), usize> = DetHashMap::default();
    let mut next_id = 0_usize;
    let canonical: Vec<usize> = mesh
        .positions
        .iter()
        .map(|&p| {
            let key = snap_pt(p);
            *pos_map.entry(key).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            })
        })
        .collect();

    let tri_count = mesh.indices.len() / 3;
    let mut half_edges: DetHashSet<(usize, usize)> = DetHashSet::default();
    for t in 0..tri_count {
        let a = canonical[mesh.indices[t * 3] as usize];
        let b = canonical[mesh.indices[t * 3 + 1] as usize];
        let c = canonical[mesh.indices[t * 3 + 2] as usize];
        half_edges.insert((a, b));
        half_edges.insert((b, c));
        half_edges.insert((c, a));
    }

    let boundary_count = half_edges
        .iter()
        .filter(|&&(a, b)| !half_edges.contains(&(b, a)))
        .count();
    assert_eq!(
        boundary_count, 0,
        "box mesh should be watertight (0 boundary edges), got {boundary_count}"
    );
}

#[test]
fn test_consistent_winding() {
    let dx = 2.0;
    let dy = 3.0;
    let dz = 4.0;
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, dx, dy, dz).unwrap();
    let mesh = tessellate_solid(&topo, solid, 0.1).unwrap();

    let mut signed_vol = 0.0;
    let tri_count = mesh.indices.len() / 3;
    for t in 0..tri_count {
        let v0 = mesh.positions[mesh.indices[t * 3] as usize];
        let v1 = mesh.positions[mesh.indices[t * 3 + 1] as usize];
        let v2 = mesh.positions[mesh.indices[t * 3 + 2] as usize];
        let a = Vec3::new(v0.x(), v0.y(), v0.z());
        let b = Vec3::new(v1.x(), v1.y(), v1.z());
        let c = Vec3::new(v2.x(), v2.y(), v2.z());
        signed_vol += a.dot(b.cross(c));
    }
    signed_vol /= 6.0;

    assert!(
        signed_vol > 0.0,
        "signed volume should be positive (outward normals), got {signed_vol}"
    );

    let expected_vol = dx * dy * dz;
    let rel_err = (signed_vol - expected_vol).abs() / expected_vol;
    assert!(
        rel_err < 0.01,
        "signed volume {signed_vol} differs from expected {expected_vol} by {:.2}%",
        rel_err * 100.0
    );
}

#[test]
fn test_vertex_on_surface_sphere() {
    let radius = 2.0;
    let mut topo = Topology::new();
    let solid = crate::primitives::make_sphere(&mut topo, radius, 16).unwrap();
    let mesh = tessellate_solid(&topo, solid, 0.1).unwrap();

    for (i, p) in mesh.positions.iter().enumerate() {
        let dist = (p.x().powi(2) + p.y().powi(2) + p.z().powi(2)).sqrt();
        assert!(
            (dist - radius).abs() < 1e-6,
            "vertex {i} at dist {dist} from origin, expected {radius}"
        );
    }
}

#[test]
fn test_no_t_junctions_box() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 1.0, 1.0, 1.0).unwrap();
    let mesh = tessellate_solid(&topo, solid, 0.1).unwrap();

    let snap = |v: f64| -> i64 { (v * 1_000_000.0).round() as i64 };
    let unique: brepkit_math::det_hash::DetHashSet<(i64, i64, i64)> = mesh
        .positions
        .iter()
        .map(|p| (snap(p.x()), snap(p.y()), snap(p.z())))
        .collect();

    assert_eq!(
        unique.len(),
        8,
        "unit box should have 8 unique vertices (no T-junctions), got {}",
        unique.len()
    );
}

#[test]
fn test_circle_deflection_scaling() {
    let mut topo = Topology::new();
    let small = crate::primitives::make_cylinder(&mut topo, 1.0, 2.0).unwrap();
    let large = crate::primitives::make_cylinder(&mut topo, 10.0, 2.0).unwrap();

    let deflection = 0.1;
    let mesh_small = tessellate_solid(&topo, small, deflection).unwrap();
    let mesh_large = tessellate_solid(&topo, large, deflection).unwrap();

    let tri_small = mesh_small.indices.len() / 3;
    let tri_large = mesh_large.indices.len() / 3;

    assert!(
        tri_large > tri_small,
        "larger cylinder should have more triangles ({tri_large}) than smaller ({tri_small})"
    );
}

#[test]
fn test_tessellate_boolean_result_watertight() {
    let mut topo = Topology::new();
    let a = crate::primitives::make_box(&mut topo, 2.0, 2.0, 2.0).unwrap();
    let b = crate::primitives::make_box(&mut topo, 1.5, 1.5, 1.5).unwrap();
    crate::transform::transform_solid(
        &mut topo,
        b,
        &brepkit_math::mat::Mat4::translation(0.5, 0.5, 0.5),
    )
    .unwrap();

    let cut = crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, a, b).unwrap();

    let mesh = tessellate_solid(&topo, cut, 0.1).unwrap();

    let snap = |v: f64| -> i64 { (v * 1_000_000.0).round() as i64 };
    let snap_pt = |p: Point3| -> (i64, i64, i64) { (snap(p.x()), snap(p.y()), snap(p.z())) };

    let mut pos_map: DetHashMap<(i64, i64, i64), usize> = DetHashMap::default();
    let mut next_id = 0_usize;
    let canonical: Vec<usize> = mesh
        .positions
        .iter()
        .map(|&p| {
            let key = snap_pt(p);
            *pos_map.entry(key).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            })
        })
        .collect();

    let tri_count = mesh.indices.len() / 3;
    let mut half_edges: DetHashSet<(usize, usize)> = DetHashSet::default();
    for t in 0..tri_count {
        let ca = canonical[mesh.indices[t * 3] as usize];
        let cb = canonical[mesh.indices[t * 3 + 1] as usize];
        let cc = canonical[mesh.indices[t * 3 + 2] as usize];
        half_edges.insert((ca, cb));
        half_edges.insert((cb, cc));
        half_edges.insert((cc, ca));
    }

    let boundary_count = half_edges
        .iter()
        .filter(|&&(a, b)| !half_edges.contains(&(b, a)))
        .count();
    assert_eq!(
        boundary_count, 0,
        "boolean cut result should be watertight (0 boundary edges), got {boundary_count}"
    );
}

// -- Winding tests --

/// Helper: compute raw signed volume WITHOUT abs(), to detect winding issues.
fn signed_volume_raw(mesh: &TriangleMesh) -> f64 {
    let idx = &mesh.indices;
    let pos = &mesh.positions;
    let tri_count = idx.len() / 3;
    let mut total = 0.0;
    for t in 0..tri_count {
        let v0 = pos[idx[t * 3] as usize];
        let v1 = pos[idx[t * 3 + 1] as usize];
        let v2 = pos[idx[t * 3 + 2] as usize];
        let a = Vec3::new(v0.x(), v0.y(), v0.z());
        let b = Vec3::new(v1.x(), v1.y(), v1.z());
        let c = Vec3::new(v2.x(), v2.y(), v2.z());
        total += a.dot(b.cross(c));
    }
    total / 6.0
}

#[test]
fn reversed_sphere_face_tessellation_correct_winding() {
    use brepkit_topology::face::Face;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let mut topo = Topology::new();
    let sphere = crate::primitives::make_sphere(&mut topo, 3.0, 32).unwrap();

    let mat = brepkit_math::mat::Mat4::translation(5.0, 5.0, 5.0);
    crate::transform::transform_solid(&mut topo, sphere, &mat).unwrap();

    let mesh_normal = tessellate_solid(&topo, sphere, 0.05).unwrap();
    let vol_normal = signed_volume_raw(&mesh_normal);

    let solid_data = topo.solid(sphere).unwrap();
    let shell = topo.shell(solid_data.outer_shell()).unwrap();
    let face_copies: Vec<_> = shell
        .faces()
        .iter()
        .map(|&fid| {
            let face = topo.face(fid).unwrap();
            (
                face.outer_wire(),
                face.inner_wires().to_vec(),
                face.surface().clone(),
            )
        })
        .collect();

    let mut rev_face_ids = Vec::new();
    for (outer_wire, inner_wires, surface) in face_copies {
        let new_face = Face::new_reversed(outer_wire, inner_wires, surface);
        rev_face_ids.push(topo.add_face(new_face));
    }
    let rev_shell = Shell::new(rev_face_ids).unwrap();
    let rev_shell_id = topo.add_shell(rev_shell);
    let rev_solid = topo.add_solid(Solid::new(rev_shell_id, vec![]));

    let mesh_reversed = tessellate_solid(&topo, rev_solid, 0.05).unwrap();
    let vol_reversed = signed_volume_raw(&mesh_reversed);

    assert!(
        vol_normal > 0.0,
        "normal sphere signed volume should be positive, got {vol_normal}"
    );
    assert!(
        vol_reversed < 0.0,
        "reversed sphere signed volume should be negative, got {vol_reversed} \
         (this fails if tessellate_nonplanar_snap double-flips)"
    );
    assert!(
        (vol_normal + vol_reversed).abs() < 1.0,
        "normal + reversed should cancel to ~0, got {}",
        vol_normal + vol_reversed
    );
}

#[test]
fn boolean_cut_result_has_positive_signed_volume() {
    let mut topo = Topology::new();
    let bx = crate::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
    let sp = crate::primitives::make_sphere(&mut topo, 3.0, 32).unwrap();
    let mat = brepkit_math::mat::Mat4::translation(5.0, 5.0, 5.0);
    crate::transform::transform_solid(&mut topo, sp, &mat).unwrap();

    let cut_result =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, bx, sp).unwrap();

    let mesh = tessellate_solid(&topo, cut_result, 0.05).unwrap();
    let vol = signed_volume_raw(&mesh);

    assert!(
        vol > 0.0,
        "boolean cut result should have positive signed volume, got {vol}"
    );

    let expected_approx = 1000.0 - (4.0 / 3.0) * std::f64::consts::PI * 27.0;
    let rel_err = (vol - expected_approx).abs() / expected_approx;
    assert!(
        rel_err < 0.15,
        "volume {vol} too far from expected ~{expected_approx:.1} (rel error {rel_err:.3})"
    );
}

#[test]
fn per_face_tessellation_matches_face_normal() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
    let solid_data = topo.solid(solid).unwrap();
    let shell = topo.shell(solid_data.outer_shell()).unwrap();

    for &fid in shell.faces() {
        let mesh = tessellate(&topo, fid, 0.1).unwrap();
        let face = topo.face(fid).unwrap();
        if let FaceSurface::Plane { normal, .. } = face.surface()
            && mesh.indices.len() >= 3
        {
            let i0 = mesh.indices[0] as usize;
            let i1 = mesh.indices[1] as usize;
            let i2 = mesh.indices[2] as usize;
            let a = mesh.positions[i1] - mesh.positions[i0];
            let b = mesh.positions[i2] - mesh.positions[i0];
            let tri_normal = a.cross(b);
            let dot = tri_normal.dot(*normal);
            assert!(
                dot > 0.0,
                "Face normal {:?} disagrees with tri normal {:?} (dot={dot})",
                normal,
                tri_normal
            );
        }
    }
}

#[test]
fn tessellate_box_with_hole_from_boolean() {
    let mut topo = Topology::new();
    let base = crate::primitives::make_box(&mut topo, 10.0, 10.0, 2.0).unwrap();
    let hole = crate::primitives::make_cylinder(&mut topo, 1.0, 4.0).unwrap();
    crate::transform::transform_solid(
        &mut topo,
        hole,
        &brepkit_math::mat::Mat4::translation(5.0, 5.0, -1.0),
    )
    .unwrap();

    let cut =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, base, hole).unwrap();

    let mesh = tessellate_solid(&topo, cut, 0.5).unwrap();
    assert!(!mesh.positions.is_empty(), "should produce vertices");
    assert!(!mesh.indices.is_empty(), "should produce triangles");
}

#[test]
fn tessellate_thin_box() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 1000.0, 1.0, 1.0).unwrap();

    let mesh = tessellate_solid(&topo, solid, 1.0).unwrap();
    assert!(!mesh.positions.is_empty(), "should produce vertices");
    assert!(!mesh.indices.is_empty(), "should produce triangles");
}

#[test]
fn tessellate_small_torus_reasonable_count() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_torus(&mut topo, 5.0, 0.1, 32).unwrap();

    let mesh = tessellate_solid(&topo, solid, 0.01).unwrap();
    let tri_count = mesh.indices.len() / 3;
    assert!(
        tri_count > 100,
        "torus should produce enough triangles: got {tri_count}"
    );
    assert!(
        tri_count < 10_000,
        "small torus should not over-tessellate: got {tri_count} triangles (expected <10000)"
    );
}

// -- Gridfinity tessellation reproducers (#259) --

#[test]
fn fillet_box_triangle_count() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
    let box_mesh = tessellate_solid(&topo, solid, 0.1).unwrap();
    let box_tris = box_mesh.indices.len() / 3;

    let edges = brepkit_topology::explorer::solid_edges(&topo, solid).unwrap();
    let filleted = crate::fillet::fillet_rolling_ball(&mut topo, solid, &edges[..1], 1.0);
    if let Ok(filleted_id) = filleted {
        let fillet_mesh = tessellate_solid(&topo, filleted_id, 0.1).unwrap();
        let fillet_tris = fillet_mesh.indices.len() / 3;
        let ratio = fillet_tris as f64 / box_tris as f64;
        assert!(
            ratio < 10.0,
            "fillet should not over-tessellate: box={box_tris}, fillet={fillet_tris}, ratio={ratio:.1}x (issue #259)"
        );
    }
}

#[test]
fn fillet_small_radius_tessellation() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 20.0, 20.0, 10.0).unwrap();
    let edges = brepkit_topology::explorer::solid_edges(&topo, solid).unwrap();
    let filleted = crate::fillet::fillet_rolling_ball(&mut topo, solid, &edges[..1], 0.5);
    if let Ok(filleted_id) = filleted {
        let mesh = tessellate_solid(&topo, filleted_id, 0.1).unwrap();
        let tri_count = mesh.indices.len() / 3;
        assert!(
            tri_count < 50_000,
            "small-radius fillet should not over-tessellate: got {tri_count} triangles (issue #259)"
        );
    }
}

#[test]
fn torus_tessellation_count() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_torus(&mut topo, 5.0, 0.1, 32).unwrap();
    let mesh = tessellate_solid(&topo, solid, 0.01).unwrap();
    let tri_count = mesh.indices.len() / 3;
    assert!(
        tri_count < 10_000,
        "torus tessellation should be bounded: got {tri_count} triangles (issue #259)"
    );
}

/// Count distinct angular bands around a cylinder's circumference by
/// projecting lateral-face vertices to their angle about the z axis.
fn distinct_angular_bands(mesh: &TriangleMesh, radius: f64) -> usize {
    let mut bins: DetHashSet<i64> = DetHashSet::default();
    for p in &mesh.positions {
        let rr = (p.x() * p.x() + p.y() * p.y()).sqrt();
        if (rr - radius).abs() > radius * 0.05 {
            continue;
        }
        let ang = p.y().atan2(p.x());
        // 0.01 rad bins -- finer than any per-segment angle of interest.
        bins.insert((ang / 0.01).round() as i64);
    }
    bins.len()
}

#[test]
fn cylinder_small_radius_respects_angular_tolerance() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_cylinder(&mut topo, 0.5, 2.0).unwrap();

    let mesh = tessellate_solid_with_tolerance(&topo, solid, 0.1, 0.35).unwrap();
    let bands = distinct_angular_bands(&mesh, 0.5);
    let expected = (std::f64::consts::TAU / 0.35).ceil() as usize;
    assert!(
        bands >= expected,
        "small-radius cylinder should have >= {expected} angular bands, got {bands}"
    );
}

#[test]
fn torus_minor_arc_min_segments() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_torus(&mut topo, 5.0, 0.4, 32).unwrap();

    let alpha = 0.35;
    let mesh = tessellate_solid_with_tolerance(&topo, solid, 0.1, alpha).unwrap();

    // Count distinct minor-circle latitudes by binning distance from the
    // tube center circle (radius R) -- a proxy for the v direction density.
    let r_major = 5.0;
    let mut bins: DetHashSet<i64> = DetHashSet::default();
    for p in &mesh.positions {
        let rho = (p.x() * p.x() + p.y() * p.y()).sqrt();
        let dr = rho - r_major;
        bins.insert(((dr).atan2(p.z()) / 0.01).round() as i64);
    }
    let expected = (std::f64::consts::TAU / alpha).ceil() as usize;
    assert!(
        bins.len() >= expected,
        "torus minor circle should have >= {expected} bands, got {}",
        bins.len()
    );
}

#[test]
fn angular_tolerance_monotonic() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_cylinder(&mut topo, 0.5, 2.0).unwrap();

    let coarse = tessellate_solid_with_tolerance(&topo, solid, 0.1, 0.5).unwrap();
    let fine = tessellate_solid_with_tolerance(&topo, solid, 0.1, 0.2).unwrap();
    assert!(
        fine.indices.len() >= coarse.indices.len(),
        "tighter angular tol must not reduce triangles: fine={} coarse={}",
        fine.indices.len(),
        coarse.indices.len()
    );
}

#[test]
fn coarse_curvature_unchanged() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_cylinder(&mut topo, 100.0, 5.0).unwrap();

    // theta_lin << alpha here, so the angular cap is inactive and the output
    // must match the legacy linear-only path (alpha disabled => 0.0).
    let with_alpha = tessellate_solid_with_tolerance(&topo, solid, 0.01, 0.5).unwrap();
    let linear_only = tessellate_solid_with_tolerance(&topo, solid, 0.01, 0.0).unwrap();
    assert_eq!(
        with_alpha.indices.len(),
        linear_only.indices.len(),
        "large-radius geometry must be backward compatible"
    );
}

#[test]
fn small_radius_cylinder_watertight_with_angular_tol() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_cylinder(&mut topo, 0.5, 2.0).unwrap();
    let mesh = tessellate_solid_with_tolerance(&topo, solid, 0.1, 0.2).unwrap();
    assert_eq!(
        boundary_edge_count(&mesh),
        0,
        "small-radius cylinder must stay watertight with angular tol"
    );
}

#[test]
fn fillet_cylinder_triangle_count() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_cylinder(&mut topo, 5.0, 10.0).unwrap();
    let edges = brepkit_topology::explorer::solid_edges(&topo, solid).unwrap();
    let filleted = crate::fillet::fillet_rolling_ball(&mut topo, solid, &edges[..1], 0.5);
    if let Ok(filleted_id) = filleted {
        let mesh = tessellate_solid(&topo, filleted_id, 0.1).unwrap();
        let tri_count = mesh.indices.len() / 3;
        assert!(
            tri_count < 50_000,
            "fillet on cylinder should not over-tessellate: got {tri_count} triangles (issue #259)"
        );
    }
}

/// Build a solid by extruding a closed ellipse (`semi_major`, `semi_minor`) in
/// the XY plane by `height` along +Z. The boundary is a single closed
/// `Ellipse` edge, matching what `sketchEllipse(a, b).extrude(h)` produces.
fn extrude_ellipse(
    topo: &mut Topology,
    semi_major: f64,
    semi_minor: f64,
    height: f64,
) -> brepkit_topology::solid::SolidId {
    let center = Point3::new(0.0, 0.0, 0.0);
    let normal = Vec3::new(0.0, 0.0, 1.0);
    let ellipse =
        brepkit_math::curves::Ellipse3D::new(center, normal, semi_major, semi_minor).unwrap();

    // A single closed edge (start == end) at the major-axis vertex (t = 0).
    let seam = ellipse.evaluate(0.0);
    let vid = topo.add_vertex(Vertex::new(seam, 1e-7));
    let edge = topo.add_edge(Edge::new(vid, vid, EdgeCurve::Ellipse(ellipse)));
    let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap());
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane { normal, d: 0.0 },
    ));

    crate::extrude::extrude(topo, face, Vec3::new(0.0, 0.0, 1.0), height).unwrap()
}

#[test]
fn eccentric_ellipse_extrude_volume_matches_analytic() {
    use std::f64::consts::PI;

    // Regression guard for the #717 ellipse tessellation density drop.
    // sketchEllipse(5, 2).extrude(10) must mesh densely enough that the
    // tessellation-derived volume matches the analytic pi*a*b*h within the
    // brepjs parity tolerance (toBeCloseTo(vol, 0) => |err| < 0.5 absolute).
    let cases = [
        (5.0_f64, 2.0_f64, 10.0_f64),
        (10.0, 1.0, 4.0),
        (8.0, 3.0, 2.0),
    ];
    for (a, b, h) in cases {
        let mut topo = Topology::new();
        let solid = extrude_ellipse(&mut topo, a, b, h);
        // brepjs measureVolume uses DEFAULT_DEFLECTION = 0.01.
        let vol = crate::measure::solid_volume(&topo, solid, 0.01).unwrap();
        let analytic = PI * a * b * h;
        assert!(
            (vol - analytic).abs() < 0.5,
            "ellipse({a},{b}).extrude({h}): mesh volume {vol:.4} vs analytic {analytic:.4} \
             (err {:.4}); eccentric ellipse wall under-tessellated",
            (vol - analytic).abs()
        );
    }
}

#[test]
fn ellipse_wall_facet_count_is_curvature_appropriate() {
    // The elliptical wall must carry enough facets to resolve its curvature
    // at the default deflection. For ellipse(5, 2) at deflection 0.01 a
    // curvature-faithful sampler needs ~200 segments around the loop; assert a
    // conservative floor so a future density regression is caught directly at
    // the tessellation layer (not only via the volume check).
    let mut topo = Topology::new();
    let solid = extrude_ellipse(&mut topo, 5.0, 2.0, 10.0);
    let mesh = tessellate_solid(&topo, solid, 0.01).unwrap();
    let n_pos = mesh.positions.len();
    assert!(
        n_pos >= 200,
        "ellipse(5,2) wall under-tessellated: only {n_pos} mesh vertices at deflection 0.01"
    );
}

#[test]
fn circle_and_degenerate_ellipse_do_not_over_tessellate() {
    // The fix must not blow up density on near-circular or circular inputs.
    // A near-circular ellipse(5, 5) extrude should produce a similar facet
    // count to a true circle of the same radius, and stay well bounded.
    let mut topo_e = Topology::new();
    let solid_e = extrude_ellipse(&mut topo_e, 5.0, 5.0, 10.0);
    let mesh_e = tessellate_solid(&topo_e, solid_e, 0.01).unwrap();
    let n_e = mesh_e.positions.len();

    let mut topo_c = Topology::new();
    let solid_c = crate::primitives::make_cylinder(&mut topo_c, 5.0, 10.0).unwrap();
    let mesh_c = tessellate_solid(&topo_c, solid_c, 0.01).unwrap();
    let n_c = mesh_c.positions.len();

    assert!(
        n_e < 4 * n_c.max(1),
        "near-circular ellipse over-tessellates: {n_e} verts vs cylinder {n_c}"
    );
    assert!(
        n_e < 5_000,
        "near-circular ellipse(5,5) over-tessellates: {n_e} mesh vertices"
    );
}

// -- Grouped solid tessellation (wasm export path) --

/// Count boundary and non-manifold edges with vertices unified by quantized
/// (1e-4) position keys -- the same equivalence an STL export induces.
fn quantized_edge_defects(mesh: &TriangleMesh) -> (usize, usize) {
    const EXPORT_GRID: f64 = 1e-4;

    let mut pos_to_canonical: DetHashMap<(i64, i64, i64), u32> = DetHashMap::default();
    let mut canonical_ids: Vec<u32> = Vec::with_capacity(mesh.positions.len());
    for pos in &mesh.positions {
        let key = point_merge_key(*pos, EXPORT_GRID);
        let next = pos_to_canonical.len() as u32;
        canonical_ids.push(*pos_to_canonical.entry(key).or_insert(next));
    }

    let mut edge_count: DetHashMap<(u32, u32), (u32, u32)> = DetHashMap::default();
    for tri in mesh.indices.chunks_exact(3) {
        let i0 = canonical_ids[tri[0] as usize];
        let i1 = canonical_ids[tri[1] as usize];
        let i2 = canonical_ids[tri[2] as usize];
        if i0 == i1 || i1 == i2 || i2 == i0 {
            continue;
        }
        for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
            let entry = edge_count.entry((a.min(b), a.max(b))).or_default();
            if a < b {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
    }

    let boundary = edge_count
        .values()
        .filter(|&&(f, r)| f + r == 1 || (f + r == 2 && (f == 0 || r == 0)))
        .count();
    let non_manifold = edge_count.values().filter(|&&(f, r)| f + r > 2).count();
    (boundary, non_manifold)
}

/// Box(21^3) cut by a through-cylinder(r=3.75) at (6,6): the canonical
/// boolean-result solid that the wasm `tessellateSolidGrouped` path exported
/// with T-junctions.
fn make_box_with_through_hole(topo: &mut Topology) -> brepkit_topology::solid::SolidId {
    use brepkit_math::mat::Mat4;
    let bx = crate::primitives::make_box(topo, 21.0, 21.0, 21.0).unwrap();
    let cyl = crate::primitives::make_cylinder(topo, 3.75, 30.0).unwrap();
    crate::transform::transform_solid(topo, cyl, &Mat4::translation(6.0, 6.0, -5.0)).unwrap();
    crate::boolean::boolean(topo, crate::boolean::BooleanOp::Cut, bx, cyl).unwrap()
}

/// Regression for the wasm `tessellateSolidGrouped` export path: the previous
/// implementation merged standalone per-face tessellations, whose mismatched
/// boundary vertices produced 156 boundary edges on this solid even under
/// STL-export (1e-4) vertex quantization. The grouped output must now match
/// the watertight shared-edge-pool invariant.
#[test]
fn grouped_tessellation_watertight_box_cut_cylinder() {
    let mut topo = Topology::new();
    let solid = make_box_with_through_hole(&mut topo);

    // The watertight ungrouped path is the reference: it must pass.
    let watertight = tessellate_solid_with_tolerance(
        &topo,
        solid,
        0.1,
        brepkit_math::chord::DEFAULT_ANGULAR_TOL,
    )
    .unwrap();
    let (wb, wn) = quantized_edge_defects(&watertight);
    assert_eq!(
        wb, 0,
        "watertight path must have 0 boundary edges, got {wb}"
    );
    assert_eq!(
        wn, 0,
        "watertight path must have 0 non-manifold edges, got {wn}"
    );

    let (mesh, _offsets) = tessellate_solid_grouped_with_tolerance(
        &topo,
        solid,
        0.1,
        brepkit_math::chord::DEFAULT_ANGULAR_TOL,
    )
    .unwrap();
    let (gb, gn) = quantized_edge_defects(&mesh);
    assert_eq!(
        gb, 0,
        "grouped tessellation must have 0 boundary edges, got {gb}"
    );
    assert_eq!(
        gn, 0,
        "grouped tessellation must have 0 non-manifold edges, got {gn}"
    );

    // Grouped output is a triangle-order permutation of the ungrouped mesh.
    assert_eq!(mesh.indices.len(), watertight.indices.len());
    assert_eq!(mesh.positions.len(), watertight.positions.len());
}

#[test]
fn grouped_tessellation_offsets_invariants() {
    let mut topo = Topology::new();
    let solid = make_box_with_through_hole(&mut topo);
    let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();

    let (mesh, offsets) = tessellate_solid_grouped_with_tolerance(
        &topo,
        solid,
        0.1,
        brepkit_math::chord::DEFAULT_ANGULAR_TOL,
    )
    .unwrap();

    assert_eq!(
        offsets.len(),
        faces.len() + 1,
        "one offset per face plus sentinel (brepjs maps faceHash positionally)"
    );
    assert_eq!(offsets[0], 0);
    assert_eq!(
        *offsets.last().unwrap() as usize,
        mesh.indices.len(),
        "sentinel must equal indices.len()"
    );
    for w in offsets.windows(2) {
        assert!(w[0] <= w[1], "offsets must be monotonic");
        assert_eq!((w[1] - w[0]) % 3, 0, "group sizes must be whole triangles");
    }
}

/// Group alignment check: every triangle in face i's group must lie on face
/// i's surface. A silent offset misalignment (e.g. triangle deletion without
/// filtering the attribution array) would put cylinder triangles in plane
/// groups and fail here.
#[test]
fn grouped_tessellation_triangles_lie_on_their_face() {
    let mut topo = Topology::new();
    let solid = make_box_with_through_hole(&mut topo);
    let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();

    let (mesh, offsets) = tessellate_solid_grouped_with_tolerance(
        &topo,
        solid,
        0.1,
        brepkit_math::chord::DEFAULT_ANGULAR_TOL,
    )
    .unwrap();

    let mut nonempty = 0;
    for (fi, &face_id) in faces.iter().enumerate() {
        let surf = topo.face(face_id).unwrap().surface().clone();
        let group = &mesh.indices[offsets[fi] as usize..offsets[fi + 1] as usize];
        if !group.is_empty() {
            nonempty += 1;
        }
        for &vid in group {
            let p = mesh.positions[vid as usize];
            let dist = match &surf {
                FaceSurface::Plane { normal, d } => {
                    (normal.dot(p - Point3::new(0.0, 0.0, 0.0)) - d).abs()
                }
                FaceSurface::Cylinder(cyl) => {
                    let to_p = p - cyl.origin();
                    let axial = to_p.dot(cyl.axis());
                    ((to_p - cyl.axis() * axial).length() - cyl.radius()).abs()
                }
                _ => 0.0,
            };
            assert!(
                dist < 1e-6,
                "face {fi} group contains a vertex {dist:.2e} off its surface"
            );
        }
    }
    assert!(
        nonempty >= faces.len() - 1,
        "expected nearly all groups nonempty, got {nonempty}/{}",
        faces.len()
    );
}

/// Build a closed prism solid whose top/bottom caps are the given planar
/// polygon (shared boundary edges with the side walls). Used to exercise
/// watertight meshing of a self-intersecting (pinched) planar cap.
fn build_prism(
    topo: &mut Topology,
    poly2d: &[(f64, f64)],
    z0: f64,
    z1: f64,
) -> brepkit_topology::solid::SolidId {
    build_prism_with_holed_wall(topo, poly2d, z0, z1, None)
}

/// [`build_prism`] with a small rectangular hole through the wall over side
/// `holed` (from vertex `holed` to the next), if given.
fn build_prism_with_holed_wall(
    topo: &mut Topology,
    poly2d: &[(f64, f64)],
    z0: f64,
    z1: f64,
    holed: Option<usize>,
) -> brepkit_topology::solid::SolidId {
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    let n = poly2d.len();
    let tol = 1e-7;
    let top_v: Vec<_> = poly2d
        .iter()
        .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, z1), tol)))
        .collect();
    let bot_v: Vec<_> = poly2d
        .iter()
        .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, z0), tol)))
        .collect();
    let top_e: Vec<_> = (0..n)
        .map(|i| topo.add_edge(Edge::new(top_v[i], top_v[(i + 1) % n], EdgeCurve::Line)))
        .collect();
    let bot_e: Vec<_> = (0..n)
        .map(|i| topo.add_edge(Edge::new(bot_v[i], bot_v[(i + 1) % n], EdgeCurve::Line)))
        .collect();
    let vert_e: Vec<_> = (0..n)
        .map(|i| topo.add_edge(Edge::new(bot_v[i], top_v[i], EdgeCurve::Line)))
        .collect();

    let top_wire = topo.add_wire(
        Wire::new(
            top_e.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
            true,
        )
        .unwrap(),
    );
    let bot_wire = topo.add_wire(
        Wire::new(
            bot_e.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
            true,
        )
        .unwrap(),
    );
    let top_face = topo.add_face(Face::new(
        top_wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: z1,
        },
    ));
    let bot_face = topo.add_face(Face::new(
        bot_wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, -1.0),
            d: -z0,
        },
    ));

    let mut faces = vec![top_face, bot_face];
    for i in 0..n {
        let j = (i + 1) % n;
        let (xi, yi) = poly2d[i];
        let (xj, yj) = poly2d[j];
        let (dx, dy) = (xj - xi, yj - yi);
        // Horizontal normal perpendicular to the wall (dir x z-axis).
        let nrm = Vec3::new(dy, -dx, 0.0);
        let len = (nrm.x() * nrm.x() + nrm.y() * nrm.y()).sqrt().max(1e-12);
        let normal = Vec3::new(nrm.x() / len, nrm.y() / len, 0.0);
        let d = normal.x() * xi + normal.y() * yi;
        let quad = Wire::new(
            vec![
                OrientedEdge::new(bot_e[i], true),
                OrientedEdge::new(vert_e[j], true),
                OrientedEdge::new(top_e[i], false),
                OrientedEdge::new(vert_e[i], false),
            ],
            true,
        )
        .unwrap();
        let quad_wire = topo.add_wire(quad);
        let mut holes = Vec::new();
        if holed == Some(i) {
            let mut at = |t: f64, z: f64| {
                let p = Point3::new(xi + t * dx, yi + t * dy, z0 + z * (z1 - z0));
                topo.add_vertex(Vertex::new(p, tol))
            };
            let corners = [at(0.3, 0.4), at(0.3, 0.6), at(0.7, 0.6), at(0.7, 0.4)];
            let edges: Vec<OrientedEdge> = (0..4)
                .map(|k| {
                    let e = Edge::new(corners[k], corners[(k + 1) % 4], EdgeCurve::Line);
                    OrientedEdge::new(topo.add_edge(e), true)
                })
                .collect();
            holes.push(topo.add_wire(Wire::new(edges, true).unwrap()));
        }
        faces.push(topo.add_face(Face::new(
            quad_wire,
            holes,
            FaceSurface::Plane { normal, d },
        )));
    }

    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// Regression: a boolean occasionally emits a planar face whose outer wire
/// pinches through zero width — two boundary arcs overlap by a few hundred
/// microns, so the projected boundary polygon self-intersects. CDT recovers the
/// crossing constraints with Steiner vertices; dropping their triangles left a
/// hole in the ledge (nonzero boundary edges). These two polygons are the exact
/// self-intersecting ledge boundaries captured from the gridfinity "2x2 with
/// stadium slot" cut at deflection 0.1 (28 pts) and 0.05 (34 pts). The prism
/// meshing must stay watertight at both, with each cap covering the ledge's
/// own area: a fan from one corner covers it twice over. The two walls whose
/// bases cross pass through each other along the vertical line over the
/// crossing, and both mesh it, so that line is the one edge more than two
/// triangles may share.
#[test]
#[allow(clippy::unreadable_literal)]
fn pinched_ledge_prism_is_watertight() {
    // defl 0.1 capture (28 pts).
    let poly_28: Vec<(f64, f64)> = vec![
        (-34.56, -40.55),
        (-16.54, -40.550000000000004),
        (-15.738116168931496, -40.49608307905734),
        (-14.950668099841263, -40.3353029453993),
        (-14.191831677633331, -40.070554012967634),
        (-13.475267711451144, -39.7066023743365),
        (-12.813876008545115, -39.25000000003244),
        (-15.240000000000073, -39.25000000000008),
        (-35.8599999999999, -39.25000000000011),
        (-38.0, -39.25000000000011),
        (-38.38627124296872, -39.18882064536907),
        (-38.73473156536566, -39.011271242968796),
        (-39.01127124296875, -38.73473156536567),
        (-39.188820645369, -38.386271242968725),
        (-39.25000000000001, -38.0),
        (-39.25000000000001, -35.85999999999999),
        (-39.250000000000014, -33.240000000000016),
        (-39.250000000000014, -30.813876008504252),
        (-39.706602374315146, -31.475267711415285),
        (-40.07055401295537, -32.19183167760453),
        (-40.335302945393764, -32.950668099821144),
        (-40.49608307905595, -33.73811616892115),
        (-40.55, -34.54),
        (-40.55, -34.56),
        (-40.256828532607976, -36.411011796305935),
        (-39.40601179630594, -38.080833661231914),
        (-38.08083366123192, -39.40601179630594),
        (-36.411011796305935, -40.256828532607976),
    ];
    // defl 0.05 capture (34 pts).
    let poly_34: Vec<(f64, f64)> = vec![
        (-34.56, -40.55),
        (-16.54, -40.550000000000004),
        (-15.966381445824009, -40.52247111140214),
        (-15.398035372875258, -40.4401374805693),
        (-14.8401857997605, -40.30375588658364),
        (-14.297960265295309, -40.114579896626324),
        (-13.776342698138523, -39.87434834366997),
        (-13.280127606436032, -39.58526934379438),
        (-12.813876008545115, -39.25000000003244),
        (-15.240000000000073, -39.25000000000008),
        (-35.8599999999999, -39.25000000000011),
        (-38.0, -39.25000000000011),
        (-38.38627124296872, -39.18882064536907),
        (-38.73473156536566, -39.011271242968796),
        (-39.01127124296875, -38.73473156536567),
        (-39.188820645369, -38.386271242968725),
        (-39.25000000000001, -38.0),
        (-39.25000000000001, -35.85999999999999),
        (-39.250000000000014, -33.240000000000016),
        (-39.250000000000014, -30.813876008504252),
        (-39.58526934377004, -31.280127606398516),
        (-39.87434834365278, -31.776342698105463),
        (-40.11457989661517, -32.29796026526766),
        (-40.30375588657729, -32.84018579973906),
        (-40.440137480566456, -33.398035372860626),
        (-40.52247111140143, -33.96638144581659),
        (-40.55, -34.54),
        (-40.55, -34.56),
        (-40.399818193969125, -35.892900394398325),
        (-39.9568035187355, -37.15896359731418),
        (-39.243170579983506, -38.294703913133816),
        (-38.294703913133816, -39.2431705799835),
        (-37.15896359731418, -39.9568035187355),
        (-35.892900394398325, -40.399818193969125),
    ];

    for (label, poly) in [("28pt/defl0.1", &poly_28), ("34pt/defl0.05", &poly_34)] {
        let mut topo = Topology::new();
        let solid = build_prism(&mut topo, poly, 0.0, 4.0);
        let outline_area = polygon_area(poly).abs();
        for defl in [0.1, 0.05] {
            let mesh = tessellate_solid(&topo, solid, defl).unwrap();
            assert_eq!(
                boundary_edge_count(&mesh),
                0,
                "{label} defl={defl}: pinched ledge left boundary edges (crack)"
            );
            for z in [0.0, 4.0] {
                let cap = level_area(&mesh, z);
                assert!(
                    (cap - outline_area).abs() < 0.01 * outline_area,
                    "{label} defl={defl}: cap at z={z} covers {cap}, the ledge {outline_area}"
                );
            }
            let mut uses: DetHashMap<(u32, u32), u32> = DetHashMap::default();
            for t in mesh.indices.chunks_exact(3) {
                for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    *uses.entry((a.min(b), a.max(b))).or_default() += 1;
                }
            }
            for (&(a, b), _) in uses.iter().filter(|&(_, &n)| n > 2) {
                let (pa, pb) = (mesh.positions[a as usize], mesh.positions[b as usize]);
                assert!(
                    (pa.x() - pb.x()).abs() < 1e-9 && (pa.y() - pb.y()).abs() < 1e-9,
                    "{label} defl={defl}: a non-manifold edge off the walls' crossing"
                );
            }
        }
    }
}

/// A wall with a hole meshes as a planar face with holes, in a batch of its
/// own; when the cap beside it crosses itself on that wall's side, the wall
/// must still take the crossing vertices or the two crack apart there. The
/// ledge's side 25 crosses two others.
#[test]
#[allow(clippy::unreadable_literal)]
fn a_holed_wall_beside_a_crossing_cap_takes_its_crossing_vertices() {
    let poly: Vec<(f64, f64)> = vec![
        (-34.56, -40.55),
        (-16.54, -40.550000000000004),
        (-15.738116168931496, -40.49608307905734),
        (-14.950668099841263, -40.3353029453993),
        (-14.191831677633331, -40.070554012967634),
        (-13.475267711451144, -39.7066023743365),
        (-12.813876008545115, -39.25000000003244),
        (-15.240000000000073, -39.25000000000008),
        (-35.8599999999999, -39.25000000000011),
        (-38.0, -39.25000000000011),
        (-38.38627124296872, -39.18882064536907),
        (-38.73473156536566, -39.011271242968796),
        (-39.01127124296875, -38.73473156536567),
        (-39.188820645369, -38.386271242968725),
        (-39.25000000000001, -38.0),
        (-39.25000000000001, -35.85999999999999),
        (-39.250000000000014, -33.240000000000016),
        (-39.250000000000014, -30.813876008504252),
        (-39.706602374315146, -31.475267711415285),
        (-40.07055401295537, -32.19183167760453),
        (-40.335302945393764, -32.950668099821144),
        (-40.49608307905595, -33.73811616892115),
        (-40.55, -34.54),
        (-40.55, -34.56),
        (-40.256828532607976, -36.411011796305935),
        (-39.40601179630594, -38.080833661231914),
        (-38.08083366123192, -39.40601179630594),
        (-36.411011796305935, -40.256828532607976),
    ];
    let mut topo = Topology::new();
    let solid = build_prism_with_holed_wall(&mut topo, &poly, 0.0, 4.0, Some(25));
    // The hole has no faces behind it, so its own rim is open; nothing else
    // may be.
    for defl in [0.1, 0.05] {
        let mesh = tessellate_solid(&topo, solid, defl).unwrap();
        let mut half: DetHashSet<(u32, u32)> = DetHashSet::default();
        for t in mesh.indices.chunks_exact(3) {
            half.extend([(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]);
        }
        for &(a, b) in &half {
            if half.contains(&(b, a)) {
                continue;
            }
            let (za, zb) = (
                mesh.positions[a as usize].z(),
                mesh.positions[b as usize].z(),
            );
            assert!(
                (1.5..=2.5).contains(&za) && (1.5..=2.5).contains(&zb),
                "defl={defl}: an open edge at z = {za}..{zb} cracks the holed wall from the cap"
            );
        }
    }
}

/// Signed area of a closed polygon in the xy-plane.
fn polygon_area(poly: &[(f64, f64)]) -> f64 {
    let n = poly.len();
    (0..n)
        .map(|i| {
            let ((x0, y0), (x1, y1)) = (poly[i], poly[(i + 1) % n]);
            x0 * y1 - x1 * y0
        })
        .sum::<f64>()
        / 2.0
}

/// Total area of the triangles lying in the plane `z`.
fn level_area(mesh: &TriangleMesh, z: f64) -> f64 {
    mesh.indices
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]))
        .filter(|p| p.iter().all(|q| (q.z() - z).abs() < 1e-9))
        .map(|[a, b, c]| 0.5 * (b - a).cross(c - a).length())
        .sum()
}

/// A 40 x 30 rectangle whose base carries a trochoid that turns up into it
/// and back across itself, sampled about 0.09 apart.
fn curled_outline() -> Vec<(f64, f64)> {
    use std::f64::consts::TAU;
    let (a, r, steps) = (1.0, 3.0, 220);
    let mut poly = vec![(0.0, 0.0)];
    for k in 0..=steps {
        let t = TAU * f64::from(k) / f64::from(steps);
        poly.push((10.0 + a * t + r * t.sin(), r * (1.0 - t.cos())));
    }
    poly.extend([(40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]);
    poly
}

/// A rim that curls through itself the way it runs (a freeform wall folding
/// over near its foot) winds twice round the inside of the curl: a notch out
/// of the cap, which must cover only what the rim winds round once. Where it
/// does, the cap and the wall both run the curl's sides the same way round,
/// so they are no crack, and the curl's samples, closer than twice the
/// deflection, must not be welded into one point.
#[test]
fn a_cap_whose_rim_curls_through_itself_leaves_the_curl_out() {
    let poly = curled_outline();

    // The curl is the loop between the two sides that cross.
    let n = poly.len();
    let cross = |p: (f64, f64), q: (f64, f64), o: (f64, f64)| {
        (q.0 - p.0) * (o.1 - p.1) - (q.1 - p.1) * (o.0 - p.0)
    };
    let (i, j) = (0..n)
        .flat_map(|i| (i + 2..n).map(move |j| (i, j)))
        .find(|&(i, j)| {
            let (p, q, s, t) = (poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n]);
            cross(p, q, s) * cross(p, q, t) < 0.0 && cross(s, t, p) * cross(s, t, q) < 0.0
        })
        .unwrap();
    let (p, q, s, t) = (poly[i], poly[i + 1], poly[j], poly[j + 1]);
    let f = cross(s, t, p) / (cross(s, t, p) - cross(s, t, q));
    let crossing = (p.0 + f * (q.0 - p.0), p.1 + f * (q.1 - p.1));
    let mut curl = vec![crossing];
    curl.extend_from_slice(&poly[i + 1..=j]);
    let once_round = polygon_area(&poly) - 2.0 * polygon_area(&curl);
    let walls: f64 = (0..n)
        .map(|k| {
            let ((x0, y0), (x1, y1)) = (poly[k], poly[(k + 1) % n]);
            (x1 - x0).hypot(y1 - y0)
        })
        .sum::<f64>()
        * 5.0;

    let mut topo = Topology::new();
    let solid = build_prism(&mut topo, &poly, 0.0, 5.0);
    for defl in [0.1, 0.05] {
        let mesh = tessellate_solid(&topo, solid, defl).unwrap();
        for z in [0.0, 5.0] {
            let cap = level_area(&mesh, z);
            assert!(
                (cap - once_round).abs() < 1e-6 * once_round,
                "defl={defl}: cap at z={z} covers {cap}, the rim winds once round {once_round}"
            );
        }
        let total: f64 = mesh
            .indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]))
            .map(|[a, b, c]| 0.5 * (b - a).cross(c - a).length())
            .sum();
        let side = total - level_area(&mesh, 0.0) - level_area(&mesh, 5.0);
        assert!(
            (side - walls).abs() < 1e-6 * walls,
            "defl={defl}: walls mesh {side} of {walls}"
        );
        let base = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap()[1];
        let alone = level_area(&tessellate(&topo, base, defl).unwrap(), 0.0);
        assert!(
            (alone - once_round).abs() < 1e-6 * once_round,
            "defl={defl}: the base meshed alone covers {alone} of {once_round}"
        );
    }
}

/// A developable band whose ruling edge carries vertices near both rims (a
/// pin's tip line sectioned by the knuckle's step plane 0.4 mm inside each
/// end) must still be meshed with every triangle inside one rim step of arc.
/// A boundary-only Delaunay fans flat triangles from such a vertex across
/// the whole 70 degree span, and every mesh consumer (export, volume) then
/// under-counts the bore by that span's sagitta.
///
/// The same band is meshed with its cylinder's origin moved far along the
/// axis: the surface and every point are unchanged, only `v` is offset, so
/// the mesh must not change with it.
#[test]
fn band_with_split_ruling_keeps_triangles_on_the_arc() {
    for origin_z in [0.0, -1.0e8] {
        band_with_split_ruling_on_cylinder_at(origin_z);
    }
}

fn band_with_split_ruling_on_cylinder_at(origin_z: f64) {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::CylindricalSurface;

    let mut topo = Topology::new();
    let axis = Vec3::new(0.0, 0.0, 1.0);
    let cyl = CylindricalSurface::new(Point3::new(0.0, 0.0, origin_z), axis, 1.0).unwrap();
    let u1 = 70.0_f64.to_radians();
    let (c, s) = (u1.cos(), u1.sin());
    let pts = [
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(c, s, 0.0),
        Point3::new(c, s, 0.4),
        Point3::new(c, s, 9.6),
        Point3::new(c, s, 10.0),
        Point3::new(1.0, 0.0, 10.0),
    ];
    let v: Vec<_> = pts
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let rim =
        |z: f64| EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, z), axis, 1.0).unwrap());
    let bottom = topo.add_edge(Edge::new(v[0], v[1], rim(0.0)));
    let r1 = topo.add_edge(Edge::new(v[1], v[2], EdgeCurve::Line));
    let r2 = topo.add_edge(Edge::new(v[2], v[3], EdgeCurve::Line));
    let r3 = topo.add_edge(Edge::new(v[3], v[4], EdgeCurve::Line));
    let top = topo.add_edge(Edge::new(v[5], v[4], rim(10.0)));
    let seam = topo.add_edge(Edge::new(v[5], v[0], EdgeCurve::Line));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(bottom, true),
            OrientedEdge::new(r1, true),
            OrientedEdge::new(r2, true),
            OrientedEdge::new(r3, true),
            OrientedEdge::new(top, false),
            OrientedEdge::new(seam, true),
        ],
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);
    let face = topo.add_face(Face::new(wid, vec![], FaceSurface::Cylinder(cyl)));

    let face_data = topo.face(face).unwrap().clone();
    let edge_global_indices: DetHashMap<usize, Vec<u32>> = DetHashMap::default();
    let mut merged = TriangleMesh::default();
    let mut point_to_global = super::PointPool::default();
    super::nonplanar::tessellate_nonplanar_cdt(
        &topo,
        face,
        &face_data,
        0.01,
        brepkit_math::chord::DEFAULT_ANGULAR_TOL,
        false,
        &edge_global_indices,
        &mut merged,
        &mut point_to_global,
    )
    .unwrap();

    // Every vertex on the surface, every triangle centroid within a few
    // chord sagittas of it (a 5 degree step sags 0.001; a 70 degree fan
    // triangle's centroid sits 0.18 inside).
    for p in &merged.positions {
        assert!(
            (p.x().hypot(p.y()) - 1.0).abs() < 1e-6,
            "origin z {origin_z}: vertex off the cylinder: {p:?}"
        );
    }
    let mut worst = (0.0_f64, String::new());
    for t in merged.indices.chunks_exact(3) {
        let q = |k: usize| merged.positions[t[k] as usize];
        let (a, b, c) = (q(0), q(1), q(2));
        let cx = (a.x() + b.x() + c.x()) / 3.0;
        let cy = (a.y() + b.y() + c.y()) / 3.0;
        let sag = 1.0 - cx.hypot(cy);
        if sag > worst.0 {
            let ang = |p: Point3| p.y().atan2(p.x()).to_degrees();
            worst = (
                sag,
                format!(
                    "({:.2}deg,z{:.2}) ({:.2}deg,z{:.2}) ({:.2}deg,z{:.2})",
                    ang(a),
                    a.z(),
                    ang(b),
                    b.z(),
                    ang(c),
                    c.z()
                ),
            );
        }
    }
    // The bar: a triangle across ONE rim step (two vertices at one sample,
    // the third at the next) has its centroid this far inside; a fan across
    // the 70 degree arc sits 0.18 in.
    let mut rim: Vec<f64> = merged
        .positions
        .iter()
        .filter(|p| p.z().abs() < 1e-9)
        .map(|p| p.y().atan2(p.x()))
        .collect();
    rim.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let step = rim.windows(2).map(|w| w[1] - w[0]).fold(0.0_f64, f64::max);
    let one_step = 1.0 - ((2.0 + step.cos()).powi(2) + step.sin().powi(2)).sqrt() / 3.0;
    assert!(
        worst.0 < 1.5 * one_step,
        "origin z {origin_z}: a triangle centroid sits {:.4} inside the cylinder at {} (one rim step allows {:.4}): the band was fanned across its arc",
        worst.0,
        worst.1,
        one_step
    );
}

/// #1487: constraint recovery can mint Steiner vertices the caller's
/// `cdt_to_global` never tracked. Pre-#1478 the interior-grid resize masked
/// the gap; with the curvature floor off, developable faces insert no
/// interior points and the vote loop indexed past `final_global_ids`.
/// A bowtie boundary in UV forces the constrained-crossing split, the
/// deterministic way to mint an untracked Steiner vertex.
#[test]
fn cdt_covers_steiner_vertices_from_constraint_recovery() {
    use brepkit_math::surfaces::CylindricalSurface;

    let mut topo = Topology::new();
    let cyl =
        CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
    let u1 = 1.0_f64;
    let pts = [
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(u1.cos(), u1.sin(), 1.0),
        Point3::new(u1.cos(), u1.sin(), 0.0),
        Point3::new(1.0, 0.0, 1.0),
    ];
    let verts: Vec<_> = pts
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
    let edges: Vec<_> = (0..4)
        .map(|i| topo.add_edge(Edge::new(verts[i], verts[(i + 1) % 4], EdgeCurve::Line)))
        .collect();
    let wire = Wire::new(
        edges.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
        true,
    )
    .unwrap();
    let wid = topo.add_wire(wire);
    let face = topo.add_face(Face::new(wid, vec![], FaceSurface::Cylinder(cyl)));

    let face_data = topo.face(face).unwrap().clone();
    let edge_global_indices: DetHashMap<usize, Vec<u32>> = DetHashMap::default();
    let mut merged = TriangleMesh::default();
    let mut point_to_global = super::PointPool::default();

    let result = super::nonplanar::tessellate_nonplanar_cdt(
        &topo,
        face,
        &face_data,
        0.1,
        brepkit_math::chord::DEFAULT_ANGULAR_TOL,
        false,
        &edge_global_indices,
        &mut merged,
        &mut point_to_global,
    );
    assert!(result.is_ok(), "CDT tessellation failed: {result:?}");

    let n = merged.positions.len() as u32;
    for &idx in &merged.indices {
        assert!(idx < n, "triangle index {idx} out of bounds (len {n})");
    }
}

/// A right triangle with a vertex on the axis, revolved a quarter turn: the
/// cone face meshed on its own covers its quarter (`π √5 / 4`) however the
/// solid is turned or mirrored.
#[test]
fn a_revolved_cone_quarter_meshes_its_own_span() {
    use brepkit_math::mat::Mat4;

    let truth = std::f64::consts::PI * 5.0_f64.sqrt() / 4.0;
    for pose in 0..4 {
        let mut topo = Topology::new();
        let corners = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 2.0),
        ];
        let ids: Vec<_> = corners
            .iter()
            .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
            .collect();
        let edges = (0..3)
            .map(|i| {
                let e = topo.add_edge(Edge::new(ids[i], ids[(i + 1) % 3], EdgeCurve::Line));
                OrientedEdge::new(e, true)
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, -1.0, 0.0),
            d: 0.0,
        };
        let profile = topo.add_face(Face::new(wire, vec![], plane));
        let origin = Point3::new(0.0, 0.0, 0.0);
        let mut solid = crate::revolve::revolve(
            &mut topo,
            profile,
            origin,
            Vec3::new(0.0, 0.0, 1.0),
            std::f64::consts::FRAC_PI_2,
        )
        .unwrap();
        match pose {
            1 => crate::transform::transform_solid(
                &mut topo,
                solid,
                &Mat4::rotation_x(std::f64::consts::PI),
            )
            .unwrap(),
            2 => crate::transform::transform_solid(
                &mut topo,
                solid,
                &Mat4::rotation_y(std::f64::consts::FRAC_PI_2),
            )
            .unwrap(),
            3 => {
                solid = crate::mirror::mirror(
                    &mut topo,
                    solid,
                    Point3::new(0.1, 0.0, 0.0),
                    Vec3::new(1.0, 0.2, 0.0),
                )
                .unwrap();
            }
            _ => {}
        }
        let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
        let cone = faces
            .into_iter()
            .find(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Cone(_)))
            .unwrap();
        let mesh = tessellate(&topo, cone, 0.002).unwrap();
        let area: f64 = mesh
            .indices
            .chunks_exact(3)
            .map(|t| {
                let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
                0.5 * (b - a).cross(c - a).length()
            })
            .sum();
        assert!(
            (area - truth).abs() < 2e-3 * truth,
            "pose {pose}: cone meshed alone has area {area}, truth {truth}"
        );
    }
}

/// The same solid meshes in the same vertex and triangle order, and with the
/// same normals bit for bit, whatever the arena held before it: a caller that
/// fingerprints or sums a mesh in order (a feature cache comparing two builds)
/// must read two builds alike. The solids are turned off the axes so their
/// shared vertices' normals are sums whose rounding depends on the order.
#[test]
fn a_solid_meshes_in_the_same_order_after_any_history() {
    type Bits = (Vec<[u64; 3]>, Vec<[u64; 3]>, Vec<u32>, Vec<u32>);
    let bits = |p: &[Point3], n: &[Vec3]| {
        (
            p.iter()
                .map(|q| [q.x().to_bits(), q.y().to_bits(), q.z().to_bits()])
                .collect::<Vec<_>>(),
            n.iter()
                .map(|v| [v.x().to_bits(), v.y().to_bits(), v.z().to_bits()])
                .collect::<Vec<_>>(),
        )
    };
    let turn = brepkit_math::mat::Mat4::rotation_x(0.37) * brepkit_math::mat::Mat4::rotation_z(1.1);
    let mesh_after = |prior: usize, cylinder: bool| -> Bits {
        let mut topo = Topology::new();
        for _ in 0..prior {
            crate::primitives::make_box(&mut topo, 1.0, 1.0, 1.0).unwrap();
        }
        let solid = if cylinder {
            crate::primitives::make_cylinder(&mut topo, 2.0, 5.0).unwrap()
        } else {
            crate::primitives::make_box(&mut topo, 10.0, 6.0, 4.0).unwrap()
        };
        crate::transform::transform_solid(&mut topo, solid, &turn).unwrap();
        let (mesh, offsets) =
            tessellate_solid_grouped_with_tolerance(&topo, solid, 0.1, 0.5).unwrap();
        let (p, n) = bits(&mesh.positions, &mesh.normals);
        (p, n, mesh.indices, offsets)
    };
    for cylinder in [false, true] {
        let first = mesh_after(0, cylinder);
        for prior in 1..4 {
            assert!(
                mesh_after(prior, cylinder) == first,
                "after {prior} earlier boxes, cylinder = {cylinder}"
            );
        }
    }
}

/// The nine control points and weights of a rational quadratic full circle
/// of unit radius in the xy plane, starting at angle `start` and running
/// counter-clockwise.
fn unit_circle_polygon(start: f64) -> Vec<(f64, f64, f64)> {
    (0..9)
        .map(|k| {
            let angle = start + f64::from(k) * std::f64::consts::FRAC_PI_4;
            let (scale, weight) = if k % 2 == 0 {
                (1.0, 1.0)
            } else {
                (std::f64::consts::SQRT_2, std::f64::consts::FRAC_1_SQRT_2)
            };
            (scale * angle.cos(), scale * angle.sin(), weight)
        })
        .collect()
}

/// The knots of [`unit_circle_polygon`] over `[lo, hi]`.
fn circle_knots(lo: f64, hi: f64) -> Vec<f64> {
    let q = |k: f64| lo + (hi - lo) * k / 4.0;
    vec![
        q(0.0),
        q(0.0),
        q(0.0),
        q(1.0),
        q(1.0),
        q(2.0),
        q(2.0),
        q(3.0),
        q(3.0),
        q(4.0),
        q(4.0),
        q(4.0),
    ]
}

/// A rational NURBS surface revolving the `(radius, z, weight)` profile
/// (its degree read off its knots) about the z axis, the turn running over
/// `turn` along u from +x, or, with `turn_along_v`, along v from -x (the
/// profile then along u), as files carry surfaces of revolution.
fn revolved_nurbs(
    profile: &[(f64, f64, f64)],
    profile_knots: Vec<f64>,
    turn_along_v: bool,
    turn: (f64, f64),
) -> NurbsSurface {
    use std::f64::consts::PI;
    let profile_degree = profile_knots.len() - profile.len() - 1;
    let start = if turn_along_v { PI } else { 0.0 };
    let turn_knots = circle_knots(turn.0, turn.1);
    let circle = unit_circle_polygon(start);
    let point = |&(cx, cy, cw): &(f64, f64, f64), &(r, z, pw): &(f64, f64, f64)| {
        (Point3::new(r * cx, r * cy, z), cw * pw)
    };
    let grid: Vec<Vec<(Point3, f64)>> = if turn_along_v {
        profile
            .iter()
            .map(|p| circle.iter().map(|c| point(c, p)).collect())
            .collect()
    } else {
        circle
            .iter()
            .map(|c| profile.iter().map(|p| point(c, p)).collect())
            .collect()
    };
    let (knots_u, knots_v, degree_u, degree_v) = if turn_along_v {
        (profile_knots, turn_knots, profile_degree, 2)
    } else {
        (turn_knots, profile_knots, 2, profile_degree)
    };
    NurbsSurface::new(
        degree_u,
        degree_v,
        knots_u,
        knots_v,
        grid.iter()
            .map(|row| row.iter().map(|&(p, _)| p).collect())
            .collect(),
        grid.iter()
            .map(|row| row.iter().map(|&(_, w)| w).collect())
            .collect(),
    )
    .unwrap()
}

/// A closed rational NURBS circle of radius `r` about the z axis at height
/// `z`, starting on +x.
fn nurbs_circle_edge(topo: &mut Topology, r: f64, z: f64) -> brepkit_topology::edge::EdgeId {
    let polygon = unit_circle_polygon(0.0);
    let curve = brepkit_math::nurbs::curve::NurbsCurve::new(
        2,
        circle_knots(0.0, 1.0),
        polygon
            .iter()
            .map(|&(x, y, _)| Point3::new(r * x, r * y, z))
            .collect(),
        polygon.iter().map(|&(_, _, w)| w).collect(),
    )
    .unwrap();
    let vertex = topo.add_vertex(Vertex::new(Point3::new(r, 0.0, z), 1e-7));
    topo.add_edge(Edge::new(vertex, vertex, EdgeCurve::NurbsCurve(curve)))
}

/// Every triangle of `faces`'s groups as its three corners.
fn face_group_triangles(mesh: &TriangleMesh, offsets: &[u32], face: usize) -> Vec<[Point3; 3]> {
    mesh.indices[offsets[face] as usize..offsets[face + 1] as usize]
        .chunks_exact(3)
        .map(|t| [0, 1, 2].map(|k| mesh.positions[t[k] as usize]))
        .collect()
}

/// The largest distance from `surface_distance` of any corner or centroid of
/// `triangles`, and their total area.
fn deviation_and_area(
    triangles: &[[Point3; 3]],
    surface_distance: &dyn Fn(Point3) -> f64,
) -> (f64, f64) {
    let mut worst: f64 = 0.0;
    let mut area = 0.0;
    for &[a, b, c] in triangles {
        let centroid = Point3::new(
            (a.x() + b.x() + c.x()) / 3.0,
            (a.y() + b.y() + c.y()) / 3.0,
            (a.z() + b.z() + c.z()) / 3.0,
        );
        for p in [a, b, c, centroid] {
            worst = worst.max(surface_distance(p));
        }
        area += 0.5 * (b - a).cross(c - a).length();
    }
    (worst, area)
}

/// The `(radius, z, weight)` profile of a hemisphere of radius `r`.
fn hemisphere_profile(r: f64) -> [(f64, f64, f64); 3] {
    [
        (r, 0.0, 1.0),
        (r, r, std::f64::consts::FRAC_1_SQRT_2),
        (0.0, r, 1.0),
    ]
}

/// A dome over a planar floor: the NURBS surface revolving `profile` (from
/// the rim at z = 0 up to the axis) about z, its face bounded by the rim
/// alone, or, with `seam`, by the rim and the meridian run up to the pole
/// and back, as files carry it, the pole's vertex `seam` sideways off it.
fn nurbs_dome(
    profile: &[(f64, f64, f64)],
    knots: Vec<f64>,
    seam: Option<f64>,
) -> (Topology, brepkit_topology::solid::SolidId) {
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    let mut topo = Topology::new();
    let rim = nurbs_circle_edge(&mut topo, profile[0].0, 0.0);
    let mut dome_edges = vec![OrientedEdge::new(rim, true)];
    if let Some(off_pole) = seam {
        let rim_vertex = topo.edge(rim).unwrap().start();
        let top = profile[profile.len() - 1];
        let pole = topo.add_vertex(Vertex::new(Point3::new(0.0, off_pole, top.1), 1e-7));
        let meridian = brepkit_math::nurbs::curve::NurbsCurve::new(
            knots.len() - profile.len() - 1,
            knots.clone(),
            profile
                .iter()
                .map(|&(r, z, _)| Point3::new(r, 0.0, z))
                .collect(),
            profile.iter().map(|&(_, _, w)| w).collect(),
        )
        .unwrap();
        let seam = topo.add_edge(Edge::new(rim_vertex, pole, EdgeCurve::NurbsCurve(meridian)));
        dome_edges.extend([
            OrientedEdge::new(seam, true),
            OrientedEdge::new(seam, false),
        ]);
    }
    let dome = revolved_nurbs(profile, knots, false, (0.0, 1.0));
    let dome_wire = topo.add_wire(Wire::new(dome_edges, true).unwrap());
    let base_wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, false)], true).unwrap());
    let dome_face = topo.add_face(Face::new(dome_wire, vec![], FaceSurface::Nurbs(dome)));
    let base_face = topo.add_face(Face::new(
        base_wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, -1.0),
            d: 0.0,
        },
    ));
    let shell = topo.add_shell(Shell::new(vec![base_face, dome_face]).unwrap());
    let solid = topo.add_solid(Solid::new(shell, vec![]));
    (topo, solid)
}

/// A rational NURBS hemisphere over a planar disc, its pole a collapsed v
/// edge with no boundary on it. Its pole closure runs a virtual seam up a
/// meridian; unsampled, the CDT spanned that meridian with one chord and
/// left two fins through the dome's inside, 3.9 off the sphere.
#[test]
fn a_nurbs_dome_meshes_its_pole_closure_on_the_sphere() {
    let r = 20.0;
    let (topo, solid) = nurbs_dome(
        &hemisphere_profile(r),
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        None,
    );
    let truth = 2.0 * std::f64::consts::PI * r * r;
    for deflection in [0.5, 0.1] {
        let (mesh, offsets) = tessellate_solid_grouped_with_tolerance(
            &topo,
            solid,
            deflection,
            brepkit_math::chord::DEFAULT_ANGULAR_TOL,
        )
        .unwrap();
        assert_eq!(boundary_edge_count(&mesh), 0, "deflection {deflection}");
        let (worst, area) = deviation_and_area(&face_group_triangles(&mesh, &offsets, 1), &|p| {
            ((p - Point3::new(0.0, 0.0, 0.0)).length() - r).abs()
        });
        assert!(
            worst <= deflection,
            "deflection {deflection}: dome mesh {worst} off the sphere"
        );
        // A mesh within `deflection` of a sphere loses that part of its
        // radius, and about as much of its area.
        assert!(
            (area - truth).abs() <= (deflection / r).max(0.01) * truth,
            "deflection {deflection}: dome mesh area {area}, truth {truth}"
        );
    }
}

/// A NURBS hemisphere written with a seam, its face bounded by the rim and a
/// meridian run up to the pole and back, the pole's vertex where it falls
/// and one a file put 1e-5 off it. The seam's two copies meet at the pole,
/// so they are one run of seam samples; given one u, the run folded onto a
/// line and the face fell to the snap mesher, which meshes the surface's
/// whole domain and welds it to the rim by proximity.
#[test]
fn a_seamed_nurbs_dome_meshes_through_its_pole() {
    let r = 20.0;
    let area = 2.0 * std::f64::consts::PI * r * r;
    let volume = 2.0 / 3.0 * std::f64::consts::PI * r.powi(3);
    for off_pole in [0.0, 1e-5] {
        let (topo, solid) = nurbs_dome(
            &hemisphere_profile(r),
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            Some(off_pole),
        );
        for deflection in [0.5, 0.1] {
            let case = format!("pole vertex {off_pole} off, deflection {deflection}");
            let (mesh, offsets) = tessellate_solid_grouped_with_tolerance(
                &topo,
                solid,
                deflection,
                brepkit_math::chord::DEFAULT_ANGULAR_TOL,
            )
            .unwrap();
            assert_eq!(boundary_edge_count(&mesh), 0, "{case}");
            let triangles = face_group_triangles(&mesh, &offsets, 1);
            let (worst, meshed) = deviation_and_area(&triangles, &|p| {
                ((p - Point3::new(0.0, 0.0, 0.0)).length() - r).abs()
            });
            assert!(
                worst <= deflection,
                "{case}: dome mesh {worst} off the sphere"
            );
            // A mesh within `deflection` of a sphere loses that part of its
            // radius, and about as much of its area.
            assert!(
                (meshed - area).abs() <= (deflection / r).max(0.01) * area,
                "{case}: dome mesh area {meshed}, truth {area}"
            );
            let enclosed = signed_volume_raw(&mesh);
            assert!(
                (enclosed - volume).abs() <= (1.5 * deflection / r).max(0.02) * volume,
                "{case}: mesh volume {enclosed}, truth {volume}"
            );
        }
    }
}

/// A dense polyline along the planar cubic Bezier `(radius, z)` profile.
fn cubic_profile_polyline(profile: [(f64, f64); 4]) -> Vec<(f64, f64)> {
    const SAMPLES: u32 = 4000;
    (0..=SAMPLES)
        .map(|k| {
            let t = f64::from(k) / f64::from(SAMPLES);
            let s = 1.0 - t;
            let b = [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t];
            (0..4).fold((0.0, 0.0), |(r, z), i| {
                (r + b[i] * profile[i].0, z + b[i] * profile[i].1)
            })
        })
        .collect()
}

/// The distance from `p` to the surface revolving the profile `polyline`
/// about the z axis: the nearest of a coarse pass over its vertices, then
/// every segment beside it.
fn distance_to_revolved_polyline(polyline: &[(f64, f64)], p: Point3) -> f64 {
    const STRIDE: usize = 20;
    let q = (p.x().hypot(p.y()), p.z());
    let to_segment = |a: (f64, f64), b: (f64, f64)| {
        let (dr, dz) = (b.0 - a.0, b.1 - a.1);
        let len2 = dr.madd(dr, dz * dz);
        let f = if len2 > 0.0 {
            ((q.0 - a.0).madd(dr, (q.1 - a.1) * dz) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (q.0 - f.madd(dr, a.0)).hypot(q.1 - f.madd(dz, a.1))
    };
    let near = (0..polyline.len())
        .step_by(STRIDE)
        .min_by(|&i, &j| {
            let d = |k: usize| (polyline[k].0 - q.0).hypot(polyline[k].1 - q.1);
            d(i).total_cmp(&d(j))
        })
        .unwrap_or(0);
    let lo = near.saturating_sub(2 * STRIDE);
    let hi = (near + 2 * STRIDE).min(polyline.len() - 1);
    (lo..hi)
        .map(|k| to_segment(polyline[k], polyline[k + 1]))
        .fold(f64::INFINITY, f64::min)
}

/// A NURBS dome whose cubic profile is inflected so that its middle lies on
/// the chord from rim to pole while its quarter points stand 0.63 off it.
/// Read only at its middle, the pole closure's meridian looked straight,
/// took no samples, and the triangles beside it cut through the dome.
#[test]
fn a_nurbs_dome_samples_an_inflected_pole_closure() {
    let profile = [(4.0, 0.0), (4.0, 6.0), (0.0, 4.0), (0.0, 10.0)];
    let weighted: Vec<(f64, f64, f64)> = profile.iter().map(|&(r, z)| (r, z, 1.0)).collect();
    let (topo, solid) = nurbs_dome(
        &weighted,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        None,
    );
    let deflection = 0.01;
    let (mesh, offsets) =
        tessellate_solid_grouped_with_tolerance(&topo, solid, deflection, 0.5).unwrap();
    assert_eq!(boundary_edge_count(&mesh), 0);
    let polyline = cubic_profile_polyline(profile);
    let (worst, _) = deviation_and_area(&face_group_triangles(&mesh, &offsets, 1), &|p| {
        distance_to_revolved_polyline(&polyline, p)
    });
    assert!(worst <= deflection, "dome mesh {worst} off its surface");
}

/// A rational NURBS half torus between two rim circles, joined by the mesher
/// along a virtual seam across the tube. Spaced like the rims (four times the
/// tube's radius), the seam's samples cut chords half a millimetre inside
/// the tube at any deflection.
#[test]
fn a_nurbs_torus_band_meshes_its_joining_seam_within_deflection() {
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    use std::f64::consts::FRAC_1_SQRT_2;
    let (major, minor) = (20.0, 5.0);
    let mut topo = Topology::new();
    let outer = nurbs_circle_edge(&mut topo, major + minor, 0.0);
    let inner = nurbs_circle_edge(&mut topo, major - minor, 0.0);
    let band = revolved_nurbs(
        &[
            (major + minor, 0.0, 1.0),
            (major + minor, minor, FRAC_1_SQRT_2),
            (major, minor, 1.0),
            (major - minor, minor, FRAC_1_SQRT_2),
            (major - minor, 0.0, 1.0),
        ],
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        false,
        (0.0, 1.0),
    );
    let wire = |topo: &mut Topology, edge, forward| {
        topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, forward)], true).unwrap())
    };
    let band_outer = wire(&mut topo, outer, true);
    let band_inner = wire(&mut topo, inner, false);
    let base_outer = wire(&mut topo, outer, false);
    let base_inner = wire(&mut topo, inner, true);
    let band_face = topo.add_face(Face::new(
        band_outer,
        vec![band_inner],
        FaceSurface::Nurbs(band),
    ));
    let base_face = topo.add_face(Face::new(
        base_outer,
        vec![base_inner],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, -1.0),
            d: 0.0,
        },
    ));
    let shell = topo.add_shell(Shell::new(vec![base_face, band_face]).unwrap());
    let solid = topo.add_solid(Solid::new(shell, vec![]));
    let truth = 2.0 * std::f64::consts::PI.powi(2) * major * minor;
    for deflection in [0.5, 0.1, 0.05] {
        let (mesh, offsets) = tessellate_solid_grouped_with_tolerance(
            &topo,
            solid,
            deflection,
            brepkit_math::chord::DEFAULT_ANGULAR_TOL,
        )
        .unwrap();
        assert_eq!(boundary_edge_count(&mesh), 0, "deflection {deflection}");
        let (worst, area) = deviation_and_area(&face_group_triangles(&mesh, &offsets, 1), &|p| {
            let ring = p.x().hypot(p.y()) - major;
            (ring.hypot(p.z()) - minor).abs()
        });
        assert!(
            worst <= deflection,
            "deflection {deflection}: band mesh {worst} off the torus"
        );
        assert!(
            (area - truth).abs() <= 0.01 * truth,
            "deflection {deflection}: band mesh area {area}, truth {truth}"
        );
    }
}

/// The radii of [`fillet_post`]'s post, fillet and top.
const FILLET_POST_RADII: (f64, f64, f64) = (0.3, 0.25, 0.05);
/// The heights of [`fillet_post`]'s base, shoulder and top.
const FILLET_POST_HEIGHTS: (f64, f64, f64) = (1.7, 2.75, 3.0);

/// A post rounded over by a revolved NURBS fillet whose profile runs along u
/// and whose turn closes along v over `turn`, seamed by its profile arc, up
/// to a small flat top: an inch-unit part's pin.
fn fillet_post(turn: (f64, f64)) -> (Topology, brepkit_topology::solid::SolidId) {
    use brepkit_math::curves::Circle3D;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2};
    let (post, fillet, top) = FILLET_POST_RADII;
    let (z_base, z_shoulder, z_top) = FILLET_POST_HEIGHTS;
    let mut topo = Topology::new();
    let vertex = |topo: &mut Topology, x: f64, z: f64| {
        topo.add_vertex(Vertex::new(Point3::new(x, 0.0, z), 1e-7))
    };
    let (v_base, v_shoulder, v_top) = (
        vertex(&mut topo, -post, z_base),
        vertex(&mut topo, -post, z_shoulder),
        vertex(&mut topo, -top, z_top),
    );
    // The rims' parametric origins lie off the seam, so their samples
    // straddle its vertices by half a step.
    let rim = |z: f64, r: f64, normal_z: f64| {
        Circle3D::new_with_ref(
            Point3::new(0.0, 0.0, z),
            Vec3::new(0.0, 0.0, normal_z),
            r,
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap()
    };
    let e_base = topo.add_edge(Edge::new(
        v_base,
        v_base,
        EdgeCurve::Circle(rim(z_base, post, -1.0)),
    ));
    let e_shoulder = topo.add_edge(Edge::new(
        v_shoulder,
        v_shoulder,
        EdgeCurve::Circle(rim(z_shoulder, post, 1.0)),
    ));
    let e_top = topo.add_edge(Edge::new(
        v_top,
        v_top,
        EdgeCurve::Circle(rim(z_top, top, -1.0)),
    ));
    let e_wall_seam = topo.add_edge(Edge::new(v_shoulder, v_base, EdgeCurve::Line));
    let e_fillet_seam = topo.add_edge(Edge::new(
        v_top,
        v_shoulder,
        EdgeCurve::Circle(
            Circle3D::new(
                Point3::new(-top, 0.0, z_shoulder),
                Vec3::new(0.0, -1.0, 0.0),
                fillet,
            )
            .unwrap(),
        ),
    ));
    let mut wire = |edges: &[(brepkit_topology::edge::EdgeId, bool)]| {
        topo.add_wire(
            Wire::new(
                edges
                    .iter()
                    .map(|&(e, forward)| OrientedEdge::new(e, forward))
                    .collect(),
                true,
            )
            .unwrap(),
        )
    };
    let wall_wire = wire(&[
        (e_shoulder, false),
        (e_wall_seam, true),
        (e_base, false),
        (e_wall_seam, false),
    ]);
    let fillet_wire = wire(&[
        (e_fillet_seam, true),
        (e_shoulder, false),
        (e_fillet_seam, false),
        (e_top, false),
    ]);
    let top_wire = wire(&[(e_top, false)]);
    let base_wire = wire(&[(e_base, true)]);
    let fillet_surface = revolved_nurbs(
        &[
            (post, z_shoulder, 1.0),
            (post, z_top, FRAC_1_SQRT_2),
            (top, z_top, 1.0),
        ],
        vec![0.0, 0.0, 0.0, FRAC_PI_2, FRAC_PI_2, FRAC_PI_2],
        true,
        turn,
    );
    let wall = topo.add_face(Face::new(
        wall_wire,
        vec![],
        FaceSurface::Cylinder(
            brepkit_math::surfaces::CylindricalSurface::new(
                Point3::new(0.0, 0.0, z_base),
                Vec3::new(0.0, 0.0, 1.0),
                post,
            )
            .unwrap(),
        ),
    ));
    let fillet_face = topo.add_face(Face::new_reversed(
        fillet_wire,
        vec![],
        FaceSurface::Nurbs(fillet_surface),
    ));
    let top_face = topo.add_face(Face::new(
        top_wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: z_top,
        },
    ));
    let base_face = topo.add_face(Face::new(
        base_wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, -1.0),
            d: -z_base,
        },
    ));
    let shell = topo.add_shell(Shell::new(vec![wall, fillet_face, top_face, base_face]).unwrap());
    let solid = topo.add_solid(Solid::new(shell, vec![]));
    (topo, solid)
}

/// [`fillet_post`] with its fillet's turn over `[-pi, pi]`, as files write
/// it, and over `[0, 1]`, whose period is not a full turn's. The CDT read
/// the seam as running along v, folded the fillet over itself and left most
/// of it, and the top disc the weld then collapsed, unmeshed.
#[test]
fn a_fillet_closed_along_v_meshes_with_its_top() {
    use std::f64::consts::{FRAC_PI_2, PI};
    let (post, fillet, top) = FILLET_POST_RADII;
    let (z_base, z_shoulder, _) = FILLET_POST_HEIGHTS;
    // Pappus over the profile: the wall's cylinder, the top's disc swept
    // down to the shoulder, and the quarter disc the fillet bounds.
    let quarter = PI * fillet * fillet / 4.0;
    let volume = PI * post * post * (z_shoulder - z_base)
        + PI * top * top * fillet
        + 2.0 * PI * (top + 4.0 * fillet / (3.0 * PI)) * quarter;
    let fillet_area = 2.0 * PI * fillet * (top * FRAC_PI_2 + fillet);
    let top_area = PI * top * top;
    for turn in [(-PI, PI), (0.0, 1.0)] {
        let (topo, solid) = fillet_post(turn);
        for deflection in [0.5, 0.05, 0.0125] {
            let case = format!("turn {turn:?}, deflection {deflection}");
            let (mesh, offsets) = tessellate_solid_grouped_with_tolerance(
                &topo,
                solid,
                deflection,
                brepkit_math::chord::DEFAULT_ANGULAR_TOL,
            )
            .unwrap();
            assert_eq!(boundary_edge_count(&mesh), 0, "{case}");
            let (worst, area) =
                deviation_and_area(&face_group_triangles(&mesh, &offsets, 1), &|p| {
                    let ring = p.x().hypot(p.y()) - top;
                    (ring.hypot(p.z() - z_shoulder) - fillet).abs()
                });
            assert!(
                worst <= deflection.min(0.01),
                "{case}: fillet mesh {worst} off the surface"
            );
            assert!(
                area >= 0.98 * fillet_area && area <= fillet_area,
                "{case}: fillet mesh area {area}, truth {fillet_area}"
            );
            let (_, cap) = deviation_and_area(&face_group_triangles(&mesh, &offsets, 2), &|_| 0.0);
            assert!(
                cap >= 0.97 * top_area && cap <= top_area,
                "{case}: top mesh area {cap}, truth {top_area}"
            );
            let meshed = signed_volume_raw(&mesh);
            assert!(
                (meshed - volume).abs() <= 0.03 * volume,
                "{case}: mesh volume {meshed}, truth {volume}"
            );
        }
    }
}

/// A hemisphere lying on its side, its one face bounded by its rim alone in
/// four arcs (as a boolean leaves a dome it splits the rim of), meshed face
/// by face. The face is no grid box, and which pole it reaches was read from
/// its rim's winding projected on the XY plane, which sees a rim standing
/// upright edge on: the mesh covered either hemisphere.
#[test]
fn a_sphere_cap_on_its_side_meshes_toward_its_own_pole() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::SphericalSurface;
    let r = 27.0;
    let origin = Point3::new(-165.0, -380.0, 0.0);
    for axis in [
        Vec3::new(0.6, 0.8, 0.0),
        Vec3::new(-0.6, -0.8, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
    ] {
        let z = Vec3::new(0.0, 0.0, 1.0);
        let x = z.cross(axis);
        let rim = Circle3D::new_with_ref(origin, axis, r, x).unwrap();
        let mut topo = Topology::new();
        let corners: Vec<_> = (0..4)
            .map(|k| {
                let p = rim.evaluate(f64::from(k) * std::f64::consts::FRAC_PI_2);
                topo.add_vertex(Vertex::new(p, 1e-7))
            })
            .collect();
        let arcs: Vec<_> = (0..4)
            .map(|k| {
                topo.add_edge(Edge::new(
                    corners[k],
                    corners[(k + 1) % 4],
                    EdgeCurve::Circle(rim.clone()),
                ))
            })
            .collect();
        let wire = topo.add_wire(
            Wire::new(
                arcs.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
                true,
            )
            .unwrap(),
        );
        let sphere = SphericalSurface::with_axis_and_ref_dir(origin, r, axis, x).unwrap();
        let cap = topo.add_face(Face::new(wire, vec![], FaceSurface::Sphere(sphere)));
        let mesh = tessellate(&topo, cap, 0.1).unwrap();
        let reach = mesh
            .positions
            .iter()
            .map(|&p| (p - origin).dot(axis))
            .fold(f64::INFINITY, f64::min);
        assert!(
            reach >= -1e-6,
            "axis {axis:?}: the cap reaches {reach} below its rim"
        );
        let area: f64 = mesh
            .indices
            .chunks_exact(3)
            .map(|t| {
                let [a, b, c] = [0, 1, 2].map(|i| mesh.positions[t[i] as usize]);
                (b - a).cross(c - a).length() / 2.0
            })
            .sum();
        let truth = 2.0 * std::f64::consts::PI * r * r;
        assert!(
            (area - truth).abs() <= 0.01 * truth,
            "axis {axis:?}: cap mesh area {area}, truth {truth}"
        );
    }
}

/// A hemisphere written with a seam: its one face bounded by the equator
/// and a meridian run up to the pole and back, as files carry sphere caps.
/// The seam's two copies meet at the pole, so they are one run of seam
/// samples; given one u, the run folded onto a line, the cap bounded nothing
/// in (u, v) and the face fell back to a grid over the other hemisphere.
#[test]
fn a_seamed_sphere_cap_meshes_its_own_hemisphere() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::SphericalSurface;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    let r = 5.0;
    let origin = Point3::new(0.0, 0.0, 0.0);
    let (x, y, z) = (
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    );
    let mut topo = Topology::new();
    let on_equator = topo.add_vertex(Vertex::new(Point3::new(r, 0.0, 0.0), 1e-7));
    let pole = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, r), 1e-7));
    let equator = topo.add_edge(Edge::new(
        on_equator,
        on_equator,
        EdgeCurve::Circle(Circle3D::new_with_ref(origin, z, r, x).unwrap()),
    ));
    let seam = topo.add_edge(Edge::new(
        on_equator,
        pole,
        EdgeCurve::Circle(Circle3D::with_axes(origin, -y, r, x, z).unwrap()),
    ));
    let cap_wire = topo.add_wire(
        Wire::new(
            vec![
                OrientedEdge::new(equator, true),
                OrientedEdge::new(seam, true),
                OrientedEdge::new(seam, false),
            ],
            true,
        )
        .unwrap(),
    );
    let floor_wire =
        topo.add_wire(Wire::new(vec![OrientedEdge::new(equator, false)], true).unwrap());
    let sphere = SphericalSurface::with_axis_and_ref_dir(origin, r, z, x).unwrap();
    let cap = topo.add_face(Face::new(cap_wire, vec![], FaceSurface::Sphere(sphere)));
    let floor = topo.add_face(Face::new(
        floor_wire,
        vec![],
        FaceSurface::Plane { normal: -z, d: 0.0 },
    ));
    let shell = topo.add_shell(Shell::new(vec![floor, cap]).unwrap());
    let solid = topo.add_solid(Solid::new(shell, vec![]));
    let area = 2.0 * std::f64::consts::PI * r * r;
    let volume = 2.0 / 3.0 * std::f64::consts::PI * r.powi(3);
    for deflection in [0.1, 0.01] {
        let (mesh, offsets) = tessellate_solid_grouped_with_tolerance(
            &topo,
            solid,
            deflection,
            brepkit_math::chord::DEFAULT_ANGULAR_TOL,
        )
        .unwrap();
        assert_eq!(boundary_edge_count(&mesh), 0, "deflection {deflection}");
        let triangles = face_group_triangles(&mesh, &offsets, 1);
        let (worst, meshed) =
            deviation_and_area(&triangles, &|p| ((p - origin).length() - r).abs());
        assert!(
            triangles.iter().flatten().all(|p| p.z() >= -1e-9),
            "deflection {deflection}: the cap reaches below its equator"
        );
        assert!(
            worst <= deflection,
            "deflection {deflection}: cap mesh {worst} off the sphere"
        );
        assert!(
            (meshed - area).abs() <= 0.01 * area,
            "deflection {deflection}: cap mesh area {meshed}, truth {area}"
        );
        let enclosed = signed_volume_raw(&mesh);
        assert!(
            (enclosed - volume).abs() <= 0.01 * volume,
            "deflection {deflection}: mesh volume {enclosed}, truth {volume}"
        );
    }
}

/// A cylinder whose wall is a rational NURBS surface of revolution with its
/// straight profile along u and its turn closing along v, bounded by two rim
/// circles and no seam: once with the surface spanning exactly the wall, and
/// once running past both rims. The mesher read the rims as winding along v,
/// which it never joins; it left the first open and covered the second's
/// whole surface.
#[test]
fn a_nurbs_wall_closed_along_v_meshes_between_its_rims() {
    use brepkit_math::curves::Circle3D;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    let (r, height) = (4.0, 10.0);
    let z = Vec3::new(0.0, 0.0, 1.0);
    for (z_lo, z_hi) in [(0.0, height), (-2.0, height + 2.0)] {
        let circle = unit_circle_polygon(0.0);
        let row = |level: f64| -> Vec<(Point3, f64)> {
            circle
                .iter()
                .map(|&(cx, cy, w)| (Point3::new(r * cx, r * cy, level), w))
                .collect()
        };
        let grid = [row(z_lo), row(z_hi)];
        let wall_surface = NurbsSurface::new(
            1,
            2,
            vec![0.0, 0.0, 1.0, 1.0],
            circle_knots(0.0, 1.0),
            grid.iter()
                .map(|row| row.iter().map(|&(p, _)| p).collect())
                .collect(),
            grid.iter()
                .map(|row| row.iter().map(|&(_, w)| w).collect())
                .collect(),
        )
        .unwrap();
        let mut topo = Topology::new();
        let mut rim = |level: f64| {
            let vertex = topo.add_vertex(Vertex::new(Point3::new(r, 0.0, level), 1e-7));
            let circle = Circle3D::new_with_ref(
                Point3::new(0.0, 0.0, level),
                z,
                r,
                Vec3::new(1.0, 0.0, 0.0),
            )
            .unwrap();
            topo.add_edge(Edge::new(vertex, vertex, EdgeCurve::Circle(circle)))
        };
        let (bottom, top) = (rim(0.0), rim(height));
        let mut wire = |edge, forward| {
            topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, forward)], true).unwrap())
        };
        let (wall_outer, wall_inner, floor_wire, roof_wire) = (
            wire(bottom, true),
            wire(top, false),
            wire(bottom, false),
            wire(top, true),
        );
        let wall = topo.add_face(Face::new_reversed(
            wall_outer,
            vec![wall_inner],
            FaceSurface::Nurbs(wall_surface),
        ));
        let floor = topo.add_face(Face::new(
            floor_wire,
            vec![],
            FaceSurface::Plane { normal: -z, d: 0.0 },
        ));
        let roof = topo.add_face(Face::new(
            roof_wire,
            vec![],
            FaceSurface::Plane {
                normal: z,
                d: height,
            },
        ));
        let shell = topo.add_shell(Shell::new(vec![floor, wall, roof]).unwrap());
        let solid = topo.add_solid(Solid::new(shell, vec![]));
        let area = 2.0 * std::f64::consts::PI * r * height;
        let volume = std::f64::consts::PI * r * r * height;
        for deflection in [0.1, 0.01] {
            let (mesh, offsets) = tessellate_solid_grouped_with_tolerance(
                &topo,
                solid,
                deflection,
                brepkit_math::chord::DEFAULT_ANGULAR_TOL,
            )
            .unwrap();
            let case = format!("profile {z_lo}..{z_hi}, deflection {deflection}");
            assert_eq!(boundary_edge_count(&mesh), 0, "{case}");
            let triangles = face_group_triangles(&mesh, &offsets, 1);
            let (worst, meshed) =
                deviation_and_area(&triangles, &|p| (p.x().hypot(p.y()) - r).abs());
            assert!(
                triangles
                    .iter()
                    .flatten()
                    .all(|p| p.z() >= -1e-9 && p.z() <= height + 1e-9),
                "{case}: the wall runs past its rims"
            );
            assert!(
                worst <= deflection,
                "{case}: wall mesh {worst} off the cylinder"
            );
            assert!(
                (meshed - area).abs() <= 0.02 * area,
                "{case}: wall mesh area {meshed}, truth {area}"
            );
            let enclosed = signed_volume_raw(&mesh);
            assert!(
                (enclosed - volume).abs() <= 0.03 * volume,
                "{case}: mesh volume {enclosed}, truth {volume}"
            );
        }
    }
}

/// Two triangular prisms stacked into one solid that keeps both copies of
/// the triangle they share, as a boolean can leave them, plus a sliver face
/// whose wire runs one edge there and back. The coincident pair of opposite
/// sense cancels to nothing by design and is no hole; the sliver bounds
/// nothing and meshes to nothing, which the mesher reports.
#[test]
fn only_a_face_left_genuinely_empty_is_reported_unmeshed() {
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    let mut topo = Topology::new();
    let triangle = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)];
    let lower = build_prism(&mut topo, &triangle, 0.0, 1.0);
    let upper = build_prism(&mut topo, &triangle, 1.0, 2.0);
    let mut faces = brepkit_topology::explorer::solid_faces(&topo, lower).unwrap();
    faces.extend(brepkit_topology::explorer::solid_faces(&topo, upper).unwrap());
    let shared: Vec<_> = faces
        .iter()
        .copied()
        .filter(|&f| {
            matches!(topo.face(f).unwrap().surface(), FaceSurface::Plane { normal, d }
                if normal.x().abs() < 1e-12 && normal.y().abs() < 1e-12 && (d.abs() - 1.0).abs() < 1e-12)
        })
        .collect();
    assert_eq!(shared.len(), 2, "the prisms share one triangle, kept twice");
    let (a, b) = (
        topo.add_vertex(Vertex::new(Point3::new(3.0, 0.0, 0.0), 1e-7)),
        topo.add_vertex(Vertex::new(Point3::new(4.0, 0.0, 0.0), 1e-7)),
    );
    let there = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
    let sliver_wire = topo.add_wire(
        Wire::new(
            vec![
                OrientedEdge::new(there, true),
                OrientedEdge::new(there, false),
            ],
            true,
        )
        .unwrap(),
    );
    let sliver = topo.add_face(Face::new(
        sliver_wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    faces.push(sliver);
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    let solid = topo.add_solid(Solid::new(shell, vec![]));
    let core = super::solid::tessellate_solid_core(
        &topo,
        solid,
        0.1,
        brepkit_math::chord::DEFAULT_ANGULAR_TOL,
        true,
        false,
    )
    .unwrap();
    let tri_faces = core.tri_faces.unwrap();
    let all = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
    for &face in &shared {
        let index = all.iter().position(|&f| f == face).unwrap();
        assert!(
            !tri_faces.iter().any(|&f| f as usize == index),
            "the coincident pair cancels in the mesh"
        );
    }
    assert_eq!(core.unmeshed, vec![sliver]);
}

/// A hole sampled from several curves can close a hair past its own start:
/// its last edge then crosses its first, leaving a sliver lobe at the first
/// vertex. A seed stepped in from that vertex lands in the lobe, and the
/// flood from it stops there, leaving the hole meshed over.
#[test]
fn hole_seed_clears_a_lobe_where_the_loop_overshoots_its_start() {
    use brepkit_math::vec::Point2;

    // A 2 x 1 rectangle walked from (0, 0), its last sample a hair past
    // the start along the first side's line.
    let hole = vec![
        Point2::new(0.0, 0.0),
        Point2::new(0.5, 0.0),
        Point2::new(1.0, 0.0),
        Point2::new(1.5, 0.0),
        Point2::new(2.0, 0.0),
        Point2::new(2.0, 1.0),
        Point2::new(1.0, 1.0),
        Point2::new(0.0, 1.0),
        Point2::new(0.0, 0.5),
        Point2::new(3e-5, -1e-6),
    ];
    let seeds = super::planar::hole_removal_seeds(&hole, &[(0, hole.len())]);
    assert_eq!(seeds.len(), 1);
    let seed = seeds[0];
    // Inside the rectangle, and clear of its overshooting corner.
    assert!(
        seed.x() > 0.0 && seed.x() < 2.0 && seed.y() > 0.0 && seed.y() < 1.0,
        "seed {seed:?} is outside the hole"
    );
    assert!(
        seed.x().hypot(seed.y()) > 0.1,
        "seed {seed:?} is in the lobe"
    );
}

/// A cylinder wall stepped along its rim: its floor is one height for part
/// of the turn and another for the rest, and its top runs nearly the whole
/// turn (a C-shaped band with a slit). It is not the (u, v) box between two
/// rims that the analytic grid fills, which meshed it as the whole band.
#[test]
fn stepped_cylinder_wall_meshes_its_own_outline() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::CylindricalSurface;

    let r = 3.5;
    let z = Vec3::new(0.0, 0.0, 1.0);
    let (a1, a2) = (185.0_f64.to_radians(), 354.6_f64.to_radians());
    let at = |angle: f64, h: f64| Point3::new(r * angle.cos(), r * angle.sin(), h);
    let mut topo = Topology::new();
    let [a, b, c, d, e, f] = [
        at(0.0, 0.0),
        at(a1, 0.0),
        at(a1, 2.5),
        at(a2, 2.5),
        at(a2, 4.0),
        at(0.0, 4.0),
    ]
    .map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let rim = |h: f64| EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, h), z, r).unwrap());
    let low = topo.add_edge(Edge::new(a, b, rim(0.0)));
    let up1 = topo.add_edge(Edge::new(b, c, EdgeCurve::Line));
    let mid = topo.add_edge(Edge::new(c, d, rim(2.5)));
    let up2 = topo.add_edge(Edge::new(d, e, EdgeCurve::Line));
    let top = topo.add_edge(Edge::new(f, e, rim(4.0)));
    let down = topo.add_edge(Edge::new(f, a, EdgeCurve::Line));
    let wire = topo.add_wire(
        Wire::new(
            vec![
                OrientedEdge::new(low, true),
                OrientedEdge::new(up1, true),
                OrientedEdge::new(mid, true),
                OrientedEdge::new(up2, true),
                OrientedEdge::new(top, false),
                OrientedEdge::new(down, true),
            ],
            true,
        )
        .unwrap(),
    );
    let cylinder = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z, r).unwrap();
    let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(cylinder)));

    let mesh = tessellate(&topo, face, 0.03).unwrap();
    let area: f64 = mesh
        .indices
        .chunks_exact(3)
        .map(|t| {
            let [p, q, s] = [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]);
            0.5 * (q - p).cross(s - p).length()
        })
        .sum();
    let exact = r * (a1 * 4.0 + (a2 - a1) * 1.5);
    assert!(
        (area - exact).abs() < 1e-2 * exact,
        "mesh area {area}, the wall's {exact}"
    );
}

/// A NURBS edge read from a file can end off its vertices by the file's
/// tolerance (6e-4 on one part). Its samples' ends are the vertices every
/// edge meeting there shares at any deflection; left unsnapped below some
/// deflection, they missed the neighbouring edges' ends and the face's
/// outline came apart there.
#[test]
fn nurbs_edge_samples_end_on_vertices_off_its_curve() {
    use brepkit_math::nurbs::curve::NurbsCurve;

    let mut topo = Topology::new();
    let start = Point3::new(0.0, 0.0, 0.0);
    let end = Point3::new(10.0, 0.0, 0.0);
    let off = Vec3::new(0.0, 5e-4, 0.0);
    let curve = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![start + off, end + off],
        vec![1.0, 1.0],
    )
    .unwrap();
    let a = topo.add_vertex(Vertex::new(start, 1e-3));
    let b = topo.add_vertex(Vertex::new(end, 1e-3));
    let id = topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(curve)));
    let edge = topo.edge(id).unwrap();
    for deflection in [0.001, 0.01, 0.05] {
        let samples =
            super::edge_sampling::sample_edge(&topo, edge, deflection, 0.5, false).unwrap();
        assert_eq!(samples.first().copied(), Some(start), "at {deflection}");
        assert_eq!(samples.last().copied(), Some(end), "at {deflection}");
    }
}

/// A box's faceted mesh gives each face its own four corners, each carrying
/// that face's outward normal, where the welded mesh shares eight corners
/// whose normals average three faces.
#[test]
fn a_faceted_box_shades_each_face_flat() {
    let mut topo = Topology::new();
    let solid = crate::primitives::make_box(&mut topo, 10.0, 10.0, 10.0).unwrap();
    let (welded, _) = tessellate_solid_grouped_with_tolerance(&topo, solid, 0.1, 0.5).unwrap();
    assert_eq!(welded.positions.len(), 8);
    let (mesh, offsets) = tessellate_solid_faceted_with_tolerance(&topo, solid, 0.1, 0.5).unwrap();
    assert_eq!(mesh.positions.len(), 24);
    assert_eq!(mesh.indices.len(), welded.indices.len());
    for w in offsets.windows(2) {
        let tris = &mesh.indices[w[0] as usize..w[1] as usize];
        let [a, b, c] = [tris[0], tris[1], tris[2]].map(|i| mesh.positions[i as usize]);
        let facing = (b - a).cross(c - a).normalize().unwrap();
        for &i in tris {
            let n = mesh.normals[i as usize];
            assert!(
                n.dot(facing) > 1.0 - 1e-12,
                "{n:?} on a face facing {facing:?}"
            );
        }
    }
}

/// A cylinder's faceted mesh carries radial normals all over its wall, rim
/// included, and axial ones over its caps.
/// A flat top running into the parabola z = x² at x = 0 meets it with the
/// same normal, +z, so the faceted mesh keeps that join smooth: the
/// parabola's copies of the join's vertices take its surface's normal there,
/// not the tilt of its first strip of triangles.
#[test]
fn a_faceted_tangent_join_stays_smooth() {
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_topology::edge::Edge;
    use brepkit_topology::face::Face;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let mut topo = Topology::new();
    let p = |x: f64, z: f64| Point3::new(x, 0.0, z);
    let corners = [
        p(-1.0, 0.0),
        p(0.0, 0.0),
        p(1.0, 1.0),
        p(1.0, -1.0),
        p(-1.0, -1.0),
    ];
    let v: Vec<_> = corners
        .iter()
        .map(|&c| topo.add_vertex(Vertex::new(c, 1e-7)))
        .collect();
    let parabola = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![p(0.0, 0.0), p(0.5, 0.0), p(1.0, 1.0)],
        vec![1.0; 3],
    )
    .unwrap();
    let edges: Vec<_> = (0..5)
        .map(|i| {
            let curve = if i == 1 {
                EdgeCurve::NurbsCurve(parabola.clone())
            } else {
                EdgeCurve::Line
            };
            let edge = topo.add_edge(Edge::new(v[i], v[(i + 1) % 5], curve));
            OrientedEdge::new(edge, true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let profile = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 1.0, 0.0),
            d: 0.0,
        },
    ));
    let solid = crate::extrude::extrude(&mut topo, profile, Vec3::new(0.0, 1.0, 0.0), 1.0).unwrap();
    let volume = crate::measure::solid_volume(&topo, solid, 0.001).unwrap();
    assert!((volume - 7.0 / 3.0).abs() < 1e-3, "{volume}");

    let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
    let (mesh, offsets) = tessellate_solid_faceted_with_tolerance(&topo, solid, 0.01, 0.5).unwrap();
    let mut checked = 0;
    for (face, w) in faces.iter().zip(offsets.windows(2)) {
        if !matches!(topo.face(*face).unwrap().surface(), FaceSurface::Nurbs(_)) {
            continue;
        }
        for &i in &mesh.indices[w[0] as usize..w[1] as usize] {
            let (at, n) = (mesh.positions[i as usize], mesh.normals[i as usize]);
            if at.x().abs() < 1e-9 {
                assert!(n.z() > 1.0 - 1e-6, "normal {n:?} at {at:?}");
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "no parabola vertex on the join");
}

/// A plate with one hole that touches its rim and one a hundredth short of it:
/// the first asks for no finer rim, though its vertex stands where it touches,
/// and the second still gets one, so no chord of the rim runs across it.
#[test]
fn a_hole_on_the_rim_leaves_the_rim_clear_of_another() {
    let up = Vec3::new(0.0, 0.0, 1.0);
    for touching in [true, false] {
        let mut topo = Topology::new();
        let round = |topo: &mut Topology, x: f64, radius: f64| {
            let center = Point3::new(x, 0.0, 0.0);
            let seam = Vec3::new(1.0, 0.0, 0.0);
            let edge = brepkit_topology::builder::make_circle_edge_with_ref(
                topo, center, up, radius, seam, 1e-7,
            );
            topo.add_wire(Wire::new(vec![OrientedEdge::new(edge.unwrap(), true)], true).unwrap())
        };
        let outline = round(&mut topo, 0.0, 10.0);
        let mut holes = vec![round(&mut topo, -8.99, 1.0)];
        if touching {
            holes.push(round(&mut topo, 9.0 - 5e-9, 1.0));
        }
        let count = f64::from(u32::try_from(holes.len()).unwrap());
        let plate = topo.add_face(Face::new(
            outline,
            holes,
            FaceSurface::Plane { normal: up, d: 0.0 },
        ));
        let solid = crate::extrude::extrude(&mut topo, plate, up, 1.0).unwrap();
        for deflection in [0.5, 0.1, 0.01] {
            let mesh = tessellate_solid(&topo, solid, deflection).unwrap();
            assert!(is_watertight(&mesh), "deflection {deflection}, {touching}");
            let triangles = mesh.indices.len() / 3;
            assert!(triangles < 2000, "deflection {deflection}: {triangles}");
            // Each round loses at most its sag all along it.
            let origin = Point3::new(0.0, 0.0, 0.0);
            let volume: f64 = mesh
                .indices
                .chunks_exact(3)
                .map(|t| {
                    let [a, b, c] = [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize] - origin);
                    a.dot(b.cross(c)) / 6.0
                })
                .sum();
            let want = std::f64::consts::PI * (100.0 - count);
            let most = std::f64::consts::TAU * (10.0 + count) * deflection;
            assert!(
                (volume - want).abs() <= most,
                "deflection {deflection}, {touching}: {volume} against {want}"
            );
        }
    }
}

#[test]
fn a_faceted_cylinder_keeps_its_rims_sharp() {
    for squash in [1.0, 2.0] {
        let mut topo = Topology::new();
        let solid = crate::primitives::make_cylinder(&mut topo, 5.0, 10.0).unwrap();
        crate::transform::transform_solid(
            &mut topo,
            solid,
            &brepkit_math::mat::Mat4::scale(squash, 1.0, 1.0),
        )
        .unwrap();
        let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
        let (mesh, offsets) =
            tessellate_solid_faceted_with_tolerance(&topo, solid, 0.05, 0.5).unwrap();
        for (face, w) in faces.iter().zip(offsets.windows(2)) {
            let planar = topo.face(*face).unwrap().surface().is_planar();
            for &i in &mesh.indices[w[0] as usize..w[1] as usize] {
                let (p, n) = (mesh.positions[i as usize], mesh.normals[i as usize]);
                if planar {
                    assert!(
                        n.z().abs() > 1.0 - 1e-9,
                        "squash {squash}: cap normal {n:?}"
                    );
                } else {
                    let out = Vec3::new(p.x() / squash, p.y() * squash, 0.0)
                        .normalize()
                        .unwrap();
                    assert!(
                        n.dot(out) > 0.99 && n.z().abs() < 1e-2,
                        "squash {squash}: wall normal {n:?} at {p:?}"
                    );
                }
            }
        }
    }
}

/// A 20 square at z = 0 lofted to the same square turned 30 degrees at
/// z = 10: its four sides are twisted bilinear patches, every parameter line
/// of them straight, though their middles stand 0.42 off the diagonals of
/// their corners. Meshed as a solid at deflections 0.1 and 0.01, the mesh is
/// closed and every triangle's centre lies within the deflection of the
/// solid's surfaces.
#[test]
fn a_loft_with_twisted_sides_meshes_its_twist() {
    let mut topo = Topology::new();
    let square = |topo: &mut Topology, turn: f64, z: f64| {
        let corners: Vec<Point3> = (0..4)
            .map(|k| {
                let a =
                    turn + std::f64::consts::FRAC_PI_2 * f64::from(k) + std::f64::consts::FRAC_PI_4;
                let r = 10.0 * std::f64::consts::SQRT_2;
                Point3::new(r * a.cos(), r * a.sin(), z)
            })
            .collect();
        let wire = brepkit_topology::builder::make_polygon_wire(topo, &corners, 1e-7).unwrap();
        brepkit_topology::builder::make_face_from_wire(topo, wire).unwrap()
    };
    let low = square(&mut topo, 0.0, 0.0);
    let high = square(&mut topo, 30f64.to_radians(), 10.0);
    let solid = crate::loft::loft(&mut topo, &[low, high]).unwrap();
    let surfaces: Vec<FaceSurface> = brepkit_topology::explorer::solid_faces(&topo, solid)
        .unwrap()
        .iter()
        .map(|&f| topo.face(f).unwrap().surface().clone())
        .collect();
    for deflection in [0.1, 0.01] {
        let mesh = crate::tessellate::tessellate_solid(&topo, solid, deflection).unwrap();
        assert_eq!(crate::tessellate::boundary_edge_count(&mesh), 0);
        assert_eq!(crate::tessellate::non_manifold_edge_count(&mesh), 0);
        let worst = mesh
            .indices
            .chunks(3)
            .map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]);
                let centre = Point3::new(
                    (a.x() + b.x() + c.x()) / 3.0,
                    (a.y() + b.y() + c.y()) / 3.0,
                    (a.z() + b.z() + c.z()) / 3.0,
                );
                surfaces
                    .iter()
                    .filter_map(|s| match s {
                        FaceSurface::Plane { normal, d } => Some(
                            (normal.dot(Vec3::new(centre.x(), centre.y(), centre.z())) - d).abs(),
                        ),
                        other => other
                            .project_point(centre)
                            .and_then(|(u, v)| other.evaluate(u, v))
                            .map(|q| (q - centre).length()),
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0.0_f64, f64::max);
        assert!(
            worst <= deflection,
            "at {deflection}: a triangle stands {worst} off"
        );
    }
}

/// A flat bilinear trapezoid with corners (0, 0), (1000, 0), (0, 1000) and
/// (10, 1000) in z = 0, whose parameters run unevenly across it, needs no
/// refinement for its twist: two triangles hold it exactly. A twisted
/// patch of the same corners lifted 10 at (10, 1000) does.
#[test]
fn a_flat_trapezoid_needs_no_grid_for_its_twist() {
    let patch = |lift: f64| {
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        NurbsSurface::new(
            1,
            1,
            knots.clone(),
            knots,
            vec![
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 1000.0, 0.0)],
                vec![
                    Point3::new(1000.0, 0.0, 0.0),
                    Point3::new(10.0, 1000.0, lift),
                ],
            ],
            vec![vec![1.0; 2]; 2],
        )
        .unwrap()
    };
    let grid = |lift: f64| {
        let surface = patch(lift);
        let at = |u: f64, v: f64| surface.evaluate(u, v);
        super::nurbs::untwisted_grid(&at, ((0.0, 1.0), (0.0, 1.0)), (1, 1), 0.01, 1024, None)
            .unwrap()
    };
    assert_eq!(grid(0.0), (1, 1));
    let (n_u, n_v) = grid(10.0);
    assert!(n_u > 1 && n_v > 1, "{n_u} x {n_v}");
    // Every cell of that grid, those at the narrow end included, holds its
    // twist within half the deflection.
    let surface = patch(10.0);
    let at = |u: f64, v: f64| surface.evaluate(u, v);
    #[allow(clippy::cast_precision_loss)]
    let (du, dv) = (1.0 / n_u as f64, 1.0 / n_v as f64);
    let worst = (0..n_u)
        .flat_map(|i| (0..n_v).map(move |j| (i, j)))
        .map(|(i, j)| {
            #[allow(clippy::cast_precision_loss)]
            let corner = (du * i as f64, dv * j as f64);
            super::nurbs::cell_twist(&at, corner, (du, dv))
        })
        .fold(0.0_f64, f64::max);
    assert!(worst <= 0.005, "{n_u} x {n_v}: a cell stands {worst} off");
}

/// How far the bilinear cell from `corner` across `size` strays from its two
/// triangles along either diagonal, read at 8 by 8 points inside it.
fn cell_strays(at: &dyn Fn(f64, f64) -> Point3, (u0, v0): (f64, f64), (du, dv): (f64, f64)) -> f64 {
    use super::nurbs::point_triangle_distance;
    let corner = |a: f64, b: f64| at(du.madd(a, u0), dv.madd(b, v0));
    let (p00, p10, p01, p11) = (
        corner(0.0, 0.0),
        corner(1.0, 0.0),
        corner(0.0, 1.0),
        corner(1.0, 1.0),
    );
    let split = |p: Point3, a: Point3, b: Point3, c: Point3, d: Point3| {
        point_triangle_distance(p, a, b, c).min(point_triangle_distance(p, a, c, d))
    };
    (1..9)
        .flat_map(|i| (1..9).map(move |j| (f64::from(i) / 9.0, f64::from(j) / 9.0)))
        .map(|(a, b)| {
            let p = corner(a, b);
            split(p, p00, p10, p11, p01).max(split(p, p10, p11, p01, p00))
        })
        .fold(0.0, f64::max)
}

/// A bilinear patch with corners `p00`, `p10`, `p01`, `p11` over the unit
/// square.
fn bilinear(p00: Point3, p10: Point3, p01: Point3, p11: Point3) -> NurbsSurface {
    let knots = vec![0.0, 0.0, 1.0, 1.0];
    NurbsSurface::new(
        1,
        1,
        knots.clone(),
        knots,
        vec![vec![p00, p01], vec![p10, p11]],
        vec![vec![1.0; 2]; 2],
    )
    .unwrap()
}

/// The saddle S(u, v) = (20u, 20v, 10000(u - c)(v - c)) is steep at its
/// edges and flattens at (c, c), where its cells stray most: at c = 0.5, and
/// at c = 0.49609375, whose flattest cell of a 128-wide grid a spread of 64
/// cells steps over. The grid taken for each at deflection 0.05 holds the
/// cells about (c, c) within the deflection.
#[test]
fn a_saddle_flattening_mid_patch_is_meshed_at_its_middle() {
    for c in [0.5_f64, 0.496_093_75] {
        let z = |u: f64, v: f64| 10000.0 * (u - c) * (v - c);
        let saddle = bilinear(
            Point3::new(0.0, 0.0, z(0.0, 0.0)),
            Point3::new(20.0, 0.0, z(1.0, 0.0)),
            Point3::new(0.0, 20.0, z(0.0, 1.0)),
            Point3::new(20.0, 20.0, z(1.0, 1.0)),
        );
        let at = |u: f64, v: f64| saddle.evaluate(u, v);
        let (n_u, n_v) =
            super::nurbs::untwisted_grid(&at, ((0.0, 1.0), (0.0, 1.0)), (1, 1), 0.05, 1024, None)
                .unwrap();
        #[allow(clippy::cast_precision_loss)]
        let (du, dv) = (1.0 / n_u as f64, 1.0 / n_v as f64);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (ci, cj) = ((c / du) as usize, (c / dv) as usize);
        let worst = (ci - 2..ci + 3)
            .flat_map(|i| (cj - 2..cj + 3).map(move |j| (i, j)))
            .map(|(i, j)| {
                #[allow(clippy::cast_precision_loss)]
                let corner = (du * i as f64, dv * j as f64);
                cell_strays(&at, corner, (du, dv))
            })
            .fold(0.0_f64, f64::max);
        assert!(
            worst <= 0.05,
            "c = {c}, {n_u} x {n_v}: a cell strays {worst}"
        );
    }
}

/// The saddle S(u, v) = (u, v, 5.78uv) has straight iso-lines, so only its
/// twist refines its grid: at deflection 0.01 it needs some 17 divisions
/// each way. The grid taken for it holds every cell within half the
/// deflection in fewer cells than doubling both directions to the first
/// grid that holds, 32 by 32.
#[test]
fn a_twisted_patch_grows_its_grid_by_what_its_worst_cell_needs() {
    let saddle = bilinear(
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
        Point3::new(1.0, 1.0, 5.78),
    );
    let at = |u: f64, v: f64| saddle.evaluate(u, v);
    let deflection = 0.01;
    let worst = |(n_u, n_v): (usize, usize)| {
        #[allow(clippy::cast_precision_loss)]
        let (du, dv) = (1.0 / n_u as f64, 1.0 / n_v as f64);
        (0..n_u)
            .flat_map(|i| (0..n_v).map(move |j| (i, j)))
            .map(|(i, j)| {
                #[allow(clippy::cast_precision_loss)]
                let corner = (du * i as f64, dv * j as f64);
                super::nurbs::cell_twist(&at, corner, (du, dv))
            })
            .fold(0.0_f64, f64::max)
    };
    let doubled = (0..=10)
        .map(|k| (1_usize << k, 1_usize << k))
        .find(|&grid| worst(grid) <= 0.5 * deflection)
        .unwrap();
    assert_eq!(doubled, (32, 32));
    let grid = super::nurbs::untwisted_grid(
        &at,
        ((0.0, 1.0), (0.0, 1.0)),
        (1, 1),
        deflection,
        1024,
        None,
    )
    .unwrap();
    assert!(
        worst(grid) <= 0.5 * deflection,
        "{grid:?} strays {}",
        worst(grid)
    );
    assert!(grid.0 * grid.1 < 32 * 32, "grew to {grid:?}");
}

/// A strip a thousandth wide that bends 1.1 radians along u, a billion off
/// the origin: its rows move along y by more than the rounding of y, so one
/// chord across the bend holds no angular tolerance.
#[test]
fn a_strip_far_from_the_origin_is_divided_for_its_bend() {
    let at = |u: f64, v: f64| Point3::new(1e9 + u, 1e-3 * v, u * u);
    let normal_at = |u: f64, _: f64| Vec3::new(-2.0 * u, 0.0, 1.0).normalize().unwrap();
    let unit = ((0.0, 1.0), (0.0, 1.0));
    let holds = |n| super::nurbs::iso_chords_hold(&at, &normal_at, true, unit, 0.5, 0.1, n);
    assert!(!holds(1));
    assert!(holds(32));
}

/// The patch S(u, v) = (u, v, 0.075 max(0, u - 0.435) + 0.075 max(0, u -
/// 0.44) + 0.3uv) creases at u = 0.435 and 0.44, its normal turning 0.075
/// at each. Sized at deflection 0.0022 and angular tolerance 0.1, a line of
/// its grid falls between the creases; refined for its twist to counts
/// that are no multiple of that grid's, a chord could take in both creases
/// and turn its normal 0.15. Every chord of the grid taken holds the
/// angular tolerance.
#[test]
fn a_twisted_grid_keeps_two_creases_in_separate_chords() {
    let ramp = |u: f64, at: f64| (u - at).max(0.0);
    let at =
        |u: f64, v: f64| Point3::new(u, v, 0.075 * (ramp(u, 0.435) + ramp(u, 0.44)) + 0.3 * u * v);
    let normal_at = |u: f64, v: f64| {
        let step = |at: f64| if u > at { 0.075 } else { 0.0 };
        let su = Vec3::new(1.0, 0.0, step(0.435) + step(0.44) + 0.3 * v);
        let sv = Vec3::new(0.0, 1.0, 0.3 * u);
        su.cross(sv).normalize().unwrap()
    };
    let (deflection, angular_tol) = (0.0022, 0.1);
    let unit = ((0.0, 1.0), (0.0, 1.0));
    let holds = |along_u: bool, n: usize| {
        super::nurbs::iso_chords_hold(&at, &normal_at, along_u, unit, deflection, angular_tol, n)
    };
    let sized = |along_u| {
        super::nurbs::iso_divisions_over(
            &at,
            &normal_at,
            along_u,
            unit,
            deflection,
            angular_tol,
            (1024, 1024),
        )
        .unwrap()
    };
    let start = (sized(true), sized(false));
    let grid =
        super::nurbs::untwisted_grid(&at, unit, start, deflection, 1024, Some(&holds)).unwrap();
    assert!(grid != start, "{start:?} needs no refinement");
    assert!(
        holds(true, grid.0) && holds(false, grid.1),
        "{start:?} grew to {grid:?}"
    );
    // Read apart from the sizing's own test: across every chord along u of
    // a few rows the normal turns within the tolerance.
    #[allow(clippy::cast_precision_loss)]
    let turn = (0..grid.0)
        .flat_map(|k| (0..8).map(move |row| (k, row)))
        .map(|(k, row)| {
            let (u0, u1) = (k as f64 / grid.0 as f64, (k + 1) as f64 / grid.0 as f64);
            let v = (f64::from(row) + 0.5) / 8.0;
            normal_at(u0, v)
                .dot(normal_at(u1, v))
                .clamp(-1.0, 1.0)
                .acos()
        })
        .fold(0.0_f64, f64::max);
    assert!(turn <= angular_tol, "{grid:?}: a chord turns {turn}");
}

/// The twisted saddle S(u, v) = (u, v, 5.78uv) from a 4 by 4 grid, under a
/// chord test that holds only counts divisible by 3, as creases might: a
/// step the test refuses goes on through the multiples of 4 to one it holds,
/// and the grid taken holds both the test and the deflection. Rounded up to
/// the next multiple of 4 alone, it ends on a count the test refuses.
#[test]
fn a_twisted_grid_steps_on_to_a_count_its_chords_hold() {
    let saddle = bilinear(
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
        Point3::new(1.0, 1.0, 5.78),
    );
    let at = |u: f64, v: f64| saddle.evaluate(u, v);
    let thirds = |_: bool, n: usize| n.is_multiple_of(3);
    let deflection = 0.01;
    let grid = super::nurbs::untwisted_grid(
        &at,
        ((0.0, 1.0), (0.0, 1.0)),
        (4, 4),
        deflection,
        1024,
        Some(&thirds),
    )
    .unwrap();
    assert!(
        thirds(true, grid.0) && thirds(false, grid.1),
        "grew to {grid:?}"
    );
    #[allow(clippy::cast_precision_loss)]
    let (du, dv) = (1.0 / grid.0 as f64, 1.0 / grid.1 as f64);
    let worst = (0..grid.0)
        .flat_map(|i| (0..grid.1).map(move |j| (i, j)))
        .map(|(i, j)| {
            #[allow(clippy::cast_precision_loss)]
            let corner = (du * i as f64, dv * j as f64);
            super::nurbs::cell_twist(&at, corner, (du, dv))
        })
        .fold(0.0_f64, f64::max);
    assert!(worst <= 0.5 * deflection, "{grid:?} strays {worst}");
}

/// S(u, v) = (u, v, 0.7uv + 0.217 h(u) h(v)), h(t) = max(0, 1 - |t - 0.125|
/// / 0.003): a twisted patch with a peak 0.217 high and 0.006 wide at
/// (0.125, 0.125). From a 1 by 1 grid at deflection 0.2, a 4 by 4 grid finds
/// the peak at a cell's middle, and one 7 by 7 would leave it between its
/// probes, 0.215 off their triangles. The grid taken holds the peak within
/// half the deflection.
#[test]
fn a_twisted_grid_keeps_a_narrow_peak_it_has_found() {
    let h = |t: f64| (1.0 - (t - 0.125).abs() / 0.003).max(0.0);
    let at = |u: f64, v: f64| Point3::new(u, v, 0.7 * u * v + 0.217 * h(u) * h(v));
    let deflection = 0.2;
    let grid = super::nurbs::untwisted_grid(
        &at,
        ((0.0, 1.0), (0.0, 1.0)),
        (1, 1),
        deflection,
        1024,
        None,
    )
    .unwrap();
    let stray = stray_in_grid(&at, grid, (0.125, 0.125));
    assert!(
        stray <= 0.5 * deflection,
        "{grid:?}: the peak stands {stray} off"
    );
}

/// The narrow peak above with no room for witnesses: the search takes only
/// whole multiples of its grids, each with the probes of the one before on
/// its vertices or probes, and the grid taken still holds the peak.
#[test]
fn a_twisted_grid_with_no_room_for_witnesses_keeps_a_narrow_peak() {
    let h = |t: f64| (1.0 - (t - 0.125).abs() / 0.003).max(0.0);
    let at = |u: f64, v: f64| Point3::new(u, v, 0.7 * u * v + 0.217 * h(u) * h(v));
    let deflection = 0.2;
    let mut held = 0;
    let grid = super::nurbs::untwisted_grid_keeping(
        &at,
        ((0.0, 1.0), (0.0, 1.0)),
        (1, 1),
        deflection,
        1024,
        (None, None),
        (0, &mut held),
    )
    .unwrap();
    let stray = stray_in_grid(&at, grid, (0.125, 0.125));
    assert!(
        stray <= 0.5 * deflection,
        "{grid:?}: the peak stands {stray} off"
    );
    assert_eq!(held, 1, "the probes held at once");
}

/// S(u, v) = (u, v, 0.0192uv + 0.003 h(u) h(v)), h(t) = max(0, 1 - |t - 1/6|
/// / 0.006), at deflection 0.002 from a 2 by 2 grid with room for 4
/// witnesses: the 2 by 2 grid's four cells stray at their middles and fill
/// the room, and the 3 by 3 grid tried next finds the peak at a cell's
/// middle with no room left to keep it. A 4 by 4 grid leaves the peak
/// between its probes, 0.0031 off their triangles. The grid taken goes on
/// from multiples of the 3 by 3 grid and holds the peak within half the
/// deflection, in three poses.
#[test]
fn a_twisted_grid_out_of_room_on_a_grid_tried_between_keeps_its_peak() {
    let turn = |angle: f64, axis: Vec3, shift: Vec3| {
        let k = axis * (1.0 / axis.length());
        let (sin, cos) = angle.sin_cos();
        move |p: Point3| {
            let v = Vec3::new(p.x(), p.y(), p.z());
            let r = v * cos + k.cross(v) * sin + k * (k.dot(v) * (1.0 - cos));
            Point3::new(r.x() + shift.x(), r.y() + shift.y(), r.z() + shift.z())
        }
    };
    let poses = [
        turn(0.0, Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, 0.0)),
        turn(0.7, Vec3::new(1.0, 2.0, 3.0), Vec3::new(5.0, -3.0, 2.0)),
        turn(2.1, Vec3::new(-2.0, 1.0, 0.5), Vec3::new(-100.0, 40.0, 7.0)),
    ];
    let h = |t: f64| (1.0 - (t - 1.0 / 6.0).abs() / 0.006).max(0.0);
    let deflection = 0.002;
    for pose in &poses {
        let at = |u: f64, v: f64| pose(Point3::new(u, v, 0.0192 * u * v + 0.003 * h(u) * h(v)));
        let mut held = 0;
        let found = super::nurbs::untwisted_grid_keeping(
            &at,
            ((0.0, 1.0), (0.0, 1.0)),
            (2, 2),
            deflection,
            1024,
            (None, None),
            (4, &mut held),
        );
        match found {
            Ok(grid) => {
                let stray = stray_in_grid(&at, grid, (1.0 / 6.0, 1.0 / 6.0));
                assert!(
                    stray <= 0.5 * deflection,
                    "{grid:?}: the peak stands {stray} off"
                );
            }
            Err(e) => assert!(
                matches!(e, crate::OperationsError::TooManySamples { .. }),
                "{e:?}"
            ),
        }
    }
}

/// The saddle S(u, v) = (u, v, uv) at deflection 1e-6 needs some 700
/// divisions each way, past a limit of 128. Every probe of every grid up to
/// 128 by 128 strays, some 110,000 in all; with room for 1,000 witnesses
/// the search holds at most twice that at once, and is refused.
#[test]
fn a_twisted_grid_past_its_limit_holds_its_witnesses_to_their_room() {
    let at = |u: f64, v: f64| Point3::new(u, v, u * v);
    let mut held = 0;
    let found = super::nurbs::untwisted_grid_keeping(
        &at,
        ((0.0, 1.0), (0.0, 1.0)),
        (1, 1),
        1e-6,
        128,
        (None, None),
        (1000, &mut held),
    );
    assert!(
        matches!(found, Err(crate::OperationsError::TooManySamples { .. })),
        "{found:?}"
    );
    assert!(held <= 2001, "{held} probes held at once");
}

/// The stray of the grid's cell holding `(u, v)` there, from either split.
fn stray_in_grid(
    at: &dyn Fn(f64, f64) -> Point3,
    (n_u, n_v): (usize, usize),
    (u, v): (f64, f64),
) -> f64 {
    use super::nurbs::point_triangle_distance;
    #[allow(clippy::cast_precision_loss)]
    let (du, dv) = (1.0 / n_u as f64, 1.0 / n_v as f64);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (i, j) = (
        ((u / du) as usize).min(n_u - 1),
        ((v / dv) as usize).min(n_v - 1),
    );
    #[allow(clippy::cast_precision_loss)]
    let corner = |a: usize, b: usize| at(du * (i + a) as f64, dv * (j + b) as f64);
    let (p00, p10, p01, p11) = (corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1));
    let p = at(u, v);
    let split = |a: Point3, b: Point3, c: Point3, d: Point3| {
        point_triangle_distance(p, a, b, c).min(point_triangle_distance(p, a, c, d))
    };
    split(p00, p10, p11, p01).max(split(p10, p11, p01, p00))
}

/// The narrow peak above under a chord test that refuses 8 divisions, as
/// creases turning opposite ways might: the grid that keeps the peak is no
/// doubling to 8 by 8, and the grid taken holds the peak and its chords.
#[test]
fn a_twisted_grid_keeps_a_narrow_peak_where_its_chords_hold() {
    let h = |t: f64| (1.0 - (t - 0.125).abs() / 0.003).max(0.0);
    let at = |u: f64, v: f64| Point3::new(u, v, 0.7 * u * v + 0.217 * h(u) * h(v));
    let not_eight = |_: bool, n: usize| n != 8;
    let deflection = 0.2;
    let grid = super::nurbs::untwisted_grid(
        &at,
        ((0.0, 1.0), (0.0, 1.0)),
        (1, 1),
        deflection,
        1024,
        Some(&not_eight),
    )
    .unwrap();
    assert!(
        not_eight(true, grid.0) && not_eight(false, grid.1),
        "{grid:?}"
    );
    let stray = stray_in_grid(&at, grid, (0.125, 0.125));
    assert!(
        stray <= 0.5 * deflection,
        "{grid:?}: the peak stands {stray} off"
    );
}

/// The patch S(u, v) = (20u(1 - 0.99v), 20v, 0.2uv) tapers from 20 wide to
/// 0.2. Its middle strays 0.05 from the two triangles of either split, but
/// toward its narrow end, where one triangle is a sliver standing steep,
/// the patch strays 0.14. The grid taken for it at deflection 0.11 holds
/// every cell within the deflection.
#[test]
fn a_tapered_patch_strays_most_toward_its_narrow_end() {
    let taper = bilinear(
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(20.0, 0.0, 0.0),
        Point3::new(0.0, 20.0, 0.0),
        Point3::new(0.2, 20.0, 0.2),
    );
    let at = |u: f64, v: f64| taper.evaluate(u, v);
    let (n_u, n_v) =
        super::nurbs::untwisted_grid(&at, ((0.0, 1.0), (0.0, 1.0)), (1, 1), 0.11, 1024, None)
            .unwrap();
    #[allow(clippy::cast_precision_loss)]
    let (du, dv) = (1.0 / n_u as f64, 1.0 / n_v as f64);
    let worst = (0..n_u)
        .flat_map(|i| (0..n_v).map(move |j| (i, j)))
        .map(|(i, j)| {
            #[allow(clippy::cast_precision_loss)]
            let corner = (du * i as f64, dv * j as f64);
            cell_strays(&at, corner, (du, dv))
        })
        .fold(0.0_f64, f64::max);
    assert!(worst <= 0.11, "{n_u} x {n_v}: a cell strays {worst}");
}

/// Three poses of a patch: as it is, and turned and moved two ways.
fn twist_poses() -> Vec<Box<dyn Fn(Point3) -> Point3>> {
    let turn = |angle: f64, axis: Vec3, shift: Vec3| -> Box<dyn Fn(Point3) -> Point3> {
        let k = axis * (1.0 / axis.length());
        let (sin, cos) = angle.sin_cos();
        Box::new(move |p: Point3| {
            let v = Vec3::new(p.x(), p.y(), p.z());
            let r = v * cos + k.cross(v) * sin + k * (k.dot(v) * (1.0 - cos));
            Point3::new(r.x() + shift.x(), r.y() + shift.y(), r.z() + shift.z())
        })
    };
    vec![
        turn(0.0, Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, 0.0)),
        turn(0.7, Vec3::new(1.0, 2.0, 3.0), Vec3::new(5.0, -3.0, 2.0)),
        turn(2.1, Vec3::new(-2.0, 1.0, 0.5), Vec3::new(-100.0, 40.0, 7.0)),
    ]
}

/// The degree-1 patch of one span over the unit square on the corners
/// `[p00, p10, p01, p11]`, moved by `pose`, weighted `[[w00, w01], [w10,
/// w11]]`.
fn posed_patch(
    pose: &dyn Fn(Point3) -> Point3,
    [p00, p10, p01, p11]: [Point3; 4],
    weights: [[f64; 2]; 2],
) -> NurbsSurface {
    let knots = vec![0.0, 0.0, 1.0, 1.0];
    NurbsSurface::new(
        1,
        1,
        knots.clone(),
        knots,
        vec![vec![pose(p00), pose(p01)], vec![pose(p10), pose(p11)]],
        weights.iter().map(|row| row.to_vec()).collect(),
    )
    .unwrap()
}

/// The corners of the twisted patch on (0, 0, 0), (1, 0, 0), (0, 1, 0) and
/// (1, 1, 1).
const TWIST: [Point3; 4] = [
    Point3::new(0.0, 0.0, 0.0),
    Point3::new(1.0, 0.0, 0.0),
    Point3::new(0.0, 1.0, 0.0),
    Point3::new(1.0, 1.0, 1.0),
];

/// The twisted patch ([`TWIST`]), weighted `w` along `u = 0` and 1 along
/// `u = 1`, in three poses: the patch of equal weights on its corners,
/// reached at a pace crowded toward `u = 0`, and a corner crowded alone.
fn crowded_twists() -> Vec<(f64, NurbsSurface)> {
    let mut patches = Vec::new();
    for w in [1.0, 1e-3, 1e-6] {
        for pose in &twist_poses() {
            patches.push((w, posed_patch(pose, TWIST, [[w, w], [1.0, 1.0]])));
        }
    }
    patches
}

/// The grid the search for a twisted face's straight edges takes on
/// `patch` over its whole box: even at its weights' pace, each cell read by
/// its twist's bound.
fn bounded_grid(
    patch: &NurbsSurface,
    deflection: f64,
) -> Result<(usize, usize), crate::OperationsError> {
    let full = ((0.0, 1.0), (0.0, 1.0));
    let (pace_u, pace_v) = super::nurbs::weight_paces(patch, full.0, full.1);
    let at = |s: f64, t: f64| patch.evaluate(pace_u.at(s), pace_v.at(t));
    let bound = |(s0, s1): (f64, f64), (t0, t1): (f64, f64)| {
        super::nurbs::bilinear_cell_stray(
            patch,
            (pace_u.at(s0), pace_u.at(s1)),
            (pace_v.at(t0), pace_v.at(t1)),
        )
    };
    super::nurbs::untwisted_grid_bounded(
        &at,
        &bound,
        full,
        (1, 1),
        deflection,
        super::MAX_DIVISIONS,
    )
}

/// The lines a face's grid search cuts on `patch`, from its box's sides.
fn paced_lines(
    patch: &NurbsSurface,
    deflection: f64,
) -> Result<(Vec<f64>, Vec<f64>), crate::OperationsError> {
    let (mut us, mut vs) = (vec![0.0, 1.0], vec![0.0, 1.0]);
    let at = |u: f64, v: f64| patch.evaluate(u, v);
    super::nurbs::untwist_paced_lines(patch, &at, &mut us, &mut vs, deflection)?;
    Ok((us, vs))
}

/// The farthest any cell of the grid `us` by `vs` on `patch` strays from its
/// triangles by the proved bound ([`super::nurbs::bilinear_cell_stray`]),
/// and, as a check on it, the farthest that points of every `stride`th cell,
/// spread at the patch's pace, stand off them on `frame`, the patch in
/// another pose.
fn proved_cell_strays(
    patch: &NurbsSurface,
    frame: &NurbsSurface,
    us: &[f64],
    vs: &[f64],
    stride: usize,
) -> (f64, f64) {
    use super::nurbs::{bilinear_cell_stray, point_triangle_distance, weight_paces};
    let (Some(&u_hi), Some(&v_hi)) = (us.last(), vs.last()) else {
        return (0.0, 0.0);
    };
    let (pace_u, pace_v) = weight_paces(patch, (us[0], u_hi), (vs[0], v_hi));
    let (mut bound, mut sampled) = (0.0_f64, 0.0_f64);
    for i in 0..us.len() - 1 {
        for j in 0..vs.len() - 1 {
            let cell = ((us[i], us[i + 1]), (vs[j], vs[j + 1]));
            bound = bound.max(bilinear_cell_stray(patch, cell.0, cell.1).unwrap());
            if i % stride != 0 || j % stride != 0 {
                continue;
            }
            let at = |u: f64, v: f64| frame.evaluate(u, v);
            let (p00, p10, p01, p11) = (
                at(us[i], vs[j]),
                at(us[i + 1], vs[j]),
                at(us[i], vs[j + 1]),
                at(us[i + 1], vs[j + 1]),
            );
            let (s0, s1) = (pace_u.fraction(us[i]), pace_u.fraction(us[i + 1]));
            let (t0, t1) = (pace_v.fraction(vs[j]), pace_v.fraction(vs[j + 1]));
            for a in 0..=4 {
                for b in 0..=4 {
                    let s = (s1 - s0).madd(f64::from(a) / 4.0, s0);
                    let t = (t1 - t0).madd(f64::from(b) / 4.0, t0);
                    let p = at(pace_u.at(s), pace_v.at(t));
                    let split = |a: Point3, b: Point3, c: Point3, d: Point3| {
                        point_triangle_distance(p, a, b, c).min(point_triangle_distance(p, a, c, d))
                    };
                    sampled = sampled.max(split(p00, p10, p11, p01).max(split(p10, p11, p01, p00)));
                }
            }
        }
    }
    (bound, sampled)
}

/// A twisted patch whose weights crowd its pace toward one side: its probes
/// at the quarters of its parameters all fall past the twist, and it kept
/// one cell 0.186 off its triangles at weight 1e-6. Its grid is now even at
/// its weights' pace and read by its cells' proved bound: at each weight
/// and in each pose it takes the grid the patch of equal weights takes, 25
/// by 25 at a deflection of 1e-3 and 778 by 778 at 1e-6, and every cell
/// strays within half the deflection. Its straight edges are sampled alike.
#[test]
fn a_crowded_twisted_patchs_grid_holds_its_twist() {
    use brepkit_topology::builder::make_polygon_wire;
    for deflection in [1e-3, 1e-6] {
        let mut counts = Vec::new();
        for (w, patch) in crowded_twists() {
            let full = ((0.0, 1.0), (0.0, 1.0));
            let (pace_u, pace_v) = super::nurbs::weight_paces(&patch, full.0, full.1);
            let at = |s: f64, t: f64| patch.evaluate(pace_u.at(s), pace_v.at(t));
            let bound = |(s0, s1): (f64, f64), (t0, t1): (f64, f64)| {
                super::nurbs::bilinear_cell_stray(
                    &patch,
                    (pace_u.at(s0), pace_u.at(s1)),
                    (pace_v.at(t0), pace_v.at(t1)),
                )
            };
            let (n_u, n_v) = super::nurbs::untwisted_grid_bounded(
                &at,
                &bound,
                full,
                (1, 1),
                deflection,
                super::MAX_DIVISIONS,
            )
            .unwrap();
            #[allow(clippy::cast_precision_loss)]
            let lines = |n: usize, pace: &super::nurbs::Pace| -> Vec<f64> {
                (0..=n).map(|k| pace.at(k as f64 / n as f64)).collect()
            };
            let stride = if deflection < 1e-4 { 97 } else { 1 };
            let (most, sampled) = proved_cell_strays(
                &patch,
                &patch,
                &lines(n_u, &pace_u),
                &lines(n_v, &pace_v),
                stride,
            );
            assert!(
                most <= 0.5 * deflection,
                "w {w}: {n_u} x {n_v} strays {most}"
            );
            assert!(
                sampled <= most * (1.0 + 1e-9),
                "w {w}: sampled {sampled} past {most}"
            );
            let on = |u: f64, v: f64| patch.evaluate(u, v);
            let mut topo = Topology::new();
            let wire = make_polygon_wire(
                &mut topo,
                &[on(0.0, 0.0), on(1.0, 0.0), on(1.0, 1.0), on(0.0, 1.0)],
                1e-7,
            )
            .unwrap();
            let face = Face::new(wire, vec![], FaceSurface::Nurbs(patch.clone()));
            let mut edges: Vec<usize> = super::edge_sampling::twisted_straight_edge_samples(
                &topo, &face, deflection, 0.0, false,
            )
            .unwrap()
            .iter()
            .map(|(_, points)| points.len())
            .collect();
            edges.sort_unstable();
            counts.push(((n_u, n_v), edges));
        }
        assert!(
            counts.windows(2).all(|pair| pair[0] == pair[1]),
            "{counts:?}"
        );
    }
}

/// The face's own grid lines on the crowded twisted patch, cut by halving
/// at its weights' pace and read by its cells' proved bound: at each weight
/// and in each pose its cells stray within the deflection, on the lines the
/// patch of equal weights takes, 17 by 17 at 1e-3 and 513 by 513 at 1e-6.
/// Read at the quarters of its parameters, it kept 10 by 129 lines at
/// weight 1e-3 and 1e-3, 1.2e-3 off.
#[test]
fn a_crowded_twisted_patchs_lines_hold_its_twist() {
    for deflection in [1e-3, 1e-6] {
        let mut counts = Vec::new();
        for (w, patch) in crowded_twists() {
            let (mut us, mut vs) = (vec![0.0, 1.0], vec![0.0, 1.0]);
            let at = |u: f64, v: f64| patch.evaluate(u, v);
            super::nurbs::untwist_paced_lines(&patch, &at, &mut us, &mut vs, deflection).unwrap();
            let stride = if deflection < 1e-4 { 61 } else { 1 };
            let (most, sampled) = proved_cell_strays(&patch, &patch, &us, &vs, stride);
            assert!(
                most <= deflection,
                "w {w}: {} x {} strays {most}",
                us.len(),
                vs.len()
            );
            assert!(
                sampled <= most * (1.0 + 1e-9),
                "w {w}: sampled {sampled} past {most}"
            );
            assert_eq!(
                (us[0], vs[0], us[us.len() - 1], vs[vs.len() - 1]),
                (0.0, 0.0, 1.0, 1.0)
            );
            counts.push((us.len(), vs.len()));
        }
        assert!(
            counts.windows(2).all(|pair| pair[0] == pair[1]),
            "{counts:?}"
        );
    }
}

/// A flat square and a flat trapezoid, weighted 1e-6 along `u = 0`: their
/// cells lie in their triangles however their pace crowds, and the
/// trapezoid's twist lies in its plane, so the grid keeps its first cell,
/// the straight edges no samples, and the lines the face is given.
#[test]
fn a_crowded_patch_with_no_twist_keeps_its_first_grid() {
    use brepkit_topology::builder::make_polygon_wire;
    let knots = vec![0.0, 0.0, 1.0, 1.0];
    let patch = |p11: Point3| {
        NurbsSurface::new(
            1,
            1,
            knots.clone(),
            knots.clone(),
            vec![
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 1.0, 0.0)],
                vec![Point3::new(1.0, 0.0, 0.0), p11],
            ],
            vec![vec![1e-6, 1e-6], vec![1.0, 1.0]],
        )
        .unwrap()
    };
    for flat in [
        patch(Point3::new(1.0, 1.0, 0.0)),
        patch(Point3::new(0.3, 1.0, 0.0)),
    ] {
        for deflection in [1e-3, 1e-6] {
            let on = |u: f64, v: f64| flat.evaluate(u, v);
            let mut topo = Topology::new();
            let wire = make_polygon_wire(
                &mut topo,
                &[on(0.0, 0.0), on(1.0, 0.0), on(1.0, 1.0), on(0.0, 1.0)],
                1e-7,
            )
            .unwrap();
            let face = Face::new(wire, vec![], FaceSurface::Nurbs(flat.clone()));
            let samples = super::edge_sampling::twisted_straight_edge_samples(
                &topo, &face, deflection, 0.0, false,
            )
            .unwrap();
            assert!(samples.is_empty(), "{samples:?}");
            let (mut us, mut vs) = (vec![0.0, 1.0], vec![0.0, 1.0]);
            super::nurbs::untwist_paced_lines(&flat, &on, &mut us, &mut vs, deflection).unwrap();
            assert_eq!((us, vs), (vec![0.0, 1.0], vec![0.0, 1.0]));
        }
    }
}

/// The grid, the lines and the straight edges' samples a twisted patch
/// takes at `deflection`, the edges' counts sorted.
type Taken = (
    Result<(usize, usize), String>,
    Result<(Vec<f64>, Vec<f64>), String>,
    Result<Vec<usize>, String>,
);

fn taken(patch: &NurbsSurface, deflection: f64) -> Taken {
    use brepkit_topology::builder::make_polygon_wire;
    let on = |u: f64, v: f64| patch.evaluate(u, v);
    let mut topo = Topology::new();
    let wire = make_polygon_wire(
        &mut topo,
        &[on(0.0, 0.0), on(1.0, 0.0), on(1.0, 1.0), on(0.0, 1.0)],
        1e-7,
    )
    .unwrap();
    let face = Face::new(wire, vec![], FaceSurface::Nurbs(patch.clone()));
    let edges =
        super::edge_sampling::twisted_straight_edge_samples(&topo, &face, deflection, 0.0, false)
            .map(|samples| {
                let mut counts: Vec<usize> =
                    samples.iter().map(|(_, points)| points.len()).collect();
                counts.sort_unstable();
                counts
            });
    (
        bounded_grid(patch, deflection).map_err(|e| e.to_string()),
        paced_lines(patch, deflection).map_err(|e| e.to_string()),
        edges.map_err(|e| e.to_string()),
    )
}

/// The twisted patch ([`TWIST`]) in three poses, with all four weights 1,
/// 1e200 or 1e-200, and with the crowded weights 1e-3 along `u = 0` and 1
/// along `u = 1` times each: the surface is the same at each scale. The
/// products of its weights overflowed or underflowed at 1e200 and 1e-200,
/// and the pace they gave was not a number: the grid stayed one cell, the
/// straight edges had no samples, and the lines it was given came back as
/// two lines at 1. At each scale it now takes the grid, the lines and the
/// edges' samples of the weights unscaled, the same lines bit for bit where
/// the weights are all alike, and 25 by 25 cells, 17 by 17 lines and 26
/// samples along each edge in all.
#[test]
fn a_common_weight_scale_keeps_a_twisted_patchs_grid() {
    let deflection = 1e-3;
    let expected = (Ok((25, 25)), (17, 17), Ok(vec![26; 4]));
    for (crowd, alike) in [(1.0, true), (1e-3, false)] {
        for pose in &twist_poses() {
            let at = |scale: f64| {
                taken(
                    &posed_patch(
                        pose,
                        TWIST,
                        [[crowd * scale, crowd * scale], [scale, scale]],
                    ),
                    deflection,
                )
            };
            let unscaled = at(1.0);
            let (us, vs) = unscaled.1.clone().unwrap();
            assert_eq!(
                (unscaled.0.clone(), (us.len(), vs.len()), unscaled.2.clone()),
                expected,
                "crowd {crowd}"
            );
            for scale in [1e200, 1e-200] {
                let scaled = at(scale);
                let (su, sv) = scaled.1.clone().unwrap();
                assert_eq!(
                    (&scaled.0, su.len(), sv.len(), &scaled.2),
                    (&unscaled.0, us.len(), vs.len(), &unscaled.2),
                    "crowd {crowd} at {scale}"
                );
                let near = |a: &[f64], b: &[f64]| {
                    a.iter().zip(b).all(|(x, y)| {
                        if alike {
                            x.to_bits() == y.to_bits()
                        } else {
                            (x - y).abs() <= 1e-12
                        }
                    })
                };
                assert!(
                    near(&su, &us) && near(&sv, &vs),
                    "crowd {crowd} at {scale}: {su:?} {us:?}"
                );
            }
        }
    }
}

/// The sliver patch on (0, 0, 0), (1e8, 0, 0), (-1e8, 1, 0) and (0, 2, 1):
/// its sides are 1e8 long and its twist (0, 1, 1). The Gram determinant of
/// its sides, 1e16, rounded to zero beside their squares of 1e32, and its
/// bound read the gap between its splits as zero, so both searches kept it
/// one cell, whose middle strays 0.11 from its triangles. In three poses
/// its bound now reads 0.25, and at a deflection of 1e-3 the grid search
/// takes 30 by 30 cells, bounded within 3.9e-4, and the line search 29 by
/// 29 lines, bounded within 6.5e-4. The strays are sampled on the patch as
/// it is, where its triangles' planes round least: 2.7e-4 and 3.3e-4.
#[test]
fn a_sliver_cells_bound_holds_its_twist() {
    let sliver = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1e8, 0.0, 0.0),
        Point3::new(-1e8, 1.0, 0.0),
        Point3::new(0.0, 2.0, 1.0),
    ];
    let deflection = 1e-3;
    let poses = twist_poses();
    let upright = posed_patch(&poses[0], sliver, [[1.0; 2]; 2]);
    let at = |u: f64, v: f64| upright.evaluate(u, v);
    let whole = cell_strays(&at, (0.0, 0.0), (1.0, 1.0));
    assert!(whole > 0.1, "{whole}");
    #[allow(clippy::cast_precision_loss)]
    let even = |n: usize| -> Vec<f64> { (0..=n).map(|k| k as f64 / n as f64).collect() };
    for pose in &poses {
        let patch = posed_patch(pose, sliver, [[1.0; 2]; 2]);
        let bound = super::nurbs::bilinear_cell_stray(&patch, (0.0, 1.0), (0.0, 1.0)).unwrap();
        assert!(bound >= whole, "{bound} below {whole}");
        let (n_u, n_v) = bounded_grid(&patch, deflection).unwrap();
        let (most, sampled) = proved_cell_strays(&patch, &upright, &even(n_u), &even(n_v), 1);
        assert!(
            most <= 0.5 * deflection && sampled <= most,
            "{n_u} x {n_v}: bound {most}, sampled {sampled}"
        );
        let (us, vs) = paced_lines(&patch, deflection).unwrap();
        let (most, sampled) = proved_cell_strays(&patch, &upright, &us, &vs, 1);
        assert!(
            most <= deflection && sampled <= most,
            "{} x {} lines: bound {most}, sampled {sampled}",
            us.len(),
            vs.len()
        );
    }
}

/// The twisted patch ([`TWIST`]) in three poses, with a control point or a
/// weight that is not a number: the surface is not a number anywhere, and
/// a plain maximum dropped each probe's stray, so both searches kept one
/// cell and the lines they were given. Both now refuse it.
#[test]
fn a_twisted_patch_that_is_not_a_number_is_refused() {
    let refused = |found: Option<&crate::OperationsError>| {
        matches!(found, Some(crate::OperationsError::TooManySamples { .. }))
    };
    for pose in &twist_poses() {
        let mut patches = vec![posed_patch(pose, TWIST, [[1.0, f64::NAN], [1.0, 1.0]])];
        for k in 0..4 {
            let mut corners = TWIST;
            corners[k] = Point3::new(f64::NAN, 0.0, 0.0);
            patches.push(posed_patch(pose, corners, [[1.0; 2]; 2]));
        }
        for patch in &patches {
            let grid = bounded_grid(patch, 1e-3);
            let lines = paced_lines(patch, 1e-3);
            assert!(
                refused(grid.as_ref().err()) && refused(lines.as_ref().err()),
                "{grid:?} {lines:?}"
            );
        }
    }
}

/// The corners of the flat unit square.
const FLAT: [Point3; 4] = [
    Point3::new(0.0, 0.0, 0.0),
    Point3::new(1.0, 0.0, 0.0),
    Point3::new(0.0, 1.0, 0.0),
    Point3::new(1.0, 1.0, 0.0),
];

/// The triangles of `mesh`, and the total length of the edges that only
/// one triangle holds.
fn mesh_rim(mesh: &crate::tessellate::TriangleMesh) -> (Vec<[Point3; 3]>, f64) {
    let triangles: Vec<[Point3; 3]> = mesh
        .indices
        .chunks(3)
        .map(|t| [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]))
        .collect();
    let mut uses: DetHashMap<(u32, u32), usize> = DetHashMap::default();
    for t in mesh.indices.chunks(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *uses.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let rim = uses
        .iter()
        .filter(|&(_, &n)| n == 1)
        .map(|(&(a, b), _)| (mesh.positions[a as usize] - mesh.positions[b as usize]).length())
        .sum();
    (triangles, rim)
}

/// A segment of the circle of radius 0.9 about (0.5, -0.3), cut off by its
/// chord from 60 to 120 degrees, on the flat unit square weighted 1, 1e-3
/// and 1e-6 along `u = 0`, in three poses. The ears along the arc were
/// tested against the trim with their paced middles read as parameters:
/// at weight 1e-3 the first pass read 9 of the 11 ears' middles, all inside
/// the face, as outside, and the mesh took 15 triangles where the even
/// face takes 33. Read back
/// through the chart, the paced faces split their ears as the even face
/// does: 33 triangles, none of them on the arc alone.
#[test]
fn a_paced_faces_ears_split_as_an_even_faces_do() {
    use brepkit_math::curves::Circle3D;
    for pose in &twist_poses() {
        let mut counts = Vec::new();
        for w in [1.0, 1e-3, 1e-6] {
            let patch = posed_patch(pose, FLAT, [[w, w], [1.0, 1.0]]);
            let at =
                |a: f64| Point3::new(0.9_f64.madd(a.cos(), 0.5), 0.9_f64.madd(a.sin(), -0.3), 0.0);
            let third = std::f64::consts::FRAC_PI_3;
            let (center, x, y) = (
                pose(Point3::new(0.5, -0.3, 0.0)),
                pose(at(third)),
                pose(at(2.0 * third)),
            );
            let axis = pose(Point3::new(0.5, -0.3, 1.0)) - center;
            let mut topo = Topology::new();
            let v = [x, y].map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
            let arc = EdgeCurve::Circle(Circle3D::new(center, axis, 0.9).unwrap());
            let edges = [
                topo.add_edge(Edge::new(v[0], v[1], arc)),
                topo.add_edge(Edge::new(v[1], v[0], EdgeCurve::Line)),
            ];
            let wire = Wire::new(
                edges.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
                true,
            )
            .unwrap();
            let wid = topo.add_wire(wire);
            let face = topo.add_face(Face::new(wid, vec![], FaceSurface::Nurbs(patch)));
            let mesh =
                crate::tessellate::tessellate_with_tolerance(&topo, face, 1e-3, 0.0).unwrap();
            let (triangles, _) = mesh_rim(&mesh);
            let on_arc = |p: Point3| ((p - center).length() - 0.9).abs() < 1e-9;
            let ears = triangles
                .iter()
                .filter(|t| t.iter().all(|&p| on_arc(p)))
                .count();
            assert_eq!(ears, 0, "w {w}");
            counts.push(triangles.len());
        }
        assert!(
            counts.windows(2).all(|pair| pair[0] == pair[1]),
            "{counts:?}"
        );
    }
}

/// The twisted patch ([`TWIST`]) weighted 1, 1e-3 and 1e-6 along `u = 0`
/// in three poses, trimmed to nine tenths of each way at its pace, meshed
/// as a face at a deflection of 1e-3 with no angular tolerance. Its
/// triangulation read the grid's raw parameters, which a crowded pace packs
/// closer than it merges points: at weight 1e-3 the surface stood 2.1e-3
/// off the mesh. It now reads the paced fractions, and at each weight and
/// in each pose the mesh takes 540 triangles and every sample of the
/// surface lies within 7e-4 of it, as with equal weights.
#[test]
fn a_crowded_twisted_face_meshes_within_its_deflection() {
    use super::nurbs::{point_triangle_distance, weight_paces};
    use brepkit_topology::builder::make_polygon_wire;
    for (w, patch) in crowded_twists() {
        let on = |u: f64, v: f64| patch.evaluate(u, v);
        let (pace_u, pace_v) = weight_paces(&patch, (0.0, 1.0), (0.0, 1.0));
        let (u_hi, v_hi) = (pace_u.at(0.9), pace_v.at(0.9));
        let mut topo = Topology::new();
        let wire = make_polygon_wire(
            &mut topo,
            &[on(0.0, 0.0), on(u_hi, 0.0), on(u_hi, v_hi), on(0.0, v_hi)],
            1e-7,
        )
        .unwrap();
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(patch.clone())));
        let mesh = crate::tessellate::tessellate_with_tolerance(&topo, face, 1e-3, 0.0).unwrap();
        let triangles: Vec<[Point3; 3]> = mesh
            .indices
            .chunks(3)
            .map(|t| [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]))
            .collect();
        let mut worst = 0.0_f64;
        for a in 0..=24 {
            for b in 0..=24 {
                let p = on(
                    pace_u.at(0.9 * f64::from(a) / 24.0),
                    pace_v.at(0.9 * f64::from(b) / 24.0),
                );
                let near = triangles
                    .iter()
                    .map(|t| point_triangle_distance(p, t[0], t[1], t[2]))
                    .fold(f64::INFINITY, f64::min);
                worst = worst.max(near);
            }
        }
        assert!(
            worst <= 1e-3,
            "w {w}: the surface stands {worst} off the mesh"
        );
    }
}

/// A flat square and the twisted patch ([`TWIST`]) weighted 1e-20 along
/// `u = 0`, in three poses. The lines at 0.5 and 1 read one fraction of the
/// pace, 1, so the square's lines 0, 0.5 and 1 came back as 0, 1 and 1.
/// Such lines are now cut in the face's own parameters: the given lines
/// stay bit for bit and rise strictly, the square keeps them, and every
/// cell's bound holds the deflection.
#[test]
fn lines_at_one_paced_fraction_keep_their_parameters() {
    let square = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
        Point3::new(1.0, 1.0, 0.0),
    ];
    for pose in &twist_poses() {
        for corners in [square, TWIST] {
            let patch = posed_patch(pose, corners, [[1e-20, 1e-20], [1.0, 1.0]]);
            let (mut us, mut vs) = (vec![0.0, 0.5, 1.0], vec![0.0, 1.0]);
            let at = |u: f64, v: f64| patch.evaluate(u, v);
            let found = super::nurbs::untwist_paced_lines(&patch, &at, &mut us, &mut vs, 1e-3);
            found.unwrap();
            let rising = |lines: &[f64]| lines.windows(2).all(|pair| pair[0] < pair[1]);
            let kept =
                |lines: &[f64], line: f64| lines.iter().any(|x| x.to_bits() == line.to_bits());
            assert!(rising(&us) && rising(&vs), "{us:?} {vs:?}");
            assert!(
                [0.0, 0.5, 1.0].iter().all(|&line| kept(&us, line)),
                "{us:?}"
            );
            for i in 0..us.len() - 1 {
                for j in 0..vs.len() - 1 {
                    let bound = super::nurbs::bilinear_cell_stray(
                        &patch,
                        (us[i], us[i + 1]),
                        (vs[j], vs[j + 1]),
                    )
                    .unwrap();
                    assert!(bound <= 1e-3, "{i} {j}: {bound}");
                }
            }
        }
    }
}

/// A flat unit square with equal weights, in three poses moved by 0, 1e3
/// and 1e9: its two triangles hold it. The rounding of its corners, read
/// at their distance from the origin, came to 3.6e-6 at 1e9, so at a
/// deflection of 1e-6 both searches cut it until they were refused. Read
/// from the net's first point, the rounding follows the cell, and both
/// keep their first grid and lines.
#[test]
fn a_flat_square_far_from_the_origin_keeps_its_first_grid() {
    let square = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(0.0, 1.0, 0.0),
        Point3::new(1.0, 1.0, 0.0),
    ];
    for shift in [0.0, 1e3, 1e9] {
        for pose in &twist_poses() {
            let moved = |p: Point3| {
                let q = pose(p);
                Point3::new(q.x() + shift, q.y() - 0.5 * shift, q.z() + 0.25 * shift)
            };
            let patch = posed_patch(&moved, square, [[1.0; 2]; 2]);
            let grid = bounded_grid(&patch, 1e-6);
            let lines = paced_lines(&patch, 1e-6);
            assert_eq!(grid.unwrap(), (1, 1), "{shift}");
            assert_eq!(lines.unwrap(), (vec![0.0, 1.0], vec![0.0, 1.0]), "{shift}");
        }
    }
}

/// The saddle S(u, v) = (20u, 20v, 10uv) trimmed to its corner u, v in 0
/// to 0.1 twists 0.1 there, which two triangles hold to 0.025: its straight
/// edges keep their ends at deflection 0.1. The whole saddle twists 10, and
/// its edges are sampled finer.
#[test]
fn a_twisted_faces_edges_are_sized_by_its_own_piece() {
    use brepkit_topology::builder::make_polygon_wire;
    let knots = vec![0.0, 0.0, 1.0, 1.0];
    let saddle = NurbsSurface::new(
        1,
        1,
        knots.clone(),
        knots,
        vec![
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 20.0, 0.0)],
            vec![Point3::new(20.0, 0.0, 0.0), Point3::new(20.0, 20.0, 10.0)],
        ],
        vec![vec![1.0; 2]; 2],
    )
    .unwrap();
    let on = |u: f64, v: f64| saddle.evaluate(u, v);
    let mut topo = Topology::new();
    let piece = |topo: &mut Topology, side: f64| {
        let wire = make_polygon_wire(
            topo,
            &[on(0.0, 0.0), on(side, 0.0), on(side, side), on(0.0, side)],
            1e-7,
        )
        .unwrap();
        let face = Face::new(wire, vec![], FaceSurface::Nurbs(saddle.clone()));
        super::edge_sampling::twisted_straight_edge_samples(topo, &face, 0.1, 0.0, false).unwrap()
    };
    assert!(piece(&mut topo, 0.1).is_empty());
    let whole = piece(&mut topo, 1.0);
    assert_eq!(whole.len(), 4);
    assert!(whole.iter().all(|(_, points)| points.len() > 2));
}

/// The saddle S(u, v) = (20u, 20v, 10uv) with a square hole between u, v =
/// 0.45 and 0.55, meshed as a face on its own: every triangle's centre lies
/// within the deflection of the saddle, those along its straight sides and
/// the hole's included.
#[test]
fn a_twisted_face_with_a_hole_meshes_its_twist_on_its_own() {
    use brepkit_topology::builder::make_polygon_wire;
    let knots = vec![0.0, 0.0, 1.0, 1.0];
    let saddle = NurbsSurface::new(
        1,
        1,
        knots.clone(),
        knots,
        vec![
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 20.0, 0.0)],
            vec![Point3::new(20.0, 0.0, 0.0), Point3::new(20.0, 20.0, 10.0)],
        ],
        vec![vec![1.0; 2]; 2],
    )
    .unwrap();
    let on = |u: f64, v: f64| saddle.evaluate(u, v);
    let mut topo = Topology::new();
    let outer = make_polygon_wire(
        &mut topo,
        &[on(0.0, 0.0), on(1.0, 0.0), on(1.0, 1.0), on(0.0, 1.0)],
        1e-7,
    )
    .unwrap();
    let hole = make_polygon_wire(
        &mut topo,
        &[
            on(0.45, 0.45),
            on(0.45, 0.55),
            on(0.55, 0.55),
            on(0.55, 0.45),
        ],
        1e-7,
    )
    .unwrap();
    let surface = FaceSurface::Nurbs(saddle.clone());
    let face = topo.add_face(Face::new(outer, vec![hole], surface.clone()));
    for deflection in [0.1, 0.01] {
        let mesh = crate::tessellate::tessellate(&topo, face, deflection).unwrap();
        assert!(!mesh.indices.is_empty(), "at {deflection}: no triangles");
        let worst = mesh
            .indices
            .chunks(3)
            .map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]);
                let centre = Point3::new(
                    (a.x() + b.x() + c.x()) / 3.0,
                    (a.y() + b.y() + c.y()) / 3.0,
                    (a.z() + b.z() + c.z()) / 3.0,
                );
                let (u, v) = surface.project_point(centre).unwrap();
                (on(u, v) - centre).length()
            })
            .fold(0.0_f64, f64::max);
        assert!(
            worst <= deflection,
            "at {deflection}: a triangle stands {worst} off"
        );
    }
}

/// Twisted bilinear faces bounded by their own domains, the saddle
/// S(u, v) = (20u, 20v, 10uv) and the same corners lifted 3, meshed as faces
/// on their own: every triangle's centre lies within the deflection.
#[test]
fn a_whole_twisted_face_meshes_its_twist_on_its_own() {
    use brepkit_topology::builder::make_polygon_wire;
    for lift in [10.0, 3.0] {
        let patch = bilinear(
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(20.0, 0.0, 0.0),
            Point3::new(0.0, 20.0, 0.0),
            Point3::new(20.0, 20.0, lift),
        );
        let on = |u: f64, v: f64| patch.evaluate(u, v);
        let mut topo = Topology::new();
        let outer = make_polygon_wire(
            &mut topo,
            &[on(0.0, 0.0), on(1.0, 0.0), on(1.0, 1.0), on(0.0, 1.0)],
            1e-7,
        )
        .unwrap();
        let surface = FaceSurface::Nurbs(patch.clone());
        let face = topo.add_face(Face::new(outer, vec![], surface.clone()));
        for deflection in [0.1, 0.01] {
            let mesh = crate::tessellate::tessellate(&topo, face, deflection).unwrap();
            let worst = mesh
                .indices
                .chunks(3)
                .map(|t| {
                    let [a, b, c] = [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]);
                    let centre = Point3::new(
                        (a.x() + b.x() + c.x()) / 3.0,
                        (a.y() + b.y() + c.y()) / 3.0,
                        (a.z() + b.z() + c.z()) / 3.0,
                    );
                    let (u, v) = surface.project_point(centre).unwrap();
                    (on(u, v) - centre).length()
                })
                .fold(0.0_f64, f64::max);
            assert!(
                worst <= deflection,
                "lifted {lift}, at {deflection}: a triangle stands {worst} off"
            );
        }
    }
}

/// A pointed cone's wall walked from a rim, not from its seam (a file can
/// start the wire anywhere), whose outline steps out across u = 0, away
/// from the seam, along rulings a file writes as B-splines: the stretch
/// after the seam was left a period off the seam copy it starts from, and
/// the wall meshed over half as much again.
#[test]
fn pointed_cone_walked_from_a_rim_meshes_its_own_area() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::ConicalSurface;
    use std::f64::consts::PI;

    let (half_angle, seam, tab, v1, v2) = (0.5_f64, 1.5_f64, 0.7_f64, 2.0_f64, 2.5_f64);
    let z = Vec3::new(0.0, 0.0, 1.0);
    let cone = ConicalSurface::with_ref_dir(
        Point3::new(0.0, 0.0, 0.0),
        z,
        half_angle,
        Vec3::new(1.0, 0.0, 0.0),
    )
    .unwrap();
    let mut topo = Topology::new();
    let mut vertex = |u: f64, v: f64| topo.add_vertex(Vertex::new(cone.evaluate(u, v), 1e-7));
    let apex = vertex(0.0, 0.0);
    let s = vertex(seam, v1);
    let r = vertex(tab, v1);
    let r2 = vertex(tab, v2);
    let q2 = vertex(-tab, v2);
    let q = vertex(-tab, v1);
    let circle = |v: f64| {
        let (sin_a, cos_a) = half_angle.sin_cos();
        EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, v * sin_a), z, v * cos_a).unwrap())
    };
    // Each circle runs with u; the wire walks every arc the other way.
    let mut edge = |a, b, curve| topo.add_edge(Edge::new(a, b, curve));
    let seam_line = edge(apex, s, EdgeCurve::Line);
    let rim_far = edge(s, q, circle(v1));
    let rim_near = edge(r, s, circle(v1));
    let ruling = |u: f64, from: f64, to: f64| {
        EdgeCurve::NurbsCurve(
            brepkit_math::nurbs::curve::NurbsCurve::new(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![cone.evaluate(u, from), cone.evaluate(u, to)],
                vec![1.0, 1.0],
            )
            .unwrap(),
        )
    };
    let step_up = edge(r, r2, ruling(tab, v1, v2));
    let tab_rim = edge(q2, r2, circle(v2));
    let step_down = edge(q2, q, ruling(-tab, v2, v1));
    let wire = Wire::new(
        vec![
            OrientedEdge::new(rim_far, false),
            OrientedEdge::new(seam_line, false),
            OrientedEdge::new(seam_line, true),
            OrientedEdge::new(rim_near, false),
            OrientedEdge::new(step_up, true),
            OrientedEdge::new(tab_rim, false),
            OrientedEdge::new(step_down, true),
        ],
        true,
    )
    .unwrap();
    let wire = topo.add_wire(wire);
    let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cone(cone)));

    let mesh = tessellate(&topo, face, 0.01).unwrap();
    let area: f64 = mesh
        .indices
        .chunks_exact(3)
        .map(|t| {
            let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
            (b - a).cross(c - a).length() / 2.0
        })
        .sum();
    // The surface's area element is v cos(a) du dv.
    let want = half_angle.cos() * (PI * v1 * v1 + tab * (v2 * v2 - v1 * v1));
    assert!(
        (area - want).abs() <= 1e-2 * want,
        "meshed {area}, the wall's area {want}"
    );
}

/// A sheet that runs straight along `u` for most of its length and then
/// curls tight, extruded along `v`: its grid lines stand close in the curl
/// alone, and the straight direction takes one span.
#[test]
fn grid_lines_stand_close_only_where_the_surface_turns() {
    // x runs 0..100 straight, then a curl of radius 0.5 over the last tenth
    // of the parameter.
    let at = |u: f64, v: f64| {
        if u <= 0.9 {
            Point3::new(u / 0.9 * 100.0, 0.0, 10.0 * v)
        } else {
            let turn = (u - 0.9) / 0.1 * std::f64::consts::PI;
            Point3::new(100.0 + 0.5 * turn.sin(), 0.5 * (1.0 - turn.cos()), 10.0 * v)
        }
    };
    let normal_at = |u: f64, _v: f64| {
        if u <= 0.9 {
            Vec3::new(0.0, -1.0, 0.0)
        } else {
            let turn = (u - 0.9) / 0.1 * std::f64::consts::PI;
            Vec3::new(turn.sin(), -turn.cos(), 0.0)
        }
    };
    let unit = ((0.0, 1.0), (0.0, 1.0));
    let us =
        super::nurbs::iso_breaks_over(&at, &normal_at, true, unit, &[], 0.01, 0.3, 1024).unwrap();
    let vs =
        super::nurbs::iso_breaks_over(&at, &normal_at, false, unit, &[], 0.01, 0.3, 1024).unwrap();
    assert_eq!(vs, vec![0.0, 1.0], "the extruded direction is straight");
    let on_run = us.iter().filter(|&&u| u < 0.85).count();
    let on_curl = us.iter().filter(|&&u| u > 0.9).count();
    assert!(on_run <= 8, "{on_run} lines on the straight run: {us:?}");
    assert!(on_curl >= 10, "{on_curl} lines on the curl: {us:?}");
    // Even lines at the curl's spacing would take ten times as many.
    assert!(us.len() < 40, "{} lines", us.len());
}

/// A knot repeated many times is one knot: a span holding it is read as any
/// other is, and not halved without end beside it. A shallow trough, its
/// outline of degree eleven in two pieces, takes the few lines its turn needs,
/// whole or trimmed a hair before the knot between them.
#[test]
fn a_knot_repeated_many_times_is_no_reason_to_cut_a_span() {
    const DEGREE: usize = 11;
    // Evenly spaced control points on a parabola.
    let outline = |z: f64| -> Vec<Point3> {
        (0..=2 * DEGREE)
            .map(|i| {
                let x = i as f64 / 2.2;
                Point3::new(x, 0.02 * x * x, z)
            })
            .collect()
    };
    let mut knots = vec![0.0; DEGREE + 1];
    knots.extend([1.0; DEGREE]);
    knots.extend([2.0; DEGREE + 1]);
    let surface = NurbsSurface::new(
        1,
        DEGREE,
        vec![0.0, 0.0, 1.0, 1.0],
        knots,
        vec![outline(0.0), outline(5.0)],
        vec![vec![1.0; 2 * DEGREE + 1]; 2],
    )
    .unwrap();
    let at = |u: f64, v: f64| surface.evaluate(u, v);
    let normal_at = |u: f64, v: f64| surface.normal(u, v).unwrap();
    for from in [0.0, 0.3, 1.0 - 4e-8] {
        let spans = ((from, 2.0), (0.0, 1.0));
        let knots = surface.knots_v();
        let lines =
            super::nurbs::iso_breaks_over(&at, &normal_at, false, spans, knots, 0.1, 0.5, 1024)
                .unwrap();
        assert!(lines.len() <= 8, "from {from}: {lines:?}");
    }
}

/// A span with no parameter strictly between its ends cannot be cut: one
/// that still fails its chord test is refused at once. Here a cylinder turns
/// 1e16 radians a unit of `u`, so the span from 1 to the next float after
/// it turns some 2.2 radians and sags far past the deflection.
#[test]
fn a_span_that_cannot_be_halved_is_refused_at_once() {
    let at = |u: f64, v: f64| Point3::new((1e16 * u).cos(), (1e16 * u).sin(), v);
    let normal_at = |u: f64, _: f64| Vec3::new((1e16 * u).cos(), (1e16 * u).sin(), 0.0);
    let span = ((1.0, 1.0 + f64::EPSILON), (0.0, 1.0));
    let started = std::time::Instant::now();
    let found =
        super::nurbs::iso_breaks_over(&at, &normal_at, true, span, &[], 0.001, 0.3, 999_999);
    assert!(
        matches!(found, Err(crate::OperationsError::TooManySamples { .. })),
        "{found:?}"
    );
    assert!(started.elapsed().as_secs() < 1, "{:?}", started.elapsed());
}

/// A sag that every span keeps cut eightfold passes the division limit in
/// one level: z = u (1 - u) to 1e-14 needs some 2.5e6 lines. The lines are
/// refused as the count passes the limit, not after the level is filled.
#[test]
fn lines_past_the_division_limit_are_refused_as_they_pass_it() {
    let at = |u: f64, v: f64| Point3::new(u, v, u * (1.0 - u));
    let normal_at = |_: f64, _: f64| Vec3::new(0.0, 0.0, 1.0);
    let unit = ((0.0, 1.0), (0.0, 1.0));
    let found =
        super::nurbs::iso_breaks_over(&at, &normal_at, true, unit, &[], 1e-14, 0.0, 999_999);
    assert!(
        matches!(&found, Err(crate::OperationsError::TooManySamples { samples, .. })
            if *samples <= 1_000_008.0),
        "{found:?}"
    );
}

#[test]
fn a_span_is_cut_by_what_it_needs() {
    use super::nurbs::parts_needed;
    assert_eq!(parts_needed(1.0, 1.0), 1);
    assert_eq!(parts_needed(0.2, 0.0), 1);
    // Four times the sag is twice the length; twice the turn is twice too.
    assert_eq!(parts_needed(3.9, 0.0), 3);
    assert_eq!(parts_needed(0.0, 1.9), 2);
    // One tight place does not size a long span: the count is bounded.
    assert_eq!(parts_needed(1e6, 0.0), 8);
}

/// A twisted cell between straight sides is cut, and a flat grid is left as
/// it is.
#[test]
fn only_twisted_cells_are_cut() {
    let flat = |u: f64, v: f64| Point3::new(10.0 * u, 10.0 * v, 0.0);
    let (mut us, mut vs) = (vec![0.0, 0.5, 1.0], vec![0.0, 1.0]);
    super::nurbs::untwist_lines(&flat, &mut us, &mut vs, 0.01, None).unwrap();
    assert_eq!((us.len(), vs.len()), (3, 2));

    let twisted = |u: f64, v: f64| Point3::new(10.0 * u, 10.0 * v, 4.0 * u * v);
    let (mut us, mut vs) = (vec![0.0, 1.0], vec![0.0, 1.0]);
    super::nurbs::untwist_lines(&twisted, &mut us, &mut vs, 0.01, None).unwrap();
    assert!(us.len() > 2 && vs.len() > 2, "{} x {}", us.len(), vs.len());
    // A bilinear cell's middle stands a quarter of its twist off its
    // triangles: 4 du dv / 4 here.
    let widest = |lines: &[f64]| lines.windows(2).map(|p| p[1] - p[0]).fold(0.0, f64::max);
    assert!(widest(&us) * widest(&vs) <= 0.01 + 1e-12);
}

/// A face of the parabolic cylinder z = y^2 whose (u, v) is skewed:
/// S(u, v) = (10u, Y, Y^2) with Y = -2 + 6v + 4u(1 - u), over x in [0, 10],
/// between the iso-line v = 0 and a straight spline edge along its ruling
/// y = z = 0. The straight edge has no sag, but its chord's middle in (u, v)
/// is (5, 1, 1) on the surface, 1.4 off the edge: unsplit, the face's outline
/// in (u, v) takes in grid points 0.86 past the edge at deflection 0.5.
#[test]
fn a_straight_spline_edge_is_halved_where_its_chord_runs_off_it_in_uv() {
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    // The Bezier coefficients of the product of two polynomials of degree
    // (2, 1), as one of degree (4, 2).
    let product = |a: &[[f64; 2]; 3], b: &[[f64; 2]; 3]| {
        let choose = |n: usize, k: usize| -> f64 {
            (0..k).fold(1.0, |c, i| c * (n - i) as f64 / (i + 1) as f64)
        };
        let mut out = [[0.0; 3]; 5];
        for (i1, row1) in a.iter().enumerate() {
            for (j1, &x1) in row1.iter().enumerate() {
                for (i2, row2) in b.iter().enumerate() {
                    for (j2, &x2) in row2.iter().enumerate() {
                        out[i1 + i2][j1 + j2] += x1 * x2 * choose(2, i1) * choose(2, i2)
                            / choose(4, i1 + i2)
                            * choose(1, j1)
                            * choose(1, j2)
                            / choose(2, j1 + j2);
                    }
                }
            }
        }
        out
    };
    let one = [[1.0; 2]; 3];
    let x = [[0.0; 2], [5.0; 2], [10.0; 2]];
    let y = [[-2.0, 4.0], [0.0, 6.0], [-2.0, 4.0]];
    let (xs, ys, zs) = (product(&x, &one), product(&y, &one), product(&y, &y));
    let net: Vec<Vec<Point3>> = (0..5)
        .map(|i| {
            (0..3)
                .map(|j| Point3::new(xs[i][j], ys[i][j], zs[i][j]))
                .collect()
        })
        .collect();
    let surface = NurbsSurface::new(
        4,
        2,
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        net.clone(),
        vec![vec![1.0; 3]; 5],
    )
    .unwrap();
    for (u, v) in [(0.3, 0.2), (0.5, 1.0 / 3.0), (0.9, 0.7)] {
        let w = -2.0 + 6.0 * v + 4.0 * u * (1.0 - u);
        let p = surface.evaluate(u, v);
        assert!((p - Point3::new(10.0 * u, w, w * w)).length() < 1e-12);
    }

    let mut topo = Topology::new();
    let corners = [
        Point3::new(0.0, -2.0, 4.0),
        Point3::new(10.0, -2.0, 4.0),
        Point3::new(10.0, 0.0, 0.0),
        Point3::new(0.0, 0.0, 0.0),
    ];
    let [v0, v1, v2, v3] = corners.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
    let curve = |degree: usize, points: Vec<Point3>| {
        let mut knots = vec![0.0; degree + 1];
        knots.extend(vec![1.0; degree + 1]);
        let weights = vec![1.0; points.len()];
        EdgeCurve::NurbsCurve(NurbsCurve::new(degree, knots, points, weights).unwrap())
    };
    // The iso-line v = 0, and the iso-lines u = 0 and u = 1 for v in
    // [0, 1/3], parabolas from y = -2 to y = 0.
    let low = curve(4, net.iter().map(|row| row[0]).collect());
    let side = |x: f64| {
        vec![
            Point3::new(x, -2.0, 4.0),
            Point3::new(x, -1.0, 0.0),
            Point3::new(x, 0.0, 0.0),
        ]
    };
    let right = curve(2, side(10.0));
    let left = curve(2, side(0.0));
    let straight = curve(1, vec![corners[3], corners[2]]);
    let low = topo.add_edge(Edge::new(v0, v1, low));
    let right = topo.add_edge(Edge::new(v1, v2, right));
    let top = topo.add_edge(Edge::new(v3, v2, straight));
    let left = topo.add_edge(Edge::new(v0, v3, left));
    let wire = topo.add_wire(
        Wire::new(
            vec![
                OrientedEdge::new(low, true),
                OrientedEdge::new(right, true),
                OrientedEdge::new(top, false),
                OrientedEdge::new(left, false),
            ],
            true,
        )
        .unwrap(),
    );
    let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface)));
    let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
    let solid = topo.add_solid(Solid::new(shell, vec![]));

    for deflection in [0.5, 0.1, 0.05] {
        let (mesh, offsets) = tessellate_solid_grouped_with_tolerance(
            &topo,
            solid,
            deflection,
            brepkit_math::chord::DEFAULT_ANGULAR_TOL,
        )
        .unwrap();
        let triangles = face_group_triangles(&mesh, &offsets, 0);
        // How far a point lies past the straight edge, which has no sag.
        let (worst, _) = deviation_and_area(&triangles, &|p| p.y().max(0.0));
        assert!(
            worst <= deflection,
            "deflection {deflection}: a point stands {worst} past the straight edge"
        );
    }
}

/// Area of the lens two circles of radii `a` and `b` overlap in when their
/// centres lie `d` apart and each crosses the other.
fn lens_area(a: f64, b: f64, d: f64) -> f64 {
    let half_angle = |p: f64, q: f64| ((d * d + p * p - q * q) / (2.0 * d * p)).acos();
    let kite = ((-d + a + b) * (d + a - b) * (d - a + b) * (d + a + b)).sqrt();
    a * a * half_angle(a, b) + b * b * half_angle(b, a) - 0.5 * kite
}

/// Fuses `large` with a cylinder of radius `r` and height 44 standing on the
/// same plane with its axis `off` from the large axis, both turned into
/// `pose` first: 0 as built, 1 upside down, 2 turned off every axis, 3
/// mirrored. The large wall's rim then runs up and down the notch the small
/// cylinder cuts into it. Checks the fuse stays analytic and holds `volume`,
/// that its mesh is closed and holds the volume at each deflection, and that
/// each curved face meshed on its own covers its area.
fn check_rim_notch_fuse(
    make_large: impl Fn(&mut Topology) -> brepkit_topology::solid::SolidId,
    r: f64,
    off: f64,
    volume: f64,
) {
    use brepkit_math::mat::Mat4;

    for pose in 0..4 {
        let mut topo = Topology::new();
        let mut large = make_large(&mut topo);
        let mut small = crate::primitives::make_cylinder(&mut topo, r, 44.0).unwrap();
        crate::transform::transform_solid(&mut topo, small, &Mat4::translation(-off, 0.0, 0.0))
            .unwrap();
        for solid in [&mut large, &mut small] {
            match pose {
                1 => crate::transform::transform_solid(
                    &mut topo,
                    *solid,
                    &Mat4::rotation_x(std::f64::consts::PI),
                )
                .unwrap(),
                2 => crate::transform::transform_solid(
                    &mut topo,
                    *solid,
                    &(Mat4::translation(3.0, -5.0, 7.0)
                        * Mat4::rotation_x(0.37)
                        * Mat4::rotation_z(1.1)),
                )
                .unwrap(),
                3 => {
                    *solid = crate::mirror::mirror(
                        &mut topo,
                        *solid,
                        Point3::new(0.1, 0.0, 0.0),
                        Vec3::new(1.0, 0.2, 0.3),
                    )
                    .unwrap();
                }
                _ => {}
            }
        }
        let fused =
            crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Fuse, large, small)
                .unwrap();
        let faces = brepkit_topology::explorer::solid_faces(&topo, fused).unwrap();
        assert!(faces.len() <= 8, "pose {pose}: {} faces", faces.len());
        let exact = crate::measure::solid_volume(&topo, fused, 0.01).unwrap();
        assert!(
            (exact - volume).abs() < 1e-6 * volume,
            "pose {pose}: solid volume {exact}, truth {volume}"
        );
        for deflection in [0.5, 0.1, 0.05, 0.01] {
            let mesh = tessellate_solid(&topo, fused, deflection).unwrap();
            assert_eq!(
                boundary_edge_count(&mesh),
                0,
                "pose {pose}, deflection {deflection}: open edges"
            );
            assert_eq!(
                non_manifold_edge_count(&mesh),
                0,
                "pose {pose}, deflection {deflection}: non-manifold edges"
            );
            let area: f64 = mesh
                .indices
                .chunks_exact(3)
                .map(|t| {
                    let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
                    0.5 * (b - a).cross(c - a).length()
                })
                .sum();
            let meshed = signed_volume_raw(&mesh);
            assert!(
                (meshed - volume).abs() <= deflection * area,
                "pose {pose}, deflection {deflection}: mesh volume {meshed}, truth {volume}"
            );
        }
        // Each wall meshed on its own covers its own area, not the notch.
        for &face in &faces {
            if matches!(
                topo.face(face).unwrap().surface(),
                FaceSurface::Plane { .. }
            ) {
                continue;
            }
            let area = crate::measure::face_area(&topo, face, 0.001).unwrap();
            let mesh = tessellate(&topo, face, 0.05).unwrap();
            let meshed: f64 = mesh
                .indices
                .chunks_exact(3)
                .map(|t| {
                    let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
                    0.5 * (b - a).cross(c - a).length()
                })
                .sum();
            assert!(
                (meshed - area).abs() <= 0.01 * area,
                "pose {pose}: {face:?} meshed alone covers {meshed}, area {area}"
            );
        }
    }
}

/// A cylinder of radius 72 and height 84 fused with a smaller cylinder in its
/// wall, both on one plane: the notch's sides run along the large wall's
/// rulings, where every rim sample has one angle.
#[test]
fn a_cylinder_wall_notched_at_its_rim_meshes_closed() {
    use std::f64::consts::PI;

    for (r, off) in [(10.0, 70.0), (30.0, 80.0)] {
        let volume = PI * 72.0 * 72.0 * 84.0 + 44.0 * (PI * r * r - lens_area(72.0, r, off));
        check_rim_notch_fuse(
            |topo| crate::primitives::make_cylinder(topo, 72.0, 84.0).unwrap(),
            r,
            off,
            volume,
        );
    }
}

/// The same notch in a cone wall (radius 72 at the base, 50 at the top 84
/// up): the notch's sides cross the cone's rulings, but climb so steeply
/// that the angular zipper joins top rim samples to them across the notch.
#[test]
fn a_cone_wall_notched_at_its_rim_meshes_closed() {
    use std::f64::consts::PI;

    let wall = |z: f64| 72.0 - 22.0 * z / 84.0;
    let frustum = PI * 84.0 / 3.0 * (72.0 * 72.0 + 72.0 * 50.0 + 50.0 * 50.0);
    // Simpson's rule over the small cylinder's height for the part of its
    // section outside the cone's.
    let steps = 2000;
    let h = 44.0 / f64::from(steps);
    let outside = (0..=steps)
        .map(|k| {
            let weight = if k == 0 || k == steps {
                1.0
            } else if k % 2 == 1 {
                4.0
            } else {
                2.0
            };
            weight * (PI * 100.0 - lens_area(wall(f64::from(k) * h), 10.0, 70.0))
        })
        .sum::<f64>()
        * h
        / 3.0;
    check_rim_notch_fuse(
        |topo| crate::primitives::make_cone(topo, 72.0, 50.0, 84.0).unwrap(),
        10.0,
        70.0,
        frustum + outside,
    );
}

/// An arc from 2.8 to 3.5 crosses the angle where a circle's projection
/// wraps from π to -π: its samples keep their order along the arc, and a
/// point off the arc reads outside its span.
#[test]
fn samples_along_an_arc_keep_their_order_across_the_wrap() {
    use std::f64::consts::TAU;

    let wrapped = |a: f64| if a > std::f64::consts::PI { a - TAU } else { a };
    let along: Vec<f64> = [2.8 - 1e-12, 3.0, 3.1, 3.3, 3.5]
        .iter()
        .map(|&a| super::solid::along_arc(wrapped(a), 2.8, 0.7))
        .collect();
    assert!(along.windows(2).all(|w| w[0] < w[1]), "{along:?}");
    assert!(along[0] < 0.0 && along[0] > -1e-8);
    assert!((along[4] - 0.7).abs() < 1e-12);
    for off in [1.0, -2.0, 4.0] {
        let a = super::solid::along_arc(wrapped(off), 2.8, 0.7);
        assert!(!(-1e-8..=0.7 + 1e-8).contains(&a), "{off} reads {a}");
    }
}

/// One face of `surface` bounded by `sides`, each a degree 1 to 3 spline
/// given by its poles and running on from the last, or a straight edge where
/// its index is in `lines`.
fn spline_bounded_face(
    surface: NurbsSurface,
    sides: &[Vec<Point3>],
    lines: &[usize],
) -> (
    Topology,
    brepkit_topology::face::FaceId,
    brepkit_topology::solid::SolidId,
) {
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let mut topo = Topology::new();
    let corners: Vec<_> = sides
        .iter()
        .map(|poles| topo.add_vertex(Vertex::new(poles[0], 1e-7)))
        .collect();
    let edges: Vec<OrientedEdge> = sides
        .iter()
        .enumerate()
        .map(|(k, poles)| {
            let degree = poles.len() - 1;
            let mut knots = vec![0.0; degree + 1];
            knots.extend(vec![1.0; degree + 1]);
            let curve = if lines.contains(&k) {
                EdgeCurve::Line
            } else {
                EdgeCurve::NurbsCurve(
                    NurbsCurve::new(degree, knots, poles.clone(), vec![1.0; poles.len()]).unwrap(),
                )
            };
            let edge = Edge::new(corners[k], corners[(k + 1) % corners.len()], curve);
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface)));
    let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
    let solid = topo.add_solid(Solid::new(shell, vec![]));
    (topo, face, solid)
}

/// The face S(u, v) = (u, v - u^2, 0) over the trapezoid (0, 0), (1, 0),
/// (0.8, 0.12), (0.1, 0.12), its long sides straight in space: the long
/// sides' chords cross in (u, v), at u = 0.4. One long side is a straight
/// spline, a straight edge, or a spline that bends 6e-4 to either side of its
/// chord and crosses it at its middle: no chord sags at its middle. A
/// straight edge's line in (u, v) runs as far off it as the spline's: halving
/// the spline alone leaves the crossing. After the chord split, the outline's
/// chords in (u, v) cross nowhere.
#[test]
fn chords_of_straight_or_inflected_sides_that_cross_in_uv_are_split() {
    let p = Point3::new;
    let surface = NurbsSurface::new(
        2,
        1,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![p(0.0, 0.0, 0.0), p(0.0, 1.0, 0.0)],
            vec![p(0.5, 0.0, 0.0), p(0.5, 1.0, 0.0)],
            vec![p(1.0, -1.0, 0.0), p(1.0, 0.0, 0.0)],
        ],
        vec![vec![1.0; 2]; 3],
    )
    .unwrap();
    let corners = [
        p(0.0, 0.0, 0.0),
        p(1.0, 0.0, 0.0),
        p(0.8, 0.12, 0.0),
        p(0.1, 0.12, 0.0),
    ];
    let inflected = vec![
        corners[0],
        p(1.0 / 3.0, 0.002, 0.0),
        p(2.0 / 3.0, -0.002, 0.0),
        corners[1],
    ];
    for (bottom, lines) in [
        (vec![corners[0], corners[1]], vec![]),
        (vec![corners[0], corners[1]], vec![0]),
        (inflected, vec![]),
    ] {
        let sides = vec![
            bottom.clone(),
            vec![corners[1], corners[2]],
            vec![corners[2], corners[3]],
            vec![corners[3], corners[0]],
        ];
        let (topo, face, _) = spline_bounded_face(surface.clone(), &sides, &lines);
        let on_face = FaceSurface::Nurbs(surface.clone());
        for deflection in [0.5, 0.1] {
            let wire = topo.wire(topo.face(face).unwrap().outer_wire()).unwrap();
            let mut edge_points = DetHashMap::default();
            let mut params = DetHashMap::default();
            for oe in wire.edges() {
                let (points, ts) = super::edge_sampling::sample_edge_with_params(
                    &topo,
                    topo.edge(oe.edge()).unwrap(),
                    deflection,
                    brepkit_math::chord::DEFAULT_ANGULAR_TOL,
                    false,
                )
                .unwrap();
                edge_points.insert(oe.edge().index(), points);
                if let Some(ts) = ts {
                    params.insert(oe.edge().index(), ts);
                }
            }
            assert_eq!(edge_points[&wire.edges()[0].edge().index()].len(), 2);
            super::solid::split_crossing_spline_chords(
                &topo,
                &[face],
                &mut edge_points,
                params,
                deflection,
            )
            .unwrap();
            let outline: Vec<(f64, f64)> = wire
                .edges()
                .iter()
                .flat_map(|oe| {
                    let points = &edge_points[&oe.edge().index()];
                    points[..points.len() - 1].to_vec()
                })
                .map(|q| on_face.project_point(q).unwrap())
                .collect();
            let n = outline.len();
            let orient = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| {
                (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
            };
            for i in 0..n {
                for j in i + 2..n {
                    if (j + 1) % n == i {
                        continue;
                    }
                    let (a, b) = (outline[i], outline[(i + 1) % n]);
                    let (c, d) = (outline[j], outline[(j + 1) % n]);
                    assert!(
                        orient(a, b, c) * orient(a, b, d) >= 0.0
                            || orient(c, d, a) * orient(c, d, b) >= 0.0,
                        "{} poles, lines {lines:?}, deflection {deflection}: chords {i} and {j} cross in {outline:?}",
                        bottom.len()
                    );
                }
            }
        }
    }
}

/// A straight spline whose parameter runs as t^3 along it, C(t) = (100 t^3,
/// 0, 0), bounding a face of S(u, v) = (100 u, v, 0): its chord's middle in
/// (u, v) is (50, 0, 0), on the edge, though the curve's middle by parameter
/// is (12.5, 0, 0). The edge keeps its two ends.
#[test]
fn a_straight_spline_with_an_uneven_parameter_keeps_its_ends() {
    let p = Point3::new;
    let surface = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![p(0.0, 0.0, 0.0), p(0.0, 1.0, 0.0)],
            vec![p(100.0, 0.0, 0.0), p(100.0, 1.0, 0.0)],
        ],
        vec![vec![1.0; 2]; 2],
    )
    .unwrap();
    let sides = vec![
        vec![
            p(0.0, 0.0, 0.0),
            p(0.0, 0.0, 0.0),
            p(0.0, 0.0, 0.0),
            p(100.0, 0.0, 0.0),
        ],
        vec![p(100.0, 0.0, 0.0), p(100.0, 1.0, 0.0)],
        vec![p(100.0, 1.0, 0.0), p(0.0, 1.0, 0.0)],
        vec![p(0.0, 1.0, 0.0), p(0.0, 0.0, 0.0)],
    ];
    let (topo, _, solid) = spline_bounded_face(surface, &sides, &[]);
    for deflection in [0.5, 0.01] {
        let mesh = tessellate_solid(&topo, solid, deflection).unwrap();
        let on_edge = mesh
            .positions
            .iter()
            .filter(|q| q.y().abs() < 1e-12)
            .count();
        assert_eq!(on_edge, 2, "deflection {deflection}");
    }
}

/// A plane face's outline runs along y = 0 from (0, 0) to (1, 0), then doubles
/// back to (0.4, 0): the two straight edges overlap from x = 0.4 to 1. Across
/// the first edge lies the face of S(u, v) = (u, v - u^2, 0), where that edge's
/// line in (u, v) runs 0.25 off it: the chord split halves the first edge at
/// (0.5, 0), inside the overlap, and nothing halves the second. The second
/// edge takes the new sample too, or the plane face's mesh has a T there.
#[test]
fn an_edge_doubling_back_over_a_split_straight_edge_takes_its_samples() {
    let p = Point3::new;
    let mut topo = Topology::new();
    let points = [
        p(0.0, 0.0, 0.0),
        p(1.0, 0.0, 0.0),
        p(0.4, 0.0, 0.0),
        p(0.4, -0.3, 0.0),
        p(0.0, -0.3, 0.0),
        p(0.8, 0.12, 0.0),
        p(0.1, 0.12, 0.0),
    ];
    let v = points.map(|q| topo.add_vertex(Vertex::new(q, 1e-7)));
    let mut line = |a: usize, b: usize| topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Line));
    let (first, second) = (line(0, 1), line(1, 2));
    let plane_sides = [first, second, line(2, 3), line(3, 4), line(4, 0)];
    let spline_sides = [first, line(1, 5), line(5, 6), line(6, 0)];
    let mut face = |edges: &[brepkit_topology::edge::EdgeId], surface: FaceSurface| {
        let wire = Wire::new(
            edges.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
            true,
        )
        .unwrap();
        let wire = topo.add_wire(wire);
        topo.add_face(Face::new(wire, vec![], surface))
    };
    let plane = face(
        &plane_sides,
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, -1.0),
            d: 0.0,
        },
    );
    let skewed = NurbsSurface::new(
        2,
        1,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        vec![
            vec![p(0.0, 0.0, 0.0), p(0.0, 1.0, 0.0)],
            vec![p(0.5, 0.0, 0.0), p(0.5, 1.0, 0.0)],
            vec![p(1.0, -1.0, 0.0), p(1.0, 0.0, 0.0)],
        ],
        vec![vec![1.0; 2]; 3],
    )
    .unwrap();
    let spline_face = face(&spline_sides, FaceSurface::Nurbs(skewed));
    let mut edge_points = DetHashMap::default();
    for &edge in plane_sides.iter().chain(&spline_sides) {
        let (points, _) = super::edge_sampling::sample_edge_with_params(
            &topo,
            topo.edge(edge).unwrap(),
            0.1,
            brepkit_math::chord::DEFAULT_ANGULAR_TOL,
            false,
        )
        .unwrap();
        edge_points.insert(edge.index(), points);
    }
    super::solid::split_chords_and_share(
        &topo,
        &[plane, spline_face],
        &mut edge_points,
        DetHashMap::default(),
        0.1,
    )
    .unwrap();
    let middle = p(0.5, 0.0, 0.0);
    let has = |edge: brepkit_topology::edge::EdgeId| {
        edge_points[&edge.index()]
            .iter()
            .any(|&q| (q - middle).length() < 1e-12)
    };
    assert!(has(first), "{:?}", edge_points[&first.index()]);
    assert!(has(second), "{:?}", edge_points[&second.index()]);
}

/// The face S(u, v) = (u, v - u^2, 0) over the trapezoid (0, 0), (1, 0),
/// (0.8, 0.12), (0.1, 0.12), of area 0.102, the only face of its shell. The
/// face and the solid mesh it whole and unfolded at every deflection, upright,
/// turned and mirrored: the weld leaves the shell's own rim alone, though the
/// rim's sides lie nearer than the weld reaches at a coarse deflection.
#[test]
fn a_flat_spline_face_in_a_skewed_parameter_space_meshes_whole() {
    use brepkit_math::mat::Mat4;

    let p = Point3::new;
    let poses = [
        Mat4::identity(),
        Mat4::translation(3.0, -2.0, 5.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(0.4),
        Mat4::scale(-1.0, 1.0, 1.0) * Mat4::rotation_y(1.1),
    ];
    for pose in poses {
        let q = |x: f64, y: f64| pose.mul_point(p(x, y, 0.0));
        let surface = NurbsSurface::new(
            2,
            1,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                vec![q(0.0, 0.0), q(0.0, 1.0)],
                vec![q(0.5, 0.0), q(0.5, 1.0)],
                vec![q(1.0, -1.0), q(1.0, 0.0)],
            ],
            vec![vec![1.0; 2]; 3],
        )
        .unwrap();
        let corners = [q(0.0, 0.0), q(1.0, 0.0), q(0.8, 0.12), q(0.1, 0.12)];
        let sides: Vec<Vec<Point3>> = (0..4)
            .map(|k| vec![corners[k], corners[(k + 1) % 4]])
            .collect();
        let (topo, face, solid) = spline_bounded_face(surface, &sides, &[]);
        for deflection in [0.5, 0.1, 0.01, 0.001] {
            for (what, mesh) in [
                ("solid", tessellate_solid(&topo, solid, deflection).unwrap()),
                ("face", tessellate(&topo, face, deflection).unwrap()),
            ] {
                let mut area = 0.0;
                let mut vector_area = Vec3::new(0.0, 0.0, 0.0);
                for t in mesh.indices.chunks_exact(3) {
                    let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
                    let n = (b - a).cross(c - a);
                    area += n.length() / 2.0;
                    vector_area += n * 0.5;
                }
                assert!(
                    (area - 0.102).abs() < 1e-9 && (vector_area.length() - 0.102).abs() < 1e-9,
                    "{what} at {deflection} in {pose:?}: {} triangles, area {area}, vector area {}",
                    mesh.indices.len() / 3,
                    vector_area.length()
                );
            }
        }
    }
}

/// Two rectangles side by side in z = 0, each the only user of its own
/// edges, the second's left side 6e-8 to the right of the first's right
/// side: the sides' samples round to different cells of the merge grid, so
/// the two faces meet across a crack the size of the gap. The weld closes
/// that crack, a join between two faces, and leaves each rectangle's own rim
/// as it is, though at 0.12 high the rectangles are narrower than its reach:
/// each corner of the join welds to the corner beside it across the crack,
/// and the corners above or below stay apart.
#[test]
fn a_join_held_by_two_edges_is_welded_across_the_merge_grid() {
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let p = Point3::new;
    let mut topo = Topology::new();
    let square = |topo: &mut Topology, corners: [Point3; 4]| {
        let v = corners.map(|q| topo.add_vertex(Vertex::new(q, 1e-7)));
        let edges = (0..4)
            .map(|k| {
                let edge = Edge::new(v[k], v[(k + 1) % 4], EdgeCurve::Line);
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ))
    };
    let x = 1.0 + 6e-8;
    let mut solids = Vec::new();
    for h in [1.0, 0.12] {
        let left = square(
            &mut topo,
            [
                p(0.0, 0.0, 0.0),
                p(1.0, 0.0, 0.0),
                p(1.0, h, 0.0),
                p(0.0, h, 0.0),
            ],
        );
        let right = square(
            &mut topo,
            [
                p(x, 0.0, 0.0),
                p(2.0, 0.0, 0.0),
                p(2.0, h, 0.0),
                p(x, h, 0.0),
            ],
        );
        let shell = topo.add_shell(Shell::new(vec![left, right]).unwrap());
        solids.push((h, topo.add_solid(Solid::new(shell, vec![]))));
    }
    for (h, solid) in solids {
        for deflection in [0.5, 0.1] {
            let mesh = tessellate_solid(&topo, solid, deflection).unwrap();
            let area: f64 = mesh
                .indices
                .chunks_exact(3)
                .map(|t| {
                    let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
                    (b - a).cross(c - a).length() / 2.0
                })
                .sum();
            let what = format!("height {h}, deflection {deflection}");
            assert_eq!(mesh.indices.len(), 12, "{what}");
            assert!((area - 2.0 * h).abs() < 1e-6, "{what}: area {area}");
            assert_eq!(boundary_edge_count(&mesh), 6, "{what}");
            assert_eq!(non_manifold_edge_count(&mesh), 0, "{what}");
        }
    }
}

/// A half disc of radius 1 and a half ring from radius 1 + 3e-7 to 2, in
/// z = 0, each the only user of its own edges: the two arcs stand 3e-7
/// apart, so their samples round to different cells of the merge grid. At
/// deflection 0.5 the weld reaches past several samples of each arc. Each
/// sample of one arc welds to the sample beside it on the other: the join
/// keeps no crack, and neither face loses area to the weld.
#[test]
fn a_dense_join_held_by_two_arcs_welds_sample_to_sample() {
    use brepkit_math::curves::Circle3D;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let p = Point3::new;
    let r = 1.0 + 3e-7;
    let mut topo = Topology::new();
    let v = [
        p(1.0, 0.0, 0.0),
        p(-1.0, 0.0, 0.0),
        p(r, 0.0, 0.0),
        p(2.0, 0.0, 0.0),
        p(-2.0, 0.0, 0.0),
        p(-r, 0.0, 0.0),
    ]
    .map(|q| topo.add_vertex(Vertex::new(q, 1e-7)));
    let arc = |radius: f64| {
        EdgeCurve::Circle(
            Circle3D::new(p(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), radius).unwrap(),
        )
    };
    let mut edge =
        |a: usize, b: usize, curve: EdgeCurve| topo.add_edge(Edge::new(v[a], v[b], curve));
    let disc_arc = edge(0, 1, arc(1.0));
    let diameter = edge(1, 0, EdgeCurve::Line);
    let right = edge(2, 3, EdgeCurve::Line);
    let outer = edge(3, 4, arc(2.0));
    let left = edge(4, 5, EdgeCurve::Line);
    let ring_arc = edge(2, 5, arc(r));
    let mut face = |edges: &[(brepkit_topology::edge::EdgeId, bool)]| {
        let wire = Wire::new(
            edges
                .iter()
                .map(|&(e, forward)| OrientedEdge::new(e, forward))
                .collect(),
            true,
        )
        .unwrap();
        let wire = topo.add_wire(wire);
        topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ))
    };
    let disc = face(&[(disc_arc, true), (diameter, true)]);
    let ring = face(&[
        (right, true),
        (outer, true),
        (left, true),
        (ring_arc, false),
    ]);
    let shell = topo.add_shell(Shell::new(vec![disc, ring]).unwrap());
    let solid = topo.add_solid(Solid::new(shell, vec![]));
    let area = |mesh: &TriangleMesh| -> f64 {
        mesh.indices
            .chunks_exact(3)
            .map(|t| {
                let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
                (b - a).cross(c - a).length() / 2.0
            })
            .sum()
    };
    for deflection in [0.5, 0.1] {
        let mesh = tessellate_solid(&topo, solid, deflection).unwrap();
        let alone = area(&tessellate(&topo, disc, deflection).unwrap())
            + area(&tessellate(&topo, ring, deflection).unwrap());
        assert!(
            (area(&mesh) - alone).abs() < 1e-5,
            "deflection {deflection}: area {} against {alone}",
            area(&mesh)
        );
        assert_eq!(non_manifold_edge_count(&mesh), 0, "deflection {deflection}");
        let directed: DetHashSet<(u32, u32)> = mesh
            .indices
            .chunks_exact(3)
            .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
            .collect();
        for &(a, b) in &directed {
            if directed.contains(&(b, a)) {
                continue;
            }
            let middle = (mesh.positions[a as usize] - p(0.0, 0.0, 0.0)
                + (mesh.positions[b as usize] - p(0.0, 0.0, 0.0)))
                * 0.5;
            assert!(
                (middle.length() - 1.0).abs() > 0.05,
                "deflection {deflection}: an open edge along the join at {middle:?}"
            );
        }
    }
}

/// How near a triangle comes to `p`: the distance from `p` to the nearest
/// point of the triangle `a`, `b`, `c`.
fn triangle_distance(p: Point3, a: Point3, b: Point3, c: Point3) -> f64 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length();
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return (p - (a + ab * (d1 / (d1 - d3)))).length();
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return (p - (a + ac * (d2 / (d2 - d6)))).length();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length();
    }
    let total = va + vb + vc;
    (p - (a + ab * (vb / total) + ac * (vc / total))).length()
}

/// A sphere's octant as the only face of its shell, bounded by three
/// quarter circles, upright, turned and mirrored, at the fillet gate's
/// deflection and angle and at a coarse one: its rims hold `n` segments
/// each, and the face meshes in rows between them, at least `n * n`
/// triangles, no angle of which is under 20 degrees. Every triangle faces
/// out of the sphere and stands off it by no more than the deflection, no
/// edge turns by more than `SQRT_2` times the angle, and the mesh's area
/// lies between the octant's and the octant's shrunk by the deflection.
#[test]
fn a_spherical_octant_meshes_in_rows_between_its_rims() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::mat::Mat4;
    use brepkit_math::surfaces::SphericalSurface;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let r = 2.0;
    let center = Point3::new(1.0, -2.0, 0.5);
    let poses = [
        Mat4::identity(),
        Mat4::rotation_x(0.7) * Mat4::rotation_z(0.4),
        Mat4::scale(-1.0, 1.0, 1.0) * Mat4::rotation_y(1.1),
    ];
    for pose in poses {
        let turn = |v: Vec3| {
            let p = pose.mul_point(Point3::new(v.x(), v.y(), v.z()));
            let o = pose.mul_point(Point3::new(0.0, 0.0, 0.0));
            p - o
        };
        let mut axes = [
            turn(Vec3::new(1.0, 0.0, 0.0)),
            turn(Vec3::new(0.0, 1.0, 0.0)),
            turn(Vec3::new(0.0, 0.0, 1.0)),
        ];
        // The wire runs counterclockwise about the outward normal.
        if axes[0].cross(axes[1]).dot(axes[2]) < 0.0 {
            axes.swap(1, 2);
        }
        let mut topo = Topology::new();
        let corners = axes.map(|a| topo.add_vertex(Vertex::new(center + a * r, 1e-7)));
        let edges: Vec<OrientedEdge> = (0..3)
            .map(|k| {
                let (a, b) = (axes[k], axes[(k + 1) % 3]);
                let circle = Circle3D::new(center, a.cross(b), r).unwrap();
                let edge = Edge::new(corners[k], corners[(k + 1) % 3], EdgeCurve::Circle(circle));
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let sphere = SphericalSurface::new(center, r).unwrap();
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Sphere(sphere)));
        let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
        let solid = topo.add_solid(Solid::new(shell, vec![]));
        let octant = std::f64::consts::PI * r * r / 2.0;
        for (deflection, angle) in [(0.5, 0.35), (0.1, 10f64.to_radians())] {
            let mesh = tessellate_solid_with_tolerance(&topo, solid, deflection, angle).unwrap();
            let what = format!("{pose:?} at {deflection}");
            let rim = boundary_edge_count(&mesh);
            assert_eq!(rim % 3, 0, "{what}: {rim} rim edges");
            let n = rim / 3;
            assert!(mesh.indices.len() / 3 >= n * n, "{what}");
            let mut area = 0.0;
            for t in mesh.indices.chunks_exact(3) {
                let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
                for (p, q, w) in [(a, b, c), (b, c, a), (c, a, b)] {
                    let turn = (p - center).dot(q - center) / (r * r);
                    assert!(
                        turn.clamp(-1.0, 1.0).acos() <= std::f64::consts::SQRT_2 * angle + 1e-9,
                        "{what}: a long edge"
                    );
                    let corner = (q - p).dot(w - p) / ((q - p).length() * (w - p).length());
                    assert!(corner.acos() >= 20f64.to_radians(), "{what}: a sliver");
                }
                let normal = (b - a).cross(c - a);
                let middle = a + ((b - a) + (c - a)) * (1.0 / 3.0);
                assert!(
                    normal.dot(middle - center) > 0.0,
                    "{what}: a triangle faces in"
                );
                let sag = r - triangle_distance(center, a, b, c);
                assert!(sag <= deflection, "{what}: sag {sag}");
                area += normal.length() / 2.0;
            }
            let shrunk = octant * (1.0 - deflection / r).powi(2);
            assert!(
                area <= octant && area >= shrunk,
                "{what}: area {area} of {octant}"
            );
        }
    }
}

/// A 20 box with its 12 edges filleted at r = 1 has a spherical octant at
/// each corner. Upright, turned and mirrored, the solid's mesh is closed,
/// and on each corner every triangle faces out of its sphere and stands off
/// it by no more than the deflection. At the fillet gate's deflection and
/// angle and at a coarse one, the corners mesh in rows, no angle of a
/// triangle under 20 degrees.
#[test]
fn the_corners_of_a_filleted_box_mesh_within_the_deflection() {
    use brepkit_math::mat::Mat4;

    let poses = [
        None,
        Some(Mat4::translation(0.3, -0.2, 0.7) * Mat4::rotation_x(0.7) * Mat4::rotation_z(0.4)),
        Some(Mat4::scale(-1.0, 1.0, 1.0) * Mat4::rotation_y(1.1)),
    ];
    for pose in poses {
        let mut topo = Topology::new();
        let b = crate::primitives::make_box(&mut topo, 20.0, 20.0, 20.0).unwrap();
        let edges = brepkit_topology::explorer::solid_edges(&topo, b).unwrap();
        let solid = crate::blend_ops::fillet_v2(&mut topo, b, &edges, 1.0)
            .unwrap()
            .solid;
        if let Some(m) = pose {
            crate::transform::transform_solid(&mut topo, solid, &m).unwrap();
        }
        let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
        for (deflection, angle) in [(0.1, 10f64.to_radians()), (0.5, 0.35), (0.01, 0.2)] {
            let (mesh, offsets) =
                tessellate_solid_grouped_with_tolerance(&topo, solid, deflection, angle).unwrap();
            let what = format!("{pose:?} at {deflection}");
            assert_eq!(boundary_edge_count(&mesh), 0, "{what}");
            assert_eq!(non_manifold_edge_count(&mesh), 0, "{what}");
            let mut corners = 0;
            for (i, &f) in faces.iter().enumerate() {
                let face = topo.face(f).unwrap();
                let FaceSurface::Sphere(sphere) = face.surface() else {
                    continue;
                };
                corners += 1;
                let (center, r) = (sphere.center(), sphere.radius());
                let sense = if face.is_reversed() { -1.0 } else { 1.0 };
                let tris = &mesh.indices[offsets[i] as usize..offsets[i + 1] as usize];
                assert!(!tris.is_empty(), "{what}: an empty corner");
                for t in tris.chunks_exact(3) {
                    let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
                    let normal = (b - a).cross(c - a);
                    let middle = a + ((b - a) + (c - a)) * (1.0 / 3.0);
                    assert!(
                        sense * normal.dot(middle - center) > 0.0,
                        "{what}: a triangle faces in"
                    );
                    let sag = r - triangle_distance(center, a, b, c);
                    assert!(sag <= deflection, "{what}: sag {sag}");
                    if deflection >= 0.1 {
                        for (p, q, w) in [(a, b, c), (b, c, a), (c, a, b)] {
                            let corner = (q - p).dot(w - p) / ((q - p).length() * (w - p).length());
                            assert!(corner.acos() >= 20f64.to_radians(), "{what}: a sliver");
                        }
                    }
                }
            }
            assert_eq!(corners, 8, "{what}");
        }
    }
}

/// A quarter of a cylinder's wall as the only face of its shell, bounded by
/// two arcs and two straight sides along the axis, upright, turned and
/// mirrored: the face meshes as one strip between the arcs, one triangle
/// for each segment of either arc. Every triangle faces out of the
/// cylinder, and no point of it lies further inside than the deflection.
#[test]
fn a_quarter_cylinder_wall_meshes_as_one_strip_between_its_arcs() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::mat::Mat4;
    use brepkit_math::surfaces::CylindricalSurface;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let (r, h) = (2.0, 5.0);
    let origin = Point3::new(1.0, -2.0, 0.5);
    let poses = [
        Mat4::identity(),
        Mat4::rotation_x(0.7) * Mat4::rotation_z(0.4),
        Mat4::scale(-1.0, 1.0, 1.0) * Mat4::rotation_y(1.1),
    ];
    for pose in poses {
        let turn = |v: Vec3| {
            let p = pose.mul_point(Point3::new(v.x(), v.y(), v.z()));
            p - pose.mul_point(Point3::new(0.0, 0.0, 0.0))
        };
        let (x, y, axis) = (
            turn(Vec3::new(1.0, 0.0, 0.0)),
            turn(Vec3::new(0.0, 1.0, 0.0)),
            turn(Vec3::new(0.0, 0.0, 1.0)),
        );
        let mut topo = Topology::new();
        let corners = [
            origin + x * r,
            origin + y * r,
            origin + y * r + axis * h,
            origin + x * r + axis * h,
        ]
        .map(|q| topo.add_vertex(Vertex::new(q, 1e-7)));
        let arc =
            |z: f64| EdgeCurve::Circle(Circle3D::new(origin + axis * z, x.cross(y), r).unwrap());
        let mut edge = |a: usize, b: usize, curve: EdgeCurve| {
            topo.add_edge(Edge::new(corners[a], corners[b], curve))
        };
        let low = edge(0, 1, arc(0.0));
        let side = edge(1, 2, EdgeCurve::Line);
        let high = edge(3, 2, arc(h));
        let back = edge(3, 0, EdgeCurve::Line);
        let wire = Wire::new(
            vec![
                OrientedEdge::new(low, true),
                OrientedEdge::new(side, true),
                OrientedEdge::new(high, false),
                OrientedEdge::new(back, true),
            ],
            true,
        )
        .unwrap();
        let wire = topo.add_wire(wire);
        let surface = CylindricalSurface::new(origin, axis, r).unwrap();
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(surface)));
        let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
        let solid = topo.add_solid(Solid::new(shell, vec![]));
        for (deflection, angle) in [(0.5, 0.35), (0.1, 10f64.to_radians()), (0.01, 0.2)] {
            let mesh = tessellate_solid_with_tolerance(&topo, solid, deflection, angle).unwrap();
            let what = format!("{pose:?} at {deflection}");
            let rim = boundary_edge_count(&mesh);
            assert_eq!(mesh.indices.len() / 3, rim - 2, "{what}");
            for t in mesh.indices.chunks_exact(3) {
                let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
                let off_axis = |p: Point3| {
                    let d = p - origin;
                    d - axis * d.dot(axis)
                };
                let middle = a + ((b - a) + (c - a)) * (1.0 / 3.0);
                assert!(
                    (b - a).cross(c - a).dot(off_axis(middle)) > 0.0,
                    "{what}: faces in"
                );
                for i in 0..=10 {
                    for j in 0..=10 - i {
                        let p =
                            a + (b - a) * (f64::from(i) / 10.0) + (c - a) * (f64::from(j) / 10.0);
                        let inside = r - off_axis(p).length();
                        assert!(inside <= deflection, "{what}: {inside} inside");
                    }
                }
            }
        }
    }
}

/// A cylinder wall of radius 1 as the only face of its shell, between two
/// arcs `span` round the axis and `height` apart, joined by two straight
/// sides.
fn cylinder_wall(span: f64, height: f64) -> (Topology, brepkit_topology::solid::SolidId) {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::CylindricalSurface;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let p = Point3::new;
    let z = Vec3::new(0.0, 0.0, 1.0);
    let mut topo = Topology::new();
    let (c, s) = (span.cos(), span.sin());
    let corners = [
        p(1.0, 0.0, 0.0),
        p(c, s, 0.0),
        p(c, s, height),
        p(1.0, 0.0, height),
    ]
    .map(|q| topo.add_vertex(Vertex::new(q, 1e-7)));
    let arc = |h: f64| EdgeCurve::Circle(Circle3D::new(p(0.0, 0.0, h), z, 1.0).unwrap());
    let mut edge = |a: usize, b: usize, curve: EdgeCurve| {
        topo.add_edge(Edge::new(corners[a], corners[b], curve))
    };
    let low = edge(0, 1, arc(0.0));
    let side = edge(1, 2, EdgeCurve::Line);
    let high = edge(3, 2, arc(height));
    let back = edge(3, 0, EdgeCurve::Line);
    let wire = Wire::new(
        vec![
            OrientedEdge::new(low, true),
            OrientedEdge::new(side, true),
            OrientedEdge::new(high, false),
            OrientedEdge::new(back, true),
        ],
        true,
    )
    .unwrap();
    let wire = topo.add_wire(wire);
    let surface = CylindricalSurface::new(p(0.0, 0.0, 0.0), z, 1.0).unwrap();
    let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(surface)));
    let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
    let solid = topo.add_solid(Solid::new(shell, vec![]));
    (topo, solid)
}

/// Walls 1e9 tall, where the arcs' distance along the axis drowns their
/// distance across it: a quarter wall at deflection 0.5 and 10 degrees, and
/// a wall round 270 degrees at deflection 0.9 with no angle limit. The arc
/// of the turn each triangle spans holds no more than `SQRT_2` times the
/// angle, and no point of a triangle lies further inside the wall than the
/// deflection.
#[test]
fn a_tall_cylinder_wall_keeps_its_triangles_within_the_tolerances() {
    use std::f64::consts::{FRAC_PI_2, SQRT_2, TAU};

    for (span, deflection, angle) in [
        (FRAC_PI_2, 0.5, 10f64.to_radians()),
        (1.5 * std::f64::consts::PI, 0.9, 0.0),
    ] {
        let (topo, solid) = cylinder_wall(span, 1e9);
        let mesh = tessellate_solid_with_tolerance(&topo, solid, deflection, angle).unwrap();
        assert!(!mesh.indices.is_empty());
        let what = format!("span {span}");
        for t in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
            if angle > 0.0 {
                let mut turns = [a, b, c].map(|q| q.y().atan2(q.x()).rem_euclid(TAU));
                turns.sort_by(f64::total_cmp);
                let widest = (turns[1] - turns[0])
                    .max(turns[2] - turns[1])
                    .max(TAU - (turns[2] - turns[0]));
                assert!(TAU - widest <= SQRT_2 * angle + 1e-9, "{what}: {turns:?}");
            }
            for i in 0..=10 {
                for j in 0..=10 - i {
                    let q = a + (b - a) * (f64::from(i) / 10.0) + (c - a) * (f64::from(j) / 10.0);
                    let inside = 1.0 - q.x().hypot(q.y());
                    assert!(inside <= deflection + 1e-9, "{what}: {inside} inside");
                }
            }
        }
    }
}

/// A unit sphere's face below z = 0.5, bounded by the circle there in three
/// arcs, its wire counterclockwise about the outward normal round the face:
/// the arcs close a small cap above the circle in their hemisphere, which is
/// not the face. Facing out of the sphere or into it, the face meshes below
/// the circle, with the area of that zone within the deflection.
#[test]
fn a_sphere_zone_bounded_by_three_arcs_meshes_on_its_own_side() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::SphericalSurface;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let p = Point3::new;
    let rho = 0.75f64.sqrt();
    let mut topo = Topology::new();
    // Clockwise about +z, so counterclockwise about the zone's outward
    // normal seen from below.
    let corners = [0.0, -1.0, -2.0].map(|k: f64| {
        let a = k * std::f64::consts::TAU / 3.0;
        topo.add_vertex(Vertex::new(p(rho * a.cos(), rho * a.sin(), 0.5), 1e-7))
    });
    let circle = Circle3D::new(p(0.0, 0.0, 0.5), Vec3::new(0.0, 0.0, -1.0), rho).unwrap();
    let edges: Vec<OrientedEdge> = (0..3)
        .map(|k| {
            let edge = Edge::new(
                corners[k],
                corners[(k + 1) % 3],
                EdgeCurve::Circle(circle.clone()),
            );
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let sphere = SphericalSurface::new(p(0.0, 0.0, 0.0), 1.0).unwrap();
    let zone = 2.0 * std::f64::consts::PI * 1.5;
    let mut solids = Vec::new();
    for reversed in [false, true] {
        let mut face = Face::new(wire, vec![], FaceSurface::Sphere(sphere.clone()));
        face.set_reversed(reversed);
        let face = topo.add_face(face);
        let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
        solids.push(topo.add_solid(Solid::new(shell, vec![])));
    }
    for (solid, (deflection, angle)) in solids
        .into_iter()
        .flat_map(|solid| [(solid, (0.5, 1.0)), (solid, (0.1, 10f64.to_radians()))])
    {
        let mesh = tessellate_solid_with_tolerance(&topo, solid, deflection, angle).unwrap();
        let mut area = 0.0;
        for t in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
            let middle = a + ((b - a) + (c - a)) * (1.0 / 3.0);
            assert!(
                middle.z() <= 0.5 + 1e-9,
                "at {deflection}: a triangle above the rim"
            );
            area += (b - a).cross(c - a).length() / 2.0;
        }
        let shrunk = zone * (1.0 - deflection).powi(2);
        assert!(
            area <= zone && area >= shrunk,
            "at {deflection}: area {area} of {zone}"
        );
    }
}

/// A curve reads as one straight segment only when it is one: degree 1 with
/// two control points. Control points along a line far longer than their
/// offsets from it, as of a turn round a thin cylinder rising far, do not
/// make a segment.
#[test]
fn only_a_one_segment_curve_reads_as_straight() {
    use brepkit_math::nurbs::curve::NurbsCurve;

    let p = Point3::new;
    let segment = NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![p(0.0, 0.0, 0.0), p(0.0, 0.0, 18.0)],
        vec![1.0, 1.0],
    )
    .unwrap();
    assert!(super::nurbs::runs_straight(&segment));
    let r = 0.001;
    let turn = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        vec![
            p(r, 0.0, 0.0),
            p(r, r, 2.5e9),
            p(-r, r, 5e9),
            p(-r, -r, 7.5e9),
            p(r, -r, 1e10),
        ],
        vec![1.0, 0.7, 1.0, 0.7, 1.0],
    )
    .unwrap();
    assert!(!super::nurbs::runs_straight(&turn));
}

/// A unit sphere's patch from the pole down to the equator between two
/// meridians 4 degrees apart, the only face of its shell: its long sides
/// hold some 45 segments each and its base 2. The patch meshes closed in
/// no more than four triangles for each segment of a long side, with no
/// edge turning by more than `SQRT_2` times the angle. Rows as long as its
/// sides would take the square of a side's segments.
#[test]
fn a_narrow_sphere_patch_takes_triangles_for_its_area() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::SphericalSurface;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let p = Point3::new;
    let o = p(0.0, 0.0, 0.0);
    let gap = 4f64.to_radians();
    let mut topo = Topology::new();
    let corners = [
        p(0.0, 0.0, 1.0),
        p(1.0, 0.0, 0.0),
        p(gap.cos(), gap.sin(), 0.0),
    ]
    .map(|q| topo.add_vertex(Vertex::new(q, 1e-7)));
    let arc = |normal: Vec3| EdgeCurve::Circle(Circle3D::new(o, normal, 1.0).unwrap());
    // A circle runs counterclockwise about its normal, so each normal is
    // the cross product of its arc's start and end.
    let sides = [
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(gap.sin(), -gap.cos(), 0.0),
    ];
    let edges: Vec<OrientedEdge> = (0..3)
        .map(|k| {
            let edge = Edge::new(corners[k], corners[(k + 1) % 3], arc(sides[k]));
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let sphere = SphericalSurface::new(o, 1.0).unwrap();
    let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Sphere(sphere)));
    let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
    let solid = topo.add_solid(Solid::new(shell, vec![]));
    let mesh = tessellate_solid_with_tolerance(&topo, solid, 0.01, 2f64.to_radians()).unwrap();
    let side = boundary_edge_count(&mesh) / 2;
    assert!(side >= 45, "{side}");
    assert_eq!(non_manifold_edge_count(&mesh), 0);
    assert!(
        mesh.indices.len() / 3 <= 4 * side,
        "{} triangles",
        mesh.indices.len() / 3
    );
    let bound = std::f64::consts::SQRT_2 * 2f64.to_radians() + 1e-9;
    for tri in mesh.indices.chunks_exact(3) {
        for k in 0..3 {
            let a = mesh.positions[tri[k] as usize] - o;
            let b = mesh.positions[tri[(k + 1) % 3] as usize] - o;
            let turn = a.cross(b).length().atan2(a.dot(b));
            assert!(
                turn <= bound,
                "an edge turns by {} degrees",
                turn.to_degrees()
            );
        }
    }
}

/// The five poses of the random boolean sweep.
fn sweep_poses() -> [(&'static str, brepkit_math::mat::Mat4); 5] {
    use brepkit_math::mat::Mat4;
    let turn = Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::rotation_y(1.1);
    [
        ("upright", Mat4::identity()),
        ("turned", turn),
        ("mirrored", Mat4::scale(1.0, -1.0, 1.0)),
        ("turned+mirrored", Mat4::scale(1.0, -1.0, 1.0) * turn),
        ("rolled", Mat4::rotation_z(2.0)),
    ]
}

/// A ball of radius `r` at `c`, turned by `spin` about x, then y, then z.
fn spun_ball(topo: &mut Topology, c: [f64; 3], r: f64, spin: [f64; 3]) -> SolidId {
    use brepkit_math::mat::Mat4;
    let s = crate::primitives::make_sphere(topo, r, 32).unwrap();
    let m = Mat4::translation(c[0], c[1], c[2])
        * Mat4::rotation_z(spin[2])
        * Mat4::rotation_y(spin[1])
        * Mat4::rotation_x(spin[0]);
    crate::transform::transform_solid(topo, s, &m).unwrap();
    s
}

/// A rod of radius `r` along `axis` (0 x, 1 y, 2 z) through `pq` (the other
/// two coordinates in cyclic order), from `t0` to `t1`, turned by `spin`
/// about its axis.
fn spun_rod(
    topo: &mut Topology,
    axis: usize,
    pq: (f64, f64),
    r: f64,
    (t0, t1): (f64, f64),
    spin: f64,
) -> SolidId {
    use brepkit_math::mat::Mat4;
    use std::f64::consts::FRAC_PI_2;
    let s = crate::primitives::make_cylinder(topo, r, t1 - t0).unwrap();
    let along_z = Mat4::translation(pq.0, pq.1, t0) * Mat4::rotation_z(spin);
    let m = match axis {
        2 => along_z,
        0 => Mat4::rotation_z(FRAC_PI_2) * Mat4::rotation_x(FRAC_PI_2) * along_z,
        _ => Mat4::rotation_x(-FRAC_PI_2) * Mat4::rotation_z(-FRAC_PI_2) * along_z,
    };
    crate::transform::transform_solid(topo, s, &m).unwrap();
    s
}

/// Checks that each triangle of the solid's mesh faces the way its face
/// does, its normal on the side of the face's outward surface normal at its
/// centroid, and that the two triangles on each edge run it opposite ways.
fn assert_faces_turn_outward(topo: &Topology, solid: SolidId, deflection: f64, name: &str) {
    let (mesh, offsets) = tessellate_solid_grouped_with_tolerance(
        topo,
        solid,
        deflection,
        brepkit_math::chord::DEFAULT_ANGULAR_TOL,
    )
    .unwrap();
    let faces = brepkit_topology::explorer::solid_faces(topo, solid).unwrap();
    for (group, w) in offsets.windows(2).enumerate() {
        let face = topo.face(faces[group]).unwrap();
        let sense = if face.is_reversed() { -1.0 } else { 1.0 };
        for t in (w[0] as usize..w[1] as usize).step_by(3) {
            let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[mesh.indices[t + k] as usize]);
            let normal = (b - a).cross(c - a);
            let centroid = Point3::new(
                (a.x() + b.x() + c.x()) / 3.0,
                (a.y() + b.y() + c.y()) / 3.0,
                (a.z() + b.z() + c.z()) / 3.0,
            );
            let outward = match face.surface() {
                FaceSurface::Plane { normal, .. } => *normal,
                surface => {
                    let (u, v) = surface.project_point(centroid).unwrap();
                    surface.normal(u, v)
                }
            } * sense;
            assert!(
                normal.dot(outward) > 0.0,
                "{name} at {deflection}: a triangle of face {group} ({}) turns inward at {centroid:?}",
                face.surface().type_tag()
            );
        }
    }
    let mut directed: DetHashMap<(u32, u32), usize> = DetHashMap::default();
    for tri in mesh.indices.chunks_exact(3) {
        for k in 0..3 {
            *directed.entry((tri[k], tri[(k + 1) % 3])).or_default() += 1;
        }
    }
    for (&(a, b), &n) in &directed {
        assert!(
            n == 1 && directed.get(&(b, a)) == Some(&1),
            "{name} at {deflection}: edge {a}-{b} runs {n} times one way and {:?} the other",
            directed.get(&(b, a))
        );
    }
}

/// Checks that each curved face of the solid with holes, meshed on its own,
/// turns each triangle the way the face does, and that two triangles on an
/// edge run it opposite ways.
fn assert_holed_faces_alone_turn_outward(
    topo: &Topology,
    solid: SolidId,
    deflection: f64,
    name: &str,
) {
    for face_id in brepkit_topology::explorer::solid_faces(topo, solid).unwrap() {
        let face = topo.face(face_id).unwrap();
        if face.inner_wires().is_empty() || face.surface().is_planar() {
            continue;
        }
        let what = format!(
            "{name} at {deflection}: face {} ({}) alone",
            face_id.index(),
            face.surface().type_tag()
        );
        let mesh = tessellate(topo, face_id, deflection).unwrap();
        assert!(!mesh.indices.is_empty(), "{what}: no triangles");
        let sense = if face.is_reversed() { -1.0 } else { 1.0 };
        let mut directed: DetHashMap<(u32, u32), usize> = DetHashMap::default();
        for tri in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| mesh.positions[i as usize]);
            let centroid = Point3::new(
                (a.x() + b.x() + c.x()) / 3.0,
                (a.y() + b.y() + c.y()) / 3.0,
                (a.z() + b.z() + c.z()) / 3.0,
            );
            let (u, v) = face.surface().project_point(centroid).unwrap();
            let outward = face.surface().normal(u, v) * sense;
            assert!(
                (b - a).cross(c - a).dot(outward) > 0.0,
                "{what}: a triangle turns inward at {centroid:?}"
            );
            for k in 0..3 {
                *directed.entry((tri[k], tri[(k + 1) % 3])).or_default() += 1;
            }
        }
        for (&(a, b), &n) in &directed {
            assert!(
                n == 1 && directed.get(&(b, a)).is_none_or(|&m| m == 1),
                "{what}: edge {a}-{b} runs {n} times one way and {:?} the other",
                directed.get(&(b, a))
            );
        }
    }
}

/// Runs `ops` on `solids` in turn with the mesh fallback off, in each pose,
/// and checks that the result is valid and meshes closed at two deflections,
/// each triangle turned outward, with the mesh's volume near the solid's.
fn assert_chain_meshes_closed(
    build: impl Fn(&mut Topology) -> Vec<SolidId>,
    ops: &[crate::boolean::BooleanOp],
) {
    let opts = crate::boolean::BooleanOptions {
        mesh_fallback: false,
        unify_faces: false,
        ..crate::boolean::BooleanOptions::default()
    };
    for (name, pose) in sweep_poses() {
        let mut topo = Topology::new();
        let solids = build(&mut topo);
        for &s in &solids {
            crate::transform::transform_solid(&mut topo, s, &pose).unwrap();
        }
        let mut result = solids[0];
        for (&op, &tool) in ops.iter().zip(&solids[1..]) {
            result =
                crate::boolean::boolean_with_options(&mut topo, op, result, tool, opts).unwrap();
        }
        let report = crate::validate::validate_solid(&topo, result).unwrap();
        assert!(report.is_valid(), "{name}: {:?}", report.issues);
        let volume = crate::measure::solid_volume(&topo, result, 0.0005).unwrap();
        for deflection in [0.01, 0.05] {
            let mesh = tessellate_solid(&topo, result, deflection).unwrap();
            assert_eq!(
                boundary_edge_count(&mesh),
                0,
                "{name} at {deflection}: open"
            );
            assert_faces_turn_outward(&topo, result, deflection, name);
            assert_holed_faces_alone_turn_outward(&topo, result, deflection, name);
            assert_eq!(
                non_manifold_edge_count(&mesh),
                0,
                "{name} at {deflection}: non-manifold"
            );
            let mesh_volume = signed_volume_raw(&mesh);
            assert!(
                ((mesh_volume - volume) / volume).abs() < 0.03,
                "{name} at {deflection}: mesh volume {mesh_volume} against {volume}"
            );
        }
    }
}

/// A ball less a ball through its top, less a blind rod along x whose
/// footprint reaches past the ball's equator by 5e-4 in latitude: the
/// footprint splits where it crosses the equator, and both hemispheres mesh
/// round their pieces of it, closed and turned outward.
#[test]
fn rod_footprint_past_a_balls_equator_meshes_closed() {
    use crate::boolean::BooleanOp::Cut;
    assert_chain_meshes_closed(
        |topo| {
            vec![
                spun_ball(topo, [0.0; 3], 1.0, [0.278_691, 0.080_613, 5.167_053]),
                spun_ball(
                    topo,
                    [0.005_691, -0.012_501, 0.805_764],
                    0.541_239,
                    [0.259_681, 0.161_073, 1.077_153],
                ),
                spun_rod(
                    topo,
                    0,
                    (0.117_418, 0.033_100),
                    0.202_387,
                    (-0.193_258, 2.0),
                    5.787_331,
                ),
            ]
        },
        &[Cut, Cut],
    );
}

/// The volume of the part of a unit ball at the origin inside a rod along x
/// of radius `rho` round the line through `(0, y0, z0)`, from `x = x0`
/// inside the ball out past it: over the rod's section, the length from
/// `x0` to the sphere, summed by Gauss points across the radius and evenly
/// round the section.
fn ball_held_by_a_rod(rho: f64, y0: f64, z0: f64, x0: f64) -> f64 {
    const ROUND: u32 = 512;
    let step = std::f64::consts::TAU / f64::from(ROUND);
    let mut sum = 0.0;
    for gp in brepkit_math::quadrature::gauss_legendre_points(20) {
        let r = 0.5 * rho * (gp.x + 1.0);
        let weight = 0.5 * rho * gp.w * r * step;
        for k in 0..ROUND {
            let a = step * f64::from(k);
            let (y, z) = (r.madd(a.cos(), y0), r.madd(a.sin(), z0));
            sum += weight * ((1.0 - y * y - z * z).sqrt() - x0);
        }
    }
    sum
}

/// Blind rods along x into an unturned unit ball, each footprint reaching
/// past the equator at its top by `rise` in latitude, as little as 1e-4.
/// The footprint splits where it crosses the equator, so in five poses each
/// cut, intersect and fuse is valid, meshes closed, and holds the volume a
/// quadrature over the rod's section gives. A ray cast reads points in the
/// rod above the equator just inside and just outside the ball's wall, in
/// the ball just above the rod there, and in the ball past the rod's blind
/// end, each as the operation keeps it.
#[test]
fn blind_rods_just_past_a_balls_equator_are_exact() {
    use crate::boolean::BooleanOp::{Cut, Fuse, Intersect};
    use brepkit_math::mat::Mat4;
    let opts = crate::boolean::BooleanOptions {
        mesh_fallback: false,
        unify_faces: false,
        ..crate::boolean::BooleanOptions::default()
    };
    let ball_volume = 4.0 / 3.0 * std::f64::consts::PI;
    for (rise, rho, y0, x0) in [
        (5e-4_f64, 0.2, 0.1, -0.2),
        (1e-2, 0.2, 0.1, -0.2),
        (2e-3, 0.3, -0.2, 0.1),
        (5e-4, 0.1, 0.4, 0.3),
        (1e-4, 0.25, 0.0, -0.5),
    ] {
        let z0 = rise.sin() - rho;
        let held = ball_held_by_a_rod(rho, y0, z0, x0);
        let rod_volume = std::f64::consts::PI * rho * rho * (2.0 - x0);
        // Where the ball's wall is at height `z` over the rod's axis.
        let wall = |z: f64| (1.0 - y0 * y0 - z * z).sqrt();
        let (low, high) = (0.5 * rise.sin(), rise.sin() + 1e-4);
        // Each probe, and whether it lies in the ball and in the rod.
        let probes = [
            (Point3::new(wall(low) - 1e-3, y0, low), true, true),
            (Point3::new(wall(low) + 1e-3, y0, low), false, true),
            (Point3::new(wall(high) - 1e-3, y0, high), true, false),
            (Point3::new(x0 - 0.05, y0, z0), true, false),
        ];
        for (op, want) in [
            (Cut, ball_volume - held),
            (Intersect, held),
            (Fuse, ball_volume - held + rod_volume),
        ] {
            for (name, pose) in sweep_poses() {
                let what = format!("rise {rise} radius {rho} {op:?} {name}");
                let mut topo = Topology::new();
                let ball = crate::primitives::make_sphere(&mut topo, 1.0, 32).unwrap();
                let rod = crate::primitives::make_cylinder(&mut topo, rho, 2.0 - x0).unwrap();
                let place = pose
                    * Mat4::translation(x0, y0, z0)
                    * Mat4::rotation_y(std::f64::consts::FRAC_PI_2);
                crate::transform::transform_solid(&mut topo, rod, &place).unwrap();
                crate::transform::transform_solid(&mut topo, ball, &pose).unwrap();
                let result =
                    crate::boolean::boolean_with_options(&mut topo, op, ball, rod, opts).unwrap();
                let report = crate::validate::validate_solid(&topo, result).unwrap();
                assert!(report.is_valid(), "{what}: {:?}", report.issues);
                let mesh = tessellate_solid(&topo, result, 0.01).unwrap();
                assert_eq!(boundary_edge_count(&mesh), 0, "{what}: open");
                assert_eq!(non_manifold_edge_count(&mesh), 0, "{what}: non-manifold");
                let volume = crate::measure::solid_volume(&topo, result, 0.0005).unwrap();
                assert!(
                    ((volume - want) / want).abs() < 1e-7,
                    "{what}: volume {volume} against {want}"
                );
                for &(at, in_ball, in_rod) in &probes {
                    let kept = match op {
                        Cut => in_ball && !in_rod,
                        Intersect => in_ball && in_rod,
                        Fuse => in_ball || in_rod,
                    };
                    let class = crate::classify::classify_point(
                        &topo,
                        result,
                        pose.mul_point(at),
                        0.0,
                        1e-7,
                    )
                    .unwrap();
                    let want = if kept {
                        crate::classify::PointClassification::Inside
                    } else {
                        crate::classify::PointClassification::Outside
                    };
                    assert_eq!(class, want, "{what}: {at:?}");
                }
            }
        }
    }
}

/// A drum fused with a box through its wall, less a rod across it along y
/// whose footprint passes 6e-3 radians from the drum's seam, which the
/// drum's rims do not sample: its mesh keeps the seam where the face has it,
/// clear of the footprint, and closes.
#[test]
fn rod_footprint_beside_a_drums_seam_meshes_closed() {
    use crate::boolean::BooleanOp::{Cut, Fuse};
    assert_chain_meshes_closed(
        |topo| {
            let block = crate::primitives::make_box(topo, 1.424_038, 0.472_777, 1.218_242).unwrap();
            let place = brepkit_math::mat::Mat4::translation(0.373_583, 0.312_583, 0.628_973);
            crate::transform::transform_solid(topo, block, &place).unwrap();
            vec![
                spun_rod(topo, 2, (0.0, 0.0), 1.0, (0.0, 4.0), 5.664_003),
                block,
                spun_rod(
                    topo,
                    1,
                    (3.042_230, 0.311_705),
                    0.499_299,
                    (-2.0, 2.0),
                    1.456_284,
                ),
            ]
        },
        &[Fuse, Cut],
    );
}

/// A unit ball whose two hemispheres meet on a polygon of `segments` straight
/// edges inscribed in the equator, as a STEP file can bound them.
fn ball_on_equator_chords(topo: &mut Topology, segments: usize) -> SolidId {
    use brepkit_math::surfaces::SphericalSurface;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let vertices: Vec<_> = (0..segments)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let theta = std::f64::consts::TAU * i as f64 / segments as f64;
            topo.add_vertex(Vertex::new(
                Point3::new(theta.cos(), theta.sin(), 0.0),
                1e-7,
            ))
        })
        .collect();
    let edges: Vec<_> = (0..segments)
        .map(|i| {
            topo.add_edge(Edge::new(
                vertices[i],
                vertices[(i + 1) % segments],
                EdgeCurve::Line,
            ))
        })
        .collect();
    let surface = SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 1.0).unwrap();
    let north = Wire::new(
        edges.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
        true,
    )
    .unwrap();
    let south = Wire::new(
        edges
            .iter()
            .rev()
            .map(|&e| OrientedEdge::new(e, false))
            .collect(),
        true,
    )
    .unwrap();
    let faces = [north, south]
        .into_iter()
        .map(|wire| {
            let wire = topo.add_wire(wire);
            topo.add_face(Face::new(
                wire,
                vec![],
                FaceSurface::Sphere(surface.clone()),
            ))
        })
        .collect();
    let shell = topo.add_shell(Shell::new(faces).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// A ball on 32 chords of its equator with flat cuts on the first chord,
/// each across a circle of angular radius 0.02 at azimuth `phi` whose edge
/// reaches past the chord's great circle by `rise` in latitude: north of it
/// for a positive `rise`, from a hole of the southern face, and south of it
/// for a negative one, from a hole of the northern face. Each circle's vertex
/// is the point that reaches past. The faces hold the circles as holes, as a
/// boolean that tests them against the chord leaves them.
fn ball_with_cuts_on_one_chord(topo: &mut Topology, cuts: &[(f64, f64)]) -> SolidId {
    use brepkit_math::curves::Circle3D;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let ball = ball_on_equator_chords(topo, 32);
    let faces = brepkit_topology::explorer::solid_faces(topo, ball).unwrap();
    let southern = |f: &brepkit_topology::face::FaceId| {
        let wire = topo.wire(topo.face(*f).unwrap().outer_wire()).unwrap();
        !wire.edges()[0].is_forward()
    };
    let (south, north): (Vec<_>, Vec<_>) = faces.into_iter().partition(southern);
    let beta: f64 = 0.02;
    let mut holes = [Vec::new(), Vec::new()];
    let mut shell_faces = Vec::new();
    for &(phi, rise) in cuts {
        let lat = if rise > 0.0 { rise - beta } else { beta + rise };
        let axis = Vec3::new(lat.cos() * phi.cos(), lat.cos() * phi.sin(), lat.sin());
        let up = Vec3::new(-lat.sin() * phi.cos(), -lat.sin() * phi.sin(), lat.cos());
        let toward = if rise > 0.0 { up } else { -up };
        let centre = Point3::new(0.0, 0.0, 0.0) + axis * beta.cos();
        let circle = Circle3D::new_with_ref(centre, axis, beta.sin(), toward).unwrap();
        let vertex = topo.add_vertex(Vertex::new(circle.evaluate(0.0), 1e-7));
        let edge = topo.add_edge(Edge::new(vertex, vertex, EdgeCurve::Circle(circle)));
        holes[usize::from(rise < 0.0)]
            .push(topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, false)], true).unwrap()));
        let rim = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap());
        shell_faces.push(topo.add_face(Face::new(
            rim,
            vec![],
            FaceSurface::Plane {
                normal: axis,
                d: beta.cos(),
            },
        )));
    }
    for (old, holes) in [south[0], north[0]].into_iter().zip(holes) {
        let face = topo.face(old).unwrap().clone();
        shell_faces.push(topo.add_face(Face::new(
            face.outer_wire(),
            holes,
            face.surface().clone(),
        )));
    }
    let shell = topo.add_shell(Shell::new(shell_faces).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// Two holes of a ball's southern face reach past one chord of its
/// equator: the chord takes the samples of both, in order along it, and
/// both hemispheres mesh closed and turned outward, whole and each holed
/// face on its own.
#[test]
fn two_holes_past_one_equator_chord_mesh_closed() {
    assert_chain_meshes_closed(
        |topo| {
            vec![ball_with_cuts_on_one_chord(
                topo,
                &[(0.06, 4e-4), (0.14, 3e-4)],
            )]
        },
        &[],
    );
}

/// A hole of a ball's southern face reaches north past one chord of its
/// equator, and a hole of its northern face south past the same chord,
/// apart along it: the chord takes the samples of both, and the ball meshes
/// closed and turned outward.
#[test]
fn holes_from_both_hemispheres_past_one_chord_mesh_closed() {
    assert_chain_meshes_closed(
        |topo| {
            vec![ball_with_cuts_on_one_chord(
                topo,
                &[(0.06, 4e-4), (0.14, -3e-4)],
            )]
        },
        &[],
    );
}

/// The samples a chord of a ball's equator takes from holes past it, on
/// both hemispheres, are the same whichever face comes first: both runs
/// in order along the chord where they lie apart, and none where they
/// overlap along it. Each of the two overlapping holes alone gives the
/// chord its samples, the southern one more than one.
#[test]
fn a_chord_takes_the_runs_of_both_hemispheres_in_either_order() {
    for (cuts, least, most) in [
        (&[(0.06, 4e-4), (0.14, -3e-4)][..], 2, 2),
        (&[(0.10, 4e-3), (0.10, -3e-3)][..], 0, 0),
        (&[(0.10, 4e-3)][..], 2, usize::MAX),
        (&[(0.10, -3e-3)][..], 1, usize::MAX),
    ] {
        let mut topo = Topology::new();
        let ball = ball_with_cuts_on_one_chord(&mut topo, cuts);
        let faces = brepkit_topology::explorer::solid_faces(&topo, ball).unwrap();
        let mut pool: DetHashMap<usize, Vec<Point3>> = DetHashMap::default();
        for &f in &faces {
            for edge in brepkit_topology::explorer::face_edges(&topo, f).unwrap() {
                let points = super::edge_sampling::sample_edge(
                    &topo,
                    topo.edge(edge).unwrap(),
                    0.01,
                    brepkit_math::chord::DEFAULT_ANGULAR_TOL,
                    false,
                )
                .unwrap();
                pool.insert(edge.index(), points);
            }
        }
        let mut results = Vec::new();
        for order in [faces.clone(), faces.iter().rev().copied().collect()] {
            let mut sampled = pool.clone();
            super::solid::sample_holes_past_sphere_chords(&topo, &order, &mut sampled).unwrap();
            let mut grown: Vec<(usize, Vec<Point3>)> = sampled
                .into_iter()
                .filter(|(index, points)| pool[index].len() != points.len())
                .collect();
            grown.sort_by_key(|(index, _)| *index);
            results.push(grown);
        }
        let grown = &results[0];
        assert!(grown.len() <= 1, "{cuts:?}: {} chords changed", grown.len());
        let taken: usize = grown.iter().map(|(i, p)| p.len() - pool[i].len()).sum();
        assert!(
            (least..=most).contains(&taken),
            "{cuts:?}: the chord takes {taken} samples"
        );
        for (_, points) in grown {
            let (a, b) = (points[0], points[points.len() - 1]);
            let ts: Vec<f64> = points.iter().map(|&p| (p - a).dot(b - a)).collect();
            assert!(ts.windows(2).all(|w| w[1] > w[0]), "{cuts:?}: out of order");
        }
        let same = results[0].len() == results[1].len()
            && results[0].iter().zip(&results[1]).all(|((i, p), (j, q))| {
                i == j
                    && p.len() == q.len()
                    && p.iter().zip(q).all(|(x, y)| (*x - *y).length() < 1e-12)
            });
        assert!(same, "{cuts:?}: the order of the faces matters");
    }
}

/// A closed rim of radius 4e-7 has every sample within 1e-6 of its one
/// vertex. Its cap and the wall beside it must still mesh, and meet.
#[test]
fn a_tiny_closed_rim_meshes_closed() {
    let mut topo = Topology::new();
    let solids = [
        crate::primitives::make_cylinder(&mut topo, 4e-7, 1e-6).unwrap(),
        crate::primitives::make_cylinder(&mut topo, 4e-7, 1.0).unwrap(),
        crate::primitives::make_cone(&mut topo, 1.0, 4e-7, 2.0).unwrap(),
    ];
    for (k, solid) in solids.into_iter().enumerate() {
        for deflection in [0.01, 0.05] {
            let mesh = tessellate_solid(&topo, solid, deflection).unwrap();
            let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
            assert!(
                mesh.indices.len() / 3 >= faces.len(),
                "solid {k} at {deflection}: {} triangles for {} faces",
                mesh.indices.len() / 3,
                faces.len()
            );
            assert_eq!(
                boundary_edge_count(&mesh),
                0,
                "solid {k} at {deflection}: open mesh"
            );
            assert_eq!(
                non_manifold_edge_count(&mesh),
                0,
                "solid {k} at {deflection}: non-manifold mesh"
            );
        }
    }
}

/// A cone's mesher reads each wire point's height along the axis over the
/// sine of the half angle, its distance along a generator. Unit circles at
/// heights 1 and 2 on a cone of half angle 1e-14 about the origin read as
/// generators 1e14 long, though the circles lie near the origin: the face
/// is refused, not meshed out past the grids' reach. A real flat cone, of
/// half angle 1e-3 with its rims on it, meshes within its own box.
#[test]
fn a_cone_whose_wires_read_far_out_along_it_is_refused() {
    use brepkit_math::mat::Mat4;
    use brepkit_math::surfaces::ConicalSurface;

    let mut topo = Topology::new();
    let rod = crate::primitives::make_cylinder(&mut topo, 1.0, 1.0).unwrap();
    crate::transform::transform_solid(&mut topo, rod, &Mat4::translation(0.0, 0.0, 1.0)).unwrap();
    let side = brepkit_topology::explorer::solid_faces(&topo, rod)
        .unwrap()
        .into_iter()
        .find(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Cylinder(_)))
        .unwrap();
    let flat =
        ConicalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1e-14).unwrap();
    topo.face_mut(side)
        .unwrap()
        .set_surface(FaceSurface::Cone(flat));
    let too_far = |found: &Result<usize, crate::OperationsError>| {
        matches!(found, Err(crate::OperationsError::InvalidInput { reason })
            if reason.contains("too far out to mesh"))
    };
    let face = tessellate(&topo, side, 1.0).map(|m| m.positions.len());
    assert!(too_far(&face), "{face:?}");
    let solid = tessellate_solid(&topo, rod, 1.0).map(|m| m.positions.len());
    assert!(too_far(&solid), "{solid:?}");

    let cone = crate::primitives::make_cone(&mut topo, 11.0, 1.0, 0.01).unwrap();
    let half_angle = brepkit_topology::explorer::solid_faces(&topo, cone)
        .unwrap()
        .into_iter()
        .find_map(|f| match topo.face(f).unwrap().surface() {
            FaceSurface::Cone(c) => Some(c.half_angle()),
            _ => None,
        })
        .unwrap();
    assert!((half_angle - 1e-3).abs() < 1e-6, "{half_angle}");
    let mesh = tessellate_solid(&topo, cone, 0.01).unwrap();
    assert!(is_watertight(&mesh));
    for p in &mesh.positions {
        assert!(
            p.x().abs() <= 11.0 + 1e-9 && p.y().abs() <= 11.0 + 1e-9 && p.z().abs() <= 0.01 + 1e-9,
            "{p:?}"
        );
    }
}

/// A ball of radius 1e10 meshed to a deflection of 0.1 asks the chord
/// formula for about 2e6 samples round its seam and 2e12 across it: the
/// solid and face meshers refuse it with an error before they allocate them.
/// A ball of radius 1e6 at the same deflection keeps each edge and
/// direction to 2e4 samples, and its grid of about 2e8 is refused where a
/// mesher sizes it. A circle of radius 1e11 drawn to a deflection of 1e-3
/// asks for about 6e7 samples, and the wireframe sampler refuses it. A ball
/// of radius 10, and the large ball at a deflection its size allows, still
/// mesh closed.
#[test]
fn a_face_or_edge_past_the_sample_limit_is_refused() {
    let refused = |found: &Result<usize, crate::OperationsError>, part: &str| {
        matches!(found, Err(crate::OperationsError::TooManySamples { what, .. })
            if what.contains(part))
    };
    let mut topo = Topology::new();
    for (radius, what) in [(1e10, ""), (1e6, "grid")] {
        let ball = crate::primitives::make_sphere(&mut topo, radius, 16).unwrap();
        let solid = tessellate_solid(&topo, ball, 0.1).map(|m| m.positions.len());
        assert!(refused(&solid, what), "{radius}: {solid:?}");
        for face in brepkit_topology::explorer::solid_faces(&topo, ball).unwrap() {
            let found = tessellate(&topo, face, 0.1).map(|m| m.positions.len());
            assert!(refused(&found, what), "{radius}: {found:?}");
        }
    }

    let ball = crate::primitives::make_sphere(&mut topo, 1e10, 16).unwrap();
    let coarse = tessellate_solid(&topo, ball, 1e7).unwrap();
    assert!(is_watertight(&coarse));
    let small = crate::primitives::make_sphere(&mut topo, 10.0, 16).unwrap();
    let mesh = tessellate_solid(&topo, small, 0.1).unwrap();
    assert!(is_watertight(&mesh));

    let rod = crate::primitives::make_cylinder(&mut topo, 1e11, 1.0).unwrap();
    let drawn = sample_solid_edges(&topo, rod, 1e-3).map(|lines| lines.positions.len());
    assert!(refused(&drawn, "edge"), "{drawn:?}");

    // A deflection so fine its chord count passes the largest `usize` is
    // refused, not wrapped round to a small count.
    let pin = crate::primitives::make_cylinder(&mut topo, 1.0, 1.0).unwrap();
    let solid = tessellate_solid(&topo, pin, 1e-300).map(|m| m.positions.len());
    assert!(refused(&solid, ""), "{solid:?}");
    for face in brepkit_topology::explorer::solid_faces(&topo, pin).unwrap() {
        let found = tessellate(&topo, face, 1e-300).map(|m| m.positions.len());
        assert!(refused(&found, ""), "{found:?}");
    }
}

/// The cone meshers count a face's columns at a radius of at least 0.01,
/// however small the cone. A cone 1e-6 across meshed to 1e-15 has edges of
/// 2e5 samples, but its meshers would count 2e7 columns at that floor: the
/// face and solid meshers refuse it before they sample. At 1e-9 it meshes
/// closed.
#[test]
fn a_small_cone_counted_at_the_meshers_radius_floor_is_refused() {
    let mut topo = Topology::new();
    let cone = crate::primitives::make_cone(&mut topo, 1e-6, 0.0, 1e-6).unwrap();
    let refused = |found: &Result<usize, crate::OperationsError>| {
        matches!(found, Err(crate::OperationsError::TooManySamples { .. }))
    };
    let side = brepkit_topology::explorer::solid_faces(&topo, cone)
        .unwrap()
        .into_iter()
        .find(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Cone(_)))
        .unwrap();
    let face = tessellate(&topo, side, 1e-15).map(|m| m.positions.len());
    assert!(refused(&face), "{face:?}");
    let solid = tessellate_solid(&topo, cone, 1e-15).map(|m| m.positions.len());
    assert!(refused(&solid), "{solid:?}");
    let mesh = tessellate_solid(&topo, cone, 1e-9).unwrap();
    assert!(is_watertight(&mesh));
}

/// A torus band whose rims are joined from several arcs takes a column at
/// each rim sample as well as its even columns. A torus notched by a box and
/// meshed to 3e-5 has 1987 even columns over 3725 rows, within the limit,
/// but samples 3005 columns, past it: the band mesher refuses the grid it
/// would sample, before it samples a row.
#[test]
fn a_band_grid_is_checked_on_the_columns_it_samples() {
    use brepkit_math::mat::Mat4;

    let mut topo = Topology::new();
    let tor = crate::primitives::make_torus(&mut topo, 10.0, 3.0, 32).unwrap();
    let bx = crate::primitives::make_box(&mut topo, 8.0, 8.0, 8.0).unwrap();
    crate::transform::transform_solid(&mut topo, bx, &Mat4::translation(6.0, -4.0, -4.0)).unwrap();
    let notched =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, tor, bx).unwrap();
    let found = tessellate_solid(&topo, notched, 3e-5).map(|m| m.positions.len());
    assert!(
        matches!(&found, Err(crate::OperationsError::TooManySamples { what, samples, .. })
            if what == "a face's grid" && (1.1e7..1.2e7).contains(samples)),
        "{found:?}"
    );
}

/// A torus face with holes goes to the holed-face mesher, which tries the
/// torus bands and then the constrained triangulation. A ring with a rod
/// cut through its tube, meshed to 1e-5, asks for a triangulation grid of
/// about 2e7: the holed-face mesher passes that refusal on, and does not
/// give the caller an empty mesh to fill with another grid.
#[test]
fn a_holed_torus_face_passes_its_sample_refusal_on() {
    use brepkit_math::mat::Mat4;

    let mut topo = Topology::new();
    let ring = crate::primitives::make_torus(&mut topo, 10.0, 3.0, 32).unwrap();
    let rod = crate::primitives::make_cylinder(&mut topo, 1.0, 20.0).unwrap();
    crate::transform::transform_solid(&mut topo, rod, &Mat4::translation(10.0, 0.0, -10.0))
        .unwrap();
    let cut =
        crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, ring, rod).unwrap();
    let wall = brepkit_topology::explorer::solid_faces(&topo, cut)
        .unwrap()
        .into_iter()
        .find(|&f| {
            let face = topo.face(f).unwrap();
            matches!(face.surface(), FaceSurface::Torus(_)) && !face.inner_wires().is_empty()
        })
        .unwrap();
    let face = topo.face(wall).unwrap();
    let local = super::nonplanar::tessellate_holed_face_local(
        &topo,
        wall,
        face,
        1e-5,
        brepkit_math::chord::DEFAULT_ANGULAR_TOL,
        false,
    )
    .map(|m| m.mesh.positions.len());
    assert!(
        matches!(local, Err(crate::OperationsError::TooManySamples { .. })),
        "{local:?}"
    );
    let mesh = tessellate(&topo, wall, 0.05).unwrap();
    assert!(!mesh.indices.is_empty());
}

/// A pointed cone with a hole in its side is meshed with each side of its
/// seam sampled down to the apex at the spacing of its rim. A cone 0.02
/// across and 1000 tall with a rod cut through it, meshed to 1e-4, spaces
/// its rim 2.6e-4 apart and would take 3.4e6 samples down its 900 long
/// seam: the mesher refuses it before it takes them. A cone 10 across and
/// 20 tall, cut the same way, meshes.
#[test]
fn a_ruling_past_the_sample_limit_is_refused() {
    use brepkit_math::mat::Mat4;

    let holed_wall = |rb: f64, h: f64| {
        let mut topo = Topology::new();
        let cone = crate::primitives::make_cone(&mut topo, rb, 0.0, h).unwrap();
        let rod = crate::primitives::make_cylinder(&mut topo, rb * 0.2, rb * 4.0).unwrap();
        let place = Mat4::translation(0.0, 0.0, h * 0.1)
            * Mat4::rotation_y(std::f64::consts::FRAC_PI_2)
            * Mat4::translation(0.0, 0.0, -rb * 2.0);
        crate::transform::transform_solid(&mut topo, rod, &place).unwrap();
        let cut =
            crate::boolean::boolean(&mut topo, crate::boolean::BooleanOp::Cut, cone, rod).unwrap();
        let wall = brepkit_topology::explorer::solid_faces(&topo, cut)
            .unwrap()
            .into_iter()
            .find(|&f| {
                let face = topo.face(f).unwrap();
                matches!(face.surface(), FaceSurface::Cone(_)) && !face.inner_wires().is_empty()
            })
            .unwrap();
        (topo, wall)
    };
    let (topo, wall) = holed_wall(1e-2, 1e3);
    let found = tessellate(&topo, wall, 1e-4).map(|m| m.positions.len());
    assert!(
        matches!(&found, Err(crate::OperationsError::TooManySamples { samples, .. })
            if *samples > 3e6),
        "{found:?}"
    );
    let (topo, wall) = holed_wall(5.0, 20.0);
    assert!(tessellate(&topo, wall, 1e-2).is_ok());
}

/// An ellipse is sampled as finely as its deflection needs, with no cap on
/// its segments. One of equal semi-axes 1e6 drawn to a deflection of 0.1
/// takes 19,870 segments and keeps each chord within 0.1 of it, where a cap
/// of 4096 left chords 0.29 off. A face bounded by it is meshed alike. An
/// ellipse with semi-axes 1e4 and 1e-2 asks for 6.3e6 segments at 0.01, past
/// the limit for one edge: the wireframe and the face meshers refuse it.
#[test]
fn an_ellipse_is_sampled_as_finely_as_its_deflection_needs() {
    let ellipse_face = |topo: &mut Topology, a: f64, b: f64| {
        let rim = brepkit_topology::builder::make_ellipse_edge(
            topo,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            a,
            b,
            1e-7,
        )
        .unwrap();
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap());
        (
            rim,
            brepkit_topology::builder::make_face_from_wire(topo, wire).unwrap(),
        )
    };
    let mut topo = Topology::new();
    let (rim, disc) = ellipse_face(&mut topo, 1e6, 1e6);
    let EdgeCurve::Ellipse(ellipse) = topo.edge(rim).unwrap().curve().clone() else {
        unreachable!("make_ellipse_edge gives an ellipse");
    };
    let points = super::edge_sampling::sample_edge(
        &topo,
        topo.edge(rim).unwrap(),
        0.1,
        brepkit_math::chord::DEFAULT_ANGULAR_TOL,
        false,
    )
    .unwrap();
    assert!(points.len() > 4097, "{}", points.len());
    let off = points
        .windows(2)
        .map(|w| {
            let mid = w[0] + (w[1] - w[0]) * 0.5;
            (ellipse.evaluate(ellipse.project(mid)) - mid).length()
        })
        .fold(0.0_f64, f64::max);
    assert!(off <= 0.1, "{off}");
    let mesh = tessellate(&topo, disc, 0.1).unwrap();
    assert!(mesh.positions.len() > 4097, "{}", mesh.positions.len());

    let (_, sliver) = ellipse_face(&mut topo, 1e4, 1e-2);
    let prism = crate::extrude::extrude(&mut topo, sliver, Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
    let drawn = sample_solid_edges(&topo, prism, 0.01).map(|lines| lines.positions.len());
    assert!(
        matches!(drawn, Err(crate::OperationsError::TooManySamples { .. })),
        "{drawn:?}"
    );
    let cap = tessellate(&topo, sliver, 0.01).map(|m| m.positions.len());
    assert!(
        matches!(cap, Err(crate::OperationsError::TooManySamples { .. })),
        "{cap:?}"
    );
}

/// A circle arc and a sphere patch are counted over their own spans, not
/// over a whole turn. A plate bounded by an arc of radius 1e10 across 1e-4
/// of a turn, and a patch 2e-7 across of a ball of radius 1e10, meshed to
/// 0.01, take a few dozen samples each: a whole turn of either would ask
/// for 6e6, past the limit for one edge, but neither mesher samples one.
#[test]
fn an_arc_and_a_patch_of_a_huge_circle_and_ball_are_counted_over_their_span() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::SphericalSurface;

    let r = 1e10;
    let mut topo = Topology::new();
    let half = 5e-5_f64;
    let at = |t: f64| Point3::new(r * t.cos(), r * t.sin(), 0.0);
    let (v0, v1) = (
        topo.add_vertex(Vertex::new(at(-half), 1e-7)),
        topo.add_vertex(Vertex::new(at(half), 1e-7)),
    );
    let arc = Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), r).unwrap();
    let rim = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Circle(arc)));
    let chord = topo.add_edge(Edge::new(v1, v0, EdgeCurve::Line));
    let wire = topo.add_wire(
        Wire::new(
            vec![OrientedEdge::new(rim, true), OrientedEdge::new(chord, true)],
            true,
        )
        .unwrap(),
    );
    let plate = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let mesh = tessellate(&topo, plate, 0.01).unwrap();
    assert!(mesh.positions.len() < 100, "{}", mesh.positions.len());

    let d = 1e-7_f64;
    let corner =
        |u: f64, v: f64| Point3::new(r * v.cos() * u.cos(), r * v.cos() * u.sin(), r * v.sin());
    let vs = [(-d, -d), (d, -d), (d, d), (-d, d)]
        .map(|(u, v)| topo.add_vertex(Vertex::new(corner(u, v), 1e-7)));
    let latitude = |v: f64| {
        EdgeCurve::Circle(
            Circle3D::with_axes(
                Point3::new(0.0, 0.0, r * v.sin()),
                Vec3::new(0.0, 0.0, 1.0),
                r * v.cos(),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            )
            .unwrap(),
        )
    };
    let meridian = |u: f64| {
        EdgeCurve::Circle(
            Circle3D::with_axes(
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(u.sin(), -u.cos(), 0.0),
                r,
                Vec3::new(u.cos(), u.sin(), 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            )
            .unwrap(),
        )
    };
    let bottom = topo.add_edge(Edge::new(vs[0], vs[1], latitude(-d)));
    let right = topo.add_edge(Edge::new(vs[1], vs[2], meridian(d)));
    let top = topo.add_edge(Edge::new(vs[3], vs[2], latitude(d)));
    let left = topo.add_edge(Edge::new(vs[0], vs[3], meridian(-d)));
    let wire = topo.add_wire(
        Wire::new(
            vec![
                OrientedEdge::new(bottom, true),
                OrientedEdge::new(right, true),
                OrientedEdge::new(top, false),
                OrientedEdge::new(left, false),
            ],
            true,
        )
        .unwrap(),
    );
    let ball = SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), r).unwrap();
    let patch = topo.add_face(Face::new(wire, vec![], FaceSurface::Sphere(ball)));
    let mesh = tessellate(&topo, patch, 0.01).unwrap();
    assert!(
        !mesh.indices.is_empty() && mesh.positions.len() < 1000,
        "{}",
        mesh.positions.len()
    );
}

/// A grid is checked along each of its directions as well as over its
/// whole. A cone 1e-6 across and 1e-6 tall meshed to 1e-14 has its columns
/// counted at the meshers' radius floor of 0.01: 2.2e6 of them, past the
/// limit for one direction, in a grid of only 4.4e6. The face mesher
/// refuses it, as the solid mesher's rim check does.
#[test]
fn a_grid_past_the_limit_in_one_direction_is_refused() {
    let mut topo = Topology::new();
    let cone = crate::primitives::make_cone(&mut topo, 1e-6, 0.0, 1e-6).unwrap();
    let side = brepkit_topology::explorer::solid_faces(&topo, cone)
        .unwrap()
        .into_iter()
        .find(|&f| matches!(topo.face(f).unwrap().surface(), FaceSurface::Cone(_)))
        .unwrap();
    let refused = |found: &Result<usize, crate::OperationsError>| {
        matches!(found, Err(crate::OperationsError::TooManySamples { samples, .. })
            if (2e6..3e6).contains(samples))
    };
    let face = tessellate(&topo, side, 1e-14).map(|m| m.positions.len());
    assert!(refused(&face), "{face:?}");
    let solid = tessellate_solid(&topo, cone, 1e-14).map(|m| m.positions.len());
    assert!(refused(&solid), "{solid:?}");
}

/// A closed spline broken at one corner (its two halves meet at a knot as
/// deep as its degree, at a turn) has two spans between the same two points.
/// Each is within a coarse deflection of its chord, but two samples enclose
/// nothing: the edge keeps three spans, and its face meshes to a triangle
/// inside its outline, not to nothing. Finer, the mesh reaches the outline's
/// area, 4/3.
#[test]
fn a_closed_spline_with_one_corner_meshes_its_face() {
    use brepkit_math::nurbs::curve::NurbsCurve;

    let mut topo = Topology::new();
    let points = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0), (1.0, -1.0), (0.0, 0.0)]
        .map(|(x, y)| Point3::new(x, y, 0.0));
    let curve = NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        points.to_vec(),
        vec![1.0; 5],
    )
    .unwrap();
    let v = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
    let edge = topo.add_edge(Edge::new(v, v, EdgeCurve::NurbsCurve(curve)));
    let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap());
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, -1.0),
            d: 0.0,
        },
    ));
    let area = |deflection: f64| {
        let mesh = tessellate_with_tolerance(&topo, face, deflection, 0.0).unwrap();
        mesh.indices
            .chunks_exact(3)
            .map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]);
                0.5 * (b - a).cross(c - a).length()
            })
            .sum::<f64>()
    };
    let coarse = area(1.0);
    assert!(coarse > 0.0 && coarse <= 4.0 / 3.0, "{coarse}");
    let fine = area(1e-4);
    assert!((fine - 4.0 / 3.0).abs() < 1e-3, "{fine}");
}

/// A sliver of a ball of radius 1e8, between two meridians 1e-4 rad apart
/// from its pole to its equator, meshed to 2 at an angle of 2e-4: its
/// meridians take about 7.9e3 samples each, and its rows a segment or two
/// each, about 1.6e4 samples in all. The rows are counted as the mesher cuts
/// them, not each as wide as its level: counted so, they came to 3.1e7,
/// past the limit for one face, and the sliver was refused.
#[test]
fn a_sliver_of_a_ball_is_counted_by_its_own_rows() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::SphericalSurface;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let (r, width) = (1e8, 1e-4_f64);
    let center = Point3::new(0.0, 0.0, 0.0);
    let axes = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(width.cos(), width.sin(), 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    let mut topo = Topology::new();
    let corners = axes.map(|a| topo.add_vertex(Vertex::new(center + a * r, 1e-7)));
    let edges: Vec<OrientedEdge> = (0..3)
        .map(|k| {
            let (a, b) = (axes[k], axes[(k + 1) % 3]);
            let circle = Circle3D::new(center, a.cross(b), r).unwrap();
            let edge = Edge::new(corners[k], corners[(k + 1) % 3], EdgeCurve::Circle(circle));
            OrientedEdge::new(topo.add_edge(edge), true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let sphere = SphericalSurface::new(center, r).unwrap();
    let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Sphere(sphere)));
    let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
    let solid = topo.add_solid(Solid::new(shell, vec![]));
    let mesh = tessellate_solid_with_tolerance(&topo, solid, 2.0, 2e-4);
    let samples = mesh
        .as_ref()
        .map(|m| (m.positions.len(), m.indices.len() / 3));
    assert!(
        matches!(samples, Ok((positions, triangles)) if triangles > 0 && positions < 100_000),
        "{samples:?}"
    );
}

/// A solid of the one face `face`, as a sheet is.
fn one_face_solid(topo: &mut Topology, face: brepkit_topology::face::FaceId) -> SolidId {
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// The rational quadratic quarter arcs of a circle about z, as control
/// points `(x, y)` and weights, from `(1, 0)` to `(0, 1)`.
const QUARTER: [((f64, f64), f64); 3] = [
    ((1.0, 0.0), 1.0),
    ((1.0, 1.0), std::f64::consts::FRAC_1_SQRT_2),
    ((0.0, 1.0), 1.0),
];

/// A rational B-spline quarter cylinder of radius 1 about z, from z = 0 to
/// z = 1: exact, so a point's distance from the cylinder is how far it
/// stands off the face's surface.
fn nurbs_quarter_cylinder(topo: &mut Topology) -> brepkit_topology::face::FaceId {
    let points = QUARTER
        .iter()
        .map(|&((x, y), _)| vec![Point3::new(x, y, 0.0), Point3::new(x, y, 1.0)])
        .collect();
    let weights = QUARTER.iter().map(|&(_, w)| vec![w, w]).collect();
    let surface = NurbsSurface::new(
        2,
        1,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        points,
        weights,
    )
    .unwrap();
    iso_bounded_face(topo, surface)
}

/// A rational B-spline patch of a torus of radii 3 and 1 about z: a quarter
/// of the way round its axis by a quarter of the way round its tube, from
/// its outer equator up to its top.
fn nurbs_torus_patch(topo: &mut Topology) -> brepkit_topology::face::FaceId {
    let tube = [
        ((4.0, 0.0), 1.0),
        ((4.0, 1.0), std::f64::consts::FRAC_1_SQRT_2),
        ((3.0, 1.0), 1.0),
    ];
    let points = QUARTER
        .iter()
        .map(|&((cx, cy), _)| {
            tube.iter()
                .map(|&((r, z), _)| Point3::new(cx * r, cy * r, z))
                .collect()
        })
        .collect();
    let weights = QUARTER
        .iter()
        .map(|&(_, wa)| tube.iter().map(|&(_, wt)| wa * wt).collect())
        .collect();
    let surface = NurbsSurface::new(
        2,
        2,
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        points,
        weights,
    )
    .unwrap();
    iso_bounded_face(topo, surface)
}

/// A face on the whole of `surface`, bounded by its four iso-curves at the
/// ends of its domain, each a B-spline edge on the surface. A surface closed
/// both ways is bounded by its two seams from one vertex, each run there
/// and back.
fn iso_bounded_face(topo: &mut Topology, surface: NurbsSurface) -> brepkit_topology::face::FaceId {
    use brepkit_math::nurbs::curve::NurbsCurve;
    let cps = surface.control_points().to_vec();
    let ws = surface.weights().to_vec();
    let (rows, cols) = (cps.len(), cps[0].len());
    let along_u = |j: usize| {
        NurbsCurve::new(
            surface.degree_u(),
            surface.knots_u().to_vec(),
            (0..rows).map(|i| cps[i][j]).collect(),
            (0..rows).map(|i| ws[i][j]).collect(),
        )
        .unwrap()
    };
    let along_v = |i: usize| {
        NurbsCurve::new(
            surface.degree_v(),
            surface.knots_v().to_vec(),
            cps[i].clone(),
            ws[i].clone(),
        )
        .unwrap()
    };
    // A degree-1 direction's iso-curves are straight: lines, as a file holds
    // them.
    let curve = |nurbs: NurbsCurve| {
        if nurbs.degree() == 1 && nurbs.control_points().len() == 2 {
            EdgeCurve::Line
        } else {
            EdgeCurve::NurbsCurve(nurbs)
        }
    };
    let closed = surface.is_periodic_u() && surface.is_periodic_v();
    let wire = if closed {
        let corner = topo.add_vertex(Vertex::new(cps[0][0], 1e-7));
        let u_seam = topo.add_edge(Edge::new(corner, corner, EdgeCurve::NurbsCurve(along_u(0))));
        let v_seam = topo.add_edge(Edge::new(corner, corner, EdgeCurve::NurbsCurve(along_v(0))));
        vec![
            OrientedEdge::new(u_seam, true),
            OrientedEdge::new(v_seam, true),
            OrientedEdge::new(u_seam, false),
            OrientedEdge::new(v_seam, false),
        ]
    } else {
        let mut corner = |i: usize, j: usize| topo.add_vertex(Vertex::new(cps[i][j], 1e-7));
        let (c00, c10, c11, c01) = (
            corner(0, 0),
            corner(rows - 1, 0),
            corner(rows - 1, cols - 1),
            corner(0, cols - 1),
        );
        let bottom = topo.add_edge(Edge::new(c00, c10, curve(along_u(0))));
        let right = topo.add_edge(Edge::new(c10, c11, curve(along_v(rows - 1))));
        let top = topo.add_edge(Edge::new(c01, c11, curve(along_u(cols - 1))));
        let left = topo.add_edge(Edge::new(c00, c01, curve(along_v(0))));
        vec![
            OrientedEdge::new(bottom, true),
            OrientedEdge::new(right, true),
            OrientedEdge::new(top, false),
            OrientedEdge::new(left, false),
        ]
    };
    let wire = topo.add_wire(Wire::new(wire, true).unwrap());
    topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface)))
}

/// A smooth, closed rational B-spline torus of radii 3 and 1 about z: each
/// way a whole circle of four rational quadratic quarters.
fn closed_rational_torus() -> NurbsSurface {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let circle: [((f64, f64), f64); 9] = [
        ((1.0, 0.0), 1.0),
        ((1.0, 1.0), s),
        ((0.0, 1.0), 1.0),
        ((-1.0, 1.0), s),
        ((-1.0, 0.0), 1.0),
        ((-1.0, -1.0), s),
        ((0.0, -1.0), 1.0),
        ((1.0, -1.0), s),
        ((1.0, 0.0), 1.0),
    ];
    let knots = vec![
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ];
    let points = circle
        .iter()
        .map(|&((cx, cy), _)| {
            circle
                .iter()
                .map(|&((a, b), _)| {
                    let r = 3.0 + a;
                    Point3::new(cx * r, cy * r, b)
                })
                .collect()
        })
        .collect();
    let weights = circle
        .iter()
        .map(|&(_, wa)| circle.iter().map(|&(_, wt)| wa * wt).collect())
        .collect();
    NurbsSurface::new(2, 2, knots.clone(), knots, points, weights).unwrap()
}

fn off_cylinder(p: Point3) -> f64 {
    (p.x().hypot(p.y()) - 1.0).abs()
}

fn off_torus(p: Point3) -> f64 {
    ((p.x().hypot(p.y()) - 3.0).hypot(p.z()) - 1.0).abs()
}

/// The farthest any corner, edge middle or centroid of `mesh`'s triangles
/// stands off a surface, by `off`.
fn worst_off(mesh: &TriangleMesh, off: &dyn Fn(Point3) -> f64) -> f64 {
    worst_off_inside(mesh, off, &|_| false)
}

/// [`worst_off`] over the triangles with no corner on the boundary, by
/// `on_boundary`.
fn worst_off_inside(
    mesh: &TriangleMesh,
    off: &dyn Fn(Point3) -> f64,
    on_boundary: &dyn Fn(Point3) -> bool,
) -> f64 {
    let mid = |a: Point3, b: Point3| {
        Point3::new(
            0.5 * (a.x() + b.x()),
            0.5 * (a.y() + b.y()),
            0.5 * (a.z() + b.z()),
        )
    };
    mesh.indices
        .chunks_exact(3)
        .map(|t| [0, 1, 2].map(|k| mesh.positions[t[k] as usize]))
        .filter(|corners| !corners.iter().any(|&p| on_boundary(p)))
        .map(|[a, b, c]| {
            let centroid = Point3::new(
                (a.x() + b.x() + c.x()) / 3.0,
                (a.y() + b.y() + c.y()) / 3.0,
                (a.z() + b.z() + c.z()) / 3.0,
            );
            [a, b, c, mid(a, b), mid(b, c), mid(c, a), centroid]
                .into_iter()
                .map(off)
                .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max)
}

/// A B-spline quarter cylinder of radius 1 meshed to 1e-9 needs some 20,000
/// divisions round its arc, past the solid mesher's former cap of 1024 a
/// direction, which left the mesh 2.0e-8 off the cylinder. Meshed to 1e-15
/// it needs some 2.5e7, past the sample limit, and is refused.
#[test]
fn a_spline_face_past_1024_divisions_a_direction_meshes_within_its_deflection() {
    let mut topo = Topology::new();
    let face = nurbs_quarter_cylinder(&mut topo);
    let solid = one_face_solid(&mut topo, face);
    let deflection = 1e-9;
    let mesh = tessellate_solid(&topo, solid, deflection).unwrap();
    let worst = worst_off(&mesh, &off_cylinder);
    assert!(worst <= deflection, "{worst:e} off the cylinder");
    let fine = tessellate_solid(&topo, solid, 1e-15).map(|m| m.positions.len());
    assert!(
        matches!(fine, Err(crate::OperationsError::TooManySamples { .. })),
        "{fine:?}"
    );
}

/// A B-spline patch of a torus of radii 3 and 1, a quarter round each way,
/// meshed to 4e-6 needs a grid of some 450,000 samples, past the solid
/// mesher's former cap of 65,536 cells, which thinned the lines and left the
/// grid 2.8e-5 off the torus. The grid's triangles now lie within the
/// deflection. Those that reach a boundary sample are left out: the
/// boundary is sampled to the whole deflection, and a triangle across its
/// strip can stand off by more. Meshed to 1e-9 the patch needs some 2.5e9
/// cells, past the sample limit, and is refused.
#[test]
fn a_spline_face_past_65536_grid_cells_meshes_within_its_deflection() {
    let mut topo = Topology::new();
    let face = nurbs_torus_patch(&mut topo);
    let solid = one_face_solid(&mut topo, face);
    let deflection = 4e-6;
    let mesh = tessellate_solid(&topo, solid, deflection).unwrap();
    // A point on the patch's boundary lies a quarter turn or none round the
    // axis or round the tube.
    let on_boundary = |p: Point3| {
        let round = p.y().atan2(p.x());
        let tube = p.z().atan2(p.x().hypot(p.y()) - 3.0);
        [round, tube]
            .iter()
            .any(|&a| a.abs() < 1e-9 || (a - std::f64::consts::FRAC_PI_2).abs() < 1e-9)
    };
    let worst = worst_off_inside(&mesh, &off_torus, &on_boundary);
    assert!(worst <= deflection, "{worst:e} off the torus");
    let fine = tessellate_solid(&topo, solid, 1e-9).map(|m| m.positions.len());
    assert!(
        matches!(fine, Err(crate::OperationsError::TooManySamples { .. })),
        "{fine:?}"
    );
}

/// A twisted bilinear patch, z = x y over the unit square, has straight
/// iso-lines: its grid is cut for its twist alone, and meshed to 1e-6 it
/// needs some 500 by 500 cells. The twist pass used to stop at 65,536 cells,
/// 6.8e-6 off the patch.
#[test]
fn a_twisted_spline_face_past_65536_cells_meshes_within_its_deflection() {
    let mut topo = Topology::new();
    let points = vec![
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 1.0, 0.0)],
        vec![Point3::new(1.0, 0.0, 0.0), Point3::new(1.0, 1.0, 1.0)],
    ];
    let surface = NurbsSurface::new(
        1,
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.0, 1.0],
        points,
        vec![vec![1.0; 2]; 2],
    )
    .unwrap();
    let face = iso_bounded_face(&mut topo, surface);
    let solid = one_face_solid(&mut topo, face);
    let deflection = 1e-6;
    let mesh = tessellate_solid(&topo, solid, deflection).unwrap();
    // How far a point stands off the surface along z bounds how far it
    // stands off it at all.
    let worst = worst_off(&mesh, &|p| (p.z() - p.x() * p.y()).abs());
    assert!(worst <= deflection, "{worst:e} off the patch");
}

/// The grid a twisted patch's straight edges are sampled by grows until no
/// cell strays past half the deflection. Past the divisions it may take, it
/// is refused: it used to stop at its cap, still straying.
#[test]
fn a_twisted_grid_past_its_divisions_is_refused() {
    let at = |u: f64, v: f64| Point3::new(u, v, u * v);
    let unit = ((0.0, 1.0), (0.0, 1.0));
    let (n_u, n_v) = super::nurbs::untwisted_grid(&at, unit, (1, 1), 1e-4, 1024, None).unwrap();
    assert!(n_u <= 1024 && n_v <= 1024);
    #[allow(clippy::cast_precision_loss)]
    let stray = 0.25 / (n_u as f64 * n_v as f64);
    assert!(stray <= 0.5e-4, "{n_u} x {n_v} strays {stray}");
    let past = super::nurbs::untwisted_grid(&at, unit, (1, 1), 1e-8, 1024, None);
    assert!(
        matches!(past, Err(crate::OperationsError::TooManySamples { .. })),
        "{past:?}"
    );
}

/// The face mesher's tree stopped six levels below its 4 by 4 roots, 256
/// cells across: a B-spline quarter cylinder meshed to 1e-6 needs some 560
/// round its arc, and the tree left it 5.2e-6 off the cylinder.
#[test]
fn the_face_mesher_meshes_a_spline_face_past_its_former_tree_depth() {
    let mut topo = Topology::new();
    let face = nurbs_quarter_cylinder(&mut topo);
    let deflection = 1e-6;
    let mesh = tessellate(&topo, face, deflection).unwrap();
    let worst = worst_off(&mesh, &off_cylinder);
    assert!(worst <= deflection, "{worst:e} off the cylinder");
}

/// A whole B-spline torus of radii 3 and 1, closed both ways, goes to the
/// face mesher's periodic grid, which capped its grid at 65,536 cells:
/// meshed to 1e-4 it needs 1024 by 512, and the cap left it 3.1e-4 off the
/// torus.
#[test]
fn a_closed_spline_torus_past_65536_cells_meshes_within_its_deflection() {
    let mut topo = Topology::new();
    let surface = closed_rational_torus();
    assert!(surface.is_periodic_u() && surface.is_periodic_v());
    let face = iso_bounded_face(&mut topo, surface);
    let deflection = 1e-4;
    let mesh = tessellate(&topo, face, deflection).unwrap();
    let worst = worst_off(&mesh, &off_torus);
    assert!(worst <= deflection, "{worst:e} off the torus");
}

/// A straight profile x in [0, 1] whose pace crowds to x = 0 under weights
/// `w`, 1, 1, extruded 1 along z, and a flat sheet crowded so both ways, in
/// three poses: each iso-line lies on its chord, so every refiner holds the
/// patch on its first lines at deflections 1e-3, 1e-6 and 1e-9. A conic
/// profile crowded alike still divides.
#[test]
fn flat_patches_with_crowded_weights_hold_on_their_first_lines() {
    let turn = |angle: f64, axis: Vec3, shift: Vec3| {
        let k = axis * (1.0 / axis.length());
        let (sin, cos) = angle.sin_cos();
        move |p: Point3| {
            let v = Vec3::new(p.x(), p.y(), p.z());
            let r = v * cos + k.cross(v) * sin + k * (k.dot(v) * (1.0 - cos));
            Point3::new(r.x() + shift.x(), r.y() + shift.y(), r.z() + shift.z())
        }
    };
    let poses = [
        turn(0.0, Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, 0.0)),
        turn(0.7, Vec3::new(1.0, 2.0, 3.0), Vec3::new(5.0, -3.0, 2.0)),
        turn(2.1, Vec3::new(-2.0, 1.0, 0.5), Vec3::new(-100.0, 40.0, 7.0)),
    ];
    let (q2, q1) = (vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], vec![0.0, 0.0, 1.0, 1.0]);
    let unit = ((0.0, 1.0), (0.0, 1.0));
    let max = super::MAX_DIVISIONS;
    for w in [1e-3, 1e-6, 2.0_f64.powi(-20)] {
        for pose in &poses {
            let extrude = |profile: [(f64, f64); 3], weights: [f64; 3]| {
                NurbsSurface::new(
                    2,
                    1,
                    q2.clone(),
                    q1.clone(),
                    profile
                        .iter()
                        .map(|&(x, y)| {
                            vec![pose(Point3::new(x, y, 0.0)), pose(Point3::new(x, y, 1.0))]
                        })
                        .collect(),
                    weights.iter().map(|&k| vec![k, k]).collect(),
                )
                .unwrap()
            };
            let straight = extrude([(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)], [w, 1.0, 1.0]);
            let crowd = [w, 1.0, 1.0];
            let sheet = NurbsSurface::new(
                2,
                2,
                q2.clone(),
                q2.clone(),
                [0.0, 0.5, 1.0]
                    .iter()
                    .map(|&x| {
                        [0.0, 0.5, 1.0]
                            .iter()
                            .map(|&y| pose(Point3::new(x, y, 0.0)))
                            .collect()
                    })
                    .collect(),
                crowd
                    .iter()
                    .map(|&a| crowd.iter().map(|&b| a * b).collect())
                    .collect(),
            )
            .unwrap();
            for surface in [&straight, &sheet] {
                let at = |u: f64, v: f64| surface.evaluate(u, v);
                let normal_at = |u: f64, v: f64| surface.normal(u, v).unwrap();
                for deflection in [1e-3, 1e-6, 1e-9] {
                    for along_u in [true, false] {
                        let divisions = super::nurbs::iso_divisions_over(
                            &at,
                            &normal_at,
                            along_u,
                            unit,
                            deflection,
                            0.3,
                            (4096, max),
                        );
                        assert_eq!(divisions.ok(), Some(1), "w {w} at {deflection}");
                        let knots = if along_u {
                            surface.knots_u()
                        } else {
                            surface.knots_v()
                        };
                        let lines = super::nurbs::iso_breaks_over(
                            &at, &normal_at, along_u, unit, knots, deflection, 0.3, max,
                        );
                        assert_eq!(lines.map(|l| l.len()).ok(), Some(2));
                    }
                    let tree = tessellate_nurbs(surface, deflection, 0.3).map(|m| m.uvs.len());
                    assert_eq!(tree.ok(), Some(25), "w {w} at {deflection}");
                }
            }
            let half = std::f64::consts::FRAC_1_SQRT_2;
            let conic = extrude([(1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], [w, w * half, 1.0]);
            let at = |u: f64, v: f64| conic.evaluate(u, v);
            let normal_at = |u: f64, v: f64| conic.normal(u, v).unwrap();
            let divisions = super::nurbs::iso_divisions_over(
                &at,
                &normal_at,
                true,
                unit,
                1e-3,
                0.3,
                (4096, max),
            )
            .unwrap();
            assert!(divisions > 1, "the conic's divisions");
        }
    }
}

/// An arch 10 square, nine tenths of it over the first 1e-5 of its `u`,
/// with a hole whose sides run aslant from that span into the next. Seen
/// from above each side is straight, so the mesh covers the square less the
/// hole exactly.
#[test]
fn a_hole_aslant_across_a_fast_knot_span_is_cut_out_whole() {
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let at = |x: f64, y: f64| Point3::new(x, y, 0.08 * y * (10.0 - y));
    let net: Vec<Vec<Point3>> = [0.0, 9.0, 10.0]
        .map(|x| [(0.0, 0.0), (5.0, 4.0), (10.0, 0.0)].map(|(y, z)| Point3::new(x, y, z)))
        .map(Vec::from)
        .to_vec();
    let arch = NurbsSurface::new(
        1,
        2,
        vec![0.0, 0.0, 1e-5, 1.0, 1.0],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        net,
        vec![vec![1.0; 3]; 3],
    )
    .unwrap();
    let square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)];
    let slot = [(7.5, 2.0), (6.9, 2.6), (9.4, 7.0), (9.8, 6.4)];
    let mut topo = Topology::new();
    let [outer, hole] = [square, slot].map(|corners| {
        let vertices = corners.map(|(x, y)| topo.add_vertex(Vertex::new(at(x, y), 1e-7)));
        let edges = (0..4)
            .map(|i| {
                let (a, b) = (corners[i], corners[(i + 1) % 4]);
                let middle = at(f64::midpoint(a.0, b.0), f64::midpoint(a.1, b.1));
                let (a, b) = (at(a.0, a.1), at(b.0, b.1));
                let apex = middle + (middle - a) * 0.5 + (middle - b) * 0.5;
                let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
                let side = NurbsCurve::new(2, knots, vec![a, apex, b], vec![1.0; 3]).unwrap();
                let ends = (vertices[i], vertices[(i + 1) % 4]);
                let edge = Edge::new(ends.0, ends.1, EdgeCurve::NurbsCurve(side));
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        topo.add_wire(Wire::new(edges, true).unwrap())
    });
    let face = topo.add_face(Face::new(outer, vec![hole], FaceSurface::Nurbs(arch)));
    let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
    let solid = topo.add_solid(Solid::new(shell, vec![]));

    for deflection in [0.1, 0.01] {
        let mesh = tessellate_solid(&topo, solid, deflection).unwrap();
        let covered: f64 = mesh
            .indices
            .chunks(3)
            .map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]);
                (b - a).cross(c - a).z() / 2.0
            })
            .sum();
        let hole = (0..4).map(|i| {
            let (a, b) = (slot[i], slot[(i + 1) % 4]);
            (a.0 * b.1 - b.0 * a.1) / 2.0
        });
        let want = 100.0 - hole.sum::<f64>().abs();
        assert!(
            (covered - want).abs() < 1e-6,
            "deflection {deflection}: {covered} against {want}"
        );
    }
}

/// A trim runs along the grid or across it however many samples it has, and
/// though each lies a few millionths off its side.
#[test]
fn a_trim_runs_along_the_grid_whatever_its_samples() {
    let closed = |corners: &[(f64, f64)], samples: u32| -> Vec<(f64, f64)> {
        let ends = corners.iter().zip(corners.iter().cycle().skip(1));
        ends.flat_map(|(&a, &b)| {
            (0..samples).map(move |k| {
                let f = f64::from(k) / f64::from(samples);
                let off = if k % 2 == 0 { 2e-6 } else { -2e-6 };
                (
                    a.0 + (b.0 - a.0) * f + 3.0 * off,
                    a.1 + (b.1 - a.1) * f + 40.0 * off,
                )
            })
        })
        .collect()
    };
    let level = [
        (0.0, 0.0),
        (3.0, 0.0),
        (3.0, 20.0),
        (1.0, 20.0),
        (1.0, 40.0),
        (0.0, 40.0),
    ];
    let slanted = [(0.0, 0.0), (3.0, 0.0), (2.0, 40.0), (0.0, 40.0)];
    let barely = [(0.0, 0.0), (3.0, 0.0), (2.99, 40.0), (0.0, 40.0)];
    for samples in [1, 2, 7, 100, 30_000] {
        let along = |corners: &[(f64, f64)]| {
            super::nonplanar::runs_along_grid(closed(corners, samples), (3.0, 40.0))
        };
        assert!(along(&level), "{samples}");
        assert!(!along(&slanted), "{samples}");
        assert!(!along(&barely), "{samples}");
    }
}

/// A disc swept along a gentle path: every point of its wall is the disc's
/// radius off the path, and each triangle stays there within the deflection.
/// The wall's grid cells are long along the path and short round it, and no
/// triangle joins the wall's two sides across its curve.
#[test]
fn a_disc_swept_along_a_gentle_path_meshes_on_its_wall() {
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::nurbs::projection::project_point_to_curve;

    let turned = [(0.36, 0.48, -0.8), (-0.8, 0.6, 0.0), (0.48, 0.64, 0.6)];
    let upright = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)];
    let mirrored = [(-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)];
    for (pose, axes) in [
        ("upright", upright),
        ("turned", turned),
        ("mirrored", mirrored),
    ] {
        let [x_axis, _, up] = axes.map(|(x, y, z)| Vec3::new(x, y, z));
        let centre = Point3::new(0.0, 0.0, 0.0);
        let path = NurbsCurve::new(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            [(0.0, 0.0), (0.0, 20.0), (1.0, 40.0), (3.0, 60.0)]
                .map(|(x, z)| centre + x_axis * x + up * z)
                .to_vec(),
            vec![1.0; 4],
        )
        .unwrap();
        let mut topo = Topology::new();
        let circle = brepkit_math::curves::Circle3D::new(centre, up, 1.0).unwrap();
        let start = topo.add_vertex(Vertex::new(circle.evaluate(0.0), 1e-7));
        let rim = topo.add_edge(Edge::new(start, start, EdgeCurve::Circle(circle)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap());
        let plane = FaceSurface::Plane { normal: up, d: 0.0 };
        let disc = topo.add_face(Face::new(wire, vec![], plane));
        let solid = crate::sweep::sweep(&mut topo, disc, &path).unwrap();

        for deflection in [0.05, 0.02] {
            let mesh = tessellate_solid(&topo, solid, deflection).unwrap();
            assert!(super::is_watertight(&mesh), "{pose}, {deflection}: open");
            let mut on_wall = 0;
            for corners in mesh.indices.chunks(3) {
                let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[corners[k] as usize]);
                let middle = a + ((b - a) + (c - a)) * (1.0 / 3.0);
                let nearest = project_point_to_curve(&path, middle, 1e-9).unwrap();
                let on_cap = nearest.parameter < 1e-6 || nearest.parameter > 1.0 - 1e-6;
                on_wall += u32::from(!on_cap);
                assert!(
                    on_cap || (nearest.distance - 1.0).abs() < deflection,
                    "{pose}, deflection {deflection}: {middle:?} is {} off the path",
                    nearest.distance
                );
            }
            assert!(on_wall > 100, "{pose}, {deflection}: {on_wall} on the wall");
        }
    }
}

/// A face curved both ways, z = 0.02 x (10 - x) + 0.2 y (10 - y), its x run
/// over 400 times faster in its first knot span than in its second, with two
/// slots cut through it a thin web apart at each of twelve turns. The slots'
/// sides are straight from above, and drawn bent they would cross the web:
/// the mesh covers the square less the slots exactly.
#[test]
fn slots_at_every_turn_across_fast_knot_spans_are_cut_out_whole() {
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    // The height's polar form: its value at (a, a) is the height at a.
    let arc = |h: f64, (a, b): (f64, f64)| h * (5.0 * (a + b) - a * b);
    let at = |x: (f64, f64), y: (f64, f64)| {
        let (mx, my) = (f64::midpoint(x.0, x.1), f64::midpoint(y.0, y.1));
        Point3::new(mx, my, arc(0.02, x) + arc(0.2, y))
    };
    let legs = [(0.0, 4.7), (4.7, 10.0)];
    let rows = std::iter::once((0.0, 0.0)).chain(legs.iter().flat_map(|&(a, b)| [(a, b), (b, b)]));
    let net: Vec<Vec<Point3>> = rows
        .map(|x| {
            [(0.0, 0.0), (0.0, 10.0), (10.0, 10.0)]
                .map(|y| at(x, y))
                .to_vec()
        })
        .collect();
    let knots = vec![0.0, 0.0, 0.0, 0.0022, 0.0022, 1.0, 1.0, 1.0];
    let ends = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let weights = vec![vec![1.0; 3]; net.len()];
    let dome = NurbsSurface::new(2, 2, knots, ends.clone(), net, weights).unwrap();

    for turn in 0..12 {
        let (sin, cos) = (f64::from(turn) * std::f64::consts::PI / 12.0).sin_cos();
        let slot = |(x, y): (f64, f64)| {
            [(-1.5, -0.25), (1.5, -0.25), (1.5, 0.25), (-1.5, 0.25)]
                .map(|(a, b)| (a + x, b + y))
                .map(|(a, b)| (5.0 + cos * a - sin * b, 5.0 + sin * a + cos * b))
        };
        let square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)];
        let mut topo = Topology::new();
        let loops = [square, slot((-0.3, -0.27)), slot((0.3, 0.27))];
        let [outer, left, right] = loops.map(|corners| {
            let vertices =
                corners.map(|(x, y)| topo.add_vertex(Vertex::new(at((x, x), (y, y)), 1e-7)));
            let edges = (0..4)
                .map(|i| {
                    let (a, b) = (corners[i], corners[(i + 1) % 4]);
                    let points = [(a, a), (a, b), (b, b)].map(|(a, b)| at((a.0, b.0), (a.1, b.1)));
                    let side =
                        NurbsCurve::new(2, ends.clone(), points.to_vec(), vec![1.0; 3]).unwrap();
                    let edge = Edge::new(
                        vertices[i],
                        vertices[(i + 1) % 4],
                        EdgeCurve::NurbsCurve(side),
                    );
                    OrientedEdge::new(topo.add_edge(edge), true)
                })
                .collect();
            topo.add_wire(Wire::new(edges, true).unwrap())
        });
        let surface = FaceSurface::Nurbs(dome.clone());
        let face = topo.add_face(Face::new(outer, vec![left, right], surface));
        let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
        let solid = topo.add_solid(Solid::new(shell, vec![]));
        let mesh = tessellate_solid(&topo, solid, 0.02).unwrap();
        let covered: f64 = mesh
            .indices
            .chunks(3)
            .map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]);
                (b - a).cross(c - a).z() / 2.0
            })
            .sum();
        assert!((covered - 97.0).abs() < 1e-6, "turn {turn}: {covered}");
    }
}

/// A wall of four legs run over in the first billionth of its domain, the
/// surface standing still over the rest, where each sample of its speed falls
/// and where a normal is only rounding.
#[test]
fn a_wall_that_stands_still_past_its_shape_meshes_whole() {
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;

    let corners = [(0.0, 0.0), (3.0, 0.0), (3.0, 2.0), (5.0, 2.0), (5.0, 6.0)];
    let knots = vec![0.0, 0.0, 1e-10, 2e-10, 3e-10, 4e-10, 1.0, 1.0];
    let rows = [0.0, 7.0].map(|z| {
        let mut row: Vec<_> = corners.iter().map(|&(x, y)| Point3::new(x, y, z)).collect();
        row.push(row[4]);
        row
    });
    let net = (0..6).map(|i| vec![rows[0][i], rows[1][i]]).collect();
    let wall = NurbsSurface::new(
        1,
        1,
        knots.clone(),
        vec![0.0, 0.0, 1.0, 1.0],
        net,
        vec![vec![1.0; 2]; 6],
    )
    .unwrap();
    let mut topo = Topology::new();
    let [bottom, top] = rows.map(|row| {
        let ends = [row[0], row[5]].map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
        let curve = NurbsCurve::new(1, knots.clone(), row, vec![1.0; 6]).unwrap();
        let edge = topo.add_edge(Edge::new(ends[0], ends[1], EdgeCurve::NurbsCurve(curve)));
        (ends, edge)
    });
    let [left, right] =
        [0, 1].map(|i| topo.add_edge(Edge::new(bottom.0[i], top.0[i], EdgeCurve::Line)));
    let edges = vec![
        OrientedEdge::new(bottom.1, true),
        OrientedEdge::new(right, true),
        OrientedEdge::new(top.1, false),
        OrientedEdge::new(left, false),
    ];
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(wall)));
    let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
    let solid = topo.add_solid(Solid::new(shell, vec![]));
    let mesh = tessellate_solid(&topo, solid, 0.01).unwrap();
    let area: f64 = mesh
        .indices
        .chunks(3)
        .map(|t| {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize]);
            (b - a).cross(c - a).length() / 2.0
        })
        .sum();
    assert!((area - 77.0).abs() < 1e-9, "{area}");
    assert_eq!(mesh.indices.len() / 3, 8);
}
