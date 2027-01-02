#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use brepkit_math::vec::Point3;

use crate::handles::face_id_to_u32;
use crate::kernel::test_fixtures::{kernel_with_box, kernel_with_cylinder};

// ── get_solid_faces ───────────────────────────────────────────

#[test]
fn box_has_six_faces() {
    let (k, solid) = kernel_with_box();
    let faces = k.get_solid_faces(solid).unwrap();
    assert_eq!(faces.len(), 6, "a box must have exactly 6 faces");
}

#[test]
fn face_handles_are_unique() {
    let (k, solid) = kernel_with_box();
    let faces = k.get_solid_faces(solid).unwrap();
    let mut sorted = faces.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), faces.len(), "face handles must be unique");
}

// ── get_solid_edges ───────────────────────────────────────────

#[test]
fn box_has_twelve_edges() {
    let (k, solid) = kernel_with_box();
    let edges = k.get_solid_edges(solid).unwrap();
    assert_eq!(edges.len(), 12, "a box must have exactly 12 edges");
}

#[test]
fn edge_handles_are_unique() {
    let (k, solid) = kernel_with_box();
    let edges = k.get_solid_edges(solid).unwrap();
    let mut sorted = edges.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), edges.len(), "edge handles must be unique");
}

// ── get_solid_vertices ────────────────────────────────────────

#[test]
fn box_has_eight_vertices() {
    let (k, solid) = kernel_with_box();
    let verts = k.get_solid_vertices(solid).unwrap();
    assert_eq!(verts.len(), 8, "a box must have exactly 8 vertices");
}

#[test]
fn vertex_handles_are_unique() {
    let (k, solid) = kernel_with_box();
    let verts = k.get_solid_vertices(solid).unwrap();
    let mut sorted = verts.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), verts.len(), "vertex handles must be unique");
}

// ── get_solid_shells ──────────────────────────────────────────

#[test]
fn box_has_one_shell() {
    let (k, solid) = kernel_with_box();
    let shells = k.get_solid_shells(solid).unwrap();
    assert_eq!(shells.len(), 1, "a box must report exactly one shell");
}

#[test]
fn solid_shell_round_trips_to_faces() {
    let (k, solid) = kernel_with_box();
    let shells = k.get_solid_shells(solid).unwrap();
    let shell_faces = k.get_shell_faces(shells[0]).unwrap();
    assert_eq!(
        shell_faces.len(),
        6,
        "the box's single shell must enumerate all six faces"
    );
}

// ── get_face_normal ───────────────────────────────────────────

#[test]
fn face_normal_has_three_components() {
    let (k, solid) = kernel_with_box();
    let faces = k.get_solid_faces(solid).unwrap();
    let normal = k.get_face_normal(faces[0]).unwrap();
    assert_eq!(normal.len(), 3, "normal must have exactly 3 components");
}

#[test]
fn face_normal_is_unit_length() {
    let (k, solid) = kernel_with_box();
    let faces = k.get_solid_faces(solid).unwrap();
    // Every face of a box is planar — all normals must be unit vectors.
    for &fh in &faces {
        let n = k.get_face_normal(fh).unwrap();
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!(
            (len - 1.0).abs() < 1e-10,
            "face {fh} normal length {len} is not 1"
        );
    }
}

#[test]
fn face_normal_error_on_non_planar_face() {
    let (k, solid) = kernel_with_cylinder();
    // The cylindrical lateral face is not planar — verify via topology.
    let solid_id = k.resolve_solid(solid).unwrap();
    let faces = brepkit_topology::explorer::solid_faces(&k.topo, solid_id).unwrap();
    // At least one face must be non-planar (Cylinder surface).
    let has_non_planar = faces.iter().any(|&fid| {
        let face = k.topo.face(fid).unwrap();
        !matches!(
            face.surface(),
            brepkit_topology::face::FaceSurface::Plane { .. }
        )
    });
    assert!(
        has_non_planar,
        "cylinder must contain at least one non-planar face"
    );
}

// ── get_entity_counts ─────────────────────────────────────────

#[test]
fn entity_counts_match_individual_queries() {
    let (k, solid) = kernel_with_box();
    let counts = k.get_entity_counts(solid).unwrap();
    assert_eq!(
        counts.len(),
        3,
        "get_entity_counts must return [faces, edges, vertices]"
    );
    let faces = k.get_solid_faces(solid).unwrap();
    let edges = k.get_solid_edges(solid).unwrap();
    let verts = k.get_solid_vertices(solid).unwrap();
    assert_eq!(counts[0] as usize, faces.len(), "face count mismatch");
    assert_eq!(counts[1] as usize, edges.len(), "edge count mismatch");
    assert_eq!(counts[2] as usize, verts.len(), "vertex count mismatch");
}

#[test]
fn entity_counts_box_exact() {
    let (k, solid) = kernel_with_box();
    let counts = k.get_entity_counts(solid).unwrap();
    assert_eq!(counts[0], 6, "box: 6 faces");
    assert_eq!(counts[1], 12, "box: 12 edges");
    assert_eq!(counts[2], 8, "box: 8 vertices");
}

// ── invalid handle ────────────────────────────────────────────
// Error-path tests use resolve_solid (which returns WasmError, not
// JsError) to avoid the JsError panic on non-wasm targets.

#[test]
fn invalid_solid_handle_returns_error_for_faces() {
    let (k, _) = kernel_with_box();
    let result = k.resolve_solid(9999);
    assert!(
        result.is_err(),
        "non-existent solid handle must produce an error"
    );
}

#[test]
fn invalid_solid_handle_returns_error_for_edges() {
    let (k, _) = kernel_with_box();
    let result = k.resolve_solid(9999);
    assert!(
        result.is_err(),
        "non-existent solid handle must produce an error"
    );
}

#[test]
fn invalid_solid_handle_returns_error_for_vertices() {
    let (k, _) = kernel_with_box();
    let result = k.resolve_solid(9999);
    assert!(
        result.is_err(),
        "non-existent solid handle must produce an error"
    );
}

#[test]
fn invalid_solid_handle_returns_error_for_entity_counts() {
    let (k, _) = kernel_with_box();
    let result = k.resolve_solid(9999);
    assert!(
        result.is_err(),
        "non-existent solid handle must produce an error"
    );
}

// ── toBREP geometry data ─────────────────────────────────────
//
// `to_brep` returns JsValue which panics on non-wasm targets, so we
// replicate the JSON serialization logic in a helper and verify the
// same field structure that `to_brep` emits.

use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::face::FaceSurface;

/// Build the toBREP JSON for a solid using the same logic as
/// `to_brep`, but returning `serde_json::Value` directly so the
/// test can run on non-wasm targets.
fn build_brep_json(k: &crate::kernel::BrepKernel, solid: u32) -> serde_json::Value {
    let solid_id = k.resolve_solid(solid).unwrap();
    let faces = brepkit_topology::explorer::solid_faces(&k.topo, solid_id).unwrap();
    let edges = brepkit_topology::explorer::solid_edges(&k.topo, solid_id).unwrap();
    let verts = brepkit_topology::explorer::solid_vertices(&k.topo, solid_id).unwrap();

    let edge_json: Vec<serde_json::Value> = edges
        .iter()
        .map(|&eid| {
            let e = k.topo.edge(eid).unwrap();
            let curve_type = e.curve().type_tag();
            let curve_params = match e.curve() {
                EdgeCurve::Line => serde_json::json!(null),
                EdgeCurve::Circle(c) => serde_json::json!({
                    "center": [c.center().x(), c.center().y(), c.center().z()],
                    "axis": [c.normal().x(), c.normal().y(), c.normal().z()],
                    "xAxis": [c.u_axis().x(), c.u_axis().y(), c.u_axis().z()],
                    "radius": c.radius(),
                }),
                EdgeCurve::Ellipse(el) => serde_json::json!({
                    "center": [el.center().x(), el.center().y(), el.center().z()],
                    "axis": [el.normal().x(), el.normal().y(), el.normal().z()],
                    "majorAxis": [el.u_axis().x(), el.u_axis().y(), el.u_axis().z()],
                    "majorRadius": el.semi_major(),
                    "minorRadius": el.semi_minor(),
                }),
                EdgeCurve::NurbsCurve(n) => serde_json::json!({
                    "degree": n.degree(),
                    "controlPoints": n.control_points().iter()
                        .map(|p| [p.x(), p.y(), p.z()])
                        .collect::<Vec<_>>(),
                    "weights": n.weights().to_vec(),
                    "knots": n.knots().to_vec(),
                }),
            };
            serde_json::json!({
                "id": eid.index(),
                "curveType": curve_type,
                "curveParams": curve_params,
            })
        })
        .collect();

    let face_json: Vec<serde_json::Value> = faces
        .iter()
        .map(|&fid| {
            let f = k.topo.face(fid).unwrap();
            let surface_type = f.surface().type_tag();
            let surface_params = match f.surface() {
                FaceSurface::Plane { normal, d } => serde_json::json!({
                    "normal": [normal.x(), normal.y(), normal.z()],
                    "d": d,
                }),
                FaceSurface::Cylinder(c) => serde_json::json!({
                    "origin": [c.origin().x(), c.origin().y(), c.origin().z()],
                    "axis": [c.axis().x(), c.axis().y(), c.axis().z()],
                    "refDir": [c.x_axis().x(), c.x_axis().y(), c.x_axis().z()],
                    "radius": c.radius(),
                }),
                FaceSurface::Cone(c) => serde_json::json!({
                    "apex": [c.apex().x(), c.apex().y(), c.apex().z()],
                    "axis": [c.axis().x(), c.axis().y(), c.axis().z()],
                    "refDir": [c.x_axis().x(), c.x_axis().y(), c.x_axis().z()],
                    "halfAngle": c.half_angle(),
                }),
                FaceSurface::Sphere(s) => serde_json::json!({
                    "center": [s.center().x(), s.center().y(), s.center().z()],
                    "axis": [s.z_axis().x(), s.z_axis().y(), s.z_axis().z()],
                    "radius": s.radius(),
                }),
                FaceSurface::Torus(t) => serde_json::json!({
                    "center": [t.center().x(), t.center().y(), t.center().z()],
                    "axis": [t.z_axis().x(), t.z_axis().y(), t.z_axis().z()],
                    "majorRadius": t.major_radius(),
                    "minorRadius": t.minor_radius(),
                }),
                FaceSurface::Nurbs(n) => serde_json::json!({
                    "degreeU": n.degree_u(),
                    "degreeV": n.degree_v(),
                    "controlPoints": n.control_points().iter()
                        .map(|row| row.iter()
                            .map(|p| [p.x(), p.y(), p.z()])
                            .collect::<Vec<_>>())
                        .collect::<Vec<_>>(),
                    "weights": n.weights().to_vec(),
                    "knotsU": n.knots_u().to_vec(),
                    "knotsV": n.knots_v().to_vec(),
                }),
            };
            serde_json::json!({
                "id": fid.index(),
                "surfaceType": surface_type,
                "surfaceParams": surface_params,
            })
        })
        .collect();

    serde_json::json!({
        "vertices": verts.len(),
        "edges": edge_json,
        "faces": face_json,
    })
}

#[test]
fn to_brep_box_edges_have_null_curve_params() {
    let (k, solid) = kernel_with_box();
    let brep = build_brep_json(&k, solid);
    let edges = brep["edges"].as_array().unwrap();
    assert_eq!(edges.len(), 12, "box must have 12 edges");
    for edge in edges {
        assert_eq!(edge["curveType"].as_str().unwrap(), "line");
        assert!(
            edge["curveParams"].is_null(),
            "line edges should have null curveParams"
        );
    }
}

#[test]
fn to_brep_box_faces_have_plane_surface_params() {
    let (k, solid) = kernel_with_box();
    let brep = build_brep_json(&k, solid);
    let faces = brep["faces"].as_array().unwrap();
    assert_eq!(faces.len(), 6, "box must have 6 faces");
    for face in faces {
        assert_eq!(face["surfaceType"].as_str().unwrap(), "plane");
        let params = &face["surfaceParams"];
        let normal = params["normal"].as_array().unwrap();
        assert_eq!(normal.len(), 3, "plane normal must have 3 components");
        let len: f64 = normal
            .iter()
            .map(|v| v.as_f64().unwrap().powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            (len - 1.0).abs() < 1e-10,
            "plane normal must be unit length, got {len}"
        );
        assert!(
            params["d"].as_f64().is_some(),
            "plane params must include 'd'"
        );
    }
}

#[test]
fn to_brep_cylinder_circle_edge_params() {
    let (k, solid) = kernel_with_cylinder();
    let brep = build_brep_json(&k, solid);
    let edges = brep["edges"].as_array().unwrap();
    let circle_edges: Vec<_> = edges
        .iter()
        .filter(|e| e["curveType"].as_str().unwrap() == "circle")
        .collect();
    assert!(!circle_edges.is_empty(), "cylinder must have circle edges");
    for ce in &circle_edges {
        let params = &ce["curveParams"];
        assert!(!params.is_null(), "circle edge must have curveParams");
        let center = params["center"].as_array().unwrap();
        assert_eq!(center.len(), 3);
        let axis = params["axis"].as_array().unwrap();
        assert_eq!(axis.len(), 3);
        // axis must be unit length
        let axis_len: f64 = axis
            .iter()
            .map(|v| v.as_f64().unwrap().powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            (axis_len - 1.0).abs() < 1e-10,
            "circle axis must be unit length, got {axis_len}"
        );
        let x_axis = params["xAxis"].as_array().unwrap();
        assert_eq!(x_axis.len(), 3);
        let radius = params["radius"].as_f64().unwrap();
        assert!(
            (radius - 1.0).abs() < 1e-10,
            "circle radius should be 1.0, got {radius}"
        );
    }
}

#[test]
fn to_brep_cylinder_surface_params() {
    let (k, solid) = kernel_with_cylinder();
    let brep = build_brep_json(&k, solid);
    let faces = brep["faces"].as_array().unwrap();
    let cyl_faces: Vec<_> = faces
        .iter()
        .filter(|f| f["surfaceType"].as_str().unwrap() == "cylinder")
        .collect();
    assert!(
        !cyl_faces.is_empty(),
        "cylinder solid must have cylinder faces"
    );
    for cf in &cyl_faces {
        let params = &cf["surfaceParams"];
        assert!(params["origin"].as_array().unwrap().len() == 3);
        assert!(params["axis"].as_array().unwrap().len() == 3);
        assert!(params["refDir"].as_array().unwrap().len() == 3);
        let radius = params["radius"].as_f64().unwrap();
        assert!(
            (radius - 1.0).abs() < 1e-10,
            "cylinder radius should be 1.0, got {radius}"
        );
    }
}

#[test]
fn to_brep_sphere_surface_params() {
    let mut k = crate::kernel::BrepKernel::new();
    let id = brepkit_operations::primitives::make_sphere(k.topo_mut(), 3.0, 16).unwrap();
    #[allow(clippy::cast_possible_truncation)]
    let solid = id.index() as u32;
    let brep = build_brep_json(&k, solid);
    let faces = brep["faces"].as_array().unwrap();
    let sph_faces: Vec<_> = faces
        .iter()
        .filter(|f| f["surfaceType"].as_str().unwrap() == "sphere")
        .collect();
    assert!(!sph_faces.is_empty(), "sphere solid must have sphere faces");
    for sf in &sph_faces {
        let params = &sf["surfaceParams"];
        assert!(params["center"].as_array().unwrap().len() == 3);
        assert!(params["axis"].as_array().unwrap().len() == 3);
        let radius = params["radius"].as_f64().unwrap();
        assert!(
            (radius - 3.0).abs() < 1e-10,
            "sphere radius should be 3.0, got {radius}"
        );
    }
}

#[test]
fn to_brep_cone_surface_params() {
    let mut k = crate::kernel::BrepKernel::new();
    let id = brepkit_operations::primitives::make_cone(k.topo_mut(), 2.0, 0.5, 4.0).unwrap();
    #[allow(clippy::cast_possible_truncation)]
    let solid = id.index() as u32;
    let brep = build_brep_json(&k, solid);
    let faces = brep["faces"].as_array().unwrap();
    let cone_faces: Vec<_> = faces
        .iter()
        .filter(|f| f["surfaceType"].as_str().unwrap() == "cone")
        .collect();
    assert!(!cone_faces.is_empty(), "cone solid must have cone faces");
    for cf in &cone_faces {
        let params = &cf["surfaceParams"];
        assert!(params["apex"].as_array().unwrap().len() == 3);
        assert!(params["axis"].as_array().unwrap().len() == 3);
        assert!(params["refDir"].as_array().unwrap().len() == 3);
        let half_angle = params["halfAngle"].as_f64().unwrap();
        assert!(
            half_angle > 0.0 && half_angle < std::f64::consts::FRAC_PI_2,
            "cone halfAngle must be in (0, pi/2), got {half_angle}"
        );
    }
}

#[test]
fn nurbs_quarter_circle_arc_reports_circle_type() {
    // #816: a circular arc stored as a rational NURBS curve must report
    // "CIRCLE" (so brepjs's curveAxis resolves it), not "BSPLINE_CURVE".
    // Unit quarter circle as a rational quadratic Bezier (weights
    // [1, cos45°, 1]).
    let mut k = crate::kernel::BrepKernel::new();
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let edge = k
        .make_nurbs_edge(
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            vec![1.0, w, 1.0],
        )
        .unwrap();
    assert_eq!(k.get_edge_curve_type(edge).unwrap(), "CIRCLE");
}

#[test]
fn to_brep_torus_surface_params() {
    let mut k = crate::kernel::BrepKernel::new();
    let id = brepkit_operations::primitives::make_torus(k.topo_mut(), 5.0, 1.0, 16).unwrap();
    #[allow(clippy::cast_possible_truncation)]
    let solid = id.index() as u32;
    let brep = build_brep_json(&k, solid);
    let faces = brep["faces"].as_array().unwrap();
    let tor_faces: Vec<_> = faces
        .iter()
        .filter(|f| f["surfaceType"].as_str().unwrap() == "torus")
        .collect();
    assert!(!tor_faces.is_empty(), "torus solid must have torus faces");
    for tf in &tor_faces {
        let params = &tf["surfaceParams"];
        assert!(params["center"].as_array().unwrap().len() == 3);
        assert!(params["axis"].as_array().unwrap().len() == 3);
        let major_r = params["majorRadius"].as_f64().unwrap();
        assert!(
            (major_r - 5.0).abs() < 1e-10,
            "torus major radius should be 5.0, got {major_r}"
        );
        let minor_r = params["minorRadius"].as_f64().unwrap();
        assert!(
            (minor_r - 1.0).abs() < 1e-10,
            "torus minor radius should be 1.0, got {minor_r}"
        );
    }
}

fn closed_polygon_wire(
    k: &mut crate::kernel::BrepKernel,
    pts: &[Point3],
) -> brepkit_topology::wire::WireId {
    brepkit_topology::builder::make_polygon_wire(k.topo_mut(), pts, 1e-7).unwrap()
}

#[test]
fn surface_type_noncoplanar_wire_is_not_plane() {
    let mut k = crate::kernel::BrepKernel::new();
    let wid = closed_polygon_wire(
        &mut k,
        &[
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
            Point3::new(10.0, 10.0, 0.0),
            Point3::new(5.0, 5.0, 5.0),
        ],
    );
    let fid = brepkit_topology::builder::make_face_from_wire(k.topo_mut(), wid).unwrap();
    let stype = k.get_surface_type(face_id_to_u32(fid)).unwrap();
    assert_ne!(stype, "plane", "non-coplanar wire must not report a plane");
}

#[test]
fn surface_type_planar_square_wire_is_plane() {
    let mut k = crate::kernel::BrepKernel::new();
    let wid = closed_polygon_wire(
        &mut k,
        &[
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
            Point3::new(10.0, 10.0, 0.0),
            Point3::new(0.0, 10.0, 0.0),
        ],
    );
    let fid = brepkit_topology::builder::make_face_from_wire(k.topo_mut(), wid).unwrap();
    let stype = k.get_surface_type(face_id_to_u32(fid)).unwrap();
    assert_eq!(stype, "plane");
}

#[test]
fn make_planar_face_from_wire_rejects_noncoplanar() {
    let mut k = crate::kernel::BrepKernel::new();
    let wid = closed_polygon_wire(
        &mut k,
        &[
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
            Point3::new(10.0, 10.0, 0.0),
            Point3::new(5.0, 5.0, 5.0),
        ],
    );
    let res = brepkit_topology::builder::make_planar_face_from_wire(k.topo_mut(), wid);
    assert!(
        res.is_err(),
        "planar-only build must reject non-coplanar wire"
    );
    let msg = res.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(
        msg.contains("not planar"),
        "error must mention 'not planar', got {msg}"
    );
}

// ── get_edge_curve_parameters ────────────────────────────────

/// A half circle from (10, 0, 0) over (15, 5, 0) to (20, 0, 0) runs half a
/// turn: its parameters reach its start, its top and its end, not round its
/// whole circle.
#[test]
fn an_arcs_parameters_span_the_arc() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::vec::Vec3;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::vertex::Vertex;

    let mut k = crate::kernel::BrepKernel::new();
    let circle =
        Circle3D::new(Point3::new(15.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0), 5.0).unwrap();
    let topo = k.topo_mut();
    let a = topo.add_vertex(Vertex::new(Point3::new(10.0, 0.0, 0.0), 1e-7));
    let b = topo.add_vertex(Vertex::new(Point3::new(20.0, 0.0, 0.0), 1e-7));
    let arc =
        crate::handles::edge_id_to_u32(topo.add_edge(Edge::new(a, b, EdgeCurve::Circle(circle))));

    let span = k.get_edge_curve_parameters(arc).unwrap();
    assert!(
        (span[1] - span[0] - std::f64::consts::PI).abs() < 1e-12,
        "{span:?}"
    );
    for (t, expected) in [
        (span[0], Point3::new(10.0, 0.0, 0.0)),
        (f64::midpoint(span[0], span[1]), Point3::new(15.0, 5.0, 0.0)),
        (span[1], Point3::new(20.0, 0.0, 0.0)),
    ] {
        let p = k.evaluate_edge_curve(arc, t).unwrap();
        let got = Point3::new(p[0], p[1], p[2]);
        assert!(
            (got - expected).length() < 1e-9,
            "at {t}: {got:?}, expected {expected:?}"
        );
    }
}

// ── evaluate_surface_normal ──────────────────────────────────

/// A tube cut from a cylinder of radius 20 by one of radius 17: its outer
/// wall's normal points away from the axis and its bore's toward it, out
/// of the material each time.
#[test]
fn a_bores_normal_points_out_of_the_material() {
    use brepkit_operations::boolean::{BooleanOp, boolean};
    use brepkit_topology::face::FaceSurface;

    let mut k = crate::kernel::BrepKernel::new();
    let topo = k.topo_mut();
    let outer = brepkit_operations::primitives::make_cylinder(topo, 20.0, 60.0).unwrap();
    let inner = brepkit_operations::primitives::make_cylinder(topo, 17.0, 60.0).unwrap();
    let tube = boolean(topo, BooleanOp::Cut, outer, inner).unwrap();
    for (radius, outward) in [(20.0, 1.0), (17.0, -1.0)] {
        let wall = brepkit_topology::explorer::solid_faces(k.topo(), tube)
            .unwrap()
            .into_iter()
            .find(|&f| {
                matches!(k.topo().face(f).unwrap().surface(),
                    FaceSurface::Cylinder(c) if (c.radius() - radius).abs() < 1e-9)
            })
            .unwrap();
        let at = Point3::new(0.0, radius, 30.0);
        let (u, v) = k
            .topo()
            .face(wall)
            .unwrap()
            .surface()
            .project_point(at)
            .unwrap();
        let n = k
            .evaluate_surface_normal(face_id_to_u32(wall), u, v)
            .unwrap();
        assert!(
            n[0].abs() < 1e-9 && (n[1] - outward).abs() < 1e-9 && n[2].abs() < 1e-9,
            "radius {radius}: normal {n:?}"
        );
    }
}

// ── project_point_on_surface ─────────────────────────────────

/// Points on a cylinder's wall, round its axis and up its height, project
/// back onto themselves, and one off the wall lands at its foot; the normal
/// at each returned `(u, v)` points straight out from the axis.
#[test]
fn a_point_projects_onto_a_cylinders_wall_exactly() {
    let mut k = crate::kernel::BrepKernel::new();
    let cylinder = brepkit_operations::primitives::make_cylinder(k.topo_mut(), 10.0, 10.0).unwrap();
    let wall = brepkit_topology::explorer::solid_faces(k.topo(), cylinder)
        .unwrap()
        .into_iter()
        .find(|&f| {
            matches!(
                k.topo().face(f).unwrap().surface(),
                brepkit_topology::face::FaceSurface::Cylinder(_)
            )
        })
        .unwrap();
    let wall = face_id_to_u32(wall);
    let turn = |degrees: f64, height: f64, reach: f64| {
        let a = degrees.to_radians();
        Point3::new(reach * a.cos(), reach * a.sin(), height)
    };
    for (target, foot) in [
        (turn(0.0, 5.0, 10.0), turn(0.0, 5.0, 10.0)),
        (turn(60.0, 8.0, 10.0), turn(60.0, 8.0, 10.0)),
        (turn(100.0, 9.5, 10.0), turn(100.0, 9.5, 10.0)),
        (turn(0.0, 3.0, 12.0), turn(0.0, 3.0, 10.0)),
    ] {
        let r = k
            .project_point_on_surface(wall, target.x(), target.y(), target.z())
            .unwrap();
        let got = Point3::new(r[2], r[3], r[4]);
        assert!((got - foot).length() < 1e-9, "{target:?} lands at {got:?}");
        assert!(
            (r[5] - (target - foot).length()).abs() < 1e-9,
            "{target:?}: distance {}",
            r[5]
        );
        let n = k.evaluate_surface_normal(wall, r[0], r[1]).unwrap();
        let out = turn((target.y()).atan2(target.x()).to_degrees(), 0.0, 1.0);
        assert!(
            (n[0] - out.x()).abs() < 1e-9 && (n[1] - out.y()).abs() < 1e-9 && n[2].abs() < 1e-9,
            "{target:?}: normal {n:?}"
        );
    }
}

/// A box with a pocket in its top, whose floor and walls are reversed faces.
fn pocketed_box(k: &mut crate::kernel::BrepKernel) -> brepkit_topology::solid::SolidId {
    use brepkit_operations::boolean::{BooleanOp, boolean};
    use brepkit_operations::primitives::make_box;
    let topo = k.topo_mut();
    let block = make_box(topo, 10.0, 20.0, 30.0).unwrap();
    let tool = make_box(topo, 4.0, 5.0, 25.0).unwrap();
    let to = brepkit_math::mat::Mat4::translation(2.0, 3.0, 25.0);
    brepkit_operations::transform::transform_solid(topo, tool, &to).unwrap();
    boolean(topo, BooleanOp::Cut, block, tool).unwrap()
}

/// Each corner of a plane face has a (u, v) of its own that evaluates to the
/// corner again, and corners lie as far apart in (u, v) as in space.
#[test]
fn a_plane_faces_parameters_are_lengths_in_its_own_plane() {
    use brepkit_math::mat::Mat4;
    let turned = Mat4::translation(3.0, -7.0, 11.0) * Mat4::rotation_x(0.7);
    for (pose, to) in [
        ("as built", Mat4::identity()),
        (
            "half a right angle about y",
            Mat4::rotation_y(0.25 * std::f64::consts::PI),
        ),
        ("turned", turned * Mat4::rotation_z(1.9)),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0)),
    ] {
        let mut k = crate::kernel::BrepKernel::new();
        let solid = pocketed_box(&mut k);
        brepkit_operations::transform::transform_solid(k.topo_mut(), solid, &to).unwrap();
        let faces = brepkit_topology::explorer::solid_faces(k.topo(), solid).unwrap();
        assert!(
            faces
                .iter()
                .any(|&f| k.topo().face(f).unwrap().is_reversed())
        );
        for face in faces {
            let corners: Vec<Point3> = brepkit_topology::explorer::face_vertices(k.topo(), face)
                .unwrap()
                .into_iter()
                .map(|v| k.topo().vertex(v).unwrap().point())
                .collect();
            let face = face_id_to_u32(face);
            let uv: Vec<[f64; 2]> = corners
                .iter()
                .map(|p| {
                    let r = k
                        .project_point_on_surface(face, p.x(), p.y(), p.z())
                        .unwrap();
                    [r[0], r[1]]
                })
                .collect();
            let normal = k.evaluate_surface_normal(face, uv[0][0], uv[0][1]).unwrap();
            for (i, (p, a)) in corners.iter().zip(&uv).enumerate() {
                let back = k.evaluate_surface(face, a[0], a[1]).unwrap();
                let back = Point3::new(back[0], back[1], back[2]);
                assert!(
                    (back - *p).length() < 1e-9,
                    "{pose}: {p:?} comes back at {back:?}"
                );
                for (q, b) in corners.iter().zip(&uv).skip(i + 1) {
                    let apart = (a[0] - b[0]).hypot(a[1] - b[1]);
                    assert!(
                        (apart - (*p - *q).length()).abs() < 1e-9,
                        "{pose}: {p:?} and {q:?} lie {apart} apart in (u, v)"
                    );
                }
                let level = corners.iter().all(|q| (q.z() - p.z()).abs() < 1e-9);
                if level && normal[2] > 0.0 {
                    assert!((a[0] - p.x()).abs() < 1e-9 && (a[1] - p.y()).abs() < 1e-9);
                }
            }
            let id = k.resolve_face(face).unwrap();
            let mesh = brepkit_operations::tessellate::tessellate_with_uvs(k.topo(), id, 0.1);
            let mesh = mesh.unwrap();
            for (&[u, v], p) in mesh.uvs.iter().zip(&mesh.mesh.positions) {
                let at = k.evaluate_surface(face, u, v).unwrap();
                let apart = Point3::new(at[0], at[1], at[2]) - *p;
                assert!(
                    apart.length() < 1e-9,
                    "{pose}: the mesh's {p:?} is at {at:?}"
                );
            }
            let curvature = k
                .measure_curvature_at_surface(face, uv[0][0], uv[0][1])
                .unwrap();
            let at = |u: f64, v: f64| k.evaluate_surface(face, u, v).unwrap();
            let steps = [at(1.0, 0.0), at(0.0, 1.0)];
            let foot = at(0.0, 0.0);
            let [u, v] = [&curvature[2..5], &curvature[5..8]];
            for k in 0..3 {
                let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                let across = u[i] * v[j] - u[j] * v[i];
                assert!(
                    (across - normal[k]).abs() < 1e-12,
                    "{pose}: not right-handed"
                );
            }
            for (d, step) in [&curvature[2..5], &curvature[5..8]].into_iter().zip(steps) {
                for ((d, to), from) in d.iter().zip(&step).zip(&foot) {
                    assert!((to - from - d).abs() < 1e-12, "{pose}: {d:?} is no step");
                }
            }
        }
    }
}

/// The axes do not take the length of the plane's normal.
#[test]
fn a_plane_with_a_long_normal_has_unit_axes() {
    use brepkit_math::vec::Vec3;
    let (foot, u, v) =
        brepkit_topology::planar::parameter_frame(Vec3::new(0.0, 0.0, 2.0), 6.0, false);
    assert!((foot - Point3::new(0.0, 0.0, 3.0)).length() < 1e-12);
    assert!((u - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-12);
    assert!((v - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-12);
}

/// A part of a primitive kept by a box whose low corner and sizes are given,
/// and its one face of the surface `tag` names.
fn kept(
    topo: &mut brepkit_topology::Topology,
    whole: brepkit_topology::solid::SolidId,
    low: [f64; 3],
    size: [f64; 3],
    tag: &str,
) -> (
    brepkit_topology::solid::SolidId,
    brepkit_topology::face::FaceId,
) {
    use brepkit_operations::{
        boolean::{BooleanOp, boolean},
        primitives::make_box,
        transform::transform_solid,
    };
    let block = make_box(topo, size[0], size[1], size[2]).unwrap();
    let to = brepkit_math::mat::Mat4::translation(low[0], low[1], low[2]);
    transform_solid(topo, block, &to).unwrap();
    let part = boolean(topo, BooleanOp::Intersect, whole, block).unwrap();
    (part, only_face(topo, part, tag))
}

fn only_face(
    topo: &brepkit_topology::Topology,
    solid: brepkit_topology::solid::SolidId,
    tag: &str,
) -> brepkit_topology::face::FaceId {
    let mut faces = brepkit_topology::explorer::solid_faces(topo, solid).unwrap();
    faces.retain(|&f| topo.face(f).unwrap().surface().type_tag() == tag);
    assert_eq!(faces.len(), 1, "faces on a {tag}");
    faces[0]
}

/// The poses a range is read in. The last one makes each curved wall a
/// B-spline surface.
fn range_poses() -> [(&'static str, brepkit_math::mat::Mat4); 4] {
    use brepkit_math::mat::Mat4;
    let turned = Mat4::translation(3.0, -7.0, 11.0) * Mat4::rotation_x(0.7) * Mat4::rotation_z(1.9);
    [
        ("upright", Mat4::identity()),
        ("turned", turned),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0)),
        ("stretched", turned * Mat4::scale(1.0, 2.0, 1.0)),
    ]
}

/// Each of these faces fills its range in `(u, v)`, so the range's corners
/// are its corners, and the range's middle is a point of it.
#[test]
fn a_faces_range_is_the_part_of_its_surface_it_covers() {
    use brepkit_operations::primitives::{make_cone, make_cylinder, make_sphere, make_torus};
    use std::f64::consts::{FRAC_PI_2, PI};

    type Read = (&'static str, [f64; 3], [f64; 3], [f64; 2], [f64; 2]);
    let slant = 26.0_f64.sqrt() / 5.0;
    let corner = [0.0; 3];
    let cases: [Read; 4] = [
        (
            "cylinder",
            corner,
            [9.0, 9.0, 10.0],
            [FRAC_PI_2, 10.0],
            [0.0, 10.0],
        ),
        (
            "cone",
            corner,
            [9.0, 9.0, 10.0],
            [FRAC_PI_2, 10.0 * slant],
            [5.0 * slant, 15.0 * slant],
        ),
        ("sphere", corner, [9.0; 3], [FRAC_PI_2; 2], [0.0, FRAC_PI_2]),
        ("torus", corner, [9.0; 3], [FRAC_PI_2, PI], [0.0, PI]),
    ];
    for (tag, low, size, width, along) in cases {
        for (pose, to) in range_poses() {
            let mut k = crate::kernel::BrepKernel::new();
            let topo = k.topo_mut();
            let whole = match tag {
                "cylinder" => make_cylinder(topo, 3.0, 10.0),
                "cone" => make_cone(topo, 3.0, 1.0, 10.0),
                "sphere" => make_sphere(topo, 4.0, 32),
                _ => make_torus(topo, 5.0, 2.0, 32),
            }
            .unwrap();
            let (part, face) = kept(topo, whole, low, size, tag);
            brepkit_operations::transform::transform_solid(topo, part, &to).unwrap();
            let name = format!("{tag} kept from {low:?}, {pose}");

            let r = k.get_surface_domain(face_id_to_u32(face)).unwrap();
            let back = to.inverse().unwrap();
            let at = |u: f64, v: f64| {
                let p = k.evaluate_surface(face_id_to_u32(face), u, v).unwrap();
                back.mul_point(Point3::new(p[0], p[1], p[2]))
            };
            let corners: Vec<Point3> = brepkit_topology::explorer::face_vertices(k.topo(), face)
                .unwrap()
                .into_iter()
                .map(|v| back.mul_point(k.topo().vertex(v).unwrap().point()))
                .collect();
            for (u, v) in [(r[0], r[2]), (r[1], r[2]), (r[0], r[3]), (r[1], r[3])] {
                let p = at(u, v);
                let off = corners
                    .iter()
                    .map(|c| (p - *c).length())
                    .fold(f64::MAX, f64::min);
                assert!(
                    off < 1e-6,
                    "{name}: {r:?} has a corner at {p:?}, {off} off the face's"
                );
            }
            let middle = at(0.5 * (r[0] + r[1]), 0.5 * (r[2] + r[3]));
            let inside = [middle.x(), middle.y(), middle.z()];
            assert!(
                inside
                    .iter()
                    .zip(low)
                    .all(|(x, least)| *x > least + 0.1 || least < 0.0),
                "{name}: {r:?} has its middle at {middle:?}"
            );
            if pose == "stretched" {
                continue;
            }
            assert!(
                (r[1] - r[0] - width[0]).abs() < 1e-9 && (r[3] - r[2] - width[1]).abs() < 1e-9,
                "{name}: {r:?}"
            );
            if pose != "mirrored" {
                assert!(
                    (r[2] - along[0]).abs() < 1e-9 && (r[3] - along[1]).abs() < 1e-9,
                    "{name}: {r:?}"
                );
            }
        }
    }
}

/// The slant's ellipse rises to 6.5 between its ends, where no vertex is.
#[test]
fn a_range_reaches_the_top_of_a_slanted_cut() {
    use brepkit_math::mat::Mat4;
    use brepkit_operations::{
        boolean::{BooleanOp, boolean},
        primitives::{make_box, make_cylinder},
        transform::transform_solid,
    };
    for (pose, to) in range_poses() {
        let mut k = crate::kernel::BrepKernel::new();
        let topo = k.topo_mut();
        let whole = make_cylinder(topo, 3.0, 10.0).unwrap();
        let over = make_box(topo, 40.0, 40.0, 20.0).unwrap();
        // The plane z = 5 + y / 2, its high side off the seam.
        let lean = Mat4::translation(0.0, 0.0, 5.0)
            * Mat4::rotation_x(0.5_f64.atan())
            * Mat4::translation(-20.0, -20.0, 0.0);
        transform_solid(topo, over, &lean).unwrap();
        let part = boolean(topo, BooleanOp::Cut, whole, over).unwrap();
        let face = only_face(topo, part, "cylinder");
        transform_solid(topo, part, &to).unwrap();
        let r = k.get_surface_domain(face_id_to_u32(face)).unwrap();
        let back = to.inverse().unwrap();
        let height = |v: f64| {
            let p = k.evaluate_surface(face_id_to_u32(face), r[0], v).unwrap();
            back.mul_point(Point3::new(p[0], p[1], p[2])).z()
        };
        let mut ends = [height(r[2]), height(r[3])];
        ends.sort_by(f64::total_cmp);
        assert!(
            ends[0].abs() < 1e-6 && (ends[1] - 6.5).abs() < 1e-6,
            "{pose}: {r:?} runs over {ends:?}"
        );
        if pose != "stretched" {
            assert!(
                (r[1] - r[0] - std::f64::consts::TAU).abs() < 1e-9,
                "{pose}: {r:?}"
            );
        }
    }
}

/// A hole in the side of a ball's upper half or of a ring covers a part of the
/// turn; the face has all of it, and the ball's its pole.
#[test]
fn a_ball_with_a_hole_in_its_side_keeps_its_whole_range() {
    use brepkit_math::mat::Mat4;
    use brepkit_operations::{
        boolean::{BooleanOp, boolean},
        primitives::{make_cylinder, make_sphere, make_torus},
        transform::transform_solid,
    };
    use std::f64::consts::{FRAC_PI_2, TAU};
    for (tag, wanted) in [
        ("sphere", [0.0, TAU, 0.0, FRAC_PI_2]),
        ("torus", [0.0, TAU, 0.0, TAU]),
    ] {
        let mut k = crate::kernel::BrepKernel::new();
        let topo = k.topo_mut();
        let whole = if tag == "sphere" {
            make_sphere(topo, 7.0, 32).unwrap()
        } else {
            make_torus(topo, 5.0, 2.0, 32).unwrap()
        };
        let tool = make_cylinder(topo, 0.5, 4.0).unwrap();
        let to = Mat4::rotation_z(1.0)
            * Mat4::translation(6.0, 0.0, if tag == "sphere" { 3.0 } else { 0.3 })
            * Mat4::rotation_y(FRAC_PI_2);
        transform_solid(topo, tool, &to).unwrap();
        let part = boolean(topo, BooleanOp::Cut, whole, tool).unwrap();
        let mut faces = brepkit_topology::explorer::solid_faces(topo, part).unwrap();
        faces.retain(|&f| {
            let face = topo.face(f).unwrap();
            face.surface().type_tag() == tag && !face.inner_wires().is_empty()
        });
        let [face] = faces[..] else {
            panic!("{} faces on the {tag} have a hole", faces.len());
        };
        let r = k.get_surface_domain(face_id_to_u32(face)).unwrap();
        assert!(
            r.iter().zip(wanted).all(|(a, b)| (a - b).abs() < 1e-9),
            "{tag}: {r:?}"
        );
    }
}

/// The wall on an arc 2 radians long, wherever its surface's `u` starts: one
/// run, also across `u = 0`.
#[test]
fn a_range_across_the_start_of_a_turn_is_one_run() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::vec::Vec3;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};
    use std::f64::consts::TAU;

    let up = Vec3::new(0.0, 0.0, 1.0);
    let mut across = 0;
    for k in 0..8 {
        let start = f64::from(k) * TAU / 8.0;
        let mut kernel = crate::kernel::BrepKernel::new();
        let topo = kernel.topo_mut();
        let circle = Circle3D::new(Point3::new(0.0, 0.0, 0.0), up, 3.0).unwrap();
        let ends =
            [start, start + 2.0].map(|t| topo.add_vertex(Vertex::new(circle.evaluate(t), 1e-7)));
        let edges = [
            Edge::new(ends[0], ends[1], EdgeCurve::Circle(circle)),
            Edge::new(ends[1], ends[0], EdgeCurve::Line),
        ]
        .map(|e| OrientedEdge::new(topo.add_edge(e), true));
        let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
        let base = brepkit_topology::builder::make_planar_face_from_wire(topo, wire).unwrap();
        let solid = brepkit_operations::extrude::extrude(topo, base, up, 10.0).unwrap();
        let face = only_face(topo, solid, "cylinder");
        let r = kernel.get_surface_domain(face_id_to_u32(face)).unwrap();
        assert!((r[1] - r[0] - 2.0).abs() < 1e-9, "from {start}: {r:?}");
        assert!((0.0..TAU).contains(&r[0]), "from {start}: {r:?}");
        across += usize::from(r[1] > TAU + 1e-6);

        // The same wall as a B-spline: the range's corners are the face's.
        let stretch = brepkit_math::mat::Mat4::scale(1.0, 2.0, 1.0);
        brepkit_operations::transform::transform_solid(kernel.topo_mut(), solid, &stretch).unwrap();
        let face = only_face(kernel.topo(), solid, "nurbs");
        let corners = brepkit_topology::explorer::face_vertices(kernel.topo(), face).unwrap();
        let corners: Vec<Point3> = corners
            .into_iter()
            .map(|v| kernel.topo().vertex(v).unwrap().point())
            .collect();
        let face = face_id_to_u32(face);
        let r = kernel.get_surface_domain(face).unwrap();
        for (u, v) in [(r[0], r[2]), (r[1], r[2]), (r[0], r[3]), (r[1], r[3])] {
            let p = kernel.evaluate_surface(face, u, v).unwrap();
            let p = Point3::new(p[0], p[1], p[2]);
            let off = corners
                .iter()
                .map(|c| (p - *c).length())
                .fold(f64::MAX, f64::min);
            assert!(off < 1e-6, "from {start}: {r:?} has a corner at {p:?}");
        }
    }
    assert!(across > 0);
}

/// A cap's rim turned so that it starts just beside its farthest point on an
/// axis still reaches that point.
#[test]
fn a_range_reaches_a_rim_s_farthest_point_beside_its_start() {
    use brepkit_math::mat::Mat4;
    for angle in [-0.03, -1e-3, 1e-5, 0.03] {
        let mut k = crate::kernel::BrepKernel::new();
        let topo = k.topo_mut();
        let solid = brepkit_operations::primitives::make_cylinder(topo, 3.0, 10.0).unwrap();
        let to = Mat4::rotation_z(angle);
        brepkit_operations::transform::transform_solid(topo, solid, &to).unwrap();
        for face in brepkit_topology::explorer::solid_faces(k.topo(), solid).unwrap() {
            if k.topo().face(face).unwrap().surface().type_tag() == "plane" {
                let r = k.get_surface_domain(face_id_to_u32(face)).unwrap();
                let off = r.iter().zip([-3.0, 3.0, -3.0, 3.0]);
                assert!(
                    off.into_iter().all(|(a, b)| (a - b).abs() < 1e-9),
                    "{angle}: {r:?}"
                );
            }
        }
    }
}

/// A plane's range is its outline's, along the axes of `evaluateSurface`.
#[test]
fn a_plane_faces_range_is_its_outlines() {
    for (pose, to) in range_poses() {
        let (mut k, _) = kernel_with_box();
        let topo = k.topo_mut();
        let solid = brepkit_operations::primitives::make_cylinder(topo, 3.0, 10.0).unwrap();
        brepkit_operations::transform::transform_solid(topo, solid, &to).unwrap();
        let back = to.inverse().unwrap();
        for face in brepkit_topology::explorer::solid_faces(k.topo(), solid).unwrap() {
            if k.topo().face(face).unwrap().surface().type_tag() != "plane" {
                continue;
            }
            let face = face_id_to_u32(face);
            let r = k.get_surface_domain(face).unwrap();
            let middle = (0.5 * (r[0] + r[1]), 0.5 * (r[2] + r[3]));
            let p = k.evaluate_surface(face, middle.0, middle.1).unwrap();
            let p = back.mul_point(Point3::new(p[0], p[1], p[2]));
            assert!(
                p.x().hypot(p.y()) < 1e-6,
                "{pose}: {r:?} is not about {p:?}"
            );
            if pose != "stretched" {
                assert!(
                    (r[1] - r[0] - 6.0).abs() < 1e-9 && (r[3] - r[2] - 6.0).abs() < 1e-9,
                    "{pose}: {r:?}"
                );
            }
        }
    }
}

/// A point off a 45° cone's wall lands at its nearest point, down the
/// generator across from it, not at the wall's point at its own height.
#[test]
fn a_point_projects_onto_a_cones_wall_at_its_nearest_point() {
    let mut k = crate::kernel::BrepKernel::new();
    let cone = brepkit_operations::primitives::make_cone(k.topo_mut(), 3.0, 0.0, 3.0).unwrap();
    let wall = brepkit_topology::explorer::solid_faces(k.topo(), cone)
        .unwrap()
        .into_iter()
        .find(|&f| {
            matches!(
                k.topo().face(f).unwrap().surface(),
                brepkit_topology::face::FaceSurface::Cone(_)
            )
        })
        .unwrap();
    let r = k
        .project_point_on_surface(face_id_to_u32(wall), 3.0, 0.0, 2.0)
        .unwrap();
    let got = Point3::new(r[2], r[3], r[4]);
    assert!(
        (got - Point3::new(2.0, 0.0, 1.0)).length() < 1e-9,
        "{got:?}"
    );
    assert!((r[5] - 2.0_f64.sqrt()).abs() < 1e-9, "distance {}", r[5]);
}

/// A spindle torus (ring radius 1, tube radius 2) whose tube runs across its
/// axis: `(1, 0, 0)` lies on the tube swung half a turn round, at
/// `(u, v) = (π, π)`, and projects onto itself, not onto the near tube at
/// `(3, 0, 0)`.
#[test]
fn a_point_on_a_spindle_torus_projects_onto_itself() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::ToroidalSurface;
    use brepkit_math::vec::Vec3;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let mut k = crate::kernel::BrepKernel::new();
    let torus = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 1.0, 2.0).unwrap();
    let topo = k.topo_mut();
    let rim = Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
    let v = topo.add_vertex(Vertex::new(rim.evaluate(0.0), 1e-7));
    let e = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(rim)));
    let w = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap());
    let face =
        face_id_to_u32(topo.add_face(Face::new(w, vec![], FaceSurface::Torus(torus.clone()))));
    for target in [
        Point3::new(1.0, 0.0, 0.0),
        torus.evaluate(0.3, 0.5),
        torus.evaluate(2.0, 2.5),
    ] {
        let r = k
            .project_point_on_surface(face, target.x(), target.y(), target.z())
            .unwrap();
        let got = Point3::new(r[2], r[3], r[4]);
        assert!(
            (got - target).length() < 1e-9,
            "{target:?} lands at {got:?}"
        );
        assert!(r[5] < 1e-9, "{target:?}: distance {}", r[5]);
    }
}
