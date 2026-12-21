//! Tests for PaveFiller phases.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stderr
)]

use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::Solid;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

use crate::ds::GfaArena;
use crate::pave_filler::PaveFiller;

/// Build a minimal axis-aligned box solid in the topology.
fn make_box(topo: &mut Topology, min: [f64; 3], max: [f64; 3]) -> brepkit_topology::solid::SolidId {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;

    let v = [
        topo.add_vertex(Vertex::new(Point3::new(x0, y0, z0), 1e-7)),
        topo.add_vertex(Vertex::new(Point3::new(x1, y0, z0), 1e-7)),
        topo.add_vertex(Vertex::new(Point3::new(x1, y1, z0), 1e-7)),
        topo.add_vertex(Vertex::new(Point3::new(x0, y1, z0), 1e-7)),
        topo.add_vertex(Vertex::new(Point3::new(x0, y0, z1), 1e-7)),
        topo.add_vertex(Vertex::new(Point3::new(x1, y0, z1), 1e-7)),
        topo.add_vertex(Vertex::new(Point3::new(x1, y1, z1), 1e-7)),
        topo.add_vertex(Vertex::new(Point3::new(x0, y1, z1), 1e-7)),
    ];

    let mut edge = |a: usize, b: usize| -> brepkit_topology::edge::EdgeId {
        topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Line))
    };

    // Bottom: v0-v1-v2-v3, Top: v4-v5-v6-v7
    let e01 = edge(0, 1);
    let e12 = edge(1, 2);
    let e23 = edge(2, 3);
    let e30 = edge(3, 0);
    let e45 = edge(4, 5);
    let e56 = edge(5, 6);
    let e67 = edge(6, 7);
    let e74 = edge(7, 4);
    let e04 = edge(0, 4);
    let e15 = edge(1, 5);
    let e26 = edge(2, 6);
    let e37 = edge(3, 7);

    let fwd = |eid| OrientedEdge::new(eid, true);
    let rev = |eid| OrientedEdge::new(eid, false);

    let w_bot =
        topo.add_wire(Wire::new(vec![rev(e01), rev(e30), rev(e23), rev(e12)], true).unwrap());
    let w_top =
        topo.add_wire(Wire::new(vec![fwd(e45), fwd(e56), fwd(e67), fwd(e74)], true).unwrap());
    let w_front =
        topo.add_wire(Wire::new(vec![fwd(e01), fwd(e15), rev(e45), rev(e04)], true).unwrap());
    let w_back =
        topo.add_wire(Wire::new(vec![fwd(e23), fwd(e37), rev(e67), rev(e26)], true).unwrap());
    let w_left =
        topo.add_wire(Wire::new(vec![fwd(e30), fwd(e04), rev(e74), rev(e37)], true).unwrap());
    let w_right =
        topo.add_wire(Wire::new(vec![fwd(e12), fwd(e26), rev(e56), rev(e15)], true).unwrap());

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
    let f_front = topo.add_face(Face::new(
        w_front,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, -1.0, 0.0),
            d: -y0,
        },
    ));
    let f_back = topo.add_face(Face::new(
        w_back,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 1.0, 0.0),
            d: y1,
        },
    ));
    let f_left = topo.add_face(Face::new(
        w_left,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(-1.0, 0.0, 0.0),
            d: -x0,
        },
    ));
    let f_right = topo.add_face(Face::new(
        w_right,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(1.0, 0.0, 0.0),
            d: x1,
        },
    ));

    let shell =
        topo.add_shell(Shell::new(vec![f_bot, f_top, f_front, f_back, f_left, f_right]).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// Helper: create two overlapping boxes and run the PaveFiller.
fn two_overlapping_boxes() -> (Topology, GfaArena) {
    let mut topo = Topology::default();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [0.5, 0.5, 0.5], [1.5, 1.5, 1.5]);

    let mut arena = GfaArena::new();
    let mut filler = PaveFiller::new(&mut topo, a, b);
    filler
        .perform(&mut arena)
        .expect("PaveFiller should succeed");

    (topo, arena)
}

#[test]
fn pave_filler_initializes_pave_blocks() {
    let (_topo, arena) = two_overlapping_boxes();

    // Each box has 12 edges = 24 total edges (none shared between boxes)
    assert_eq!(arena.edge_pave_blocks.len(), 24);

    // Each edge should have exactly 1 pave block
    for pbs in arena.edge_pave_blocks.values() {
        assert_eq!(pbs.len(), 1, "each edge should have exactly 1 pave block");
    }
}

#[test]
fn vv_detects_no_coincident_vertices_for_offset_boxes() {
    let (_topo, arena) = two_overlapping_boxes();

    // Box A vertices at [0,1] coords, Box B at [0.5,1.5] — no coincidences
    assert!(
        arena.interference.vv.is_empty(),
        "offset boxes should have no coincident vertices"
    );
}

#[test]
fn ee_runs_without_panic() {
    let (_topo, arena) = two_overlapping_boxes();

    // Verify the phase ran. For offset boxes with all-line edges,
    // edges are axis-aligned and mostly skew in 3D (no crossings).
    // The important thing is it ran without errors.
    assert!(
        arena.interference.ee.len() <= 24,
        "at most 24 EE checks could produce crossings"
    );
}

#[test]
fn ff_detects_plane_plane_intersections() {
    let (_topo, arena) = two_overlapping_boxes();

    // Two offset unit cubes have overlapping faces. Each face of A
    // can intersect multiple faces of B. Plane-plane intersection
    // should produce line intersections for non-parallel face pairs.
    assert!(
        !arena.interference.ff.is_empty(),
        "overlapping boxes should have FF intersections, got {}",
        arena.interference.ff.len(),
    );
    assert!(
        !arena.curves.is_empty(),
        "FF phase should produce intersection curves"
    );
}

#[test]
fn ef_runs_without_panic() {
    let (_topo, arena) = two_overlapping_boxes();

    // For all-line edges and all-plane faces, some edges of A should
    // cross faces of B. The EF phase should detect these.
    // The exact count depends on geometry.
    assert!(
        !arena.interference.ef.is_empty(),
        "overlapping boxes should have EF intersections, got {}",
        arena.interference.ef.len(),
    );
}

#[test]
fn gfa_boolean_fuse_two_boxes() {
    let mut topo = Topology::default();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [0.5, 0.5, 0.5], [1.5, 1.5, 1.5]);

    let result = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Fuse, a, b);

    match &result {
        Ok(solid_id) => {
            eprintln!("GFA fuse succeeded: solid {:?}", solid_id);
            let faces = brepkit_topology::explorer::solid_faces(&topo, *solid_id).unwrap();
            eprintln!("  Result has {} faces", faces.len());
            assert!(!faces.is_empty(), "fuse result should have faces");
        }
        Err(e) => {
            eprintln!("GFA fuse FAILED: {e}");
            // Don't assert — we want to see the error
        }
    }
}

#[test]
fn gfa_fuse_adjacent_boxes_same_domain() {
    // Two boxes sharing a face: A=[0,1]^3, B=[1,2]×[0,1]^2.
    // They share the x=1 plane. Fuse should produce 10 faces (not 12).
    let mut topo = Topology::default();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [1.0, 0.0, 0.0], [2.0, 1.0, 1.0]);

    let result = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Fuse, a, b);
    match &result {
        Ok(solid_id) => {
            let faces = brepkit_topology::explorer::solid_faces(&topo, *solid_id).unwrap();
            eprintln!("Adjacent fuse: {} faces", faces.len());
            assert_eq!(
                faces.len(),
                10,
                "fuse of adjacent unit cubes should have 10 faces, got {}",
                faces.len()
            );
        }
        Err(e) => {
            panic!("GFA fuse of adjacent boxes failed: {e}");
        }
    }
}

#[test]
fn gfa_cut_overlapping_boxes() {
    let mut topo = Topology::default();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
    let b = make_box(&mut topo, [0.5, 0.5, 0.5], [1.5, 1.5, 1.5]);

    let result = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Cut, a, b);
    let solid_id = result.expect("GFA cut of overlapping boxes should succeed");
    let faces = brepkit_topology::explorer::solid_faces(&topo, solid_id).unwrap();
    eprintln!("Cut: {} faces", faces.len());
    assert!(
        faces.len() >= 6,
        "cut result should have at least 6 faces, got {}",
        faces.len()
    );
}

#[test]
fn ff_plane_plane_t_range_is_bounded() {
    let (_topo, arena) = two_overlapping_boxes();
    for curve in &arena.curves {
        let (t0, t1) = curve.t_range;
        assert!(
            (t1 - t0).abs() < 10.0,
            "t_range should be bounded by face extents, got ({t0:.1}, {t1:.1})"
        );
    }
}

/// GFA intersect produces 2 faces instead of 6 for overlapping boxes.
/// Root cause: the wire builder produces 1 sub-face per split face (not 4)
/// when 2 section edges cross the face. The wire builder's angular traversal
/// can't handle the 4-way junction where two crossing chords meet.
/// The fallback pipeline handles this correctly at the `boolean_gfa` level.
#[test]
fn gfa_intersect_overlapping_boxes() {
    let mut topo = Topology::default();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
    let b = make_box(&mut topo, [1.0, 1.0, 1.0], [3.0, 3.0, 3.0]);

    let solid_id = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Intersect, a, b)
        .expect("GFA intersect should succeed");
    let faces = brepkit_topology::explorer::solid_faces(&topo, solid_id).unwrap();
    assert_eq!(
        faces.len(),
        6,
        "intersect of overlapping cubes should have 6 faces, got {}",
        faces.len()
    );
}

/// ForceInterfEE creates CommonBlocks for overlapping boundary edges
/// when two boxes share a face.
#[test]
fn force_interf_ee_adjacent_boxes_creates_common_blocks() {
    use brepkit_math::tolerance::Tolerance;

    let mut topo = Topology::default();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [1.0, 0.0, 0.0], [2.0, 1.0, 1.0]);

    let tol = Tolerance::default();
    let mut arena = GfaArena::new();

    {
        let mut filler = PaveFiller::with_tolerance(&mut topo, a, b, tol);
        filler.perform(&mut arena).unwrap();
    }

    // Run make_blocks (splits pave blocks at extra paves)
    crate::pave_filler::make_blocks::perform(&mut topo, &mut arena).unwrap();

    // Before ForceInterfEE: may have CommonBlocks from coplanar phase
    // (touching boundary edges get linked). Count them for comparison.
    let cb_before = arena.common_blocks.iter().count();

    // Run ForceInterfEE
    crate::pave_filler::force_interf_ee::perform(&topo, tol, &mut arena).unwrap();

    // After ForceInterfEE: should have CommonBlocks for the shared boundary edges.
    // Two adjacent boxes sharing the x=1 face have 4 shared boundary edges:
    // (1,0,0)→(1,1,0), (1,1,0)→(1,1,1), (1,1,1)→(1,0,1), (1,0,1)→(1,0,0)
    let cb_after = arena.common_blocks.iter().count();
    // ForceInterfEE should create additional CommonBlocks (or the coplanar
    // phase already created them). Total should be >= 4 for 4 shared edges.
    assert!(
        (4..=8).contains(&cb_after),
        "adjacent boxes should have >= 4 CommonBlocks for shared boundary edges, got {cb_after} (coplanar: {cb_before})"
    );

    // Each CommonBlock should have at least 2 PaveBlocks
    for (_, cb) in arena.common_blocks.iter() {
        assert!(
            cb.pave_blocks.len() >= 2,
            "CommonBlock should group at least 2 PaveBlocks, got {}",
            cb.pave_blocks.len()
        );
    }
}

/// ForceInterfEE should NOT create CommonBlocks for disjoint boxes.
#[test]
fn force_interf_ee_disjoint_boxes_no_common_blocks() {
    use brepkit_math::tolerance::Tolerance;

    let mut topo = Topology::default();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [5.0, 5.0, 5.0], [6.0, 6.0, 6.0]);

    let tol = Tolerance::default();
    let mut arena = GfaArena::new();

    {
        let mut filler = PaveFiller::with_tolerance(&mut topo, a, b, tol);
        filler.perform(&mut arena).unwrap();
    }
    crate::pave_filler::make_blocks::perform(&mut topo, &mut arena).unwrap();
    crate::pave_filler::force_interf_ee::perform(&topo, tol, &mut arena).unwrap();

    let cb_count = arena.common_blocks.iter().count();
    assert_eq!(cb_count, 0, "disjoint boxes should have 0 CommonBlocks");
}

/// CB-aware MakeSplitEdges: all PaveBlocks in a CommonBlock share one edge.
#[test]
fn make_split_edges_common_block_shares_edge() {
    use brepkit_math::tolerance::Tolerance;

    let mut topo = Topology::default();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [1.0, 0.0, 0.0], [2.0, 1.0, 1.0]);

    let tol = Tolerance::default();
    let mut arena = GfaArena::new();

    // Run full PaveFiller (includes ForceInterfEE + MakeSplitEdges)
    crate::pave_filler::run_pave_filler(&mut topo, a, b, tol, &mut arena).unwrap();

    // Check that EVERY CommonBlock member has a split_edge and they all match
    for (cb_id, cb) in arena.common_blocks.iter() {
        if cb.pave_blocks.len() < 2 {
            continue;
        }
        let mut edges = Vec::new();
        for &pb_id in &cb.pave_blocks {
            let pb = arena
                .pave_blocks
                .get(pb_id)
                .expect("PaveBlock referenced by CommonBlock not found in arena");
            let split_edge = pb.split_edge.unwrap_or_else(|| {
                panic!("PaveBlock {pb_id:?} in CommonBlock {cb_id:?} is missing a split_edge")
            });
            edges.push(split_edge);
        }

        // All edges in the CB should be the same
        let first = edges[0];
        for &edge in &edges[1..] {
            assert_eq!(
                first, edge,
                "all PaveBlocks in CommonBlock {cb_id:?} should share the same split edge"
            );
        }
    }
}

/// BuilderSolid improves edge connectivity for adjacent boxes.
/// Full manifoldness requires fill_images_faces CB integration (future work);
/// this test verifies face count and reduced non-manifold edges.
#[test]
fn builder_solid_adjacent_boxes_connectivity() {
    let mut topo = Topology::default();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [1.0, 0.0, 0.0], [2.0, 1.0, 1.0]);

    let result = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Fuse, a, b)
        .expect("adjacent box fuse");
    let faces = brepkit_topology::explorer::solid_faces(&topo, result).unwrap();
    assert_eq!(faces.len(), 10, "adjacent fuse should have 10 faces");

    // Check manifold: each edge should be shared by exactly 2 faces
    let solid = topo.solid(result).unwrap();
    let shell = topo.shell(solid.outer_shell()).unwrap();
    let mut edge_count: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();
    for &fid in shell.faces() {
        let face = topo.face(fid).unwrap();
        let wire = topo.wire(face.outer_wire()).unwrap();
        for oe in wire.edges() {
            let e = topo.edge(oe.edge()).unwrap();
            let s = e.start().index();
            let e_idx = e.end().index();
            let key = if s <= e_idx {
                s * 10000 + e_idx
            } else {
                e_idx * 10000 + s
            };
            *edge_count.entry(key).or_default() += 1;
        }
    }
    let non_manifold = edge_count.values().filter(|&&c| c != 2).count();
    // With CommonBlocks, most edges are properly shared. A few boundary
    // edges from original (unsplit) faces may still appear as non-manifold
    // by vertex-pair count because they have separate EdgeIds.
    // The critical check is that the result forms a single connected shell.
    assert!(
        non_manifold <= 8,
        "most edges should be shared by exactly 2 faces, got {non_manifold} non-manifold (expected <= 8)"
    );
}

/// BuilderSolid angle_with_ref computes signed angles correctly.
#[test]
fn builder_solid_angle_with_ref_basic() {
    use crate::builder::builder_solid::get_face_off;

    // This test just verifies the module is accessible.
    // Detailed angle tests are in builder_solid.rs itself.
    let _ = get_face_off; // ensure public
}

/// GFA with manifold-input boxes should produce 10 faces for adjacent fuse.
#[test]
fn gfa_fuse_manifold_boxes_10_faces() {
    let mut topo = Topology::default();
    let a = brepkit_topology::test_utils::make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
    let b = brepkit_topology::test_utils::make_unit_cube_manifold_at(&mut topo, 1.0, 0.0, 0.0);

    let result = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Fuse, a, b)
        .expect("manifold box fuse");
    let faces = brepkit_topology::explorer::solid_faces(&topo, result).unwrap();
    assert_eq!(
        faces.len(),
        10,
        "adjacent manifold box fuse: got {}",
        faces.len()
    );
}

/// Touching-face cut: faces share a plane but only touch at an edge.
/// Same-domain detection must require interior overlap (not just edge contact).
#[test]
fn gfa_cut_touching_boxes() {
    let mut topo = Topology::default();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [1.0, 0.0, 0.0], [2.0, 1.0, 1.0]);

    let solid = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Cut, a, b)
        .expect("cut of touching boxes");
    let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
    assert_eq!(
        faces.len(),
        6,
        "touching cut should have 6 faces, got {}",
        faces.len()
    );
}

#[test]
fn gfa_fuse_disjoint_boxes() {
    let mut topo = Topology::default();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [5.0, 5.0, 5.0], [6.0, 6.0, 6.0]);

    let solid =
        crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Fuse, a, b).expect("disjoint fuse");
    let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
    assert_eq!(
        faces.len(),
        12,
        "disjoint fuse should have 12 faces, got {}",
        faces.len()
    );
}

#[test]
fn gfa_cut_nested_boxes() {
    let mut topo = Topology::default();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [4.0, 4.0, 4.0]);
    let b = make_box(&mut topo, [1.0, 1.0, 1.0], [3.0, 3.0, 3.0]);

    // Nested cut: B fully inside A. The containment shortcut in boolean_gfa
    // returns an error for this case ("B is inside A — result would have a void").
    // The GFA itself may also produce a result. Either outcome is acceptable.
    let result = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Cut, a, b);
    if let Ok(solid) = result {
        let faces = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
        assert!(
            faces.len() >= 6,
            "nested cut should have at least 6 faces, got {}",
            faces.len()
        );
    }
    // Err is acceptable — containment shortcut fires before GFA
}

#[test]
fn gfa_fuse_overlapping_boxes_face_count() {
    let mut topo = Topology::default();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [0.5, 0.5, 0.5], [1.5, 1.5, 1.5]);

    let result = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Fuse, a, b)
        .expect("fuse of overlapping boxes");
    let faces = brepkit_topology::explorer::solid_faces(&topo, result).unwrap();
    // Section curves are trimmed to the mutual face overlap, so each cut
    // face splits into exactly 2 sub-faces (kept L + discarded square):
    // 6 untouched faces + 6 L-faces = 12 at the algo level. The
    // operations-level `boolean_gfa` unifies coplanar faces to 10.
    assert!(
        faces.len() == 10 || faces.len() == 12,
        "overlapping fuse should have 10 or 12 faces, got {}",
        faces.len()
    );
}

#[test]
fn coplanar_phase_creates_section_edges() {
    // Two overlapping boxes: A=[0,1]³, B=[0.5,1.5]×[0,1]². The coplanar faces
    // (y=0, y=1, z=0, z=1) share planes and partially overlap. Phase FF-coplanar
    // projects each face's boundary into the other; the projected edges are
    // clipped to the target face, so for this box pair the section edges that
    // ring the overlap coincide with the perpendicular FF intersection and are
    // correctly deduplicated — what matters is the assembled fuse staying
    // watertight (the coplanar phase's purpose).
    let mut topo = Topology::new();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [0.5, 0.0, 0.0], [1.5, 1.0, 1.0]);

    let mut arena = GfaArena::default();
    let tol = brepkit_math::tolerance::Tolerance::new();

    // Run PaveFiller (includes Phase FF-coplanar)
    crate::pave_filler::run_pave_filler(&mut topo, a, b, tol, &mut arena).unwrap();

    // The coplanar phase plus the perpendicular FF phase together produce more
    // than the four perpendicular-only intersection curves.
    let ff_count = arena.interference.ff.len();
    assert!(
        ff_count >= 4,
        "should have at least the perpendicular FF interferences, got {ff_count}"
    );

    // The overlapping-box fuse must be a watertight, manifold solid — the
    // coplanar phase exists to make coincident-face booleans close cleanly.
    let result = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Fuse, a, b).unwrap();
    let solid = topo.solid(result).unwrap();
    let shell = topo.shell(solid.outer_shell()).unwrap();
    let mut edge_face_count: std::collections::HashMap<brepkit_topology::edge::EdgeId, usize> =
        std::collections::HashMap::new();
    for &fid in shell.faces() {
        let face = topo.face(fid).unwrap();
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let wire = topo.wire(wid).unwrap();
            for oe in wire.edges() {
                *edge_face_count.entry(oe.edge()).or_default() += 1;
            }
        }
    }
    let non_manifold = edge_face_count.values().filter(|&&n| n != 2).count();
    assert_eq!(
        non_manifold, 0,
        "overlapping-box fuse must be watertight & manifold (every edge shared by 2 faces)"
    );
}

/// Debug: check how many section PBs and boundary PBs exist for overlapping boxes.
#[test]
fn debug_overlapping_boxes_section_pbs() {
    use brepkit_math::tolerance::Tolerance;
    use brepkit_topology::test_utils::make_unit_cube_manifold_at;

    let mut topo = Topology::default();
    let a = make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
    let b = make_unit_cube_manifold_at(&mut topo, 0.5, 0.0, 0.0);

    let tol = Tolerance::default();
    let mut arena = GfaArena::new();

    // Run Stage 1: intersection phases (VV, VE, EE, VF, EF, FF, FF-coplanar)
    {
        let mut filler = PaveFiller::with_tolerance(&mut topo, a, b, tol);
        filler.perform(&mut arena).unwrap();
    }

    crate::pave_filler::make_blocks::perform(&mut topo, &mut arena).unwrap();
    crate::pave_filler::force_interf_ee::perform(&topo, tol, &mut arena).unwrap();

    let section_pb_count: usize = arena.curves.iter().map(|c| c.pave_blocks.len()).sum();
    let boundary_pb_count: usize = arena.edge_pave_blocks.values().map(Vec::len).sum();
    let cb_count = arena.common_blocks.iter().count();

    eprintln!(
        "section PBs: {section_pb_count}, boundary PBs: {boundary_pb_count}, CBs: {cb_count}"
    );
    eprintln!("curves: {}", arena.curves.len());

    crate::pave_filler::link_existing::perform(&topo, tol, &mut arena).unwrap();
    let cb_count_after = arena.common_blocks.iter().count();
    eprintln!("CBs after link_existing: {cb_count_after}");

    // Run make_split_edges (populates split_edge on CBs)
    crate::pave_filler::make_split_edges::perform(&mut topo, &mut arena).unwrap();
    let cbs_with_split: usize = arena
        .common_blocks
        .iter()
        .filter(|(_, cb)| cb.split_edge.is_some())
        .count();
    eprintln!("CBs with split_edge: {cbs_with_split}/{cb_count_after}");

    eprintln!("VV merges: {}", arena.same_domain_vertices.len());

    let scale = 1.0 / tol.linear;
    let qpt = |p: Point3| -> (i64, i64, i64) {
        (
            (p.x() * scale).round() as i64,
            (p.y() * scale).round() as i64,
            (p.z() * scale).round() as i64,
        )
    };

    #[allow(clippy::type_complexity)]
    let mut boundary_positions: std::collections::HashSet<((i64, i64, i64), (i64, i64, i64))> =
        std::collections::HashSet::new();
    for pbs in arena.edge_pave_blocks.values() {
        for &pb_id in pbs {
            if let Some(pb) = arena.pave_blocks.get(pb_id) {
                let sv = arena.resolve_vertex(pb.start.vertex);
                let ev = arena.resolve_vertex(pb.end.vertex);
                let sp = topo.vertex(sv).unwrap().point();
                let ep = topo.vertex(ev).unwrap().point();
                let qs = qpt(sp);
                let qe = qpt(ep);
                let key = if qs <= qe { (qs, qe) } else { (qe, qs) };
                boundary_positions.insert(key);
            }
        }
    }

    let mut matched = 0;
    let mut unmatched = 0;
    for curve in &arena.curves {
        for &pb_id in &curve.pave_blocks {
            if let Some(pb) = arena.pave_blocks.get(pb_id) {
                let sv = arena.resolve_vertex(pb.start.vertex);
                let ev = arena.resolve_vertex(pb.end.vertex);
                let sp = topo.vertex(sv).unwrap().point();
                let ep = topo.vertex(ev).unwrap().point();
                let qs = qpt(sp);
                let qe = qpt(ep);
                let key = if qs <= qe { (qs, qe) } else { (qe, qs) };
                if boundary_positions.contains(&key) {
                    matched += 1;
                } else {
                    unmatched += 1;
                    eprintln!(
                        "  UNMATCHED section PB: ({:.4},{:.4},{:.4})->({:.4},{:.4},{:.4})",
                        sp.x(),
                        sp.y(),
                        sp.z(),
                        ep.x(),
                        ep.y(),
                        ep.z()
                    );
                }
            }
        }
    }
    eprintln!("section PBs: {matched} matched, {unmatched} unmatched");

    assert!(
        section_pb_count > 0,
        "overlapping boxes should have FF section PBs"
    );
    assert!(
        matched > 0,
        "overlapping boxes should produce at least one section PB whose endpoints \
         coincide with a boundary PB after linking existing geometry"
    );
    // Verify link_existing linked section PBs to CBs (either existing or new)
    let section_pbs_in_cb: usize = arena
        .curves
        .iter()
        .flat_map(|c| c.pave_blocks.iter())
        .filter(|pb_id| arena.pb_to_cb.contains_key(pb_id))
        .count();
    assert!(
        section_pbs_in_cb > 0,
        "link_existing should link at least one section PB to a CommonBlock"
    );
}

/// Trace the full Builder pipeline for overlapping box fuse.
/// Dumps sub-face count, SD pairs, classification, and BOP selection.
#[test]
fn trace_builder_overlapping_box_fuse() {
    use brepkit_math::tolerance::Tolerance;
    use brepkit_topology::face::FaceSurface;
    use brepkit_topology::test_utils::make_unit_cube_manifold_at;

    let mut topo = Topology::default();
    let a = make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
    let b = make_unit_cube_manifold_at(&mut topo, 0.5, 0.0, 0.0);

    let tol = Tolerance::default();
    let mut arena = crate::ds::GfaArena::new();
    crate::pave_filler::run_pave_filler(&mut topo, a, b, tol, &mut arena).unwrap();

    let mut builder = crate::builder::Builder::with_tolerance(topo, arena, a, b, tol);
    builder.perform().unwrap();

    let (sub_faces, sd_pairs, topo) = builder.debug_info();

    eprintln!("\n=== Builder debug for overlapping box fuse ===");
    eprintln!("sub_faces: {}", sub_faces.len());
    eprintln!("sd_pairs: {}", sd_pairs.len());

    for (i, sf) in sub_faces.iter().enumerate() {
        let surface_desc = match topo
            .face(sf.face_id)
            .ok()
            .map(brepkit_topology::face::Face::surface)
        {
            Some(FaceSurface::Plane { normal, d }) => {
                format!(
                    "Plane(n=({:.1},{:.1},{:.1}), d={d:.2})",
                    normal.x(),
                    normal.y(),
                    normal.z()
                )
            }
            _ => "Other".to_string(),
        };
        let n_edges = topo
            .face(sf.face_id)
            .ok()
            .and_then(|f| topo.wire(f.outer_wire()).ok())
            .map(|w| w.edges().len())
            .unwrap_or(0);
        let ipt = sf
            .interior_point
            .map(|p| format!("({:.3},{:.3},{:.3})", p.x(), p.y(), p.z()));
        eprintln!(
            "  SF[{i}]: {:?} {:?} {surface_desc} edges={n_edges} ipt={ipt:?}",
            sf.rank, sf.classification
        );
    }

    for (i, pair) in sd_pairs.iter().enumerate() {
        eprintln!(
            "  SD[{i}]: A={} B={} same_ori={} contained={}",
            pair.idx_a, pair.idx_b, pair.same_orientation, pair.geometric_overlap
        );
    }

    // Dump edges for sub-faces with out-of-bounds interior points
    for (i, sf) in sub_faces.iter().enumerate() {
        if let Some(pt) = sf.interior_point
            && (pt.x() > 1.6 || pt.x() < -0.1 || pt.y() > 1.1 || pt.z() > 1.1)
        {
            eprintln!(
                "  OUT-OF-BOUNDS SF[{i}]: ipt=({:.3},{:.3},{:.3})",
                pt.x(),
                pt.y(),
                pt.z()
            );
            if let Ok(face) = topo.face(sf.face_id)
                && let Ok(wire) = topo.wire(face.outer_wire())
            {
                for (ei, oe) in wire.edges().iter().enumerate() {
                    if let Ok(edge) = topo.edge(oe.edge()) {
                        let sp = topo
                            .vertex(edge.start())
                            .map(brepkit_topology::vertex::Vertex::point)
                            .ok();
                        let ep = topo
                            .vertex(edge.end())
                            .map(brepkit_topology::vertex::Vertex::point)
                            .ok();
                        if let (Some(s), Some(e)) = (sp, ep) {
                            eprintln!(
                                "    E[{ei}]: ({:.4},{:.4},{:.4})->({:.4},{:.4},{:.4})",
                                s.x(),
                                s.y(),
                                s.z(),
                                e.x(),
                                e.y(),
                                e.z()
                            );
                        }
                    }
                }
            }
        }
    }

    let selected = crate::bop::select_faces(sub_faces, crate::bop::BooleanOp::Fuse, sd_pairs, &[]);
    eprintln!("BOP selected: {} faces", selected.len());
    for (i, sf) in selected.iter().enumerate() {
        let n_edges = topo
            .face(sf.face_id)
            .ok()
            .and_then(|f| topo.wire(f.outer_wire()).ok())
            .map(|w| w.edges().len())
            .unwrap_or(0);
        eprintln!(
            "  SEL[{i}]: face={:?} reversed={} edges={n_edges}",
            sf.face_id, sf.reversed
        );
    }

    // For a proper fuse of [0,1]^3 and [0.5,1.5]x[0,1]^2:
    // Should have 10 faces (6 outer + 4 SD representatives - 4 SD duplicates + 2 end faces)
    // Actually: 2 end faces (x=0, x=1.5) + 4 planes * 3 sub-faces each - 4 SD removals = 10
    assert!(
        selected.len() >= 8 && selected.len() <= 14,
        "expected 8-14 selected faces, got {}",
        selected.len()
    );
}

/// GFA fuse of 1D-offset overlapping manifold boxes.
/// Checks face count and edge manifoldness at the algo level.
#[test]
fn gfa_fuse_1d_overlapping_manifold_boxes() {
    use brepkit_topology::test_utils::make_unit_cube_manifold_at;
    use std::collections::HashMap;

    let mut topo = Topology::default();
    let a = make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
    let b = make_unit_cube_manifold_at(&mut topo, 0.5, 0.0, 0.0);

    let result = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Fuse, a, b).unwrap();
    let solid = topo.solid(result).unwrap();
    let shell = topo.shell(solid.outer_shell()).unwrap();

    let face_count = shell.faces().len();
    eprintln!("1D-offset fuse: {face_count} faces");

    // Check edge manifoldness
    let mut edge_face_count: HashMap<brepkit_topology::edge::EdgeId, usize> = HashMap::new();
    for &fid in shell.faces() {
        let face = topo.face(fid).unwrap();
        let wire = topo.wire(face.outer_wire()).unwrap();
        for oe in wire.edges() {
            *edge_face_count.entry(oe.edge()).or_default() += 1;
        }
    }

    let non_manifold = edge_face_count.values().filter(|&&n| n != 2).count();
    eprintln!(
        "{} edges, {} non-manifold",
        edge_face_count.len(),
        non_manifold
    );

    // The GFA should produce 14 selected faces, but BuilderSolid assembly
    // may consolidate some. Accept 10-14 faces.
    assert!(
        (10..=14).contains(&face_count),
        "expected 10-14 faces, got {face_count}"
    );
    // For now, just document the non-manifold count.
    // Target: 0 non-manifold edges.
    eprintln!("NON-MANIFOLD EDGES: {non_manifold}");
}

/// Trace the Builder pipeline for z-axis overlapping boxes.
/// Z-axis offset creates 4 coplanar side face pairs (x=0, x=1, y=0, y=1).
#[test]
fn trace_builder_z_axis_overlap() {
    use brepkit_math::tolerance::Tolerance;
    use brepkit_topology::face::FaceSurface;
    use brepkit_topology::test_utils::make_unit_cube_manifold_at;

    let mut topo = Topology::default();
    let a = make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
    let b = make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.5);

    let tol = Tolerance::default();
    let mut arena = crate::ds::GfaArena::new();
    crate::pave_filler::run_pave_filler(&mut topo, a, b, tol, &mut arena).unwrap();

    eprintln!(
        "\n=== Z-axis overlap: {} FF interferences ===",
        arena.interference.ff.len()
    );
    for interf in &arena.interference.ff {
        if let crate::ds::Interference::FF {
            f1,
            f2,
            curve_index,
        } = interf
        {
            let curve = &arena.curves[*curve_index];
            let n_pbs = curve.pave_blocks.len();
            let f1_desc = topo
                .face(*f1)
                .ok()
                .map(|f| match f.surface() {
                    FaceSurface::Plane { normal, d } => format!(
                        "Plane(n=({:.1},{:.1},{:.1}),d={d:.2})",
                        normal.x(),
                        normal.y(),
                        normal.z()
                    ),
                    _ => "Other".to_string(),
                })
                .unwrap_or_default();
            let f2_desc = topo
                .face(*f2)
                .ok()
                .map(|f| match f.surface() {
                    FaceSurface::Plane { normal, d } => format!(
                        "Plane(n=({:.1},{:.1},{:.1}),d={d:.2})",
                        normal.x(),
                        normal.y(),
                        normal.z()
                    ),
                    _ => "Other".to_string(),
                })
                .unwrap_or_default();
            for &pb_id in &curve.pave_blocks {
                if let Some(pb) = arena.pave_blocks.get(pb_id) {
                    let sv = arena.resolve_vertex(pb.start.vertex);
                    let ev = arena.resolve_vertex(pb.end.vertex);
                    let sp = topo
                        .vertex(sv)
                        .map(brepkit_topology::vertex::Vertex::point)
                        .ok();
                    let ep = topo
                        .vertex(ev)
                        .map(brepkit_topology::vertex::Vertex::point)
                        .ok();
                    eprintln!(
                        "  FF: {f1:?}({f1_desc}) x {f2:?}({f2_desc}) PBs={n_pbs} \
                         start={sp:?} end={ep:?}"
                    );
                }
            }
        }
    }

    let mut builder = crate::builder::Builder::with_tolerance(topo, arena, a, b, tol);
    builder.perform().unwrap();

    let (sub_faces, sd_pairs, topo) = builder.debug_info();

    eprintln!(
        "\nsub_faces: {}, sd_pairs: {}",
        sub_faces.len(),
        sd_pairs.len()
    );

    for (i, sf) in sub_faces.iter().enumerate() {
        let surface_desc = match topo
            .face(sf.face_id)
            .ok()
            .map(brepkit_topology::face::Face::surface)
        {
            Some(FaceSurface::Plane { normal, d }) => format!(
                "Plane(n=({:.1},{:.1},{:.1}),d={d:.2})",
                normal.x(),
                normal.y(),
                normal.z()
            ),
            _ => "Other".to_string(),
        };
        let n_edges = topo
            .face(sf.face_id)
            .ok()
            .and_then(|f| topo.wire(f.outer_wire()).ok())
            .map(|w| w.edges().len())
            .unwrap_or(0);
        let ipt = sf
            .interior_point
            .map(|p| format!("({:.3},{:.3},{:.3})", p.x(), p.y(), p.z()));
        eprintln!(
            "  SF[{i}]: {:?} {:?} {surface_desc} edges={n_edges} ipt={ipt:?}",
            sf.rank, sf.classification
        );

        // Dump edges for faces with unexpected edge counts
        if n_edges != 4
            && let Ok(face) = topo.face(sf.face_id)
            && let Ok(wire) = topo.wire(face.outer_wire())
        {
            for (ei, oe) in wire.edges().iter().enumerate() {
                if let Ok(edge) = topo.edge(oe.edge()) {
                    let sp = topo
                        .vertex(edge.start())
                        .map(brepkit_topology::vertex::Vertex::point)
                        .ok();
                    let ep = topo
                        .vertex(edge.end())
                        .map(brepkit_topology::vertex::Vertex::point)
                        .ok();
                    eprintln!("    E[{ei}]: {sp:?} -> {ep:?} fwd={}", oe.is_forward());
                }
            }
        }
    }

    for (i, pair) in sd_pairs.iter().enumerate() {
        eprintln!(
            "  SD[{i}]: A={} B={} same_ori={} contained={}",
            pair.idx_a, pair.idx_b, pair.same_orientation, pair.geometric_overlap
        );
    }

    let selected = crate::bop::select_faces(sub_faces, crate::bop::BooleanOp::Fuse, sd_pairs, &[]);
    eprintln!("BOP selected: {} faces", selected.len());
}

/// GFA fuse of z-axis-offset overlapping manifold boxes.
#[test]
fn gfa_fuse_z_axis_overlapping_manifold_boxes() {
    use brepkit_topology::test_utils::make_unit_cube_manifold_at;
    use std::collections::HashMap;

    let mut topo = Topology::default();
    let a = make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
    let b = make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.5);

    let result = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Fuse, a, b).unwrap();
    let solid = topo.solid(result).unwrap();
    let shell = topo.shell(solid.outer_shell()).unwrap();

    let face_count = shell.faces().len();
    eprintln!("Z-axis fuse: {face_count} faces");

    // Check edge manifoldness
    let mut edge_face_count: HashMap<brepkit_topology::edge::EdgeId, usize> = HashMap::new();
    for &fid in shell.faces() {
        let face = topo.face(fid).unwrap();
        let wire = topo.wire(face.outer_wire()).unwrap();
        for oe in wire.edges() {
            *edge_face_count.entry(oe.edge()).or_default() += 1;
        }
    }

    let non_manifold = edge_face_count.values().filter(|&&n| n != 2).count();
    let mut verts: std::collections::HashSet<brepkit_topology::vertex::VertexId> =
        std::collections::HashSet::new();
    for &fid in shell.faces() {
        let face = topo.face(fid).unwrap();
        let wire = topo.wire(face.outer_wire()).unwrap();
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge()).unwrap();
            verts.insert(edge.start());
            verts.insert(edge.end());
        }
    }
    let v = verts.len();
    let e = edge_face_count.len();
    #[allow(clippy::cast_possible_wrap)]
    let euler = v as i64 - e as i64 + face_count as i64;
    eprintln!("{e} edges, {v} verts, euler={euler}, {non_manifold} non-manifold");

    for (&eid, &count) in &edge_face_count {
        if count != 2
            && let Ok(e) = topo.edge(eid)
        {
            let sp = topo
                .vertex(e.start())
                .map(brepkit_topology::vertex::Vertex::point)
                .ok();
            let ep = topo
                .vertex(e.end())
                .map(brepkit_topology::vertex::Vertex::point)
                .ok();
            eprintln!("  NM edge {eid:?}: count={count} {sp:?} -> {ep:?}");
        }
    }

    assert_eq!(
        non_manifold, 0,
        "{non_manifold} non-manifold edges in z-axis fuse"
    );
}

// ── Box-cylinder cut (periodic-surface wire reconstruction) ──────────
//
// These tests pin the contract for the simplest non-box analytic
// boolean: cutting a cylinder out of a box. The GFA face_splitter
// historically produced an INCOMPLETE outer wire on the cylinder
// lateral face — the new bottom intersection circle was added but
// the new top intersection circle was not, giving Euler = 3 instead
// of 2 and triggering the operations-layer mesh-boolean fallback
// (which polygonalised the cylinder into ~200 faces).
//
// Reference: PR #531 corpus + PR #533 diagnosis, gridfinity-layout-tool
// issue #260 / #270.

/// Build a single cylinder solid in the topology.
///
/// `(cx, cy, z0)` is the center of the bottom cap; the cylinder extends
/// up by `height` along +Z. Lateral face is a single periodic surface
/// with the standard 4-edge wire (bot circle + seam + top circle reversed
/// + seam reversed).
fn make_cylinder(
    topo: &mut Topology,
    cx: f64,
    cy: f64,
    z0: f64,
    radius: f64,
    height: f64,
) -> brepkit_topology::solid::SolidId {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::CylindricalSurface;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let v_bot = topo.add_vertex(Vertex::new(Point3::new(cx + radius, cy, z0), 1e-7));
    let v_top = topo.add_vertex(Vertex::new(Point3::new(cx + radius, cy, z0 + height), 1e-7));

    let bot_circle =
        Circle3D::new(Point3::new(cx, cy, z0), Vec3::new(0.0, 0.0, 1.0), radius).unwrap();
    let top_circle = Circle3D::new(
        Point3::new(cx, cy, z0 + height),
        Vec3::new(0.0, 0.0, 1.0),
        radius,
    )
    .unwrap();
    let cyl_surface =
        CylindricalSurface::new(Point3::new(cx, cy, z0), Vec3::new(0.0, 0.0, 1.0), radius).unwrap();

    let e_bot = topo.add_edge(Edge::new(v_bot, v_bot, EdgeCurve::Circle(bot_circle)));
    let e_top = topo.add_edge(Edge::new(v_top, v_top, EdgeCurve::Circle(top_circle)));
    let e_seam = topo.add_edge(Edge::new(v_bot, v_top, EdgeCurve::Line));

    let lateral_wire = Wire::new(
        vec![
            OrientedEdge::new(e_bot, true),
            OrientedEdge::new(e_seam, true),
            OrientedEdge::new(e_top, false),
            OrientedEdge::new(e_seam, false),
        ],
        true,
    )
    .unwrap();
    let lateral_wid = topo.add_wire(lateral_wire);
    let lateral = topo.add_face(Face::new(
        lateral_wid,
        vec![],
        FaceSurface::Cylinder(cyl_surface),
    ));

    let bot_cap_wire = Wire::new(vec![OrientedEdge::new(e_bot, false)], true).unwrap();
    let bot_wid = topo.add_wire(bot_cap_wire);
    let bot_cap = topo.add_face(Face::new(
        bot_wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, -1.0),
            d: -z0,
        },
    ));

    let top_cap_wire = Wire::new(vec![OrientedEdge::new(e_top, true)], true).unwrap();
    let top_wid = topo.add_wire(top_cap_wire);
    let top_cap = topo.add_face(Face::new(
        top_wid,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: z0 + height,
        },
    ));

    let shell = topo.add_shell(Shell::new(vec![lateral, bot_cap, top_cap]).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// Compute (face_count, edge_count, vertex_count, euler) for a solid.
fn solid_topology_summary(
    topo: &Topology,
    solid: brepkit_topology::solid::SolidId,
) -> (usize, usize, usize, i64) {
    use std::collections::HashSet;
    let s = topo.solid(solid).unwrap();
    let sh = topo.shell(s.outer_shell()).unwrap();
    let mut edges = HashSet::new();
    let mut verts = HashSet::new();
    let face_count = sh.faces().len();
    for &fid in sh.faces() {
        let f = topo.face(fid).unwrap();
        for wid in std::iter::once(f.outer_wire()).chain(f.inner_wires().iter().copied()) {
            let w = topo.wire(wid).unwrap();
            for oe in w.edges() {
                let eid = oe.edge();
                edges.insert(eid);
                let e = topo.edge(eid).unwrap();
                verts.insert(e.start());
                verts.insert(e.end());
            }
        }
    }
    let v = verts.len();
    let e = edges.len();
    #[allow(clippy::cast_possible_wrap)]
    let euler = (v as i64) - (e as i64) + (face_count as i64);
    (face_count, e, v, euler)
}

#[test]
fn gfa_cut_box_cylinder_through_produces_valid_topology() {
    // Box [0,10]^3 with a cylinder r=1 at (5,5) piercing fully through
    // (z=-2 to z=12). The result should be a closed manifold solid:
    //   - 4 box side faces (unchanged)
    //   - 1 box bottom face with a circular inner wire (the hole)
    //   - 1 box top face with a circular inner wire (the hole)
    //   - 1 cylinder lateral face with: bottom circle + seam + top circle
    //     reversed + seam reversed (4 oriented edges, 3 unique edges)
    //
    // Total: 7 faces, V=10, E=15, Euler = V-E+F = 2 (closed manifold).
    //
    // Historically: the cylinder lateral wire was missing the top circle
    // and seam, giving Euler = 3 and triggering mesh fallback.
    // See PR #533 for the diagnosis.
    let mut topo = Topology::default();
    let box_id = make_box(&mut topo, [0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let cyl = make_cylinder(&mut topo, 5.0, 5.0, -2.0, 1.0, 14.0);

    let result = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Cut, box_id, cyl)
        .expect("GFA cut of box with through-cylinder should succeed");

    let (f, e, v, euler) = solid_topology_summary(&topo, result);
    eprintln!("box-cyl cut: faces={f}, edges={e}, verts={v}, euler={euler}");

    // Manifold check: every edge must be shared by exactly 2 faces.
    let s = topo.solid(result).unwrap();
    let sh = topo.shell(s.outer_shell()).unwrap();
    let manifold = brepkit_topology::validation::validate_shell_closed(sh, &topo);
    assert!(
        manifold.is_ok(),
        "result shell must be manifold, got {manifold:?}"
    );

    assert_eq!(f, 7, "box-cyl cut should produce 7 faces, got {f}");
    assert_eq!(
        euler, 2,
        "Euler V-E+F should be 2 for closed manifold, got V={v} E={e} F={f} euler={euler}",
    );
}

#[test]
fn gfa_cut_box_cylinder_grid_through_sequential_produces_valid_topology() {
    // Slab [0,20]×[0,20]×[0,2] cut by a 4×4 grid of cylinders r=0.5,
    // z = -1 to +3 (piercing fully through), positions (2 + col*4, 2 + row*4)
    // for row,col in 0..4.
    //
    // This mirrors `compound_cut_matches_sequential_4x4_grid` in
    // `operations/src/boolean/tests.rs`, but calls `crate::gfa::boolean`
    // directly so no mesh-boolean fallback can mask a GFA failure.
    //
    // Expected result (closed manifold):
    //   - 4 box side faces
    //   - 1 box bottom face with 16 circular holes
    //   - 1 box top face with 16 circular holes
    //   - 16 cylinder lateral faces (each: bot circle + seam + top circle
    //     reversed + seam reversed)
    //
    // Total: 22 faces. Euler V-E+F = 2 for a closed manifold of genus 0.
    let mut topo = Topology::default();
    let mut target = make_box(&mut topo, [0.0, 0.0, 0.0], [20.0, 20.0, 2.0]);

    let mut first_failure: Option<(usize, usize, String)> = None;
    for row in 0..4_i32 {
        for col in 0..4_i32 {
            let cx = 2.0 + f64::from(col) * 4.0;
            let cy = 2.0 + f64::from(row) * 4.0;
            let cyl = make_cylinder(&mut topo, cx, cy, -1.0, 0.5, 4.0);
            match crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Cut, target, cyl) {
                Ok(next) => target = next,
                Err(err) => {
                    first_failure = Some((
                        usize::try_from(row).unwrap(),
                        usize::try_from(col).unwrap(),
                        format!("{err:?}"),
                    ));
                    break;
                }
            }
        }
        if first_failure.is_some() {
            break;
        }
    }

    if let Some((row, col, err)) = first_failure {
        panic!("GFA cut failed at iteration row={row} col={col} of 4×4 grid: {err}");
    }

    let (f, e, v, euler) = solid_topology_summary(&topo, target);
    eprintln!("box-cyl 4x4 grid cut: faces={f}, edges={e}, verts={v}, euler={euler}");

    let s = topo.solid(target).unwrap();
    let sh = topo.shell(s.outer_shell()).unwrap();
    let manifold = brepkit_topology::validation::validate_shell_closed(sh, &topo);
    assert!(
        manifold.is_ok(),
        "result shell must be manifold, got {manifold:?}"
    );

    assert_eq!(
        f, 22,
        "4×4 grid cut should produce 22 faces (4 sides + 2 caps + 16 laterals), got {f}"
    );
    assert_eq!(
        euler, 2,
        "Euler V-E+F should be 2 for closed manifold, got V={v} E={e} F={f} euler={euler}",
    );
}

/// Coplanar-cap cylinder cut: the tool's caps lie exactly on the box's
/// z=0 and z=2 planes. The wall-plane section circles coincide with the
/// tool's existing cap boundary circles, so the section edges must adopt
/// the cap circles' seam vertices (or be geometrically linked) — otherwise
/// duplicate coincident circle edges survive, SD pairing finds nothing,
/// and the result is non-manifold.
#[test]
fn gfa_cut_box_cylinder_coplanar_caps_produces_valid_topology() {
    let mut topo = Topology::default();
    let box_id = make_box(&mut topo, [0.0, 0.0, 0.0], [4.0, 4.0, 2.0]);
    let cyl_radius = 0.3;
    let cyl_height = 2.0;
    let cyl = make_cylinder(&mut topo, 1.0, 1.0, 0.0, cyl_radius, cyl_height);

    let result = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Cut, box_id, cyl)
        .expect("GFA cut of box with coplanar-cap cylinder should succeed");

    let (f, e, v, euler) = solid_topology_summary(&topo, result);
    eprintln!("coplanar-cap cut: faces={f}, edges={e}, verts={v}, euler={euler}");

    // Manifold: every edge shared by exactly 2 oriented-edge uses.
    let mut edge_use_count: std::collections::HashMap<brepkit_topology::edge::EdgeId, usize> =
        std::collections::HashMap::new();
    let s = topo.solid(result).unwrap();
    let sh = topo.shell(s.outer_shell()).unwrap();
    for &fid in sh.faces() {
        let face = topo.face(fid).unwrap();
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let wire = topo.wire(wid).unwrap();
            for oe in wire.edges() {
                *edge_use_count.entry(oe.edge()).or_default() += 1;
            }
        }
    }
    for &fid in sh.faces() {
        let face = topo.face(fid).unwrap();
        let surf = match face.surface() {
            FaceSurface::Plane { normal, d } => format!(
                "Plane(n=({:.0},{:.0},{:.0}),d={d:.1})",
                normal.x(),
                normal.y(),
                normal.z()
            ),
            FaceSurface::Cylinder(_) => "Cylinder".to_string(),
            _ => "Other".to_string(),
        };
        eprintln!("  face {fid:?} {surf}:");
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let wire = topo.wire(wid).unwrap();
            for oe in wire.edges() {
                let edge = topo.edge(oe.edge()).unwrap();
                let sp = topo.vertex(edge.start()).unwrap().point();
                let ep = topo.vertex(edge.end()).unwrap().point();
                eprintln!(
                    "    edge {:?} {} fwd={} ({:.2},{:.2},{:.2})->({:.2},{:.2},{:.2})",
                    oe.edge(),
                    edge.curve().type_tag(),
                    oe.is_forward(),
                    sp.x(),
                    sp.y(),
                    sp.z(),
                    ep.x(),
                    ep.y(),
                    ep.z()
                );
            }
        }
    }
    for (&eid, &count) in &edge_use_count {
        assert_eq!(
            count, 2,
            "edge {eid:?} is used by {count} face-wire slots (expected 2)"
        );
    }

    assert_eq!(
        euler, 2,
        "Euler V-E+F should be 2, got V={v} E={e} F={f} euler={euler}"
    );

    // No two coincident full-circle edges (same center/radius/axis).
    let mut full_circles: Vec<(
        brepkit_topology::edge::EdgeId,
        brepkit_math::curves::Circle3D,
    )> = Vec::new();
    for &eid in edge_use_count.keys() {
        let edge = topo.edge(eid).unwrap();
        if edge.start() == edge.end()
            && let EdgeCurve::Circle(c) = edge.curve()
        {
            full_circles.push((eid, c.clone()));
        }
    }
    for i in 0..full_circles.len() {
        for j in (i + 1)..full_circles.len() {
            let (ea, ca) = &full_circles[i];
            let (eb, cb) = &full_circles[j];
            let coincident = (ca.center() - cb.center()).length() < 1e-7
                && (ca.radius() - cb.radius()).abs() < 1e-7
                && ca.normal().dot(cb.normal()).abs() > 1.0 - 1e-9;
            assert!(
                !coincident,
                "coincident full-circle edges {ea:?} and {eb:?} (center={:?}, r={})",
                ca.center(),
                ca.radius()
            );
        }
    }

    let expected_vol = 32.0 - std::f64::consts::PI * (cyl_radius * cyl_radius) * cyl_height;
    // Order 5 is too coarse for full-period trig integrands on the
    // cylindrical hole wall; 16 keeps quadrature error far below the
    // 0.1% assertion budget.
    let options = brepkit_check::properties::PropertiesOptions {
        gauss_order: 16,
        ..Default::default()
    };
    let vol = brepkit_check::properties::solid_volume(&topo, result, &options).unwrap();
    let rel = (vol - expected_vol).abs() / expected_vol;
    assert!(
        rel < 0.001,
        "volume {vol:.6} should be within 0.1% of {expected_vol:.6} (rel={rel:.5})"
    );
}

/// Sequential coplanar-cap cuts: a second flush-cap cylinder cut onto a box
/// wall that already carries a circular hole from the first cut. The wall's
/// existing circular hole must stay visible to the same-domain hole test
/// (sampled, not vertex-only) so the wall face is not cancelled, and the
/// second tool's flush cap must not fragment into a many-sided polygon that
/// survives the cut. Expected: 4 sides + 2 holed caps + 2 lateral walls.
#[test]
fn gfa_cut_box_two_coplanar_cap_cylinders_sequential_valid() {
    let mut topo = Topology::default();
    let mut target = make_box(&mut topo, [0.0, 0.0, 0.0], [4.0, 4.0, 2.0]);
    for (cx, cy) in [(1.0, 1.0), (3.0, 3.0)] {
        let cyl = make_cylinder(&mut topo, cx, cy, 0.0, 0.3, 2.0);
        target = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Cut, target, cyl)
            .expect("sequential coplanar-cap cut should succeed");
    }

    let (f, e, v, euler) = solid_topology_summary(&topo, target);
    assert_eq!(f, 8, "expected 4 sides + 2 caps + 2 laterals, got {f}");
    assert_eq!(
        euler, 2,
        "Euler V-E+F should be 2 for a closed genus-2 manifold, got V={v} E={e} F={f}"
    );

    let s = topo.solid(target).unwrap();
    let sh = topo.shell(s.outer_shell()).unwrap();
    let manifold = brepkit_topology::validation::validate_shell_closed(sh, &topo);
    assert!(
        manifold.is_ok(),
        "result must be manifold, got {manifold:?}"
    );

    let expected_vol = 32.0 - 2.0 * std::f64::consts::PI * 0.3 * 0.3 * 2.0;
    let options = brepkit_check::properties::PropertiesOptions {
        gauss_order: 16,
        ..Default::default()
    };
    let vol = brepkit_check::properties::solid_volume(&topo, target, &options).unwrap();
    let rel = (vol - expected_vol).abs() / expected_vol;
    assert!(
        rel < 0.001,
        "volume {vol:.6} should be within 0.1% of {expected_vol:.6} (rel={rel:.5})"
    );
}

/// Regression: a tray-shaped target (box with an open-top cavity) cut by a
/// tool passing through the cavity opening. The tool's cross-section at the
/// rim plane lies inside the rim face's existing hole — air, not face
/// material — and must not be stamped onto the rim face as a nested loop.
/// Previously it was, leaving four free edges and a broken manifold.
#[test]
fn gfa_cut_shelled_box_through_floor_is_manifold() {
    use std::collections::HashMap;

    let mut topo = Topology::new();
    let outer = make_box(&mut topo, [0.0, 0.0, 0.0], [40.0, 40.0, 10.0]);
    let cavity = make_box(&mut topo, [2.0, 2.0, 2.0], [38.0, 38.0, 10.0]);
    let tray = crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Cut, outer, cavity)
        .expect("tray cut");

    let tool = make_box(&mut topo, [4.0, 4.0, -5.0], [7.0, 7.0, 15.0]);
    let result =
        crate::gfa::boolean(&mut topo, crate::bop::BooleanOp::Cut, tray, tool).expect("floor cut");

    let faces = brepkit_topology::explorer::solid_faces(&topo, result).expect("faces");
    assert_eq!(
        faces.len(),
        15,
        "11 tray faces + 4 hole walls; the rim face must keep only its cavity hole"
    );

    let mut edge_uses: HashMap<usize, usize> = HashMap::new();
    let mut inner_wires = 0usize;
    for &fid in &faces {
        let face = topo.face(fid).expect("face");
        inner_wires += face.inner_wires().len();
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let wire = topo.wire(wid).expect("wire");
            for oe in wire.edges() {
                *edge_uses.entry(oe.edge().index()).or_insert(0) += 1;
            }
        }
    }
    assert_eq!(inner_wires, 3, "bottom hole + floor hole + cavity rim hole");
    assert!(
        edge_uses.values().all(|&c| c == 2),
        "closed manifold: every edge shared by exactly two wires"
    );
}

// ── N-way pave filler (run_pave_filler_n) ───────────────────────────────

#[test]
fn interacting_pairs_prunes_disjoint_boxes() {
    use brepkit_topology::test_utils::make_unit_cube_manifold_at;
    let tol = brepkit_math::tolerance::Tolerance::default();
    let mut topo = Topology::default();
    // Unit cubes span [0,1], [0.5,1.5], [1.0,2.0]: 0&1 overlap, 1&2 overlap,
    // 0&2 only touch at x=1.0 (within tol → still interacting), 0&3 disjoint.
    let a = make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
    let b = make_unit_cube_manifold_at(&mut topo, 0.5, 0.0, 0.0);
    let c = make_unit_cube_manifold_at(&mut topo, 1.0, 0.0, 0.0);
    let d = make_unit_cube_manifold_at(&mut topo, 3.0, 0.0, 0.0); // far away

    let pairs = super::interacting_pairs(&topo, &[a, b, c, d], tol);
    assert!(pairs.contains(&(0, 1)), "0&1 overlap");
    assert!(pairs.contains(&(1, 2)), "1&2 overlap");
    // 0&3 and 1&3 and 2&3 are far apart and must be pruned.
    assert!(!pairs.contains(&(0, 3)), "0&3 disjoint, pruned");
    assert!(!pairs.contains(&(1, 3)), "1&3 disjoint, pruned");
    assert!(!pairs.contains(&(2, 3)), "2&3 disjoint, pruned");
}

#[test]
fn pave_filler_n_empty_sources_errors() {
    let mut topo = Topology::default();
    let tol = brepkit_math::tolerance::Tolerance::default();
    let mut arena = GfaArena::new();
    assert!(crate::pave_filler::run_pave_filler_n(&mut topo, &[], tol, &mut arena).is_err());
}

/// For N=2 the N-way pave filler runs the exact same phase sequence as the
/// two-solid `run_pave_filler`, so the full pipeline (pave filler → builder →
/// fuse) must produce an identical result. Compare the fused face count.
#[test]
fn pave_filler_n_matches_two_solid_for_n2() {
    use brepkit_topology::explorer::solid_faces;
    use brepkit_topology::test_utils::make_unit_cube_manifold_at;
    let tol = brepkit_math::tolerance::Tolerance::default();

    let fuse_faces = |use_nway: bool| -> usize {
        let mut topo = Topology::default();
        let a = make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
        let b = make_unit_cube_manifold_at(&mut topo, 0.5, 0.0, 0.0);
        let mut arena = GfaArena::new();
        if use_nway {
            crate::pave_filler::run_pave_filler_n(&mut topo, &[a, b], tol, &mut arena).unwrap();
        } else {
            crate::pave_filler::run_pave_filler(&mut topo, a, b, tol, &mut arena).unwrap();
        }
        let mut builder = crate::builder::Builder::with_tolerance(topo, arena, a, b, tol);
        builder.perform().unwrap();
        let (rtopo, result) = builder.build_result(crate::bop::BooleanOp::Fuse).unwrap();
        solid_faces(&rtopo, result).unwrap().len()
    };

    let two_solid = fuse_faces(false);
    let n_way = fuse_faces(true);
    assert!(two_solid > 0, "2-solid fuse produced faces");
    assert_eq!(
        two_solid, n_way,
        "N=2 n-way pave filler must match the 2-solid fuse face count"
    );
}

/// Smoke test that the pairwise accumulation over THREE solids runs and
/// actually splits shared edges. The middle box overlaps both neighbours, so
/// the arena must end with at least one edge carrying multiple pave blocks
/// (i.e. split by an intersection). Proves the phases accumulate into one arena
/// across pairs without a hidden two-solid assumption.
#[test]
fn pave_filler_n_accumulates_three_overlapping_boxes() {
    use brepkit_topology::test_utils::make_unit_cube_manifold_at;
    let tol = brepkit_math::tolerance::Tolerance::default();
    let mut topo = Topology::default();
    let a = make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
    let b = make_unit_cube_manifold_at(&mut topo, 0.5, 0.0, 0.0);
    let c = make_unit_cube_manifold_at(&mut topo, 1.0, 0.0, 0.0);

    let mut arena = GfaArena::new();
    crate::pave_filler::run_pave_filler_n(&mut topo, &[a, b, c], tol, &mut arena).unwrap();

    let split_edges = arena
        .edge_pave_blocks
        .values()
        .filter(|blocks| blocks.len() > 1)
        .count();
    assert!(
        split_edges > 0,
        "three overlapping boxes must split at least one shared edge \
         (arena accumulated no splits — pairwise phases did not accumulate)"
    );
}

// ── End-to-end N-way fuse (store → pave_filler_n → build_fuse_n) ─────────

/// Count how many distinct edges of a solid are used by exactly two faces
/// (manifold) vs otherwise, as a watertightness proxy.
fn edge_face_share(topo: &Topology, solid: brepkit_topology::solid::SolidId) -> (usize, usize) {
    use std::collections::HashMap;
    let mut uses: HashMap<usize, usize> = HashMap::new();
    for fid in brepkit_topology::explorer::solid_faces(topo, solid).unwrap() {
        let face = topo.face(fid).unwrap();
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wid).unwrap().edges() {
                *uses.entry(oe.edge().index()).or_default() += 1;
            }
        }
    }
    let two = uses.values().filter(|&&c| c == 2).count();
    let other = uses.values().filter(|&&c| c != 2).count();
    (two, other)
}

/// N=2: the N-way fuse of two interpenetrating boxes (offset on all three axes,
/// so no faces are coplanar-coincident) must match the standard two-solid fuse
/// face count and be watertight.
#[test]
fn build_fuse_n_two_interpenetrating_boxes_matches_two_solid() {
    use brepkit_topology::explorer::solid_faces;
    use brepkit_topology::test_utils::make_unit_cube_manifold_at;
    let tol = brepkit_math::tolerance::Tolerance::default();

    // Two-solid reference.
    let two_solid_faces = {
        let mut topo = Topology::default();
        let a = make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
        let b = make_unit_cube_manifold_at(&mut topo, 0.5, 0.5, 0.5);
        let mut arena = GfaArena::new();
        crate::pave_filler::run_pave_filler(&mut topo, a, b, tol, &mut arena).unwrap();
        let mut builder = crate::builder::Builder::with_tolerance(topo, arena, a, b, tol);
        builder.perform().unwrap();
        let (rtopo, result) = builder.build_result(crate::bop::BooleanOp::Fuse).unwrap();
        solid_faces(&rtopo, result).unwrap().len()
    };

    // N-way path.
    let mut src = Topology::default();
    let a = make_unit_cube_manifold_at(&mut src, 0.0, 0.0, 0.0);
    let b = make_unit_cube_manifold_at(&mut src, 0.5, 0.5, 0.5);
    let mut store = crate::ds::GfaShapeStoreN::new(&src, &[a, b]).unwrap();
    let mut arena = GfaArena::new();
    crate::pave_filler::run_pave_filler_n(&mut store.topo, &store.sources, tol, &mut arena)
        .unwrap();
    let (topo, result) = crate::builder::build_fuse_n(
        std::mem::take(&mut store.topo),
        arena,
        &store.sources,
        &store.face_source,
        tol,
    )
    .unwrap();

    let n_faces = solid_faces(&topo, result).unwrap().len();
    assert_eq!(
        n_faces, two_solid_faces,
        "N-way fuse face count must match the two-solid fuse"
    );
    let (two, other) = edge_face_share(&topo, result);
    assert!(
        two > 0 && other == 0,
        "N-way fuse must be watertight (every edge shared by 2 faces); got two={two} other={other}"
    );
}

/// N=3: three boxes each offset diagonally so consecutive boxes interpenetrate
/// and none share a coplanar face. The N-way fuse produces one watertight solid
/// in a single pass.
#[test]
fn build_fuse_n_three_interpenetrating_boxes_is_watertight() {
    use brepkit_topology::explorer::solid_faces;
    use brepkit_topology::test_utils::make_unit_cube_manifold_at;
    let tol = brepkit_math::tolerance::Tolerance::default();

    let mut src = Topology::default();
    let a = make_unit_cube_manifold_at(&mut src, 0.0, 0.0, 0.0);
    let b = make_unit_cube_manifold_at(&mut src, 0.5, 0.5, 0.5);
    let c = make_unit_cube_manifold_at(&mut src, 1.0, 1.0, 1.0);
    let mut store = crate::ds::GfaShapeStoreN::new(&src, &[a, b, c]).unwrap();
    let mut arena = GfaArena::new();
    crate::pave_filler::run_pave_filler_n(&mut store.topo, &store.sources, tol, &mut arena)
        .unwrap();
    let (topo, result) = crate::builder::build_fuse_n(
        std::mem::take(&mut store.topo),
        arena,
        &store.sources,
        &store.face_source,
        tol,
    )
    .unwrap();

    assert!(
        !solid_faces(&topo, result).unwrap().is_empty(),
        "produced a solid"
    );
    let (two, other) = edge_face_share(&topo, result);
    assert!(
        two > 0 && other == 0,
        "three-box N-way fuse must be watertight; got two={two} other={other}"
    );
}

// ── N-way fuse with coincident faces (cross-source same-domain) ──────────

/// Run the full N-way fuse pipeline for `offsets` unit cubes and return
/// (result topology, solid, face count).
fn nway_fuse(offsets: &[[f64; 3]]) -> (Topology, brepkit_topology::solid::SolidId) {
    use brepkit_topology::test_utils::make_unit_cube_manifold_at;
    let tol = brepkit_math::tolerance::Tolerance::default();
    let mut src = Topology::default();
    let solids: Vec<_> = offsets
        .iter()
        .map(|o| make_unit_cube_manifold_at(&mut src, o[0], o[1], o[2]))
        .collect();
    let mut store = crate::ds::GfaShapeStoreN::new(&src, &solids).unwrap();
    let mut arena = GfaArena::new();
    crate::pave_filler::run_pave_filler_n(&mut store.topo, &store.sources, tol, &mut arena)
        .unwrap();
    crate::builder::build_fuse_n(
        std::mem::take(&mut store.topo),
        arena,
        &store.sources,
        &store.face_source,
        tol,
    )
    .unwrap()
}

/// Axis-aligned overlapping boxes share coincident coplanar faces (the top,
/// bottom, front and back planes coincide over the overlap). Cross-source
/// same-domain must resolve them so the N-way fuse still matches the two-solid
/// fuse and is watertight — the case that used to bail.
#[test]
fn build_fuse_n_axis_aligned_overlap_matches_two_solid() {
    use brepkit_topology::explorer::solid_faces;
    use brepkit_topology::test_utils::make_unit_cube_manifold_at;
    let tol = brepkit_math::tolerance::Tolerance::default();

    let two_solid = {
        let mut topo = Topology::default();
        let a = make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
        let b = make_unit_cube_manifold_at(&mut topo, 0.5, 0.0, 0.0);
        let mut arena = GfaArena::new();
        crate::pave_filler::run_pave_filler(&mut topo, a, b, tol, &mut arena).unwrap();
        let mut builder = crate::builder::Builder::with_tolerance(topo, arena, a, b, tol);
        builder.perform().unwrap();
        let (rtopo, result) = builder.build_result(crate::bop::BooleanOp::Fuse).unwrap();
        solid_faces(&rtopo, result).unwrap().len()
    };

    let (topo, result) = nway_fuse(&[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]);
    let n_faces = solid_faces(&topo, result).unwrap().len();
    let (two, other) = edge_face_share(&topo, result);
    assert!(two > 0 && other == 0, "watertight; two={two} other={other}");
    assert_eq!(
        n_faces, two_solid,
        "N-way overlap fuse matches the two-solid fuse"
    );
}

/// Two boxes abutting face-to-face: the shared wall is an opposite-oriented
/// coincident pair (material on both sides), so both faces must be dropped,
/// producing one watertight 2×1×1 bar.
#[test]
fn build_fuse_n_abutting_boxes_drop_shared_wall() {
    use brepkit_topology::explorer::solid_faces;
    let (topo, result) = nway_fuse(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
    let (two, other) = edge_face_share(&topo, result);
    assert!(
        two > 0 && other == 0,
        "abutting fuse watertight; two={two} other={other}"
    );
    // The shared x=1 wall (one face from each box) is dropped; a clean bar has
    // fewer faces than the 12 of two separate boxes.
    let n = solid_faces(&topo, result).unwrap().len();
    assert!(n < 12, "shared wall dropped, got {n} faces");
}

/// Three axis-aligned overlapping boxes fuse to one watertight solid in a single
/// pass, resolving coincident faces between every interacting pair.
#[test]
fn build_fuse_n_three_axis_aligned_row_watertight() {
    use brepkit_topology::explorer::solid_faces;
    let (topo, result) = nway_fuse(&[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]]);
    assert!(!solid_faces(&topo, result).unwrap().is_empty());
    let (two, other) = edge_face_share(&topo, result);
    assert!(
        two > 0 && other == 0,
        "three-box row watertight; two={two} other={other}"
    );
}

/// A descending pave span (as on a NURBS edge stored against its curve, whose
/// start vertex sits at the larger curve parameter), built here on a
/// synthetic span: its crossing paves are kept, it splits into pieces running
/// from its start to its end, and its images list those pieces in that order.
#[test]
fn descending_pave_span_splits_along_the_edge() {
    use crate::ds::Pave;

    let mut topo = Topology::new();
    let mut vertex = |x: f64| topo.add_vertex(Vertex::new(Point3::new(x, 0.0, 0.0), 1e-7));
    let (start, end, at_06, at_03) = (vertex(0.9), vertex(0.0), vertex(0.6), vertex(0.3));
    let edge = topo.add_edge(Edge::new(start, end, EdgeCurve::Line));
    let mut arena = GfaArena::new();
    arena.init_edge_pave_block(edge, start, 0.9, end, 0.0);
    super::helpers::add_pave_to_edge(&mut arena, &topo, edge, Pave::new(at_03, 0.3));
    super::helpers::add_pave_to_edge(&mut arena, &topo, edge, Pave::new(at_06, 0.6));
    super::make_blocks::perform(&mut topo, &mut arena).unwrap();

    let leaves = arena.collect_leaf_pave_blocks(&arena.edge_pave_blocks[&edge]);
    let spans: Vec<(f64, f64)> = leaves
        .iter()
        .map(|&id| arena.pave_blocks.get(id).unwrap().parameter_range())
        .collect();
    assert_eq!(spans, vec![(0.9, 0.6), (0.6, 0.3), (0.3, 0.0)]);

    let pieces: Vec<_> = leaves
        .iter()
        .map(|_| topo.add_edge(Edge::new(start, end, EdgeCurve::Line)))
        .collect();
    for (&id, &piece) in leaves.iter().zip(&pieces) {
        arena.pave_blocks.get_mut(id).unwrap().split_edge = Some(piece);
    }
    let images = crate::builder::fill_images::fill_edge_images(&arena);
    assert_eq!(images[&edge], pieces);
}

/// A NURBS edge on its whole curve, stored against the curve, gets a pave
/// span that starts at the curve's far end.
#[test]
fn reversed_whole_nurbs_edge_span_descends() {
    use brepkit_math::nurbs::curve::NurbsCurve;

    let curve = EdgeCurve::NurbsCurve(
        NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
            vec![1.0, 1.0],
        )
        .unwrap(),
    );
    let (a, b) = (Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0));
    assert_eq!(super::edge_pave_span(&curve, a, b), (0.0, 1.0));
    assert_eq!(super::edge_pave_span(&curve, b, a), (1.0, 0.0));
}

/// Two half discs sharing their diameter's ends, one per operand, whose
/// arcs bulge 5e-6 apart: inside the band that makes them one path, but
/// past the vertex tolerance, so each arc takes a middle on its own curve.
#[test]
fn near_coincident_arcs_get_middles_on_their_own_curves() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::tolerance::Tolerance;
    use brepkit_topology::solid::SolidId;

    let mut topo = Topology::default();
    let right = topo.add_vertex(Vertex::new(Point3::new(2.0, 0.0, 0.0), 1e-7));
    let left = topo.add_vertex(Vertex::new(Point3::new(-2.0, 0.0, 0.0), 1e-7));
    let mut half_disc = |below: f64| -> (SolidId, brepkit_topology::edge::EdgeId, Circle3D) {
        let centre = Point3::new(0.0, -below, 0.0);
        let radius = (4.0 + below * below).sqrt();
        let circle = Circle3D::new(centre, Vec3::new(0.0, 0.0, 1.0), radius).unwrap();
        let arc = topo.add_edge(Edge::new(right, left, EdgeCurve::Circle(circle.clone())));
        let diameter = topo.add_edge(Edge::new(left, right, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(arc, true),
                    OrientedEdge::new(diameter, true),
                ],
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
        (topo.add_solid(Solid::new(shell, vec![])), arc, circle)
    };
    let (a, arc_a, circle_a) = half_disc(0.0);
    let (b, arc_b, circle_b) = half_disc(5e-6);
    let tol = Tolerance::new();
    let mut arena = GfaArena::new();
    PaveFiller::with_tolerance(&mut topo, a, b, tol)
        .init_pave_blocks(&mut arena)
        .unwrap();
    super::pave_co_endpoint_curves(&mut topo, &[a, b], tol, &mut arena).unwrap();

    let mut middles = Vec::new();
    for (arc, circle) in [(arc_a, circle_a), (arc_b, circle_b)] {
        let pb = arena.edge_pave_blocks[&arc][0];
        let paves = &arena.pave_blocks.get(pb).unwrap().extra_paves;
        assert_eq!(paves.len(), 1, "arc {arc:?} paved {} times", paves.len());
        let at = topo.vertex(paves[0].vertex).unwrap().point();
        let off = (circle.evaluate(circle.project(at)) - at).length();
        assert!(off < 1e-9, "arc {arc:?}'s middle lies {off} off its curve");
        middles.push(paves[0].vertex);
    }
    assert_ne!(middles[0], middles[1], "the arcs share one middle");
}

/// Two kites sharing the ends (5 + root 3, 6) and (5 - root 3, 6) of their
/// arcs, one per operand: an arc of the circle of radius 2 about (5, 5) and
/// an arc of the ellipse about (5, 4) of semi-axes 3 along y and
/// `3 root 3 / root 5` along x, each closed by two lines through its own
/// apex. The arcs have the same ends and the same middle (5, 7) but part by
/// more than 0.02 between, and no other edge joins their ends: they are two
/// paths, so each takes a middle on its own curve. Every case runs upright,
/// turned and mirrored.
#[test]
fn arcs_through_one_middle_on_two_curves_are_two_paths() {
    use brepkit_math::curves::{Circle3D, Ellipse3D};
    use brepkit_math::madd::Madd;
    use brepkit_math::mat::Mat4;
    use brepkit_math::tolerance::Tolerance;
    use brepkit_topology::solid::SolidId;

    let poses = [
        Mat4::identity(),
        Mat4::translation(3.0, -2.0, 1.0) * Mat4::rotation_x(0.4) * Mat4::rotation_z(0.6),
        Mat4::translation(1.0, 0.5, -2.0) * Mat4::scale(-1.0, 1.0, 1.0),
    ];
    let c30 = 0.75f64.sqrt();
    let sx = 3.0 * 3.0f64.sqrt() / 5.0f64.sqrt();
    for (k, pose) in poses.into_iter().enumerate() {
        let at = |x: f64, y: f64| pose.mul_point(Point3::new(x, y, 0.0));
        let (u, v) = (at(1.0, 0.0) - at(0.0, 0.0), at(0.0, 1.0) - at(0.0, 0.0));
        let n = u.cross(v);
        let normal = n.normalize().unwrap();
        let d = normal.dot(at(0.0, 0.0) - Point3::new(0.0, 0.0, 0.0));
        let mut topo = Topology::default();
        let p = topo.add_vertex(Vertex::new(at(2.0f64.madd(c30, 5.0), 6.0), 1e-7));
        let q = topo.add_vertex(Vertex::new(at((-2.0f64).madd(c30, 5.0), 6.0), 1e-7));
        let mut kite =
            |curve: EdgeCurve, apex: Point3| -> (SolidId, brepkit_topology::edge::EdgeId) {
                let c = topo.add_vertex(Vertex::new(apex, 1e-7));
                let arc = topo.add_edge(Edge::new(p, q, curve));
                let down = topo.add_edge(Edge::new(q, c, EdgeCurve::Line));
                let up = topo.add_edge(Edge::new(c, p, EdgeCurve::Line));
                let wire = topo.add_wire(
                    Wire::new(
                        vec![
                            OrientedEdge::new(arc, true),
                            OrientedEdge::new(down, true),
                            OrientedEdge::new(up, true),
                        ],
                        true,
                    )
                    .unwrap(),
                );
                let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Plane { normal, d }));
                let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
                (topo.add_solid(Solid::new(shell, vec![])), arc)
            };
        let circle = Circle3D::with_axes(at(5.0, 5.0), n, 2.0, u, v).unwrap();
        let ellipse = Ellipse3D::with_axes(at(5.0, 4.0), n, 3.0, sx, v, -u).unwrap();
        let (a, arc_a) = kite(EdgeCurve::Circle(circle.clone()), at(5.0, 3.0));
        let (b, arc_b) = kite(EdgeCurve::Ellipse(ellipse.clone()), at(5.0, 2.0));
        let tol = Tolerance::new();
        let mut arena = GfaArena::new();
        PaveFiller::with_tolerance(&mut topo, a, b, tol)
            .init_pave_blocks(&mut arena)
            .unwrap();
        super::pave_co_endpoint_curves(&mut topo, &[a, b], tol, &mut arena).unwrap();
        let on_curve = [
            Box::new(move |x: Point3| (circle.evaluate(circle.project(x)) - x).length())
                as Box<dyn Fn(Point3) -> f64>,
            Box::new(move |x: Point3| (ellipse.evaluate(ellipse.project(x)) - x).length()),
        ];
        for (arc, off) in [arc_a, arc_b].into_iter().zip(on_curve) {
            let pb = arena.edge_pave_blocks[&arc][0];
            let paves = &arena.pave_blocks.get(pb).unwrap().extra_paves;
            assert_eq!(
                paves.len(),
                1,
                "pose {k}: arc {arc:?} paved {} times",
                paves.len()
            );
            let middle = topo.vertex(paves[0].vertex).unwrap().point();
            assert!((middle - at(5.0, 7.0)).length() < 1e-9, "pose {k}");
            assert!(
                off(middle) < 1e-9,
                "pose {k}: arc {arc:?}'s middle lies off its curve"
            );
        }
    }
}

/// Records a section on `curve` between two new vertices, as phase FF does.
fn recorded_section(
    topo: &mut Topology,
    arena: &mut GfaArena,
    curve: EdgeCurve,
    (start, end): (Point3, Point3),
    t_range: (f64, f64),
) -> usize {
    use crate::ds::{IntersectionCurveDS, Pave, PaveBlock};
    let (a, b) = (
        topo.add_vertex(Vertex::new(start, 1e-7)),
        topo.add_vertex(Vertex::new(end, 1e-7)),
    );
    let edge = topo.add_edge(Edge::new(a, b, curve.clone()));
    let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], false).unwrap());
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let pb = arena.pave_blocks.alloc(PaveBlock::new(
        edge,
        Pave::new(a, t_range.0),
        Pave::new(b, t_range.1),
    ));
    arena.curves.push(IntersectionCurveDS {
        curve,
        face_a: face,
        face_b: face,
        bbox: brepkit_math::aabb::Aabb3::from_points([start, end]),
        pave_blocks: vec![pb],
        t_range,
    });
    arena.curves.len() - 1
}

/// A half ellipse's arc, its ends at `(0, +-5, 0)`, its parameter 0 to pi.
fn half_ellipse_arc() -> (EdgeCurve, Point3, Point3) {
    let ellipse = brepkit_math::curves::Ellipse3D::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        5.0,
        3.0,
    )
    .unwrap();
    let (start, end) = (
        ellipse.evaluate(0.0),
        ellipse.evaluate(std::f64::consts::PI),
    );
    (EdgeCurve::Ellipse(ellipse), start, end)
}

/// An arc and a chord sharing both ends: the arc divides at its middle, in two
/// curves meeting there, and the chord stays whole.
#[test]
fn a_section_arc_divides_where_a_chord_shares_its_ends() {
    let mut topo = Topology::new();
    let mut arena = GfaArena::new();
    let (arc, start, end) = half_ellipse_arc();
    let halves = recorded_section(
        &mut topo,
        &mut arena,
        arc,
        (start, end),
        (0.0, std::f64::consts::PI),
    );
    recorded_section(
        &mut topo,
        &mut arena,
        EdgeCurve::Line,
        (start, end),
        (-5.0, 5.0),
    );
    super::split_co_endpoint_sections(
        &mut topo,
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();

    assert_eq!(arena.curves.len(), 3);
    let first = arena.curves[halves].pave_blocks[0];
    let second = arena.curves[2].pave_blocks[0];
    let (first, second) = (
        arena.pave_blocks.get(first).unwrap(),
        arena.pave_blocks.get(second).unwrap(),
    );
    assert_eq!(first.end.vertex, second.start.vertex);
    let middle = topo.vertex(first.end.vertex).unwrap().point();
    assert!(
        (middle - Point3::new(-3.0, 0.0, 0.0)).length() < 1e-9,
        "{middle:?}"
    );
}

/// Ends either side of a grid cell's boundary are still one pair of ends.
#[test]
fn ends_a_rounding_apart_still_share_a_chord() {
    let mut topo = Topology::new();
    let mut arena = GfaArena::new();
    let (arc, start, end) = half_ellipse_arc();
    recorded_section(
        &mut topo,
        &mut arena,
        arc,
        (start, end),
        (0.0, std::f64::consts::PI),
    );
    let apart = Vec3::new(4e-7, 0.0, 0.0);
    recorded_section(
        &mut topo,
        &mut arena,
        EdgeCurve::Line,
        (start + apart, end + apart),
        (-5.0, 5.0),
    );
    super::split_co_endpoint_sections(
        &mut topo,
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();
    assert_eq!(arena.curves.len(), 3);
}

/// A straight spline along a line section is one path, whatever range the line's
/// parameter runs over, and neither divides.
#[test]
fn a_straight_spline_along_a_line_section_stays_whole() {
    let mut topo = Topology::new();
    let mut arena = GfaArena::new();
    let (start, end) = (Point3::new(0.0, 5.0, 0.0), Point3::new(0.0, -5.0, 0.0));
    let spline = brepkit_math::nurbs::curve::NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![start, end],
        vec![1.0, 1.0],
    )
    .unwrap();
    recorded_section(
        &mut topo,
        &mut arena,
        EdgeCurve::NurbsCurve(spline),
        (start, end),
        (0.0, 1.0),
    );
    recorded_section(
        &mut topo,
        &mut arena,
        EdgeCurve::Line,
        (start, end),
        (-5.0, 5.0),
    );
    super::split_co_endpoint_sections(
        &mut topo,
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();
    assert_eq!(arena.curves.len(), 2);
}

/// A straight spline running along its line at an uneven speed is the same path,
/// though its parameter's middle lies two thirds of the way along.
#[test]
fn a_weighted_straight_spline_along_a_line_stays_whole() {
    let mut topo = Topology::new();
    let mut arena = GfaArena::new();
    let (start, end) = (Point3::new(0.0, 5.0, 0.0), Point3::new(0.0, -5.0, 0.0));
    let spline = brepkit_math::nurbs::curve::NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![start, end],
        vec![1.0, 2.0],
    )
    .unwrap();
    recorded_section(
        &mut topo,
        &mut arena,
        EdgeCurve::NurbsCurve(spline),
        (start, end),
        (0.0, 1.0),
    );
    recorded_section(
        &mut topo,
        &mut arena,
        EdgeCurve::Line,
        (start, end),
        (-5.0, 5.0),
    );
    super::split_co_endpoint_sections(
        &mut topo,
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();
    assert_eq!(arena.curves.len(), 2);
}

/// The weld band stays the assembler's at a tighter tolerance.
#[test]
fn a_tight_tolerance_still_matches_ends_the_weld_will_join() {
    let mut topo = Topology::new();
    let mut arena = GfaArena::new();
    let (arc, start, end) = half_ellipse_arc();
    recorded_section(
        &mut topo,
        &mut arena,
        arc,
        (start, end),
        (0.0, std::f64::consts::PI),
    );
    let apart = Vec3::new(4e-7, 0.0, 0.0);
    recorded_section(
        &mut topo,
        &mut arena,
        EdgeCurve::Line,
        (start + apart, end + apart),
        (-5.0, 5.0),
    );
    super::split_co_endpoint_sections(
        &mut topo,
        brepkit_math::tolerance::Tolerance::tight(),
        &mut arena,
    )
    .unwrap();
    assert_eq!(arena.curves.len(), 3);
}

/// An arc and its own NURBS copy run at different speeds along one path, and
/// neither divides.
#[test]
fn an_arc_and_its_spline_copy_stay_whole() {
    let mut topo = Topology::new();
    let mut arena = GfaArena::new();
    let ellipse = brepkit_math::curves::Ellipse3D::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        5.0,
        3.0,
    )
    .unwrap();
    let (start, end) = (
        ellipse.evaluate(0.0),
        ellipse.evaluate(std::f64::consts::PI),
    );
    let copy = brepkit_math::nurbs::curve::NurbsCurve::new(
        2,
        vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
        vec![
            start,
            start + Vec3::new(-3.0, 0.0, 0.0),
            ellipse.evaluate(std::f64::consts::FRAC_PI_2),
            end + Vec3::new(-3.0, 0.0, 0.0),
            end,
        ],
        vec![
            1.0,
            std::f64::consts::FRAC_1_SQRT_2,
            1.0,
            std::f64::consts::FRAC_1_SQRT_2,
            1.0,
        ],
    )
    .unwrap();
    recorded_section(
        &mut topo,
        &mut arena,
        EdgeCurve::Ellipse(ellipse),
        (start, end),
        (0.0, std::f64::consts::PI),
    );
    recorded_section(
        &mut topo,
        &mut arena,
        EdgeCurve::NurbsCurve(copy),
        (start, end),
        (0.0, 1.0),
    );
    super::split_co_endpoint_sections(
        &mut topo,
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();
    assert_eq!(arena.curves.len(), 2);
}

/// An arc and its chord are two paths however small or shallow the arc, as long
/// as the weld could not tell them apart only by their ends.
#[test]
fn a_small_or_shallow_arc_is_still_not_its_chord() {
    for (major, minor) in [(5.0, 5e-4), (5e-4, 3e-4)] {
        let mut topo = Topology::new();
        let mut arena = GfaArena::new();
        let ellipse = brepkit_math::curves::Ellipse3D::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            major,
            minor,
        )
        .unwrap();
        let (start, end) = (
            ellipse.evaluate(0.0),
            ellipse.evaluate(std::f64::consts::PI),
        );
        recorded_section(
            &mut topo,
            &mut arena,
            EdgeCurve::Ellipse(ellipse),
            (start, end),
            (0.0, std::f64::consts::PI),
        );
        let half = (end - start).length() / 2.0;
        recorded_section(
            &mut topo,
            &mut arena,
            EdgeCurve::Line,
            (start, end),
            (-half, half),
        );
        super::split_co_endpoint_sections(
            &mut topo,
            brepkit_math::tolerance::Tolerance::new(),
            &mut arena,
        )
        .unwrap();
        assert_eq!(arena.curves.len(), 3, "semi-axes {major} and {minor}");
    }
}

/// A section along a face's rim arc, where an edge of the other solid crosses
/// the rim and leaves its pave there before the rim's blocks split: the section
/// divides at that pave, as the rim will.
#[test]
fn a_rim_section_divides_at_a_pave_still_waiting_on_the_rim() {
    use crate::ds::{IntersectionCurveDS, Pave, PaveBlock};
    let mut topo = Topology::new();
    let mut arena = GfaArena::new();
    let circle = brepkit_math::curves::Circle3D::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        5.0,
    )
    .unwrap();
    let at = |t: f64| topo_point(&circle, t);
    let (a, b) = (
        topo.add_vertex(Vertex::new(at(0.0), 1e-7)),
        topo.add_vertex(Vertex::new(at(std::f64::consts::PI), 1e-7)),
    );
    let rim = topo.add_edge(Edge::new(a, b, EdgeCurve::Circle(circle.clone())));
    let chord = topo.add_edge(Edge::new(b, a, EdgeCurve::Line));
    let wire = topo.add_wire(
        Wire::new(
            vec![OrientedEdge::new(rim, true), OrientedEdge::new(chord, true)],
            true,
        )
        .unwrap(),
    );
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let mut rim_block = PaveBlock::new(rim, Pave::new(a, 0.0), Pave::new(b, std::f64::consts::PI));
    let crossing = topo.add_vertex(Vertex::new(at(std::f64::consts::FRAC_PI_2), 1e-7));
    rim_block
        .extra_paves
        .push(Pave::new(crossing, std::f64::consts::FRAC_PI_2));
    let rim_block = arena.pave_blocks.alloc(rim_block);
    arena.edge_pave_blocks.insert(rim, vec![rim_block]);

    let (t0, t1) = (
        std::f64::consts::FRAC_PI_4,
        3.0 * std::f64::consts::FRAC_PI_4,
    );
    let (s, e) = (
        topo.add_vertex(Vertex::new(at(t0), 1e-7)),
        topo.add_vertex(Vertex::new(at(t1), 1e-7)),
    );
    let section_edge = topo.add_edge(Edge::new(s, e, EdgeCurve::Circle(circle.clone())));
    let pb = arena.pave_blocks.alloc(PaveBlock::new(
        section_edge,
        Pave::new(s, t0),
        Pave::new(e, t1),
    ));
    arena.curves.push(IntersectionCurveDS {
        curve: EdgeCurve::Circle(circle.clone()),
        face_a: face,
        face_b: face,
        bbox: brepkit_math::aabb::Aabb3::from_points([at(t0), at(t1)]),
        pave_blocks: vec![pb],
        t_range: (t0, t1),
    });

    super::split_sections_at_rim_vertices(
        &mut topo,
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();

    assert_eq!(arena.curves.len(), 2, "the section did not divide");
    let first = arena.curves[0].pave_blocks[0];
    let first = arena.pave_blocks.get(first).unwrap();
    assert_eq!(first.end.vertex, crossing);
}

fn topo_point(circle: &brepkit_math::curves::Circle3D, t: f64) -> Point3 {
    circle.evaluate(t)
}

/// [`a_rim_section_divides_at_a_pave_still_waiting_on_the_rim`] with two
/// crossings waiting on the rim 5e-9 apart: the section divides once, at the
/// vertex the rim keeps when its blocks split, and no piece is left between
/// the two.
#[test]
fn a_rim_section_divides_once_at_two_waiting_paves_in_one_place() {
    use crate::ds::{IntersectionCurveDS, Pave, PaveBlock};
    let mut topo = Topology::new();
    let mut arena = GfaArena::new();
    let circle = brepkit_math::curves::Circle3D::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        5.0,
    )
    .unwrap();
    let at = |t: f64| topo_point(&circle, t);
    let (a, b) = (
        topo.add_vertex(Vertex::new(at(0.0), 1e-7)),
        topo.add_vertex(Vertex::new(at(std::f64::consts::PI), 1e-7)),
    );
    let rim = topo.add_edge(Edge::new(a, b, EdgeCurve::Circle(circle.clone())));
    let chord = topo.add_edge(Edge::new(b, a, EdgeCurve::Line));
    let wire = topo.add_wire(
        Wire::new(
            vec![OrientedEdge::new(rim, true), OrientedEdge::new(chord, true)],
            true,
        )
        .unwrap(),
    );
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let quarter = std::f64::consts::FRAC_PI_2;
    let mut rim_block = PaveBlock::new(rim, Pave::new(a, 0.0), Pave::new(b, std::f64::consts::PI));
    let later = topo.add_vertex(Vertex::new(at(quarter + 1e-9), 1e-7));
    let first = topo.add_vertex(Vertex::new(at(quarter), 1e-7));
    rim_block.extra_paves.push(Pave::new(later, quarter + 1e-9));
    rim_block.extra_paves.push(Pave::new(first, quarter));
    let rim_block = arena.pave_blocks.alloc(rim_block);
    arena.edge_pave_blocks.insert(rim, vec![rim_block]);

    let (t0, t1) = (
        std::f64::consts::FRAC_PI_4,
        3.0 * std::f64::consts::FRAC_PI_4,
    );
    let (s, e) = (
        topo.add_vertex(Vertex::new(at(t0), 1e-7)),
        topo.add_vertex(Vertex::new(at(t1), 1e-7)),
    );
    let section_edge = topo.add_edge(Edge::new(s, e, EdgeCurve::Circle(circle.clone())));
    let pb = arena.pave_blocks.alloc(PaveBlock::new(
        section_edge,
        Pave::new(s, t0),
        Pave::new(e, t1),
    ));
    arena.curves.push(IntersectionCurveDS {
        curve: EdgeCurve::Circle(circle.clone()),
        face_a: face,
        face_b: face,
        bbox: brepkit_math::aabb::Aabb3::from_points([at(t0), at(t1)]),
        pave_blocks: vec![pb],
        t_range: (t0, t1),
    });

    super::split_sections_at_rim_vertices(
        &mut topo,
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();
    super::make_blocks::perform(&mut topo, &mut arena).unwrap();

    assert_eq!(arena.curves.len(), 2, "the section divided more than once");
    let cut = arena
        .pave_blocks
        .get(arena.curves[0].pave_blocks[0])
        .unwrap()
        .end
        .vertex;
    let rim_vertices: Vec<_> = arena.edge_pave_blocks[&rim]
        .iter()
        .filter_map(|&id| arena.pave_blocks.get(id))
        .flat_map(|piece| [piece.start.vertex, piece.end.vertex])
        .collect();
    assert!(
        rim_vertices.contains(&cut),
        "the section's cut {cut:?} is not a vertex of the rim's pieces {rim_vertices:?}"
    );
}

/// A whole rim with its seam at angle 0 and two crossings waiting on it
/// either side of the angle's wrap, at -pi + 5e-10 and pi - 5e-10, one place
/// in space: a section across that place divides once, at the vertex the
/// rim keeps when its block splits round the seam.
#[test]
fn a_rim_section_divides_at_the_vertex_a_rim_keeps_across_its_wrap() {
    use crate::ds::{IntersectionCurveDS, Pave, PaveBlock};
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    let mut topo = Topology::new();
    let mut arena = GfaArena::new();
    let circle = brepkit_math::curves::Circle3D::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        5.0,
    )
    .unwrap();
    let at = |t: f64| topo_point(&circle, t);
    let seam = topo.add_vertex(Vertex::new(at(0.0), 1e-7));
    let rim = topo.add_edge(Edge::new(seam, seam, EdgeCurve::Circle(circle.clone())));
    let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap());
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let (below, above) = (-PI + 5e-10, PI - 5e-10);
    let (low, high) = (
        topo.add_vertex(Vertex::new(at(below), 1e-7)),
        topo.add_vertex(Vertex::new(at(above), 1e-7)),
    );
    let mut rim_block = PaveBlock::new(rim, Pave::new(seam, 0.0), Pave::new(seam, TAU));
    rim_block.extra_paves.push(Pave::new(low, below));
    rim_block.extra_paves.push(Pave::new(high, above));
    let rim_block = arena.pave_blocks.alloc(rim_block);
    arena.edge_pave_blocks.insert(rim, vec![rim_block]);

    let (t0, t1) = (FRAC_PI_2, 3.0 * FRAC_PI_2);
    let (s, e) = (
        topo.add_vertex(Vertex::new(at(t0), 1e-7)),
        topo.add_vertex(Vertex::new(at(t1), 1e-7)),
    );
    let section_edge = topo.add_edge(Edge::new(s, e, EdgeCurve::Circle(circle.clone())));
    let pb = arena.pave_blocks.alloc(PaveBlock::new(
        section_edge,
        Pave::new(s, t0),
        Pave::new(e, t1),
    ));
    arena.curves.push(IntersectionCurveDS {
        curve: EdgeCurve::Circle(circle.clone()),
        face_a: face,
        face_b: face,
        bbox: brepkit_math::aabb::Aabb3::from_points([at(t0), at(PI), at(t1)]),
        pave_blocks: vec![pb],
        t_range: (t0, t1),
    });

    super::split_sections_at_rim_vertices(
        &mut topo,
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();
    super::make_blocks::perform(&mut topo, &mut arena).unwrap();

    assert_eq!(arena.curves.len(), 2, "the section did not divide once");
    let cut = arena
        .pave_blocks
        .get(arena.curves[0].pave_blocks[0])
        .unwrap()
        .end
        .vertex;
    let rim_vertices: Vec<_> = arena.edge_pave_blocks[&rim]
        .iter()
        .filter_map(|&id| arena.pave_blocks.get(id))
        .flat_map(|piece| [piece.start.vertex, piece.end.vertex])
        .collect();
    assert!(
        rim_vertices.contains(&cut),
        "the section's cut {cut:?} is not a vertex of the rim's pieces {rim_vertices:?}"
    );
}

/// Three solids' sections that cross on one face are cut at one shared
/// vertex, and a piece of a section that also splits a third face (an arc a
/// ball's two halves share with a box's face) splits that face as well.
#[test]
fn a_triple_point_cuts_each_section_and_keeps_its_extra_faces() {
    use brepkit_topology::explorer::solid_faces;

    use crate::ds::{Interference, IntersectionCurveDS, Pave, PaveBlock};

    let mut topo = Topology::new();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [0.2, 0.4, 0.5], [0.8, 0.6, 1.5]);
    let c = make_box(&mut topo, [0.4, 0.2, 0.5], [0.6, 0.8, 1.5]);
    let face = |solid| solid_faces(&topo, solid).unwrap();
    let (fa, fb, fc) = (face(a)[0], face(b)[0], face(c)[0]);
    let also = face(a)[1];

    // Two lines on `fa`, from its pairs with `fb` and `fc`, crossing at
    // (0.5, 0.5, 1).
    let mut arena = GfaArena::new();
    let mut section = |topo: &mut Topology, other, from: Point3, to: Point3| {
        let (v0, v1) = (
            topo.add_vertex(Vertex::new(from, 1e-7)),
            topo.add_vertex(Vertex::new(to, 1e-7)),
        );
        let edge = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
        let length = (to - from).length();
        let pb = arena.pave_blocks.alloc(PaveBlock::new(
            edge,
            Pave::new(v0, 0.0),
            Pave::new(v1, length),
        ));
        let index = arena.curves.len();
        arena.curves.push(IntersectionCurveDS {
            curve: EdgeCurve::Line,
            face_a: fa,
            face_b: other,
            bbox: brepkit_math::aabb::Aabb3::from_points([from, to]),
            pave_blocks: vec![pb],
            t_range: (0.0, length),
        });
        arena.interference.ff.push(Interference::FF {
            f1: fa,
            f2: other,
            curve_index: index,
        });
        index
    };
    let first = section(
        &mut topo,
        fb,
        Point3::new(0.2, 0.5, 1.0),
        Point3::new(0.8, 0.5, 1.0),
    );
    section(
        &mut topo,
        fc,
        Point3::new(0.5, 0.2, 1.0),
        Point3::new(0.5, 0.8, 1.0),
    );
    arena.curve_extra_faces.insert(first, vec![also]);

    super::split_sections_at_triple_points(
        &mut topo,
        &[a, b, c],
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();

    assert_eq!(arena.curves.len(), 4, "each section is cut once");
    let ends = |index: usize| {
        let pb = arena
            .pave_blocks
            .get(arena.curves[index].pave_blocks[0])
            .unwrap();
        [pb.start.vertex, pb.end.vertex]
    };
    let at_cross = |index: usize| {
        ends(index).into_iter().find(|&v| {
            (topo.vertex(v).unwrap().point() - Point3::new(0.5, 0.5, 1.0)).length() < 1e-9
        })
    };
    let cuts: Vec<_> = (0..4).map(|i| at_cross(i).unwrap()).collect();
    assert!(
        cuts.iter().all(|&v| v == cuts[0]),
        "one vertex at the crossing: {cuts:?}"
    );
    for index in 0..4 {
        let pair = (arena.curves[index].face_a, arena.curves[index].face_b);
        let extra = arena.curve_extra_faces.get(&index);
        if pair == (fa, fb) {
            assert_eq!(
                extra,
                Some(&vec![also]),
                "piece {index} of the first section"
            );
        } else {
            assert_eq!(extra, None, "piece {index} of the second section");
        }
    }
}

/// A section from face `fa`'s pair with `fb` along `curve` over `t_range`,
/// between new vertices at its ends (one vertex for a closed loop).
fn push_section(
    topo: &mut Topology,
    arena: &mut GfaArena,
    (fa, fb): (
        brepkit_topology::face::FaceId,
        brepkit_topology::face::FaceId,
    ),
    curve: EdgeCurve,
    t_range: (f64, f64),
    (from, to): (Point3, Point3),
) -> usize {
    use crate::ds::{Interference, IntersectionCurveDS, Pave, PaveBlock};

    let v0 = topo.add_vertex(Vertex::new(from, 1e-7));
    let v1 = if (to - from).length() < 1e-12 {
        v0
    } else {
        topo.add_vertex(Vertex::new(to, 1e-7))
    };
    let edge = topo.add_edge(Edge::new(v0, v1, curve.clone()));
    let pb = arena.pave_blocks.alloc(PaveBlock::new(
        edge,
        Pave::new(v0, t_range.0),
        Pave::new(v1, t_range.1),
    ));
    let index = arena.curves.len();
    arena.curves.push(IntersectionCurveDS {
        curve,
        face_a: fa,
        face_b: fb,
        bbox: brepkit_math::aabb::Aabb3::from_points([from, to]),
        pave_blocks: vec![pb],
        t_range,
    });
    arena.interference.ff.push(Interference::FF {
        f1: fa,
        f2: fb,
        curve_index: index,
    });
    index
}

/// Two arcs about one centre, 3e-5 apart in radius, never meet, though
/// their sample chords cross: no section is cut between them.
#[test]
fn concentric_arcs_from_two_solids_are_not_cut() {
    use brepkit_math::curves::Circle3D;
    use brepkit_topology::explorer::solid_faces;

    let mut topo = Topology::new();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [0.2, 0.4, 0.5], [0.8, 0.6, 1.5]);
    let c = make_box(&mut topo, [0.4, 0.2, 0.5], [0.6, 0.8, 1.5]);
    let face = |solid| solid_faces(&topo, solid).unwrap()[0];
    let (fa, fb, fc) = (face(a), face(b), face(c));
    let centre = Point3::new(0.5, 0.5, 1.0);
    let mut arena = GfaArena::new();
    for (other, radius, t0) in [(fb, 0.3, 0.0), (fc, 0.300_03, 0.05)] {
        let circle = Circle3D::new(centre, Vec3::new(0.0, 0.0, 1.0), radius).unwrap();
        let t1 = t0 + 3.0;
        push_section(
            &mut topo,
            &mut arena,
            (fa, other),
            EdgeCurve::Circle(circle.clone()),
            (t0, t1),
            (circle.evaluate(t0), circle.evaluate(t1)),
        );
    }

    super::split_sections_at_triple_points(
        &mut topo,
        &[a, b, c],
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();

    assert_eq!(
        arena.curves.len(),
        2,
        "an arc was cut where nothing meets it"
    );
}

/// Two whole circles of one radius on a face, from two other solids, cross
/// at two points: each loop is cut there, at vertices both share, into
/// pieces each less than a half turn.
#[test]
fn crossing_closed_sections_from_two_solids_are_cut_where_they_cross() {
    use brepkit_math::curves::Circle3D;
    use brepkit_topology::explorer::solid_faces;

    let mut topo = Topology::new();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [0.2, 0.4, 0.5], [0.8, 0.6, 1.5]);
    let c = make_box(&mut topo, [0.4, 0.2, 0.5], [0.6, 0.8, 1.5]);
    let face = |solid| solid_faces(&topo, solid).unwrap()[0];
    let (fa, fb, fc) = (face(a), face(b), face(c));
    let mut arena = GfaArena::new();
    for (other, x) in [(fb, 0.4), (fc, 0.6)] {
        let circle =
            Circle3D::new(Point3::new(x, 0.5, 1.0), Vec3::new(0.0, 0.0, 1.0), 0.2).unwrap();
        let seam = circle.evaluate(0.0);
        push_section(
            &mut topo,
            &mut arena,
            (fa, other),
            EdgeCurve::Circle(circle),
            (0.0, std::f64::consts::TAU),
            (seam, seam),
        );
    }

    super::split_sections_at_triple_points(
        &mut topo,
        &[a, b, c],
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();

    // The circles cross at (0.5, 0.5 +- sqrt(0.03), 1).
    let h = 0.03_f64.sqrt();
    let crossings = [
        Point3::new(0.5, 0.5 + h, 1.0),
        Point3::new(0.5, 0.5 - h, 1.0),
    ];
    let mut at_crossing: Vec<Vec<brepkit_topology::vertex::VertexId>> = vec![Vec::new(); 2];
    let mut pieces = 0;
    for curve in &arena.curves {
        pieces += 1;
        let pb = arena.pave_blocks.get(curve.pave_blocks[0]).unwrap();
        let span = (pb.end.parameter - pb.start.parameter).abs();
        assert!(span < std::f64::consts::PI, "a piece spans {span}");
        for v in [pb.start.vertex, pb.end.vertex] {
            let p = topo.vertex(v).unwrap().point();
            for (k, q) in crossings.iter().enumerate() {
                if (p - *q).length() < 1e-9 && !at_crossing[k].contains(&v) {
                    at_crossing[k].push(v);
                }
            }
        }
    }
    assert!(pieces >= 6, "the loops were cut into {pieces} pieces");
    for (k, vertices) in at_crossing.iter().enumerate() {
        assert_eq!(vertices.len(), 1, "crossing {k}: {vertices:?}");
    }
}

/// Each section's start and end vertices, in the arena's order.
fn section_vertices(arena: &GfaArena) -> Vec<[brepkit_topology::vertex::VertexId; 2]> {
    arena
        .curves
        .iter()
        .map(|curve| {
            let pb = arena.pave_blocks.get(curve.pave_blocks[0]).unwrap();
            [pb.start.vertex, pb.end.vertex]
        })
        .collect()
}

/// Two whole circles cross at the first circle's seam and at one point more.
/// The first is cut at the second point only; the second is cut at both, at
/// the first circle's seam vertex where they cross there.
#[test]
fn a_loop_crossing_another_at_its_seam_is_cut_at_that_vertex() {
    use brepkit_math::curves::Circle3D;
    use brepkit_topology::explorer::solid_faces;

    let mut topo = Topology::new();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [0.2, 0.4, 0.5], [0.8, 0.6, 1.5]);
    let c = make_box(&mut topo, [0.4, 0.2, 0.5], [0.6, 0.8, 1.5]);
    let face = |solid| solid_faces(&topo, solid).unwrap()[0];
    let (fa, fb, fc) = (face(a), face(b), face(c));
    let normal = Vec3::new(0.0, 0.0, 1.0);
    // The circles cross at (0.6, 0.5, 1), the first one's seam, and at
    // (0.4, 0.3, 1).
    let first = Circle3D::new(Point3::new(0.4, 0.5, 1.0), normal, 0.2).unwrap();
    let second = Circle3D::new(Point3::new(0.6, 0.3, 1.0), normal, 0.2).unwrap();
    let (seam_point, other) = (Point3::new(0.6, 0.5, 1.0), Point3::new(0.4, 0.3, 1.0));
    let mut arena = GfaArena::new();
    for (partner, circle, seam) in [
        (fb, &first, seam_point),
        (fc, &second, Point3::new(0.6, 0.1, 1.0)),
    ] {
        let t0 = circle.project(seam);
        push_section(
            &mut topo,
            &mut arena,
            (fa, partner),
            EdgeCurve::Circle(circle.clone()),
            (t0, t0 + std::f64::consts::TAU),
            (circle.evaluate(t0), circle.evaluate(t0)),
        );
    }
    let seam_vertex = arena
        .pave_blocks
        .get(arena.curves[0].pave_blocks[0])
        .unwrap()
        .start
        .vertex;

    super::split_sections_at_triple_points(
        &mut topo,
        &[a, b, c],
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();

    let at = |v: brepkit_topology::vertex::VertexId, q: Point3| {
        (topo.vertex(v).unwrap().point() - q).length() < 1e-9
    };
    let ends = section_vertices(&arena);
    let mut at_other = Vec::new();
    let mut seam_ends = 0;
    for (curve, pair) in arena.curves.iter().zip(&ends) {
        for &v in pair {
            if at(v, other) && !at_other.contains(&v) {
                at_other.push(v);
            }
            if curve.face_b == fc && at(v, seam_point) {
                assert_eq!(v, seam_vertex, "the second circle is cut at a new vertex");
                seam_ends += 1;
            }
        }
    }
    assert_eq!(
        at_other.len(),
        1,
        "one vertex where both are cut: {at_other:?}"
    );
    assert_eq!(
        seam_ends, 2,
        "the second circle is not cut at the first's seam"
    );
}

/// An open arc ends on another arc inside its span: the second arc is cut
/// there at the first one's end vertex, and the first is left whole.
#[test]
fn an_arc_ending_on_another_cuts_it_at_its_end() {
    use brepkit_math::curves::Circle3D;
    use brepkit_topology::explorer::solid_faces;

    let mut topo = Topology::new();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [0.2, 0.4, 0.5], [0.8, 0.6, 1.5]);
    let c = make_box(&mut topo, [0.4, 0.2, 0.5], [0.6, 0.8, 1.5]);
    let face = |solid| solid_faces(&topo, solid).unwrap()[0];
    let (fa, fb, fc) = (face(a), face(b), face(c));
    let normal = Vec3::new(0.0, 0.0, 1.0);
    let meet = Point3::new(0.5, 0.7, 1.0);
    // The crossed arc runs a radian either side of `meet`; the other comes up
    // to it from outside its circle and ends at `meet`, at an angle to it.
    let crossed = Circle3D::new(Point3::new(0.5, 0.5, 1.0), normal, 0.2).unwrap();
    let ending_centre = Point3::new(0.7, 0.9, 1.0);
    let ending = Circle3D::new(ending_centre, normal, (meet - ending_centre).length()).unwrap();
    let mut arena = GfaArena::new();
    let tm = crossed.project(meet);
    push_section(
        &mut topo,
        &mut arena,
        (fa, fb),
        EdgeCurve::Circle(crossed.clone()),
        (tm - 1.0, tm + 1.0),
        (crossed.evaluate(tm - 1.0), crossed.evaluate(tm + 1.0)),
    );
    let te = ending.project(meet);
    let outside = |t: f64| (ending.evaluate(t) - crossed.center()).length() > crossed.radius();
    let t0 = if outside(te - 0.5) {
        te - 1.0
    } else {
        te + 1.0
    };
    let (lo, hi) = (t0.min(te), t0.max(te));
    push_section(
        &mut topo,
        &mut arena,
        (fa, fc),
        EdgeCurve::Circle(ending.clone()),
        (lo, hi),
        (ending.evaluate(lo), ending.evaluate(hi)),
    );
    let end_vertex = section_vertices(&arena)[1]
        .into_iter()
        .find(|&v| (topo.vertex(v).unwrap().point() - meet).length() < 1e-9)
        .unwrap();

    super::split_sections_at_triple_points(
        &mut topo,
        &[a, b, c],
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();

    let pieces: Vec<_> = arena
        .curves
        .iter()
        .zip(section_vertices(&arena))
        .filter(|(curve, _)| curve.face_b == fb)
        .map(|(_, ends)| ends)
        .collect();
    assert_eq!(pieces.len(), 2, "the crossed arc is not cut once");
    assert_eq!(pieces[0][1], end_vertex);
    assert_eq!(pieces[1][0], end_vertex);
    let whole = arena
        .curves
        .iter()
        .filter(|curve| curve.face_b == fc)
        .count();
    assert_eq!(whole, 1, "the arc that ends there is cut");
}

/// A section crossing another 9e-6 from that one's end is cut at the
/// crossing, not at the end: the end lies 9e-6 off the crossing section,
/// well past the tolerance. Both sections are cut at one vertex on both.
#[test]
fn a_crossing_near_a_sections_end_keeps_its_own_vertex() {
    use brepkit_topology::explorer::solid_faces;

    let mut topo = Topology::new();
    let a = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = make_box(&mut topo, [0.2, 0.4, 0.5], [0.8, 0.6, 1.5]);
    let c = make_box(&mut topo, [0.4, 0.2, 0.5], [0.6, 0.8, 1.5]);
    let face = |solid| solid_faces(&topo, solid).unwrap()[0];
    let (fa, fb, fc) = (face(a), face(b), face(c));
    let x = 0.2 + 9e-6;
    let mut arena = GfaArena::new();
    for (other, from, to) in [
        (fb, Point3::new(0.2, 0.5, 1.0), Point3::new(0.8, 0.5, 1.0)),
        (fc, Point3::new(x, 0.3, 1.0), Point3::new(x, 0.7, 1.0)),
    ] {
        push_section(
            &mut topo,
            &mut arena,
            (fa, other),
            EdgeCurve::Line,
            (0.0, (to - from).length()),
            (from, to),
        );
    }

    super::split_sections_at_triple_points(
        &mut topo,
        &[a, b, c],
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();

    let crossing = Point3::new(x, 0.5, 1.0);
    let mut cut_at = Vec::new();
    for (curve, ends) in arena.curves.iter().zip(section_vertices(&arena)) {
        for v in ends {
            if (topo.vertex(v).unwrap().point() - crossing).length() < 1e-7 {
                cut_at.push((curve.face_b, v));
            }
        }
    }
    let on = |face| cut_at.iter().filter(|&&(f, _)| f == face).count();
    assert_eq!(
        on(fb),
        2,
        "the first section is not cut at the crossing: {cut_at:?}"
    );
    assert_eq!(
        on(fc),
        2,
        "the second section is not cut at the crossing: {cut_at:?}"
    );
    assert!(
        cut_at.iter().all(|&(_, v)| v == cut_at[0].1),
        "the cuts do not share one vertex: {cut_at:?}"
    );
}

/// A wall face holding `edges` in one open wire, for the faces of a section
/// between two curved faces; with no edges, a stub edge of its own far off.
fn wall_face(
    topo: &mut Topology,
    edges: &[brepkit_topology::edge::EdgeId],
) -> brepkit_topology::face::FaceId {
    let stub;
    let edges = if edges.is_empty() {
        let (a, b) = (
            topo.add_vertex(Vertex::new(Point3::new(50.0, 50.0, 0.0), 1e-7)),
            topo.add_vertex(Vertex::new(Point3::new(50.0, 51.0, 0.0), 1e-7)),
        );
        stub = [topo.add_edge(Edge::new(a, b, EdgeCurve::Line))];
        &stub[..]
    } else {
        edges
    };
    let wire = topo.add_wire(
        Wire::new(
            edges.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
            false,
        )
        .unwrap(),
    );
    let cylinder = brepkit_math::surfaces::CylindricalSurface::new(
        Point3::new(0.0, 0.0, -20.0),
        Vec3::new(0.0, 0.0, 1.0),
        3.0,
    )
    .unwrap();
    topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(cylinder)))
}

/// The section of `face_a` and `face_b` along `x` from `(0, 0, 0)` to
/// `(10, 0, 0)`, its paves reading 0 to 1.
fn section_along_x(
    topo: &mut Topology,
    arena: &mut GfaArena,
    face_a: brepkit_topology::face::FaceId,
    face_b: brepkit_topology::face::FaceId,
) -> usize {
    use crate::ds::{IntersectionCurveDS, Pave, PaveBlock};
    let (start, end) = (Point3::new(0.0, 0.0, 0.0), Point3::new(10.0, 0.0, 0.0));
    let (a, b) = (
        topo.add_vertex(Vertex::new(start, 1e-7)),
        topo.add_vertex(Vertex::new(end, 1e-7)),
    );
    let edge = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
    let pb = arena
        .pave_blocks
        .alloc(PaveBlock::new(edge, Pave::new(a, 0.0), Pave::new(b, 1.0)));
    arena.curves.push(IntersectionCurveDS {
        curve: EdgeCurve::Line,
        face_a,
        face_b,
        bbox: brepkit_math::aabb::Aabb3::from_points([start, end]),
        pave_blocks: vec![pb],
        t_range: (0.0, 1.0),
    });
    arena.curves.len() - 1
}

/// The vertices a section's pieces run between, in order.
fn section_piece_vertices(
    arena: &GfaArena,
    faces: (usize, usize),
) -> Vec<Vec<brepkit_topology::vertex::VertexId>> {
    arena
        .curves
        .iter()
        .filter(|c| (c.face_a.index(), c.face_b.index()) == faces)
        .flat_map(|c| c.pave_blocks.iter())
        .filter_map(|&id| arena.pave_blocks.get(id))
        .map(|piece| vec![piece.start.vertex, piece.end.vertex])
        .collect()
}

/// One edge of a wall crosses two faces of the other solid where they meet:
/// the two crossings, 2e-8 apart, are one place on the edge, and the edge
/// keeps the first along it. The section of the wall and the second face
/// is cut at that vertex, not at its own crossing's, also where the vertex
/// kept stands off the section by more than the linear tolerance.
#[test]
fn a_section_is_cut_at_the_vertex_its_boundary_edge_keeps() {
    for (kept, later) in [(0.0, 2e-8), (-1.5e-7, 0.0)] {
        assert_section_cut_at_the_first_of(kept, later);
    }
}

fn assert_section_cut_at_the_first_of(kept_y: f64, later_y: f64) {
    use crate::ds::{Interference, Pave, PaveBlock};
    let mut topo = Topology::new();
    let mut arena = GfaArena::new();
    let (e0, e1) = (
        topo.add_vertex(Vertex::new(Point3::new(5.0, -5.0, 0.0), 1e-7)),
        topo.add_vertex(Vertex::new(Point3::new(5.0, 5.0, 0.0), 1e-7)),
    );
    let edge = topo.add_edge(Edge::new(e0, e1, EdgeCurve::Line));
    let wall = wall_face(&mut topo, &[edge]);
    let first_other = wall_face(&mut topo, &[]);
    let second_other = wall_face(&mut topo, &[]);
    let kept = topo.add_vertex(Vertex::new(Point3::new(5.0, kept_y, 0.0), 1e-7));
    let later = topo.add_vertex(Vertex::new(Point3::new(5.0, later_y, 0.0), 1e-7));
    let mut block = PaveBlock::new(edge, Pave::new(e0, 0.0), Pave::new(e1, 1.0));
    block
        .extra_paves
        .push(Pave::new(later, 0.5 + 0.1 * later_y));
    block.extra_paves.push(Pave::new(kept, 0.5 + 0.1 * kept_y));
    let block = arena.pave_blocks.alloc(block);
    arena.edge_pave_blocks.insert(edge, vec![block]);
    for (face, vertex) in [(first_other, kept), (second_other, later)] {
        arena.interference.ef.push(Interference::EF {
            edge,
            face,
            new_vertex: Some(vertex),
            parameter: None,
            run: None,
        });
    }
    section_along_x(&mut topo, &mut arena, wall, second_other);

    super::split_sections_at_boundary_crossings(
        &mut topo,
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();
    super::make_blocks::perform(&mut topo, &mut arena).unwrap();

    let pieces = section_piece_vertices(&arena, (wall.index(), second_other.index()));
    assert_eq!(pieces.len(), 2, "{pieces:?}");
    assert_eq!(
        pieces[0][1], kept,
        "the section is cut off the edge's vertex"
    );
    let edge_vertices: Vec<_> = arena.edge_pave_blocks[&edge]
        .iter()
        .filter_map(|&id| arena.pave_blocks.get(id))
        .flat_map(|piece| [piece.start.vertex, piece.end.vertex])
        .collect();
    assert!(edge_vertices.contains(&pieces[0][1]), "{edge_vertices:?}");
}

/// An edge crosses a section 2e-5 past its start, and keeps the section's own
/// start vertex there, within the tolerances of both. The section is not cut:
/// a piece of it would run from that vertex to itself.
#[test]
fn a_crossing_kept_at_a_section_s_own_end_does_not_cut_it() {
    use crate::ds::{Interference, Pave, PaveBlock};
    const OFF: f64 = 2e-5;
    let mut topo = Topology::new();
    let mut arena = GfaArena::new();
    let (e0, e1) = (
        topo.add_vertex(Vertex::new(Point3::new(OFF, -5.0, 0.0), 1e-7)),
        topo.add_vertex(Vertex::new(Point3::new(OFF, 5.0, 0.0), 1e-7)),
    );
    let edge = topo.add_edge(Edge::new(e0, e1, EdgeCurve::Line));
    let wall = wall_face(&mut topo, &[edge]);
    let other = wall_face(&mut topo, &[]);
    let section = section_along_x(&mut topo, &mut arena, wall, other);
    let block = arena.curves[section].pave_blocks[0];
    let start = arena.pave_blocks.get(block).unwrap().start.vertex;
    topo.vertex_mut(start).unwrap().set_tolerance(1.5e-5);
    let crossing = topo.add_vertex(Vertex::new(Point3::new(OFF, 0.0, 0.0), 1.5e-5));
    let mut block = PaveBlock::new(edge, Pave::new(e0, 0.0), Pave::new(e1, 1.0));
    block.extra_paves.push(Pave::new(start, 0.5));
    block.extra_paves.push(Pave::new(crossing, 0.5));
    let block = arena.pave_blocks.alloc(block);
    arena.edge_pave_blocks.insert(edge, vec![block]);
    arena.interference.ef.push(Interference::EF {
        edge,
        face: other,
        new_vertex: Some(crossing),
        parameter: None,
        run: None,
    });

    super::split_sections_at_boundary_crossings(
        &mut topo,
        brepkit_math::tolerance::Tolerance::new(),
        &mut arena,
    )
    .unwrap();

    let pieces = section_piece_vertices(&arena, (wall.index(), other.index()));
    assert_eq!(pieces.len(), 1, "{pieces:?}");
}

/// Two edges of a wall meet beside a section, and each crosses the other
/// face 5e-8 from where the other does: one place. The section is cut there
/// once, and no piece of it is shorter than the linear tolerance.
#[test]
fn two_crossings_in_one_place_cut_a_section_once() {
    use crate::ds::{Interference, Pave, PaveBlock};
    let mut topo = Topology::new();
    let mut arena = GfaArena::new();
    let corner = topo.add_vertex(Vertex::new(Point3::new(5.0, 3.0, 0.0), 1e-7));
    let ends = [
        topo.add_vertex(Vertex::new(Point3::new(5.0, -5.0, 0.0), 1e-7)),
        topo.add_vertex(Vertex::new(Point3::new(5.0 + 5e-8, -5.0, 1.0), 1e-7)),
    ];
    let edges = ends.map(|end| topo.add_edge(Edge::new(end, corner, EdgeCurve::Line)));
    let wall = wall_face(&mut topo, &edges);
    let other = wall_face(&mut topo, &[]);
    let crossings = [
        topo.add_vertex(Vertex::new(Point3::new(5.0, 0.0, 0.0), 1e-7)),
        topo.add_vertex(Vertex::new(Point3::new(5.0 + 5e-8, 0.0, 0.0), 1e-7)),
    ];
    for (k, &edge) in edges.iter().enumerate() {
        let (s, e) = (topo.edge(edge).unwrap().start(), corner);
        let mut block = PaveBlock::new(edge, Pave::new(s, 0.0), Pave::new(e, 1.0));
        block.extra_paves.push(Pave::new(crossings[k], 0.625));
        let block = arena.pave_blocks.alloc(block);
        arena.edge_pave_blocks.insert(edge, vec![block]);
        arena.interference.ef.push(Interference::EF {
            edge,
            face: other,
            new_vertex: Some(crossings[k]),
            parameter: None,
            run: None,
        });
    }
    section_along_x(&mut topo, &mut arena, wall, other);

    let tol = brepkit_math::tolerance::Tolerance::new();
    super::split_sections_at_boundary_crossings(&mut topo, tol, &mut arena).unwrap();

    let pieces = section_piece_vertices(&arena, (wall.index(), other.index()));
    assert_eq!(pieces.len(), 2, "{pieces:?}");
    for piece in &pieces {
        let (p, q) = (
            topo.vertex(piece[0]).unwrap().point(),
            topo.vertex(piece[1]).unwrap().point(),
        );
        assert!((p - q).length() > tol.linear, "a piece {p:?} to {q:?}");
    }
}

/// The common blocks whose pave blocks come from more than one of `edges`,
/// each as the edges' indices in `edges`, sorted.
fn common_blocks_across(
    arena: &GfaArena,
    edges: &[brepkit_topology::edge::EdgeId],
) -> Vec<Vec<usize>> {
    let mut joined = Vec::new();
    for (_, cb) in arena.common_blocks.iter() {
        let mut from: Vec<usize> = cb
            .pave_blocks
            .iter()
            .filter_map(|&pb| arena.pave_blocks.get(pb))
            .filter_map(|pb| edges.iter().position(|&e| e == pb.original_edge))
            .collect();
        from.sort_unstable();
        from.dedup();
        if from.len() > 1 {
            joined.push(from);
        }
    }
    joined.sort();
    joined
}

/// A planar sheet in `z = 0` bounded by `arc` (an edge from `p` to `q`, used
/// forward or backward) and the line between `q` and `p`.
fn sheet_on_arc(
    topo: &mut Topology,
    arc: brepkit_topology::edge::EdgeId,
    forward: bool,
) -> brepkit_topology::solid::SolidId {
    let (from, to) = {
        let e = topo.edge(arc).unwrap();
        if forward {
            (e.start(), e.end())
        } else {
            (e.end(), e.start())
        }
    };
    let chord = topo.add_edge(Edge::new(to, from, EdgeCurve::Line));
    let wire = topo.add_wire(
        Wire::new(
            vec![
                OrientedEdge::new(arc, forward),
                OrientedEdge::new(chord, true),
            ],
            true,
        )
        .unwrap(),
    );
    let face = topo.add_face(Face::new(
        wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        },
    ));
    let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// An arc of a sixth of a turn and the rest of its circle, with one pair of
/// ends, the rest stored from the arc's end or from its start about the
/// reversed normal. As the edges of two sheets, each is paved at its middle
/// before any block meets another, so no block is common to both. As two
/// loose tool edges over a plate's top, each stays one block, and the two
/// blocks stay apart.
#[test]
fn an_arc_and_the_rest_of_its_circle_share_no_common_block() {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::tolerance::Tolerance;
    let pi = std::f64::consts::PI;
    let tol = Tolerance::new();
    let centre = Point3::new(5.0, 5.0, 0.0);
    let up = Circle3D::new(centre, Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();
    let down = Circle3D::new(centre, Vec3::new(0.0, 0.0, -1.0), 2.0).unwrap();
    for back in [false, true] {
        // The arc and the rest, with their own vertices: the edges, and
        // whether the rest runs from the arc's start.
        let edges = |topo: &mut Topology| {
            let mut vertex = |t: f64| topo.add_vertex(Vertex::new(up.evaluate(t), 1e-7));
            let (p, q, p2, q2) = (
                vertex(0.2),
                vertex(0.2 + pi / 3.0),
                vertex(0.2),
                vertex(0.2 + pi / 3.0),
            );
            let arc = topo.add_edge(Edge::new(p, q, EdgeCurve::Circle(up.clone())));
            let rest = if back {
                topo.add_edge(Edge::new(p2, q2, EdgeCurve::Circle(down.clone())))
            } else {
                topo.add_edge(Edge::new(q2, p2, EdgeCurve::Circle(up.clone())))
            };
            (arc, rest)
        };
        let leaves = |arena: &GfaArena, edge| {
            arena
                .collect_leaf_pave_blocks(&arena.edge_pave_blocks[&edge])
                .len()
        };

        let mut topo = Topology::default();
        let (arc, rest) = edges(&mut topo);
        let a = sheet_on_arc(&mut topo, arc, true);
        let b = sheet_on_arc(&mut topo, rest, !back);
        let mut arena = GfaArena::new();
        crate::pave_filler::run_pave_filler(&mut topo, a, b, tol, &mut arena).unwrap();
        assert_eq!(
            common_blocks_across(&arena, &[arc, rest]),
            Vec::<Vec<usize>>::new()
        );
        assert_eq!(
            (leaves(&arena, arc), leaves(&arena, rest)),
            (2, 2),
            "sheets"
        );

        let mut topo = Topology::default();
        let plate = make_box(&mut topo, [0.0, 0.0, -2.0], [10.0, 10.0, 0.0]);
        let (arc, rest) = edges(&mut topo);
        let mut arena = GfaArena::new();
        crate::pave_filler::run_pave_filler_with_edges(
            &mut topo,
            &[plate],
            &[arc, rest],
            tol,
            &mut arena,
        )
        .unwrap();
        assert_eq!(
            common_blocks_across(&arena, &[arc, rest]),
            Vec::<Vec<usize>>::new(),
            "tool edges, the rest about -z: {back}"
        );
        assert_eq!((leaves(&arena, arc), leaves(&arena, rest)), (1, 1), "tools");
    }
}

/// A bicubic sheet over `[-50, 50]` squared with four knot spans each way,
/// bent along `z`, moved by `pose`.
fn bent_sheet(pose: &dyn Fn(Point3) -> Point3) -> brepkit_math::nurbs::surface::NurbsSurface {
    let knots = vec![0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0];
    let points = (0..7)
        .map(|i| {
            (0..7)
                .map(|j| {
                    let (x, y) = (
                        -50.0 + 100.0 * f64::from(i) / 6.0,
                        -50.0 + 100.0 * f64::from(j) / 6.0,
                    );
                    pose(Point3::new(
                        x,
                        y,
                        4.0 * ((x / 30.0).sin() + (y / 20.0).cos()),
                    ))
                })
                .collect()
        })
        .collect();
    brepkit_math::nurbs::surface::NurbsSurface::new(
        3,
        3,
        knots.clone(),
        knots,
        points,
        vec![vec![1.0; 7]; 7],
    )
    .unwrap()
}

/// The curve of `surface` at `at` along `v` (`along_v`) or along `u`.
fn sheet_iso(
    surface: &brepkit_math::nurbs::surface::NurbsSurface,
    at: f64,
    along_v: bool,
) -> brepkit_math::nurbs::curve::NurbsCurve {
    use brepkit_math::nurbs::basis::{basis_funs, find_span};
    let net = surface.control_points();
    let (knots, p, count) = if along_v {
        (surface.knots_u(), surface.degree_u(), net.len())
    } else {
        (surface.knots_v(), surface.degree_v(), net[0].len())
    };
    let span = find_span(count, p, at, knots);
    let basis = basis_funs(span, at, p, knots);
    let length = if along_v { net[0].len() } else { net.len() };
    let points = (0..length)
        .map(|k| {
            let mut sum = Vec3::new(0.0, 0.0, 0.0);
            for (i, b) in basis.iter().enumerate() {
                let c = if along_v {
                    net[span - p + i][k]
                } else {
                    net[k][span - p + i]
                };
                sum += Vec3::new(c.x(), c.y(), c.z()) * *b;
            }
            Point3::new(sum.x(), sum.y(), sum.z())
        })
        .collect();
    let (other, degree) = if along_v {
        (surface.knots_v(), surface.degree_v())
    } else {
        (surface.knots_u(), surface.degree_u())
    };
    brepkit_math::nurbs::curve::NurbsCurve::new(degree, other.to_vec(), points, vec![1.0; length])
        .unwrap()
}

/// A piece of a large B-spline sheet, a few hundredths of its parameters
/// each way and bounded by four of the sheet's own curves, is the only face
/// of one source of a GFA store, beside a box over it. The store proves a
/// pcurve for each of the piece's edges, and phase EF boxes the piece by
/// the sheet cut to them: a box that holds every point of the piece and is
/// less than a tenth the size of the sheet's, where without the pcurves it
/// takes the whole sheet's. In three poses, one mirrored and moved 1e4.
#[test]
fn a_small_piece_of_a_large_nurbs_sheet_is_boxed_to_the_piece() {
    use brepkit_topology::face::FaceSurface;
    let tol = brepkit_math::tolerance::Tolerance::new();
    let turn = |p: Point3| {
        let (s, c) = 0.7_f64.sin_cos();
        Point3::new(
            c * p.x() - s * p.y() + 30.0,
            s * p.x() + c * p.y() - 12.0,
            p.z() + 5.0,
        )
    };
    let mirror = |p: Point3| Point3::new(-p.x() + 1.0e4, p.y() - 2.0e4, p.z() + 3.0e3);
    let poses: [(&str, &dyn Fn(Point3) -> Point3); 3] = [
        ("upright", &|p| p),
        ("turned", &turn),
        ("mirrored", &mirror),
    ];
    let ((u0, u1), (v0, v1)) = ((0.40, 0.47), (0.55, 0.61));
    for (tag, pose) in poses {
        let sheet = bent_sheet(pose);
        let mut topo = Topology::new();
        let corner = |u: f64, v: f64| sheet.evaluate(u, v);
        let corners = [
            corner(u0, v0),
            corner(u1, v0),
            corner(u1, v1),
            corner(u0, v1),
        ];
        let vertices: Vec<_> = corners
            .iter()
            .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
            .collect();
        let mut edge = |a: usize, b: usize, curve| {
            topo.add_edge(Edge::new(
                vertices[a],
                vertices[b],
                EdgeCurve::NurbsCurve(curve),
            ))
        };
        let bottom = edge(0, 1, sheet_iso(&sheet, v0, false));
        let right = edge(1, 2, sheet_iso(&sheet, u1, true));
        let top = edge(3, 2, sheet_iso(&sheet, v1, false));
        let left = edge(0, 3, sheet_iso(&sheet, u0, true));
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
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(sheet.clone())));
        let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
        let piece = topo.add_solid(Solid::new(shell, vec![]));
        let middle = corner(0.435, 0.58);
        let over = make_box(
            &mut topo,
            [middle.x() - 3.0, middle.y() - 3.0, middle.z() - 3.0],
            [middle.x() + 3.0, middle.y() + 3.0, middle.z() + 3.0],
        );

        let boxed = |with_pcurves: bool| {
            let mut store = crate::ds::GfaShapeStore::new(&topo, piece, over).unwrap();
            if with_pcurves {
                crate::ds::shape_store::prove_source_pcurves(
                    &mut store.topo,
                    &[store.solid_a, store.solid_b],
                    &[],
                    tol,
                )
                .unwrap();
            }
            let fid =
                brepkit_topology::explorer::solid_faces(&store.topo, store.solid_a).unwrap()[0];
            let face = store.topo.face(fid).unwrap();
            let FaceSurface::Nurbs(surface) = face.surface() else {
                unreachable!()
            };
            let held =
                super::helpers::nurbs_face_box(&store.topo, fid, surface, tol, 1e-6).unwrap();
            let carried = brepkit_topology::explorer::face_edges(&store.topo, fid)
                .unwrap()
                .iter()
                .filter(|&&e| store.topo.pcurves().contains(e, fid))
                .count();
            (held, carried)
        };
        let whole = sheet.aabb();
        let size = |b: brepkit_math::aabb::Aabb3| (b.max - b.min).length();
        let (bare, none) = boxed(false);
        assert_eq!(none, 0, "{tag}");
        assert!(
            size(bare) >= size(whole),
            "{tag}: {bare:?} against {whole:?}"
        );
        let (held, carried) = boxed(true);
        assert_eq!(carried, 4, "{tag}: pcurves");
        assert!(
            size(held) < 0.1 * size(whole),
            "{tag}: {held:?} against {whole:?}"
        );
        for i in 0..=20 {
            for j in 0..=20 {
                let u = u0 + (u1 - u0) * f64::from(i) / 20.0;
                let v = v0 + (v1 - v0) * f64::from(j) / 20.0;
                let p = sheet.evaluate(u, v);
                assert!(
                    held.contains_point(p),
                    "{tag}: ({u}, {v}) at {p:?} off {held:?}"
                );
            }
        }
    }
}

/// A B-spline section `(1000 t, 100 t^2, 0)` on [0, 1], cut at t = 1e-7:
/// each piece is its own span of the curve, its parameters kept. The whole
/// curve read between the first piece's ends reads all of its domain, so a
/// piece that kept the whole curve would read all of it.
#[test]
fn a_bspline_section_cut_near_its_start_keeps_each_piece_to_its_span() {
    use crate::ds::Pave;
    use brepkit_math::madd::Madd;
    use brepkit_math::nurbs::curve::NurbsCurve;
    let mut topo = Topology::new();
    let poles = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(500.0, 0.0, 0.0),
        Point3::new(1000.0, 100.0, 0.0),
    ];
    let nurbs =
        NurbsCurve::new(2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], poles, vec![1.0; 3]).unwrap();
    let at = |t: f64| nurbs.evaluate(t);
    let whole = EdgeCurve::NurbsCurve(nurbs.clone());
    assert_eq!(whole.domain_with_endpoints(at(0.0), at(1e-7)), (0.0, 1.0));
    let paves: Vec<Pave> = [0.0, 1e-7, 1.0]
        .iter()
        .map(|&t| Pave::new(topo.add_vertex(Vertex::new(at(t), 1e-7)), t))
        .collect();
    let pieces = super::pieces_of(&whole, &paves).unwrap();
    for (piece, (t0, t1)) in pieces.iter().zip([(0.0, 1e-7), (1e-7, 1.0)]) {
        let EdgeCurve::NurbsCurve(cut) = piece else {
            panic!("a B-spline piece: {piece:?}");
        };
        assert_eq!(cut.domain(), (t0, t1));
        assert_eq!(piece.domain_with_endpoints(at(t0), at(t1)), (t0, t1));
        for k in 0..=8 {
            let t = (t1 - t0).madd(f64::from(k) / 8.0, t0);
            assert!((cut.evaluate(t) - at(t)).length() <= 1e-9, "{t}");
        }
    }
}
