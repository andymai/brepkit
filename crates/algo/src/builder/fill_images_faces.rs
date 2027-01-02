//! Split faces using `FaceInfo` data from the PaveFiller.
//!
//! For each face that has section pave blocks, converts them to
//! [`SectionEdge`] entries and calls [`split_face_2d`] to produce
//! geometric sub-faces. Faces without intersection data pass through
//! unchanged.

use brepkit_math::madd::Madd;
use std::collections::{BTreeMap, HashMap};
use std::hash::BuildHasher;
use std::sync::LazyLock;

/// `BK_SECEDGE=1`: the clipped 3D extent of every section handed to the
/// splitter — the level at which a section that survived phase FF can still be
/// clipped to the wrong window (#1510). Read once; these sit on hot paths.
static TRACE_SECEDGE: LazyLock<bool> = LazyLock::new(|| std::env::var("BK_SECEDGE").is_ok());

/// `BK_CLIP=1`: per-call chord vs true-arc crossings in
/// `clip_line_to_face_boundary`, which is what separates a chord-short clip
/// from a genuinely absent section.
static TRACE_CLIP: LazyLock<bool> = LazyLock::new(|| std::env::var("BK_CLIP").is_ok());
/// `BK_SPLIT_TRACE=<face index>` also dumps that face's emitted sub-face wires.
static TRACE_SPLIT_FACE: LazyLock<Option<String>> =
    LazyLock::new(|| std::env::var("BK_SPLIT_TRACE").ok());

/// Quantized 3D position pair for CommonBlock edge matching.
type CbEdgeKey = ((i64, i64, i64), (i64, i64, i64));

/// Scale for vertex deduplication in the face splitter.
///
/// Uses 1e10 to match vertices from the same computation path that
/// may differ by floating-point noise (~1e-14). This is coarser than
/// bit-identical (1e12) but much tighter than modeling tolerance (1e7).
/// Vertices from the same plane-plane intersection that land on
/// different face splits will share VertexIds, reducing the Euler
/// vertex count. Geometrically distinct vertices (>1e-10 apart)
/// remain separate.
const VERTEX_DEDUP_SCALE: f64 = 1e10;

use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

use crate::ds::{GfaArena, PaveBlockId, Rank};

use super::SubFace;
use super::face_class::FaceClass;
use super::face_splitter::{split_face_2d, split_plane_into_cells};
use super::split_types::{OrientedPCurveEdge, SectionEdge, SplitSubFace, SurfaceInfo};

/// Build sub-faces for all faces that have intersection data.
///
/// For faces with section edges (from FF intersection), calls the full
/// face splitter to produce geometrically split sub-faces. Faces
/// without intersection data pass through as single sub-faces.
///
/// While `imprinting`, rank A is the solid and rank B its tool faces, whose
/// sections can meet mid-way: a plane tool comes apart into the cells of their
/// arrangement. The solid's faces keep only the sections that divide them, so a
/// cut from an outline to a hole, or a lone loop around a whole ring, leaves the
/// face whole.
#[allow(clippy::too_many_lines, clippy::type_complexity)]
pub fn fill_images_faces<S: BuildHasher, S2: BuildHasher>(
    topo: &mut Topology,
    arena: &GfaArena,
    edge_images: &HashMap<EdgeId, Vec<EdgeId>, S>,
    face_ranks: &HashMap<FaceId, Rank, S2>,
    imprinting: bool,
    tol: Tolerance,
) -> (Vec<SubFace>, Vec<FaceId>, Vec<(FaceId, Point3, Point3)>) {
    let mut sub_faces = Vec::new();
    let input_faces: Vec<FaceId> = face_ranks.keys().copied().collect();
    let adjacency = InputAdjacency {
        faces: &input_faces,
        index: std::cell::OnceCell::new(),
    };
    let face_loops = FaceLoopsCache::default();
    // Faces whose sections the splitter could not lay out.
    let mut unsplit: Vec<FaceId> = Vec::new();
    // Faces kept whole although a section runs across them, with a point on
    // either side of each such section: the face may stand whole only if
    // both sides take the same class.
    let mut whole: Vec<(FaceId, Point3, Point3)> = Vec::new();

    // Shared edge cache: (face_id, source_edge_idx) → EdgeId. Ensures section
    // edges (which appear in both forward and reverse in adjacent loops from
    // the SAME face's split) reference the SAME topology edge entity.
    let mut shared_edge_cache: HashMap<(usize, usize), brepkit_topology::edge::EdgeId> =
        HashMap::new();

    // CommonBlock position-pair → shared EdgeId. When building sub-face edges,
    // if the edge endpoints match a CB's split_edge endpoints (by quantized
    // position), reuse the CB's edge entity. This ensures faces from different
    // input solids share the same EdgeId at their common boundaries.
    let cb_qpair_edges: HashMap<CbEdgeKey, Vec<brepkit_topology::edge::EdgeId>> = {
        let scale = VERTEX_DEDUP_SCALE;
        let qpt = |p: brepkit_math::vec::Point3| -> (i64, i64, i64) {
            (
                (p.x() * scale).round() as i64,
                (p.y() * scale).round() as i64,
                (p.z() * scale).round() as i64,
            )
        };
        let mut map = HashMap::new();
        for (_, cb) in arena.common_blocks.iter() {
            if let Some(edge_id) = cb.split_edge
                && let Ok(edge) = topo.edge(edge_id)
                && let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end()))
            {
                let qs = qpt(sv.point());
                let qe = qpt(ev.point());
                let key = if qs <= qe { (qs, qe) } else { (qe, qs) };
                map.entry(key).or_insert_with(Vec::new).push(edge_id);
            }
        }
        map
    };

    // Build vertex seed from VV-phase merged vertices.
    //
    // `same_domain_vertices` is a BTreeMap (deterministic iteration), but
    // the previous implementation collected its values into a HashSet for
    // dedup before iterating. HashSet iteration uses a randomized hasher,
    // so the order of `seed.entry(key).or_insert(vid)` calls varied per
    // run — when two distinct VertexIds quantized to the same key, the
    // "winning" vid was nondeterministic. That nondeterminism propagated
    // into face ordering in the result solid and ultimately drove
    // 100-500× variance in `bench_boolean_64_holes`.
    //
    // Fix: dedup the BTreeMap values via a sorted Vec. The canonical
    // policy is now explicit — lowest VertexId wins per quantized key,
    // independent of how `same_domain_vertices` was populated. Different
    // from the BTreeMap's natural value order (which is the order keys
    // were inserted), but that order wasn't load-bearing here, and an
    // explicit "lowest id wins" policy is easier to reason about than
    // "whatever the BTreeMap's value iteration happened to be."
    let vv_vertex_seed: BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId> = {
        let scale = VERTEX_DEDUP_SCALE;
        let mut seed = BTreeMap::new();
        let mut canonical_vids: Vec<brepkit_topology::vertex::VertexId> =
            arena.same_domain_vertices.values().copied().collect();
        canonical_vids.sort();
        canonical_vids.dedup();
        for vid in canonical_vids {
            if let Ok(v) = topo.vertex(vid) {
                let pt = v.point();
                let key = (
                    (pt.x() * scale).round() as i64,
                    (pt.y() * scale).round() as i64,
                    (pt.z() * scale).round() as i64,
                );
                seed.entry(key).or_insert(vid);
            }
        }
        seed
    };

    // Shared quantization helper for vertex position dedup.
    let qpos = |p: Point3| -> (i64, i64, i64) {
        (
            (p.x() * VERTEX_DEDUP_SCALE).round() as i64,
            (p.y() * VERTEX_DEDUP_SCALE).round() as i64,
            (p.z() * VERTEX_DEDUP_SCALE).round() as i64,
        )
    };

    // PB vertex registry: cross-face pool of FRESH vertices at CB positions.
    // Wire vertices this build has resolved or minted, by position. The layered caches
    // quantize exactly (1e-10 cells), but each face's sub-face wires carry
    // their own marched endpoint drift (~1e-5 at the kumiko strut corner:
    // four distinct vertices minted at one junction), so the mint fallback
    // consults this pool with a weld-scale band before creating a vertex.
    let mut wire_vertex_pool = WireVertexPool::new(tol);
    let mut pb_vertex_registry: BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId> =
        BTreeMap::new();

    // ── CommonBlock vertex pre-pass ─────────────────────────────────
    // Create FRESH vertices at CommonBlock split edge positions.
    {
        let cb_positions: Vec<Point3> = arena
            .common_blocks
            .iter()
            .filter_map(|(_, cb)| {
                let eid = cb.split_edge?;
                let e = topo.edge(eid).ok()?;
                let mut pts = Vec::new();
                if let Ok(v) = topo.vertex(e.start()) {
                    pts.push(v.point());
                }
                if let Ok(v) = topo.vertex(e.end()) {
                    pts.push(v.point());
                }
                Some(pts)
            })
            .flatten()
            .collect();
        for pt in cb_positions {
            pb_vertex_registry
                .entry(qpos(pt))
                .or_insert_with(|| topo.add_vertex(Vertex::new(pt, tol.linear)));
        }
    }

    // ── Cross-rank fresh-vertex pool ──────────────────────────────
    // Create FRESH vertices at positions of face vertices shared by
    // 2+ unique faces (any rank). This covers box corners (3 faces)
    // and shared edge endpoints (2 faces). Using a single cross-rank
    // pool ensures that faces from different solids sharing a vertex
    // position get the SAME fresh VertexId, eliminating the Euler
    // vertex excess from per-rank duplication. Fresh vertices don't
    // connect to input solid topology (no contamination).
    let shared_vertex_pool: BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId> = {
        // Count UNIQUE faces per resolved vertex position (any rank).
        let mut vid_faces: HashMap<usize, (Point3, std::collections::HashSet<usize>)> =
            HashMap::new();
        for (&face_id, &_rank) in face_ranks {
            if let Ok(face) = topo.face(face_id)
                && let Ok(wire) = topo.wire(face.outer_wire())
            {
                for oe in wire.edges() {
                    if let Ok(edge) = topo.edge(oe.edge()) {
                        for &vid in &[edge.start(), edge.end()] {
                            let rv = arena.resolve_vertex(vid);
                            if let Ok(v) = topo.vertex(rv) {
                                let entry = vid_faces.entry(rv.index()).or_insert_with(|| {
                                    (v.point(), std::collections::HashSet::new())
                                });
                                entry.1.insert(face_id.index());
                            }
                        }
                    }
                }
            }
        }
        // Create fresh vertices for positions with 2+ unique faces.
        // Reuse CB pre-pass vertex if available at this position.
        //
        // Sort by the resolved VertexId index so that `topo.add_vertex` is
        // called in a deterministic order. Iterating `vid_faces` directly
        // picks up HashMap iteration order, which uses a random per-process
        // seed — different orderings assign different fresh VertexIds to
        // the same quantized positions, producing nondeterministic topology
        // downstream and intermittent compound-boolean failures.
        let mut pool = BTreeMap::new();
        let mut sorted_entries: Vec<(usize, &(Point3, std::collections::HashSet<usize>))> =
            vid_faces.iter().map(|(&k, v)| (k, v)).collect();
        sorted_entries.sort_by_key(|(k, _)| *k);
        for (_, (pt, faces)) in sorted_entries {
            if faces.len() >= 2 {
                let key = qpos(*pt);
                pool.entry(key).or_insert_with(|| {
                    pb_vertex_registry
                        .get(&key)
                        .copied()
                        .unwrap_or_else(|| topo.add_vertex(Vertex::new(*pt, tol.linear)))
                });
            }
        }
        pool
    };

    let section_map = build_section_map(topo, arena);

    // ── Periodic seam anchor pre-pass ───────────────────────────────
    // Closed circle intersection curves on a u-periodic face (cylinder /
    // cone lateral) are re-anchored so the circle's start/end vertex sits
    // on the face's seam. The band splitter connects consecutive circles
    // with seam segments; without re-anchoring, those segments would join
    // arbitrary section angles and cut through the surface interior.
    // Pre-registering the anchor vertices makes the periodic face's band
    // wires and the opposing plane faces' hole wires resolve to the same
    // VertexId, so merge_duplicate_edges can share the circle edge.
    if let Some(face) = seam_through_a_crossing(topo, arena) {
        return (Vec::new(), vec![face], Vec::new());
    }
    let seam_anchors = compute_seam_anchors(topo, arena);
    for seam in seam_anchors.values() {
        let cuts = seam.pieces.iter().map(|&(_, _, end)| end);
        for point in std::iter::once(seam.anchor).chain(cuts) {
            pb_vertex_registry
                .entry(qpos(point))
                .or_insert_with(|| topo.add_vertex(Vertex::new(point, tol.linear)));
        }
    }

    // No boundary edge cache — each face creates its own edges with its own
    // vertices. Cross-face edge sharing is handled by merge_duplicate_edges
    // in builder_solid. Sharing edges across parent faces via a position-pair
    // cache caused VertexId mismatches at wire junctions (different parent
    // faces have different vertex caches producing different IDs at the same
    // position).

    // Sort faces by ID index for deterministic processing order.
    // HashMap iteration order varies between compilations (different hash
    // seeds), which causes non-deterministic edge sharing in the
    // shared_edge_cache — an edge created by the first face processed
    // gets shared with later faces. Sorting ensures consistent results.
    let mut sorted_faces: Vec<(FaceId, Rank)> =
        face_ranks.iter().map(|(&fid, &r)| (fid, r)).collect();
    // Plane faces first: their arrangements register section split points
    // (keyed by pave block) that curved faces sharing the same section curves
    // consume, so both sides of a shared curve split at identical 3D points.
    sorted_faces.sort_by_key(|(fid, _)| {
        let curved = topo
            .face(*fid)
            .map(|f| {
                !matches!(
                    f.surface(),
                    brepkit_topology::face::FaceSurface::Plane { .. }
                )
            })
            .unwrap_or(true);
        (curved, fid.index())
    });
    let mut section_split_registry: std::collections::HashMap<
        usize,
        Vec<brepkit_math::vec::Point3>,
    > = std::collections::HashMap::new();

    for (face_id, rank) in sorted_faces {
        let fi = arena.face_info(face_id);
        let has_sections =
            fi.is_some_and(|fi| !fi.pave_blocks_sc.is_empty() || !fi.pave_blocks_in.is_empty());

        log::debug!("fill_images_faces: face {face_id:?} has_sections={has_sections}");

        if !has_sections {
            // TODO: Use fresh-vertex face to achieve V=16.
            // Currently disabled — the fresh faces have correct topology
            // but incorrect geometry (volume 2/3 of expected, one face
            // normal flipped). Root cause under investigation.
            let _fresh = rebuild_face_with_fresh_vertices(
                topo,
                face_id,
                Some(&shared_vertex_pool),
                &mut pb_vertex_registry,
                &qpos,
                tol,
            );
            let expanded =
                rebuild_face_with_edge_images(topo, face_id, edge_images).unwrap_or(face_id);
            let rebuilt =
                rebuild_face_with_cb_edges(topo, expanded, &cb_qpair_edges, &vv_vertex_seed, tol);
            sub_faces.push(SubFace {
                face_id: rebuilt.unwrap_or(expanded),
                source_face: face_id,
                classification: FaceClass::Unknown,
                rank,
                interior_point: None,
                interior_unclear: false,
            });
            continue;
        }

        // A face whose sections cannot be told apart from its own boundary
        // refuses its split, and with it the build.
        let Some(sections) = build_section_edges(
            topo,
            arena,
            face_id,
            &section_map,
            &seam_anchors,
            &adjacency,
            &face_loops,
            tol,
        ) else {
            unsplit.push(face_id);
            continue;
        };

        // Only the planar arrangement welds a section duplicating a boundary
        // edge end to end (the exemption in `section_on_existing_boundary`).
        // A curved face's splitter traces it beside the boundary edge, one
        // copy each way, and the loop through them swallows the region the
        // face's other sections close (a corner band notched by one lattice
        // strut, the next strut's top plane flush with the notch's ceiling).
        // A face whose only sections are such duplicates keeps them: they
        // route it through the split that adopts the shared edges.
        let sections =
            drop_boundary_duplicates_beside_real_sections(topo, face_id, sections, tol.linear);
        let sections = drop_sections_covered_by_others(topo, face_id, sections);
        let sections = drop_arcs_on_closed_sections(sections, tol.linear);
        log::debug!(
            "fill_images_faces: face {:?} has_sections={} sections={}",
            face_id,
            has_sections,
            sections.len()
        );
        if *TRACE_SECEDGE {
            for (i, s) in sections.iter().enumerate() {
                log::debug!(
                    "SECEDGE face={face_id:?} #{i} ({:.3},{:.3},{:.3})->({:.3},{:.3},{:.3})",
                    s.start.x(),
                    s.start.y(),
                    s.start.z(),
                    s.end.x(),
                    s.end.y(),
                    s.end.z()
                );
            }
        }
        let sections = if imprinting && rank == Rank::A {
            drop_sections_dividing_nothing(topo, face_id, sections, tol.linear)
        } else {
            sections
        };
        // A whole ring's lone loop round the ring or the tube parts nothing:
        // the other solid's boundary only touches the ring there (a cone's
        // wall resting on the tube along one circle), and the ring lies
        // whole on one side of it.
        if sections.is_empty() || lone_loop_around_ring(topo, face_id, &sections) {
            let expanded =
                rebuild_face_with_edge_images(topo, face_id, edge_images).unwrap_or(face_id);
            sub_faces.push(SubFace {
                face_id: expanded,
                source_face: face_id,
                classification: FaceClass::Unknown,
                rank,
                interior_point: None,
                interior_unclear: false,
            });
            continue;
        }

        // Build SurfaceInfo for periodicity
        let info = build_surface_info(topo, face_id);

        // Curved faces: pre-split sections at the registry's points for the
        // same pave block (the plane-side arrangement split the shared curve
        // there; the endpoint-T machinery cascades the knock-on splits).
        let is_plane_face = topo
            .face(face_id)
            .map(|f| {
                matches!(
                    f.surface(),
                    brepkit_topology::face::FaceSurface::Plane { .. }
                )
            })
            .unwrap_or(false);
        let sections = if !is_plane_face && !section_split_registry.is_empty() {
            presplit_sections_at_registry(&sections, &section_split_registry, tol.linear)
        } else {
            sections
        };

        if std::env::var("BK_SECS").is_ok() {
            for (si, sec) in sections.iter().enumerate() {
                let (a, b) = (sec.start, sec.end);
                let touches = |q: brepkit_math::vec::Point3| {
                    (37.9..38.11).contains(&q.x())
                        && (-41.8..-40.0).contains(&q.y())
                        && (31.4..34.9).contains(&q.z())
                };
                if touches(a) || touches(b) {
                    log::debug!(
                        "SECS face={face_id:?} sec[{si}] ({:.3},{:.3},{:.3})->({:.3},{:.3},{:.3})",
                        a.x(),
                        a.y(),
                        a.z(),
                        b.x(),
                        b.y(),
                        b.z()
                    );
                }
            }
        }
        let cells = (imprinting && rank == Rank::B)
            .then(|| split_plane_into_cells(topo, face_id, &sections, rank, tol.linear))
            .flatten();
        let split_results = cells.unwrap_or_else(|| {
            split_face_2d(
                topo,
                face_id,
                &sections,
                rank,
                &tol,
                None, // PlaneFrame built internally by face_splitter
                info.as_ref(),
                edge_images,
                &arena.co_endpoint_middles,
                Some(&mut section_split_registry),
            )
        });
        let split_results = split_pieces_at_rings(split_results, tol.linear);

        if std::env::var("BK_SPLITW").is_ok_and(|v| v == format!("{}", face_id.index())) {
            if let Ok(face) = topo.face(face_id)
                && let brepkit_topology::face::FaceSurface::Plane { normal, .. } = face.surface()
            {
                for (ri, r) in split_results.iter().enumerate() {
                    if r.outer_wire.len() < 3 {
                        continue;
                    }
                    let uvs: Vec<brepkit_math::vec::Point2> =
                        r.outer_wire.iter().map(|e| e.start_uv).collect();
                    let mut uv_area = 0.0;
                    for k in 0..uvs.len() {
                        let a = uvs[k];
                        let b = uvs[(k + 1) % uvs.len()];
                        uv_area += a.x() * b.y() - b.x() * a.y();
                    }
                    let pts: Vec<brepkit_math::vec::Point3> =
                        r.outer_wire.iter().map(|e| e.start_3d).collect();
                    let mut acc = brepkit_math::vec::Vec3::new(0.0, 0.0, 0.0);
                    for k in 1..pts.len().saturating_sub(1) {
                        let u = pts[k] - pts[0];
                        let v = pts[k + 1] - pts[0];
                        acc += u.cross(v);
                    }
                    log::debug!(
                        "SPLITW piece[{ri}] rev={} uv_area={:.4} n_area={:.4}",
                        r.reversed,
                        uv_area * 0.5,
                        acc.dot(*normal) * 0.5
                    );
                }
            }
            for (si, sec) in sections.iter().enumerate() {
                log::debug!(
                    "SPLITW sec[{si}] {} ({:.4},{:.4},{:.4})->({:.4},{:.4},{:.4})",
                    sec.curve_3d.type_tag(),
                    sec.start.x(),
                    sec.start.y(),
                    sec.start.z(),
                    sec.end.x(),
                    sec.end.y(),
                    sec.end.z()
                );
            }
            for (ri, r) in split_results.iter().enumerate() {
                for (ei, e) in r.outer_wire.iter().enumerate() {
                    log::debug!(
                        "SPLITW piece[{ri}] e[{ei}] {} ({:.3},{:.3},{:.3})->({:.3},{:.3},{:.3})",
                        e.curve_3d.type_tag(),
                        e.start_3d.x(),
                        e.start_3d.y(),
                        e.start_3d.z(),
                        e.end_3d.x(),
                        e.end_3d.y(),
                        e.end_3d.z()
                    );
                }
                for (wi, w) in r.inner_wires.iter().enumerate() {
                    for (ei, e) in w.iter().enumerate() {
                        log::debug!(
                            "SPLITW piece[{ri}] inner[{wi}] e[{ei}] {} ({:.3},{:.3},{:.3})->({:.3},{:.3},{:.3})",
                            e.curve_3d.type_tag(),
                            e.start_3d.x(),
                            e.start_3d.y(),
                            e.start_3d.z(),
                            e.end_3d.x(),
                            e.end_3d.y(),
                            e.end_3d.z()
                        );
                    }
                }
            }
        }
        log::debug!(
            "fill_images_faces: face {face_id:?} split into {} sub-faces",
            split_results.len()
        );

        if split_results.is_empty() {
            log::warn!("fill_images_faces: split_face_2d returned empty for face {face_id:?}");
            // Kept whole it takes one class; that is sound only when no
            // section actually crosses it.
            if crossing_points(topo, face_id, &sections).0.is_empty() {
                whole.extend(
                    cut_across_probes(topo, face_id, &sections)
                        .into_iter()
                        .map(|(p, q)| (face_id, p, q)),
                );
            } else {
                unsplit.push(face_id);
            }
            let expanded =
                rebuild_face_with_edge_images(topo, face_id, edge_images).unwrap_or(face_id);
            sub_faces.push(SubFace {
                face_id: expanded,
                source_face: face_id,
                classification: FaceClass::Unknown,
                rank,
                interior_point: None,
                interior_unclear: false,
            });
            continue;
        }
        // One piece with no section in its wires stands whole across its
        // sections, as a face split into nothing does: both sides of each
        // must take one class. A taper pin's cone, whose two loops round its
        // side did not split it, stood whole partly inside the rod and partly
        // out, and the rod's own faces assembled the rod uncut. A section the
        // piece runs out and back, as a slit, splits nothing either.
        if !imprinting
            && let [only] = split_results.as_slice()
            && sections_only_as_slits(&only.outer_wire, &only.inner_wires, tol.linear)
            && let Some(loops) = face_loops.get(topo, face_id)
        {
            whole.extend(
                section_side_probes(topo, face_id, &loops, &sections)
                    .into_iter()
                    .map(|(p, q)| (face_id, p, q)),
            );
        }

        // Build the parent face's PlaneFrame for consistent UV→3D conversion.
        // interior_point_3d needs the SAME frame that the face splitter used
        // for UV projection; creating a new frame from sub-face wire points
        // uses a different origin and produces wrong 3D coordinates.
        let parent_frame = {
            let face = topo.face(face_id).ok();
            let is_plane = face
                .as_ref()
                .is_some_and(|f| matches!(f.surface(), FaceSurface::Plane { .. }));
            if is_plane {
                let normal = face
                    .as_ref()
                    .and_then(|f| match f.surface() {
                        FaceSurface::Plane { normal, .. } => Some(*normal),
                        _ => None,
                    })
                    .unwrap_or(brepkit_math::vec::Vec3::new(0.0, 0.0, 1.0));
                let wire_pts: Vec<_> = face
                    .as_ref()
                    .and_then(|f| topo.wire(f.outer_wire()).ok())
                    .map(|w| {
                        w.edges()
                            .iter()
                            .filter_map(|oe| {
                                topo.edge(oe.edge())
                                    .ok()
                                    .and_then(|e| topo.vertex(e.start()).ok())
                                    .map(brepkit_topology::vertex::Vertex::point)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                Some(super::plane_frame::PlaneFrame::from_plane_face(
                    normal, &wire_pts,
                ))
            } else {
                None
            }
        };

        // Each SplitSubFace represents a geometric sub-region.
        // Build real topology entities (Vertex → Edge → Wire → Face) for each,
        // and compute a distinct interior point for classification.
        for split in &split_results {
            let rank_pool = Some(&shared_vertex_pool);
            let new_face_id = build_topology_face(
                topo,
                split,
                tol,
                face_id,
                &mut shared_edge_cache,
                &cb_qpair_edges,
                &vv_vertex_seed,
                rank_pool,
                &mut pb_vertex_registry,
                &mut wire_vertex_pool,
                arena,
            );
            let resolved_face_id = new_face_id.unwrap_or(face_id);
            // For a curved-lens-hole wall (cylinder/cone with closed
            // Circle/Ellipse/NURBS holes) the generic `interior_point_3d` is
            // unsafe — it can sample inside the removed lens. The dedicated
            // search ran in the splitter; if it found a contained point it is in
            // `precomputed_interior`. When it is unset for such a face, leave the
            // interior unset so the classifier aborts the analytic split (→ mesh
            // fallback) instead of classifying the wall from inside the lens.
            let mut interior_unclear = false;
            let mut interior_point = match split.precomputed_interior {
                Some(pt) => Some(pt),
                None if super::face_splitter::face_has_curved_lens_holes(
                    topo,
                    resolved_face_id,
                ) =>
                {
                    // Not every split path that can leave a closed curved hole
                    // on a cylinder/cone wall runs the dedicated remainder
                    // search (e.g. a wall keeping a pre-existing lens hole
                    // through the generic split). Run it here as a last resort;
                    // only when even the dense grid finds nothing does the
                    // classifier abort to mesh.
                    super::face_splitter::cylinder_cone_remainder_interior(split, tol.linear)
                }
                None => {
                    let pt = super::face_splitter::interior_point_3d(
                        split,
                        parent_frame.as_ref(),
                        tol.linear,
                    );
                    interior_unclear = pt.is_none();
                    pt
                }
            };
            // A ball piece's point is read on the piece's own wires. Its
            // outline in `(u, v)` runs on chords, and the middle of a thin
            // piece can lie between a section's arc and its chords, on the
            // neighbouring piece. A point that is not clear inside it gives
            // way to another candidate the wires accept, or to none: the
            // piece is then not classified from a point off it.
            if let Some(p) = interior_point
                && new_face_id.is_some()
                && matches!(split.surface, FaceSurface::Sphere(_))
                && let Ok(Some(trim)) =
                    crate::classifier::SphereFaceTrim::new(topo, resolved_face_id)
            {
                let near = tol.linear * 10.0;
                if !trim.holds_clear(p, near) {
                    interior_point =
                        super::face_splitter::ball_interior_point_clear(split, &trim, near);
                    interior_unclear = interior_point.is_none();
                }
            }

            // A piece with no clear interior whose wires run out and back
            // along the same curves (two coincident rims split alike, the
            // section linked to one and the other kept beside it) bounds no
            // area: it is no face of the result, and its edges' twins are
            // joined when the result's duplicate edges merge.
            if interior_unclear && folded_sliver(topo, resolved_face_id, tol.linear) {
                log::debug!("fill_images_faces: dropped folded sliver {resolved_face_id:?}");
                continue;
            }
            sub_faces.push(SubFace {
                face_id: resolved_face_id,
                source_face: face_id,
                classification: FaceClass::Unknown,
                rank,
                interior_point,
                interior_unclear,
            });
        }
    }

    share_split_rims(topo, &mut sub_faces, edge_images);

    // ── Post-processing: merge duplicate vertices via wire rebuild ──
    // The per-face vertex cache creates separate vertices at the same
    // position. Instead of mutating shared edges in-place (which creates
    // crossed polygons), rebuild each face's wire with NEW edges using
    // canonical vertices. Each face gets its own edges — no sharing.
    let all_planar = sub_faces.iter().all(|sf| {
        topo.face(sf.face_id)
            .is_ok_and(|f| matches!(f.surface(), FaceSurface::Plane { .. }))
    });
    let ranks: std::collections::HashSet<_> = sub_faces.iter().map(|sf| sf.rank).collect();
    let no_inner_wires = sub_faces.iter().all(|sf| {
        topo.face(sf.face_id)
            .is_ok_and(|f| f.inner_wires().is_empty())
    });
    if all_planar && ranks.len() == 2 && no_inner_wires {
        let q12 = |p: Point3| -> (i64, i64, i64) {
            (
                (p.x() * 1e12).round() as i64,
                (p.y() * 1e12).round() as i64,
                (p.z() * 1e12).round() as i64,
            )
        };

        // Build per-rank merge maps.
        let mut rank_merge_maps: HashMap<Rank, HashMap<usize, brepkit_topology::vertex::VertexId>> =
            HashMap::new();
        {
            let mut rank_edges: HashMap<Rank, Vec<EdgeId>> = HashMap::new();
            for sf in &sub_faces {
                let edges = rank_edges.entry(sf.rank).or_default();
                if let Ok(face) = topo.face(sf.face_id) {
                    let mut seen = std::collections::HashSet::new();
                    if let Ok(wire) = topo.wire(face.outer_wire()) {
                        for oe in wire.edges() {
                            if seen.insert(oe.edge().index()) {
                                edges.push(oe.edge());
                            }
                        }
                    }
                }
            }
            for (&rank, edges) in &rank_edges {
                let mut canonical: BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId> =
                    BTreeMap::new();
                let mut merge_map: HashMap<usize, brepkit_topology::vertex::VertexId> =
                    HashMap::new();
                for &eid in edges {
                    if let Ok(edge) = topo.edge(eid) {
                        for &vid in &[edge.start(), edge.end()] {
                            if let Ok(v) = topo.vertex(vid) {
                                let key = q12(v.point());
                                let canon = *canonical.entry(key).or_insert(vid);
                                if canon != vid {
                                    merge_map.insert(vid.index(), canon);
                                }
                            }
                        }
                    }
                }
                if !merge_map.is_empty() {
                    rank_merge_maps.insert(rank, merge_map);
                }
            }
        }

        // Rebuild each SubFace's wire with NEW edges using merged vertices.
        for sf in &sub_faces {
            let merge_map = match rank_merge_maps.get(&sf.rank) {
                Some(m) => m,
                None => continue,
            };
            let (outer_oes, surface, is_reversed) = {
                let Ok(face) = topo.face(sf.face_id) else {
                    continue;
                };
                let Ok(wire) = topo.wire(face.outer_wire()) else {
                    continue;
                };
                (
                    wire.edges().to_vec(),
                    face.surface().clone(),
                    face.is_reversed(),
                )
            };
            let mut any_changed = false;
            let mut new_oes = Vec::with_capacity(outer_oes.len());
            for oe in &outer_oes {
                let Ok(edge) = topo.edge(oe.edge()) else {
                    new_oes.push(*oe);
                    continue;
                };
                // Get the TRAVERSAL-ORDER vertices (what the wire sees).
                let (trav_start, trav_end) = if oe.is_forward() {
                    (edge.start(), edge.end())
                } else {
                    (edge.end(), edge.start())
                };
                let ns = merge_map
                    .get(&trav_start.index())
                    .copied()
                    .unwrap_or(trav_start);
                let ne = merge_map
                    .get(&trav_end.index())
                    .copied()
                    .unwrap_or(trav_end);
                if ns == ne {
                    // Degenerate after merge — skip
                    continue;
                }
                if ns != trav_start || ne != trav_end {
                    // Create NEW edge in traversal order (start→end = forward).
                    let new_eid = topo.add_edge(Edge::new(ns, ne, edge.curve().clone()));
                    new_oes.push(OrientedEdge::new(new_eid, true));
                    any_changed = true;
                } else {
                    new_oes.push(*oe);
                }
            }
            if any_changed
                && new_oes.len() >= 3
                && let Ok(new_wire) = Wire::new(new_oes, true)
            {
                let wid = topo.add_wire(new_wire);
                let new_face = if is_reversed {
                    Face::new_reversed(wid, vec![], surface)
                } else {
                    Face::new(wid, vec![], surface)
                };
                if let Ok(face) = topo.face_mut(sf.face_id) {
                    *face = new_face;
                }
            }
        }
    }

    (sub_faces, unsplit, whole)
}

/// Create a NEW face from an unsplit face using fresh pool vertices.
#[allow(dead_code)]
fn rebuild_face_with_fresh_vertices(
    topo: &mut Topology,
    face_id: FaceId,
    rank_pool: Option<&BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>>,
    pb_registry: &mut BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>,
    qpos: &dyn Fn(Point3) -> (i64, i64, i64),
    tol: Tolerance,
) -> Option<FaceId> {
    let face = topo.face(face_id).ok()?;
    let surface = face.surface().clone();
    let is_reversed = face.is_reversed();
    let outer_wid = face.outer_wire();
    let inner_wids: Vec<_> = face.inner_wires().to_vec();

    let wire = topo.wire(outer_wid).ok()?;
    let orig_edges: Vec<_> = wire
        .edges()
        .iter()
        .map(|oe| {
            let edge = topo.edge(oe.edge()).ok()?;
            let sv = topo.vertex(edge.start()).ok()?;
            let ev = topo.vertex(edge.end()).ok()?;
            Some((
                oe.is_forward(),
                edge.curve().clone(),
                sv.point(),
                ev.point(),
            ))
        })
        .collect::<Option<Vec<_>>>()?;

    let mut new_edges: Vec<(bool, brepkit_topology::edge::EdgeId)> = Vec::new();
    for (is_fwd, curve, sp, ep) in &orig_edges {
        let start_vid = {
            let key = qpos(*sp);
            rank_pool
                .and_then(|p| p.get(&key).copied())
                .unwrap_or_else(|| {
                    *pb_registry
                        .entry(key)
                        .or_insert_with(|| topo.add_vertex(Vertex::new(*sp, tol.linear)))
                })
        };
        let end_vid = {
            let key = qpos(*ep);
            rank_pool
                .and_then(|p| p.get(&key).copied())
                .unwrap_or_else(|| {
                    *pb_registry
                        .entry(key)
                        .or_insert_with(|| topo.add_vertex(Vertex::new(*ep, tol.linear)))
                })
        };
        let eid = topo.add_edge(Edge::new(start_vid, end_vid, curve.clone()));
        new_edges.push((*is_fwd, eid));
    }

    let oes: Vec<_> = new_edges
        .iter()
        .map(|(is_fwd, eid)| OrientedEdge::new(*eid, *is_fwd))
        .collect();
    let new_wire = topo.add_wire(Wire::new(oes, true).ok()?);

    let new_face = if is_reversed {
        Face::new_reversed(new_wire, inner_wids, surface)
    } else {
        Face::new(new_wire, inner_wids, surface)
    };
    Some(topo.add_face(new_face))
}

/// Map from face ID to section pave block IDs (from FF intersection curves).
/// Rebuild a face expanding boundary edges that have been split into
/// multiple children. Only expands edges with 2+ split images; single-edge
/// replacements (1:1 CB mappings) are left for `merge_duplicate_edges`.
#[allow(clippy::too_many_lines)]
fn rebuild_face_with_edge_images<S: BuildHasher>(
    topo: &mut Topology,
    face_id: FaceId,
    edge_images: &HashMap<EdgeId, Vec<EdgeId>, S>,
) -> Option<FaceId> {
    rebuild_face_expanding(topo, face_id, edge_images, expands)
}

/// [`rebuild_face_with_edge_images`] for the edges `expands` takes.
#[allow(clippy::too_many_lines)]
fn rebuild_face_expanding<S: BuildHasher>(
    topo: &mut Topology,
    face_id: FaceId,
    edge_images: &HashMap<EdgeId, Vec<EdgeId>, S>,
    expands: impl Fn(&Topology, EdgeId) -> bool,
) -> Option<FaceId> {
    let (surface, is_reversed, outer_edges, inner_edges_list) = {
        let face = topo.face(face_id).ok()?;
        let surface = face.surface().clone();
        let is_reversed = face.is_reversed();
        let outer_wire = topo.wire(face.outer_wire()).ok()?;
        let outer_edges: Vec<(EdgeId, bool)> = outer_wire
            .edges()
            .iter()
            .map(|oe| (oe.edge(), oe.is_forward()))
            .collect();
        let inner_wids = face.inner_wires().to_vec();
        let mut inner_edges_list = Vec::new();
        for &iw in &inner_wids {
            if let Ok(w) = topo.wire(iw) {
                inner_edges_list.push(
                    w.edges()
                        .iter()
                        .map(|oe| (oe.edge(), oe.is_forward()))
                        .collect::<Vec<_>>(),
                );
            }
        }
        (surface, is_reversed, outer_edges, inner_edges_list)
    };

    let has_multi_split = outer_edges
        .iter()
        .chain(inner_edges_list.iter().flatten())
        .any(|(eid, _)| {
            non_degenerate_image_count(topo, *eid, edge_images) > 1 && expands(topo, *eid)
        });

    if !has_multi_split {
        return None;
    }

    let new_outer_oes: Vec<OrientedEdge> = outer_edges
        .iter()
        .flat_map(|&(eid, fwd)| expand_edge(topo, eid, fwd, edge_images, &expands))
        .collect();
    let new_outer = Wire::new(new_outer_oes, true).ok()?;
    let new_outer_id = topo.add_wire(new_outer);

    let mut new_inner_ids = Vec::new();
    for inner_edges in &inner_edges_list {
        let oes: Vec<OrientedEdge> = inner_edges
            .iter()
            .flat_map(|&(eid, fwd)| expand_edge(topo, eid, fwd, edge_images, &expands))
            .collect();
        if let Ok(w) = Wire::new(oes, true) {
            new_inner_ids.push(topo.add_wire(w));
        } else {
            // Inner wire reconstruction failed — fall back to the
            // original face to avoid silently dropping holes.
            log::warn!(
                "rebuild_face_with_edge_images: inner wire failed for \
                 face {face_id:?}, keeping original"
            );
            return None;
        }
    }

    let mut new_face = Face::new(new_outer_id, new_inner_ids, surface);
    if is_reversed {
        new_face.set_reversed(true);
    }
    let new_fid = topo.add_face(new_face);
    log::debug!("rebuild_face_with_edge_images: face {face_id:?} → {new_fid:?}");
    Some(new_fid)
}

/// Whether an edge is replaced by its split images in a face no section
/// crosses: an open edge's images chain from its start to its end whatever
/// its curve. A closed curve's wrap its seam and stay whole here; a closed
/// B-spline's are taken where a face across it has them
/// ([`share_split_rims`]).
fn expands(topo: &Topology, eid: EdgeId) -> bool {
    topo.edge(eid).is_ok_and(|e| {
        matches!(e.curve(), brepkit_topology::edge::EdgeCurve::Line) || e.start() != e.end()
    })
}

/// Gives each face still holding a closed B-spline rim whole the rim's
/// pieces, where another face was cut across the rim and holds one of them.
/// A rim cut by no face stays whole on both sides, whatever vertices lie on
/// it. Two pieces share both their ends, and are left.
fn share_split_rims<S: BuildHasher>(
    topo: &mut Topology,
    sub_faces: &mut [SubFace],
    edge_images: &HashMap<EdgeId, Vec<EdgeId>, S>,
) {
    let edges_of = |topo: &Topology, face: FaceId| -> Vec<EdgeId> {
        topo.face(face).map_or_else(
            |_| Vec::new(),
            |f| {
                std::iter::once(f.outer_wire())
                    .chain(f.inner_wires().iter().copied())
                    .filter_map(|w| topo.wire(w).ok())
                    .flat_map(|w| w.edges().iter().map(OrientedEdge::edge))
                    .collect()
            },
        )
    };
    let ends = |topo: &Topology, id: EdgeId| -> Option<(Point3, Point3)> {
        let e = topo.edge(id).ok()?;
        let (a, b) = (topo.vertex(e.start()).ok()?, topo.vertex(e.end()).ok()?);
        Some((a.point(), b.point()))
    };
    let mut rims: Vec<EdgeId> = edge_images
        .keys()
        .copied()
        .filter(|&rim| {
            topo.edge(rim).is_ok_and(|e| {
                matches!(e.curve(), EdgeCurve::NurbsCurve(_)) && e.start() == e.end()
            }) && non_degenerate_image_count(topo, rim, edge_images) > 2
        })
        .collect();
    if rims.is_empty() {
        return;
    }
    rims.sort_unstable();
    let held: Vec<Vec<EdgeId>> = sub_faces
        .iter()
        .map(|sf| edges_of(topo, sf.face_id))
        .collect();
    for rim in rims {
        let Some(pieces) = edge_images.get(&rim) else {
            continue;
        };
        let in_pieces = held.iter().flatten().any(|&edge| {
            pieces.iter().any(|&piece| {
                if is_degenerate_image(topo, piece) {
                    return false;
                }
                if piece == edge {
                    return true;
                }
                let (Some((a, b)), Some((c, d))) = (ends(topo, piece), ends(topo, edge)) else {
                    return false;
                };
                let near = |p: Point3, q: Point3| (p - q).length() <= 1e-6;
                ((near(a, c) && near(b, d)) || (near(a, d) && near(b, c)))
                    && topo
                        .edge(piece)
                        .is_ok_and(|e| cb_edge_runs_along(topo, e.curve(), a, b, edge))
            })
        });
        if !in_pieces {
            continue;
        }
        for (sub, edges) in sub_faces.iter_mut().zip(&held) {
            // A face split elsewhere holds its own copy of the whole rim.
            let whole: Vec<EdgeId> = edges
                .iter()
                .copied()
                .filter(|&edge| edge == rim || is_copy_of_rim(topo, edge, rim))
                .collect();
            if whole.is_empty() {
                continue;
            }
            let images: HashMap<EdgeId, Vec<EdgeId>> =
                whole.into_iter().map(|e| (e, pieces.clone())).collect();
            if let Some(face) = rebuild_face_expanding(topo, sub.face_id, &images, |_, _| true) {
                sub.face_id = face;
            }
        }
    }
}

/// Whether `edge` is closed at the vertex of the closed B-spline `rim`, on
/// the same curve.
fn is_copy_of_rim(topo: &Topology, edge: EdgeId, rim: EdgeId) -> bool {
    let (Ok(e), Ok(r)) = (topo.edge(edge), topo.edge(rim)) else {
        return false;
    };
    let (EdgeCurve::NurbsCurve(a), EdgeCurve::NurbsCurve(b)) = (e.curve(), r.curve()) else {
        return false;
    };
    let at = |v| topo.vertex(v).map(brepkit_topology::vertex::Vertex::point);
    let (Ok(p), Ok(q)) = (at(e.start()), at(r.start())) else {
        return false;
    };
    e.start() == e.end()
        && (p - q).length() <= 1e-6
        && a.degree() == b.degree()
        && a.knots() == b.knots()
        && a.weights() == b.weights()
        && a.control_points() == b.control_points()
}

/// True when an image edge collapses to a point (shared start/end vertex).
///
/// Phase EF intersects each edge against the INFINITE plane of every face,
/// so a split point landing on an edge's own endpoint yields a zero-length
/// stub image. Propagating that stub into a rebuilt wire corrupts the face
/// and produces free edges, so such images must be discarded.
fn is_degenerate_image(topo: &Topology, img: EdgeId) -> bool {
    topo.edge(img).is_ok_and(|e| e.start() == e.end())
}

/// Count of an edge's split images that are not zero-length stubs.
fn non_degenerate_image_count<S: BuildHasher>(
    topo: &Topology,
    eid: EdgeId,
    edge_images: &HashMap<EdgeId, Vec<EdgeId>, S>,
) -> usize {
    edge_images.get(&eid).map_or(0, |imgs| {
        imgs.iter()
            .filter(|&&img| !is_degenerate_image(topo, img))
            .count()
    })
}

/// Expand a single edge into its multi-split image edges, chained from the
/// edge's start: only edges `expands` takes, with 2+ non-degenerate
/// children; everything else (including edges whose only extra images are
/// zero-length stubs) stays as-is.
fn expand_edge<S: BuildHasher>(
    topo: &Topology,
    eid: EdgeId,
    fwd: bool,
    edge_images: &HashMap<EdgeId, Vec<EdgeId>, S>,
    expands: impl Fn(&Topology, EdgeId) -> bool,
) -> Vec<OrientedEdge> {
    if !expands(topo, eid) {
        return vec![OrientedEdge::new(eid, fwd)];
    }
    let real_imgs: Vec<EdgeId> = match edge_images.get(&eid) {
        Some(imgs) => imgs
            .iter()
            .copied()
            .filter(|&img| !is_degenerate_image(topo, img))
            .collect(),
        None => return vec![OrientedEdge::new(eid, fwd)],
    };
    if real_imgs.len() < 2 {
        return vec![OrientedEdge::new(eid, fwd)];
    }
    // Orient each image by endpoint chaining instead of assuming it is minted
    // in the parent's direction: a CommonBlock split_edge is shared with the
    // coincident partner solid and keeps THAT solid's direction, so a parent
    // whose common span runs opposite gets a backwards sub-edge (unclosed
    // wire + same-direction shared edges on the #1538 deep-cutout pocket).
    let ends = |id: EdgeId| -> Option<(Point3, Point3)> {
        let e = topo.edge(id).ok()?;
        Some((
            topo.vertex(e.start()).ok()?.point(),
            topo.vertex(e.end()).ok()?.point(),
        ))
    };
    let Some((p_start, p_end)) = ends(eid) else {
        return vec![OrientedEdge::new(eid, fwd)];
    };
    let mut cursor = if fwd { p_start } else { p_end };
    let ordered: Vec<EdgeId> = if fwd {
        real_imgs
    } else {
        real_imgs.into_iter().rev().collect()
    };
    // The images need not come in walk order (a curve stored against its
    // edge sorts its pieces by its own parameter): take next the one that
    // touches the cursor.
    let mut left = ordered;
    let mut out = Vec::with_capacity(left.len());
    while !left.is_empty() {
        let mut best: Option<(f64, usize, bool, Point3)> = None;
        for (k, &img) in left.iter().enumerate() {
            let Some((s, e)) = ends(img) else { continue };
            for (gap, img_fwd, next) in [
                ((s - cursor).length_squared(), true, e),
                ((e - cursor).length_squared(), false, s),
            ] {
                if best.is_none_or(|b| gap < b.0) {
                    best = Some((gap, k, img_fwd, next));
                }
            }
        }
        let Some((_, k, img_fwd, next)) = best else {
            out.extend(
                std::mem::take(&mut left)
                    .into_iter()
                    .map(|img| OrientedEdge::new(img, fwd)),
            );
            break;
        };
        out.push(OrientedEdge::new(left.remove(k), img_fwd));
        cursor = next;
    }
    out
}

/// Whether `cb_edge` runs where an edge on `curve` from `start` to `end`
/// does. The CommonBlock map is keyed by endpoint pair alone, and a chord
/// shares both ends with the arc it subtends (a mesh polygon's edge on a
/// cone's rim circle), as do two different arcs: substituting it would trace
/// the face along the other curve. The two must be proved one curve, within
/// the band the copies of one edge keep, along their whole length.
fn cb_edge_runs_along(
    topo: &Topology,
    curve: &EdgeCurve,
    start: Point3,
    end: Point3,
    cb_edge: EdgeId,
) -> bool {
    let Ok(cb) = topo.edge(cb_edge) else {
        return false;
    };
    let (Ok(cs), Ok(ce)) = (topo.vertex(cb.start()), topo.vertex(cb.end())) else {
        return false;
    };
    let band = 1e-4_f64.max(1e-4 * (end - start).length());
    super::face_splitter::curves_one_curve(
        (curve, start, end),
        (cb.curve(), cs.point(), ce.point()),
        band,
    )
}

/// The CommonBlock edge among `candidates` that the edge `(curve, start,
/// end)` takes: the first that runs where it does
/// ([`cb_edge_runs_along`]), `own` among them, so all the edges of one
/// bucket take the same one; `None` where that first is `own`, which the
/// edge already is.
fn cb_edge_for(
    topo: &Topology,
    candidates: Option<&Vec<EdgeId>>,
    (curve, start, end): (&EdgeCurve, Point3, Point3),
    own: EdgeId,
) -> Option<EdgeId> {
    candidates?
        .iter()
        .copied()
        .find(|&cb| cb == own || cb_edge_runs_along(topo, curve, start, end, cb))
        .filter(|&cb| cb != own)
}

/// Rebuild an unsplit face replacing boundary edges with CommonBlock shared edges.
///
/// For each boundary edge of the face, checks if its PaveBlock belongs to a
/// CommonBlock. If so, replaces the edge with the CB's `split_edge`. This
/// ensures that unsplit faces from different solids share edge entities at
/// their common boundaries.
///
/// Returns `Some(new_face_id)` if any edges were replaced, `None` if unchanged.
/// Falls back to `None` (keeping the original face) if any wire rebuild fails.
#[allow(clippy::too_many_lines)]
fn rebuild_face_with_cb_edges(
    topo: &mut Topology,
    face_id: FaceId,
    cb_qpair_edges: &HashMap<CbEdgeKey, Vec<brepkit_topology::edge::EdgeId>>,
    vv_vertex_seed: &std::collections::BTreeMap<
        (i64, i64, i64),
        brepkit_topology::vertex::VertexId,
    >,
    _tol: Tolerance,
) -> Option<FaceId> {
    if cb_qpair_edges.is_empty() && vv_vertex_seed.is_empty() {
        return None;
    }

    let face = topo.face(face_id).ok()?;
    let surface = face.surface().clone();
    let is_reversed = face.is_reversed();
    let outer_wid = face.outer_wire();
    let inner_wids: Vec<_> = face.inner_wires().to_vec();

    // Use VERTEX_DEDUP_SCALE consistently for all position lookups —
    // both VV vertex seed and CB edge matching.
    let scale = VERTEX_DEDUP_SCALE;
    let qpt = |p: brepkit_math::vec::Point3| -> (i64, i64, i64) {
        (
            (p.x() * scale).round() as i64,
            (p.y() * scale).round() as i64,
            (p.z() * scale).round() as i64,
        )
    };

    // Check if any edge needs replacement (CB edge or vertex canonicalization).
    // Uses a block scope so the immutable borrow of `topo` is released before
    // the mutable `remap_wire` closure below.
    let any_replaced = {
        let check_wire = |wid: brepkit_topology::wire::WireId| -> bool {
            let Ok(wire) = topo.wire(wid) else {
                return false;
            };
            for oe in wire.edges() {
                let Ok(edge) = topo.edge(oe.edge()) else {
                    continue;
                };
                let Ok(sv) = topo.vertex(edge.start()) else {
                    continue;
                };
                let Ok(ev) = topo.vertex(edge.end()) else {
                    continue;
                };
                let qs = qpt(sv.point());
                let qe = qpt(ev.point());
                let key = if qs <= qe { (qs, qe) } else { (qe, qs) };
                if cb_edge_for(
                    topo,
                    cb_qpair_edges.get(&key),
                    (edge.curve(), sv.point(), ev.point()),
                    oe.edge(),
                )
                .is_some()
                {
                    return true;
                }
                if vv_vertex_seed
                    .get(&qs)
                    .is_some_and(|&vid| vid != edge.start())
                {
                    return true;
                }
                if vv_vertex_seed
                    .get(&qe)
                    .is_some_and(|&vid| vid != edge.end())
                {
                    return true;
                }
            }
            false
        };
        let mut found = check_wire(outer_wid);
        if !found {
            for &iw in &inner_wids {
                if check_wire(iw) {
                    found = true;
                    break;
                }
            }
        }
        found
    };

    if !any_replaced {
        return None;
    }

    // Rebuild wires with CB edge replacements + vertex canonicalization.
    // For each edge: (1) if it matches a CB, use the CB's shared edge.
    // (2) Otherwise, if its start or end vertex has a canonical VV vertex
    //     at the same position, create a new edge with the canonical vertex.
    // This ensures ALL boundary edges share canonical vertices, not just
    // CB-matched edges.
    let remap_wire = |topo: &mut Topology,
                      wid: brepkit_topology::wire::WireId|
     -> Option<brepkit_topology::wire::WireId> {
        // Snapshot wire data (snapshot-then-allocate pattern)
        let wire = topo.wire(wid).ok()?;
        let snap: Vec<_> = wire
            .edges()
            .iter()
            .map(|oe| {
                let edge = topo.edge(oe.edge()).ok();
                let (start_vid, end_vid, start_q, end_q, curve) = if let Some(e) = edge {
                    let sv = topo
                        .vertex(e.start())
                        .ok()
                        .map(brepkit_topology::vertex::Vertex::point);
                    let ev = topo
                        .vertex(e.end())
                        .ok()
                        .map(brepkit_topology::vertex::Vertex::point);
                    let qs = sv.map(&qpt);
                    let qe = ev.map(&qpt);
                    (
                        Some(e.start()),
                        Some(e.end()),
                        qs,
                        qe,
                        Some(e.curve().clone()),
                    )
                } else {
                    (None, None, None, None, None)
                };
                (
                    oe.edge(),
                    oe.is_forward(),
                    start_vid,
                    end_vid,
                    start_q,
                    end_q,
                    curve,
                )
            })
            .collect();

        // Pre-lookup CB edge start positions (needed for orientation)
        let cb_start_qs: HashMap<brepkit_topology::edge::EdgeId, (i64, i64, i64)> = {
            let mut m = HashMap::new();
            for &eid in cb_qpair_edges.values().flatten() {
                if let Ok(e) = topo.edge(eid)
                    && let Ok(v) = topo.vertex(e.start())
                {
                    m.insert(eid, qpt(v.point()));
                }
            }
            m
        };

        // Allocate new edges where needed
        let mut oes = Vec::with_capacity(snap.len());
        for (eid, fwd, start_vid, end_vid, start_q, end_q, curve) in snap {
            let (Some(sv), Some(ev), Some(qs), Some(qe)) = (start_vid, end_vid, start_q, end_q)
            else {
                oes.push(OrientedEdge::new(eid, fwd));
                continue;
            };

            // (1) CB edge replacement
            let key = if qs <= qe { (qs, qe) } else { (qe, qs) };
            let shared = curve.as_ref().and_then(|c| {
                let (Ok(a), Ok(b)) = (topo.vertex(sv), topo.vertex(ev)) else {
                    return None;
                };
                cb_edge_for(
                    topo,
                    cb_qpair_edges.get(&key),
                    (c, a.point(), b.point()),
                    eid,
                )
            });
            if let Some(cb_edge) = shared {
                let new_fwd = if qs == qe {
                    // Closed rim replaced by the CB circle: endpoints cannot
                    // orient it (start == end makes the position test read
                    // "same start" for either traversal), and the CB curve
                    // can parameterize opposite the original rim (the #1538
                    // pocket ring: a kept wall's own rim vs the section
                    // circle). Compare tangents at the shared point and carry
                    // the original traversal across the direction map.
                    let same_dir = (|| {
                        let orig_curve = curve.as_ref()?;
                        let at = topo.vertex(sv).ok()?.point();
                        let cbe = topo.edge(cb_edge).ok()?;
                        closed_curves_same_direction(orig_curve, cbe.curve(), at)
                    })()
                    .unwrap_or(true);
                    if same_dir { fwd } else { !fwd }
                } else {
                    let oriented_start_q = if fwd { qs } else { qe };
                    // If we can't look up the CB edge's start position,
                    // preserve the original orientation rather than
                    // guessing `false`.
                    cb_start_qs
                        .get(&cb_edge)
                        .map_or(fwd, |&cs| cs == oriented_start_q)
                };
                oes.push(OrientedEdge::new(cb_edge, new_fwd));
                continue;
            }

            // (2) Vertex canonicalization via VV seed
            let canon_start = vv_vertex_seed.get(&qs).copied().filter(|&vid| vid != sv);
            let canon_end = vv_vertex_seed.get(&qe).copied().filter(|&vid| vid != ev);
            if let (true, Some(curve)) = (canon_start.is_some() || canon_end.is_some(), curve) {
                let new_s = canon_start.unwrap_or(sv);
                let new_e = canon_end.unwrap_or(ev);
                let new_edge = Edge::new(new_s, new_e, curve);
                let new_eid = topo.add_edge(new_edge);
                oes.push(OrientedEdge::new(new_eid, fwd));
                continue;
            }

            oes.push(OrientedEdge::new(eid, fwd));
        }
        let new_wire = Wire::new(oes, true).ok()?;
        Some(topo.add_wire(new_wire))
    };

    let new_outer = remap_wire(topo, outer_wid)?;
    let mut new_inner_ids = Vec::new();
    for &iw in &inner_wids {
        // If remapping fails, keep the original inner wire rather than
        // silently dropping it (which would remove a hole from the face).
        new_inner_ids.push(remap_wire(topo, iw).unwrap_or(iw));
    }

    let mut new_face = Face::new(new_outer, new_inner_ids, surface);
    if is_reversed {
        new_face.set_reversed(true);
    }
    let new_fid = topo.add_face(new_face);
    log::debug!(
        "rebuild_face_with_cb_edges: face {face_id:?} → {new_fid:?} (replaced CB boundary edges)"
    );
    Some(new_fid)
}

/// Source of a section edge — either a complete intersection curve or
/// an individual PaveBlock (for IN edges that don't belong to a curve).
enum SectionSource {
    /// Complete intersection curve — use the curve's geometry, not individual PBs.
    Curve(usize),
    /// Individual PaveBlock. The optional face is the OPPOSING FF face that the
    /// same intersection line bounds; a Line section is clipped to it as well as
    /// to this face, so a wide face (e.g. a box cap) does not extend the section
    /// past where the narrow opposing face (e.g. a notch tool's front) actually
    /// is. `None` for IN edges from EF, which have no single opposing face.
    PaveBlock(PaveBlockId, Option<FaceId>),
}

/// Tolerance on `|t_range| - 2π` for treating a circle edge as a full circle.
/// Angular (radian) comparison on a parameter span.
const FULL_CIRCLE_T_TOL: f64 = 1e-9;

/// Minimum 3D length for a seam Line edge to count as non-degenerate.
const SEAM_DEGENERATE_TOL: f64 = 1e-10;

/// Radial/planar tolerance for accepting the seam point as lying on the
/// circle. Looser than the linear default (1e-7) because the anchor is built
/// from two `project_point` + `evaluate` round-trips whose float error
/// accumulates; tightening it would spuriously reject valid anchors.
const SEAM_ON_CIRCLE_TOL: f64 = 1e-6;

/// A closed section curve's seam point, and for a closed NURBS loop the
/// curve re-parameterized to start there (a circle is re-anchored in place).
/// A loop that also crosses the seam of a periodic face it does not wind (a
/// bore's hole in a tube's wall, straddling the wall's seam) is cut into
/// `pieces` at those crossings, so every face it bounds shares the vertices
/// the wall's notched seam needs. For a window of a closed loop, `anchor` is
/// the window's start and `pieces` are the window cut at its own crossings.
struct SeamAnchor {
    anchor: Point3,
    rotated: Option<brepkit_math::nurbs::curve::NurbsCurve>,
    pieces: Vec<(EdgeCurve, Point3, Point3)>,
}

/// Compute seam-anchored start points for closed intersection curves.
///
/// For each full-circle FF curve whose face pair includes a u-periodic
/// surface (cylinder/cone) with a seam Line edge, returns the point on the
/// circle at the seam's u parameter; for each closed NURBS curve that winds
/// such a surface's period once, the point where it crosses the seam and the
/// curve re-parameterized to start there; for a window of a closed NURBS
/// loop or an open NURBS section, the curve cut at the seam crossings inside
/// it. Keyed by the curve's arena index.
fn compute_seam_anchors(topo: &Topology, arena: &GfaArena) -> BTreeMap<usize, SeamAnchor> {
    use std::f64::consts::TAU;

    let mut anchors = BTreeMap::new();
    for (idx, curve_ds) in arena.curves.iter().enumerate() {
        if let EdgeCurve::NurbsCurve(nurbs) = &curve_ds.curve {
            let faces = [curve_ds.face_a, curve_ds.face_b];
            let (d0, d1) = nurbs.domain();
            let (w0, w1) = curve_ds.t_range;
            let open = (nurbs.evaluate(d0) - nurbs.evaluate(d1)).length() > SEAM_ON_CIRCLE_TOL;
            if open || w1 - w0 < (d1 - d0) * (1.0 - 1e-9) {
                if let Some(seam) = cut_window_at_seams(topo, arena, idx, nurbs) {
                    anchors.insert(idx, seam);
                }
                continue;
            }
            if loop_meets_a_sibling_twice(arena, idx, nurbs) {
                continue;
            }
            let winding = faces.iter().find_map(|&fid| {
                let face = topo.face(fid).ok()?;
                seam_anchor_on_winding_loop(topo, face, nurbs)
            });
            let mut crossings: Vec<f64> = faces
                .iter()
                .filter_map(|&fid| topo.face(fid).ok())
                .flat_map(|face| seam_crossings_of_contractible_loop(topo, face, nurbs))
                .collect();
            crossings.sort_by(f64::total_cmp);
            if let Some(seam) = anchor_and_cut_loop(nurbs, winding, &crossings) {
                anchors.insert(idx, seam);
            }
            continue;
        }
        let EdgeCurve::Circle(circle) = &curve_ds.curve else {
            continue;
        };
        let (t0, t1) = curve_ds.t_range;
        if ((t1 - t0).abs() - TAU).abs() > FULL_CIRCLE_T_TOL {
            continue;
        }
        for fid in [curve_ds.face_a, curve_ds.face_b] {
            let Ok(face) = topo.face(fid) else { continue };
            let surface = face.surface();
            if !matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) {
                continue;
            }
            let Some(anchor) = seam_anchor_on_circle(topo, face, circle) else {
                continue;
            };
            let pieces = arcs_at_coincident_rim_vertices(topo, arena, curve_ds, circle, anchor);
            anchors.insert(
                idx,
                SeamAnchor {
                    anchor,
                    rotated: None,
                    pieces,
                },
            );
            break;
        }
    }
    anchors
}

/// Whether a whole ring's only section is one closed loop winding around the
/// ring or its tube: the surface stays in one piece on either side of it.
fn lone_loop_around_ring(topo: &Topology, face_id: FaceId, sections: &[SectionEdge]) -> bool {
    use std::f64::consts::{PI, TAU};
    const STEPS: u32 = 64;
    let [section] = sections else {
        return false;
    };
    let Some(torus) = super::whole_ring(topo, face_id) else {
        return false;
    };
    let (t0, t1) = section
        .curve_3d
        .domain_with_endpoints(section.start, section.end);
    let at = |k: u32| {
        let t = (t1 - t0).madd(f64::from(k) / f64::from(STEPS), t0);
        torus.project_point(
            section
                .curve_3d
                .evaluate_with_endpoints(t, section.start, section.end),
        )
    };
    let wrap = |d: f64| (d + PI).rem_euclid(TAU) - PI;
    let (mut turned_u, mut turned_v) = (0.0, 0.0);
    let (mut u, mut v) = at(0);
    for k in 1..=STEPS {
        let (next_u, next_v) = at(k);
        turned_u += wrap(next_u - u);
        turned_v += wrap(next_v - v);
        (u, v) = (next_u, next_v);
    }
    f64::abs(turned_u) > PI || f64::abs(turned_v) > PI
}

/// The u of `face`'s seam: the start of its first non-degenerate Line edge.
fn face_seam_u(topo: &Topology, face: &Face) -> Option<f64> {
    let wire = topo.wire(face.outer_wire()).ok()?;
    for oe in wire.edges() {
        let Ok(edge) = topo.edge(oe.edge()) else {
            continue;
        };
        if matches!(edge.curve(), EdgeCurve::Line) {
            let sp = topo.vertex(edge.start()).ok()?.point();
            let ep = topo.vertex(edge.end()).ok()?.point();
            if (sp - ep).length() > SEAM_DEGENERATE_TOL {
                return face.surface().project_point(sp).map(|(u, _)| u);
            }
        }
    }
    None
}

/// A closed NURBS section that winds `face`'s periodic u once (a bore's
/// entry loop on the bore's wall): the point where it crosses the face's
/// seam, and the curve re-parameterized to start there, so the band splitter
/// finds its seam vertex on every face the curve bounds.
fn seam_anchor_on_winding_loop(
    topo: &Topology,
    face: &Face,
    nurbs: &brepkit_math::nurbs::curve::NurbsCurve,
) -> Option<(Point3, f64)> {
    const SAMPLES: u32 = 64;
    let surface = face.surface();
    // A cylinder's or cone's angle, or a NURBS tube's `u` closed over its
    // knot span.
    let period = match surface {
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_) => std::f64::consts::TAU,
        FaceSurface::Nurbs(n) if n.is_periodic_u() => {
            let (u0, u1) = n.domain_u();
            u1 - u0
        }
        _ => return None,
    };
    let half = 0.5 * period;
    let (t0, t1) = nurbs.domain();
    if (nurbs.evaluate(t0) - nurbs.evaluate(t1)).length() > SEAM_ON_CIRCLE_TOL {
        return None;
    }
    let seam_u = face_seam_u(topo, face)?;
    let wrap = |d: f64| (d + half).rem_euclid(period) - half;
    let delta = |t: f64| {
        surface
            .project_point(nurbs.evaluate(t))
            .map(|(u, _)| wrap(u - seam_u))
    };
    let param = |k: u32| t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES);
    let samples = (0..=SAMPLES)
        .map(|k| delta(param(k)))
        .collect::<Option<Vec<f64>>>()?;
    let mut winding = 0.0;
    let mut crossing = None;
    for k in 1..=SAMPLES {
        let (prev, d) = (samples[k as usize - 1], samples[k as usize]);
        winding += wrap(d - prev);
        // A crossing exactly at a sample reads zero there: it belongs to the
        // step that reaches it, when the loop goes on to the other side (the
        // next sample; the loop's last sample is its first).
        let crosses = if d == 0.0 {
            prev * samples[if k == SAMPLES { 1 } else { k as usize + 1 }] < 0.0
        } else {
            prev * d < 0.0
        };
        if crossing.is_none() && crosses && (prev - d).abs() < half {
            crossing = Some((param(k - 1), param(k), prev));
        }
    }
    if (winding.abs() - period).abs() > 0.5 * period / std::f64::consts::TAU {
        return None;
    }
    let (mut lo, mut hi, d_lo) = crossing?;
    for _ in 0..60 {
        let tm = 0.5 * (lo + hi);
        if (delta(tm)? > 0.0) == (d_lo > 0.0) {
            lo = tm;
        } else {
            hi = tm;
        }
    }
    let t_seam = 0.5 * (lo + hi);
    Some((nurbs.evaluate(t_seam), t_seam))
}

/// Whether another closed NURBS section of the same face pair comes within
/// a tenth of this closed loop's extent along two separate stretches of it.
/// Equal crossing cylinders meet along two loops that touch at two rulings
/// (the lens fuse's self-touching seam), which split the band between them
/// in two; those stay unanchored and uncut, for the internal-loops path. A
/// bore's entry and exit loops lie a tube's chord apart, and a rod whose
/// side touches a wall leaves loops that meet at one point: the band
/// between them stays whole, and they are anchored like any other.
fn loop_meets_a_sibling_twice(
    arena: &GfaArena,
    idx: usize,
    nurbs: &brepkit_math::nurbs::curve::NurbsCurve,
) -> bool {
    const SAMPLES: u32 = 64;
    let samples = |curve: &brepkit_math::nurbs::curve::NurbsCurve| -> Vec<Point3> {
        let (t0, t1) = curve.domain();
        (0..SAMPLES)
            .map(|k| curve.evaluate(t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES)))
            .collect()
    };
    let (t0, t1) = nurbs.domain();
    if (nurbs.evaluate(t0) - nurbs.evaluate(t1)).length() > SEAM_ON_CIRCLE_TOL {
        return false;
    }
    let own = samples(nurbs);
    let extent = own
        .iter()
        .flat_map(|p| own.iter().map(move |q| (*p - *q).length()))
        .fold(0.0, f64::max);
    let this = &arena.curves[idx];
    arena.curves.iter().enumerate().any(|(other_idx, other)| {
        let same_pair = (other.face_a == this.face_a && other.face_b == this.face_b)
            || (other.face_a == this.face_b && other.face_b == this.face_a);
        let EdgeCurve::NurbsCurve(other_nurbs) = &other.curve else {
            return false;
        };
        if other_idx == idx || !same_pair {
            return false;
        }
        let theirs = samples(other_nurbs);
        let near: Vec<bool> = own
            .iter()
            .map(|p| theirs.iter().any(|q| (*p - *q).length() < 0.1 * extent))
            .collect();
        let stretches = (0..near.len())
            .filter(|&k| near[k] && !near[(k + near.len() - 1) % near.len()])
            .count();
        stretches >= 2
    })
}

/// Whether a closed curve winds once around the axis of `face`'s cylinder
/// or cone, read from its angle about the axis alone, so a curve that
/// starts on the seam counts like any other.
fn winds_once(face: &Face, nurbs: &brepkit_math::nurbs::curve::NurbsCurve) -> bool {
    use std::f64::consts::{PI, TAU};
    const SAMPLES: u32 = 64;
    let surface = face.surface();
    if !matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) {
        return false;
    }
    let (t0, t1) = nurbs.domain();
    let Some(angles) = (0..=SAMPLES)
        .map(|k| {
            let t = (t1 - t0).madd(f64::from(k) / f64::from(SAMPLES), t0);
            surface.project_point(nurbs.evaluate(t)).map(|(u, _)| u)
        })
        .collect::<Option<Vec<f64>>>()
    else {
        return false;
    };
    let winding: f64 = angles
        .windows(2)
        .map(|w| (w[1] - w[0] + PI).rem_euclid(TAU) - PI)
        .sum();
    (winding.abs() - TAU).abs() <= 0.5
}

/// A face whose seam runs through the point where two closed sections of
/// one face pair meet, both winding the face: the two halves of a curve
/// crossing itself there (a rod whose side touches a wall, the rod's seam on
/// the touching ruling). Both would be anchored at that one seam point and
/// pinch the band between them to it, which the band splitter does not lay
/// out.
fn seam_through_a_crossing(topo: &Topology, arena: &GfaArena) -> Option<FaceId> {
    let closed_start = |curve: &EdgeCurve| -> Option<Point3> {
        let EdgeCurve::NurbsCurve(nurbs) = curve else {
            return None;
        };
        let (t0, t1) = nurbs.domain();
        let start = nurbs.evaluate(t0);
        ((start - nurbs.evaluate(t1)).length() <= SEAM_ON_CIRCLE_TOL).then_some(start)
    };
    for (idx, this) in arena.curves.iter().enumerate() {
        let (EdgeCurve::NurbsCurve(nurbs), Some(start)) = (&this.curve, closed_start(&this.curve))
        else {
            continue;
        };
        let shared = arena.curves.iter().enumerate().any(|(other_idx, other)| {
            let same_pair = (other.face_a == this.face_a && other.face_b == this.face_b)
                || (other.face_a == this.face_b && other.face_b == this.face_a);
            other_idx != idx
                && same_pair
                && closed_start(&other.curve)
                    .is_some_and(|p| (p - start).length() <= SEAM_ON_CIRCLE_TOL)
        });
        if !shared {
            continue;
        }
        for fid in [this.face_a, this.face_b] {
            let Ok(face) = topo.face(fid) else { continue };
            let Some(seam_u) = face_seam_u(topo, face) else {
                continue;
            };
            let on_seam = face.surface().project_point(start).is_some_and(|(_, v)| {
                face.surface()
                    .evaluate(seam_u, v)
                    .is_some_and(|p| (p - start).length() <= SEAM_ON_CIRCLE_TOL)
            });
            if on_seam && winds_once(face, nurbs) {
                return Some(fid);
            }
        }
    }
    None
}

/// The parameters where a closed NURBS section crosses `face`'s seam
/// meridian while winding the face's period zero times: a hole in the face
/// that straddles its seam. Empty for a winding loop or one clear of the
/// seam.
fn seam_crossings_of_contractible_loop(
    topo: &Topology,
    face: &Face,
    nurbs: &brepkit_math::nurbs::curve::NurbsCurve,
) -> Vec<f64> {
    use std::f64::consts::{PI, TAU};
    const SAMPLES: u32 = 64;
    let surface = face.surface();
    if !matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) {
        return Vec::new();
    }
    let (t0, t1) = nurbs.domain();
    if (nurbs.evaluate(t0) - nurbs.evaluate(t1)).length() > SEAM_ON_CIRCLE_TOL {
        return Vec::new();
    }
    let Some(seam_u) = face_seam_u(topo, face) else {
        return Vec::new();
    };
    let wrap = |d: f64| (d + PI).rem_euclid(TAU) - PI;
    let delta = |t: f64| {
        surface
            .project_point(nurbs.evaluate(t))
            .map(|(u, _)| wrap(u - seam_u))
    };
    let param = |k: f64| t0 + (t1 - t0) * k / f64::from(SAMPLES);
    let fold = |t: f64| {
        if t < t0 || t >= t1 {
            t0 + (t - t0).rem_euclid(t1 - t0)
        } else {
            t
        }
    };
    // A sample within the tolerance of the seam meridian is snapped to the
    // seam: its angle is float noise of either sign. A loop that starts on
    // the seam reads alike at both ends of its domain, so the noise there
    // would drop the crossing at its start or count it twice.
    let read = |t: f64| {
        let p = nurbs.evaluate(t);
        let (u, v) = surface.project_point(p)?;
        let snapped = surface
            .evaluate(seam_u, v)
            .is_some_and(|q| (q - p).length() <= SEAM_ON_CIRCLE_TOL);
        Some((wrap(u - seam_u), snapped))
    };
    let Some(reads) = (0..=SAMPLES)
        .map(|k| read(param(f64::from(k))))
        .collect::<Option<Vec<(f64, bool)>>>()
    else {
        return Vec::new();
    };
    let raw: Vec<f64> = reads.iter().map(|&(d, _)| d).collect();
    let snapped: Vec<bool> = reads.iter().map(|&(_, s)| s).collect();
    let level: Vec<f64> = reads
        .iter()
        .map(|&(d, s)| if s { 0.0 } else { d })
        .collect();
    let winding: f64 = level.windows(2).map(|w| wrap(w[1] - w[0])).sum();
    if winding.abs() > 0.5 {
        return Vec::new();
    }
    // The loop's samples form a ring of `SAMPLES`: its last sample is its
    // first. `side` is the sign of the raw angle that the root leaves behind.
    let n = SAMPLES as usize;
    let root = |from: f64, to: f64, side: f64| {
        let (mut lo, mut hi) = (from, to);
        for _ in 0..60 {
            let tm = 0.5 * (lo + hi);
            match delta(fold(tm)) {
                Some(dm) if (dm > 0.0) == (side > 0.0) => lo = tm,
                Some(_) => hi = tm,
                None => break,
            }
        }
        fold(0.5 * (lo + hi))
    };
    let mut crossings = Vec::new();
    for k in 0..n {
        let next = (k + 1) % n;
        let (prev, d) = (level[k], level[next]);
        if !snapped[k] && !snapped[next] && prev * d < 0.0 && (prev - d).abs() < PI {
            let from = k as f64;
            crossings.push(root(param(from), param(from + 1.0), prev));
        }
    }
    // A run of snapped samples is one crossing when the loop leaves it on the
    // other side from where it came. The root lies where the raw angle first
    // changes sign along the run, found on the step that holds the change; a
    // run at the ring's seam gives a step that starts before the domain.
    for first in 0..n {
        if !snapped[first] || snapped[(first + n - 1) % n] {
            continue;
        }
        let len = (0..n).take_while(|&i| snapped[(first + i) % n]).count();
        let (before, after) = (level[(first + n - 1) % n], level[(first + len) % n]);
        if before * after >= 0.0 || (before - after).abs() >= PI {
            continue;
        }
        let across =
            (1..=len + 1).find(|&m| (raw[(first + m + n - 1) % n] > 0.0) != (before > 0.0));
        let Some(m) = across else { continue };
        let from = (first + m) as f64 - 2.0;
        crossings.push(root(param(from), param(from + 1.0), before));
    }
    crossings.sort_by(f64::total_cmp);
    crossings
}

/// The parameters inside `window` where an open NURBS section crosses
/// `face`'s seam meridian. Each face the section bounds is cut there, so a
/// wall whose seam the section crosses and the face across it share the
/// vertex at the crossing. Empty for a face with no seam.
fn seam_crossings_of_open_curve(
    topo: &Topology,
    face: &Face,
    nurbs: &brepkit_math::nurbs::curve::NurbsCurve,
    (w0, w1): (f64, f64),
) -> Vec<f64> {
    use std::f64::consts::{PI, TAU};
    const SAMPLES: u32 = 64;
    let surface = face.surface();
    if !matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) {
        return Vec::new();
    }
    let Some(seam_u) = face_seam_u(topo, face) else {
        return Vec::new();
    };
    let wrap = |d: f64| (d + PI).rem_euclid(TAU) - PI;
    let delta = |t: f64| {
        surface
            .project_point(nurbs.evaluate(t))
            .map(|(u, _)| wrap(u - seam_u))
    };
    let param = |k: u32| w0 + (w1 - w0) * f64::from(k) / f64::from(SAMPLES);
    let Some(samples) = (0..=SAMPLES)
        .map(|k| delta(param(k)))
        .collect::<Option<Vec<f64>>>()
    else {
        return Vec::new();
    };
    let mut crossings = Vec::new();
    for k in 1..=SAMPLES {
        let (prev, d) = (samples[k as usize - 1], samples[k as usize]);
        // A crossing exactly at an inner sample belongs to the step that
        // reaches it, when the curve goes on to the other side.
        let crosses = if d == 0.0 && k < SAMPLES {
            prev * samples[k as usize + 1] < 0.0
        } else {
            prev * d < 0.0
        };
        if !crosses || (prev - d).abs() >= PI {
            continue;
        }
        let (mut lo, mut hi) = (param(k - 1), param(k));
        for _ in 0..60 {
            let tm = 0.5 * (lo + hi);
            match delta(tm) {
                Some(dm) if (dm > 0.0) == (prev > 0.0) => lo = tm,
                Some(_) => hi = tm,
                None => break,
            }
        }
        crossings.push(0.5 * (lo + hi));
    }
    crossings
}

/// A section that is a window of a closed loop (the loop crosses a boundary
/// of one of its faces, a ball's equator, and each face keeps its own arc) is
/// an open curve: it is cut at the seam crossings inside the window only, so
/// no face receives the arcs of the loop that lie on another. An open
/// section is cut at its own crossings alike. `None` when the window crosses
/// no seam and has no twin, or a split fails.
fn cut_window_at_seams(
    topo: &Topology,
    arena: &GfaArena,
    idx: usize,
    nurbs: &brepkit_math::nurbs::curve::NurbsCurve,
) -> Option<SeamAnchor> {
    let curve_ds = arena.curves.get(idx)?;
    let (d0, d1) = nurbs.domain();
    let (w0, w1) = curve_ds.t_range;
    let (Some(from), Some(to)) = curve_endpoints(topo, arena, curve_ds) else {
        return None;
    };
    let closed = (nurbs.evaluate(d0) - nurbs.evaluate(d1)).length() <= SEAM_ON_CIRCLE_TOL;
    let mut cuts: Vec<f64> = [curve_ds.face_a, curve_ds.face_b]
        .iter()
        .filter_map(|&fid| topo.face(fid).ok())
        .flat_map(|face| {
            if closed {
                seam_crossings_of_contractible_loop(topo, face, nurbs)
            } else {
                seam_crossings_of_open_curve(topo, face, nurbs, (w0, w1))
            }
        })
        .filter(|&t| {
            let p = nurbs.evaluate(t);
            t > w0
                && t < w1
                && (p - from).length() > SEAM_ON_CIRCLE_TOL
                && (p - to).length() > SEAM_ON_CIRCLE_TOL
        })
        .collect();
    // The loop's other window ends where this one does, and the edge merge
    // would weld two uncut windows into one edge: a vertex midway keeps them
    // apart.
    if cuts.is_empty()
        && closed
        && shares_both_ends_with_another_section(topo, arena, idx, from, to)
    {
        cuts.push(0.5 * (w0 + w1));
    }
    if cuts.is_empty() {
        return None;
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|a, b| (nurbs.evaluate(*a) - nurbs.evaluate(*b)).length() <= SEAM_ON_CIRCLE_TOL);
    let mut window = nurbs.clone();
    let edge = 1e-9 * (d1 - d0);
    if w0 > d0 + edge {
        window = brepkit_math::nurbs::knot_ops::curve_split(&window, w0)
            .ok()?
            .1;
    }
    if w1 < d1 - edge {
        window = brepkit_math::nurbs::knot_ops::curve_split(&window, w1)
            .ok()?
            .0;
    }
    let mut pieces = Vec::with_capacity(cuts.len() + 1);
    let (mut rest, mut at) = (window, from);
    for &t in &cuts {
        let (head, tail) = brepkit_math::nurbs::knot_ops::curve_split(&rest, t).ok()?;
        let next = nurbs.evaluate(t);
        pieces.push((head, at, next));
        rest = tail;
        at = next;
    }
    pieces.push((rest, at, to));
    Some(SeamAnchor {
        anchor: from,
        rotated: None,
        pieces: pieces
            .into_iter()
            .map(|(piece, a, b)| (EdgeCurve::NurbsCurve(piece), a, b))
            .collect(),
    })
}

/// Whether another NURBS section on one of the same faces as curve `idx`
/// runs between the same two ends.
fn shares_both_ends_with_another_section(
    topo: &Topology,
    arena: &GfaArena,
    idx: usize,
    from: Point3,
    to: Point3,
) -> bool {
    let Some(this) = arena.curves.get(idx) else {
        return false;
    };
    arena.curves.iter().enumerate().any(|(other_idx, other)| {
        let shares_a_face = [other.face_a, other.face_b]
            .iter()
            .any(|&f| f == this.face_a || f == this.face_b);
        if other_idx == idx || !shares_a_face || !matches!(other.curve, EdgeCurve::NurbsCurve(_)) {
            return false;
        }
        let (Some(a), Some(b)) = curve_endpoints(topo, arena, other) else {
            return false;
        };
        let near = |p: Point3, q: Point3| (p - q).length() <= SEAM_ON_CIRCLE_TOL;
        (near(a, from) && near(b, to)) || (near(a, to) && near(b, from))
    })
}

/// A closed NURBS loop started at its winding face's seam point (or, with
/// none, at its first straddled-seam crossing) and cut at every other
/// crossing. `None` when the loop needs neither.
fn anchor_and_cut_loop(
    nurbs: &brepkit_math::nurbs::curve::NurbsCurve,
    winding: Option<(Point3, f64)>,
    crossings: &[f64],
) -> Option<SeamAnchor> {
    let (t0, t1) = nurbs.domain();
    let (anchor, t_start) = match (winding, crossings.first()) {
        (Some(w), _) => w,
        (None, Some(&t)) => (nurbs.evaluate(t), t),
        (None, None) => return None,
    };
    let rotated = start_closed_curve_at(nurbs, t_start)?;
    let (r0, r1) = rotated.domain();
    let weld = SEAM_ON_CIRCLE_TOL;
    let mut cuts: Vec<f64> = crossings
        .iter()
        .map(|&t| {
            let shifted = r0 + (t - t_start).rem_euclid(t1 - t0);
            shifted.clamp(r0, r1)
        })
        .filter(|&t| {
            let p = rotated.evaluate(t);
            (p - anchor).length() > weld
        })
        .collect();
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|a, b| (rotated.evaluate(*a) - rotated.evaluate(*b)).length() <= weld);
    let mut pieces = Vec::with_capacity(cuts.len() + 1);
    let (mut rest, mut from) = (rotated.clone(), anchor);
    for &t in &cuts {
        let (head, tail) = brepkit_math::nurbs::knot_ops::curve_split(&rest, t).ok()?;
        let to = rotated.evaluate(t);
        pieces.push((head, from, to));
        rest = tail;
        from = to;
    }
    if !pieces.is_empty() {
        pieces.push((rest, from, anchor));
    }
    // Two pieces share both endpoints, and the edge merge would weld them
    // into one edge; a vertex midway along each keeps them apart.
    if pieces.len() == 2 {
        let mut halved = Vec::with_capacity(4);
        for (piece, from, to) in pieces {
            let (p0, p1) = piece.domain();
            let mid = 0.5 * (p0 + p1);
            let (head, tail) = brepkit_math::nurbs::knot_ops::curve_split(&piece, mid).ok()?;
            let at = piece.evaluate(mid);
            halved.push((head, from, at));
            halved.push((tail, at, to));
        }
        pieces = halved;
    }
    Some(SeamAnchor {
        anchor,
        rotated: Some(rotated),
        pieces: pieces
            .into_iter()
            .map(|(piece, a, b)| (EdgeCurve::NurbsCurve(piece), a, b))
            .collect(),
    })
}

/// A closed NURBS curve re-parameterized to start and end at `t`: split
/// there and joined the other way round. The halves meet at the curve's old
/// start, whose weight the second half is scaled to match.
pub fn start_closed_curve_at(
    curve: &brepkit_math::nurbs::curve::NurbsCurve,
    t: f64,
) -> Option<brepkit_math::nurbs::curve::NurbsCurve> {
    use brepkit_math::nurbs::curve::NurbsCurve;
    let (t0, t1) = curve.domain();
    if (t - t0).abs() <= 1e-12 * (t1 - t0) || (t1 - t).abs() <= 1e-12 * (t1 - t0) {
        return Some(curve.clone());
    }
    let p = curve.degree();
    let (head, tail) = brepkit_math::nurbs::knot_ops::curve_split(curve, t).ok()?;
    let scale = tail.weights().last()? / head.weights().first()?;
    let shift = t1 - t0;
    let tail_knots = tail.knots();
    let mut knots: Vec<f64> = tail_knots[..tail_knots.len() - 1].to_vec();
    knots.extend(head.knots()[p + 1..].iter().map(|k| k + shift));
    let mut points = tail.control_points().to_vec();
    points.extend_from_slice(&head.control_points()[1..]);
    let mut weights = tail.weights().to_vec();
    weights.extend(head.weights()[1..].iter().map(|w| w * scale));
    NurbsCurve::new(p, knots, points, weights).ok()
}

/// Whether a closed circle or ellipse lies in a plane face's plane and wholly
/// off the face, in one of its holes or past its outline.
fn closed_conic_off_plane_face(
    topo: &Topology,
    face_id: FaceId,
    curve: &EdgeCurve,
    tol: f64,
) -> bool {
    conic_side_of_plane_face(topo, face_id, curve, tol) == Some(false)
}

/// Which side of a plane face a closed circle or ellipse in its plane lies
/// on, read on the face's own lines and arcs, holes included: `Some(true)`
/// wholly on the face, `Some(false)` wholly off it. Every sample must read
/// the same side, and every two neighbouring samples stand farther from the
/// boundary together than the arc joining them is long, so the curve cannot
/// cross it there; arcs that fail are halved down to a depth. A face with a
/// NURBS edge is read through chords ([`chorded_boundary`]). `None` when the
/// curve meets the boundary or cannot be read (another curve or face, a
/// sample off the plane).
pub(super) fn conic_side_of_plane_face(
    topo: &Topology,
    face_id: FaceId,
    curve: &EdgeCurve,
    tol: f64,
) -> Option<bool> {
    use brepkit_math::region2d::{distance_to_boundary, point_in_region};
    use brepkit_math::vec::Point2;
    const SAMPLES: u32 = 16;
    const DEPTH: u32 = 8;
    let face = topo.face(face_id).ok()?;
    let FaceSurface::Plane { normal, d } = *face.surface() else {
        return None;
    };
    // `reach` bounds the curve's speed, so `reach` times an angle bounds
    // the length of the arc it spans.
    let (center, reach, at): (Point3, f64, Box<dyn Fn(f64) -> Point3 + '_>) = match curve {
        EdgeCurve::Circle(c) => (c.center(), c.radius(), Box::new(|t| c.evaluate(t))),
        EdgeCurve::Ellipse(e) => (
            e.center(),
            e.semi_major().max(e.semi_minor()),
            Box::new(|t| e.evaluate(t)),
        ),
        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => return None,
    };
    let frame = brepkit_math::frame::Frame3::from_normal(center, normal).ok()?;
    // With a NURBS edge the boundary is read through chords, every distance
    // to it shrunk by how far they stray from their curves.
    let (pieces, slack) =
        match brepkit_topology::planar::face_boundary_2d(topo, face_id, center, frame.x, frame.y)
            .ok()?
        {
            Some(pieces) => (pieces, 0.0),
            None => chorded_boundary(topo, face, center, frame.x, frame.y)?,
        };
    let flat = |t: f64| -> Option<Point2> {
        let p = at(t);
        let off = p - center;
        ((normal.dot(brepkit_math::vec::Vec3::new(p.x(), p.y(), p.z())) - d).abs() <= tol)
            .then(|| Point2::new(off.dot(frame.x), off.dot(frame.y)))
    };
    let step = std::f64::consts::TAU / f64::from(SAMPLES);
    let mut side: Option<bool> = None;
    let mut stack: Vec<(f64, f64, u32)> = (0..SAMPLES)
        .map(|k| (step * f64::from(k), step * f64::from(k + 1), 0))
        .collect();
    while let Some((t0, t1, depth)) = stack.pop() {
        let (a, b) = (flat(t0)?, flat(t1)?);
        for q in [a, b] {
            // Chords' slack widens the band a sample must clear, not the
            // parity test, which skips pieces shorter than its tolerance.
            if slack > 0.0 && distance_to_boundary(&pieces, q) <= tol + slack {
                return None;
            }
            let here = point_in_region(&pieces, q, tol)?;
            if side.is_some_and(|s| s != here) {
                return None;
            }
            side = Some(here);
        }
        if distance_to_boundary(&pieces, a) + distance_to_boundary(&pieces, b) - 2.0 * slack
            > reach * (t1 - t0)
        {
            continue;
        }
        if depth >= DEPTH {
            return None;
        }
        stack.push((t0, 0.5 * (t0 + t1), depth + 1));
        stack.push((0.5 * (t0 + t1), t1, depth + 1));
    }
    side
}

/// A plane face's boundary as chords in the plane through `origin` spanned
/// by `x` and `y`, holes included, with a bound on how far its curves stand
/// off them. Lines are exact. A circle or ellipse is cut every 64th of a turn,
/// its chords' sag at their middles doubled. A NURBS edge is cut eight times
/// in each knot span, each chord bounded by the farthest control point of its
/// piece's Bezier form, which holds the piece by the convex hull. `None` when
/// a piece has a weight that is not positive, or cannot be read.
fn chorded_boundary(
    topo: &Topology,
    face: &Face,
    origin: Point3,
    x: brepkit_math::vec::Vec3,
    y: brepkit_math::vec::Vec3,
) -> Option<(Vec<brepkit_math::region2d::Boundary2>, f64)> {
    use brepkit_math::region2d::Boundary2;
    use brepkit_math::vec::Point2;
    let flat = |p: Point3| {
        let off = p - origin;
        Point2::new(off.dot(x), off.dot(y))
    };
    let to_segment = |c: Point3, p: Point3, q: Point3| {
        let d = q - p;
        let len2 = d.dot(d);
        let s = if len2 > 0.0 {
            ((c - p).dot(d) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (c - (p + d * s)).length()
    };
    let mut pieces = Vec::new();
    let mut slack = 0.0_f64;
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oe in topo.wire(wid).ok()?.edges() {
            let edge = topo.edge(oe.edge()).ok()?;
            let (a, b) = (
                topo.vertex(edge.start()).ok()?.point(),
                topo.vertex(edge.end()).ok()?.point(),
            );
            let curve = edge.curve();
            let (t0, t1) = curve.domain_with_endpoints(a, b);
            match curve {
                EdgeCurve::Line => pieces.push(Boundary2::Segment(flat(a), flat(b))),
                EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let n =
                        ((64.0 * (t1 - t0).abs() / std::f64::consts::TAU).ceil() as usize).max(4);
                    #[allow(clippy::cast_precision_loss)]
                    let at = |k: usize| (t1 - t0).madd(k as f64 / n as f64, t0);
                    for k in 0..n {
                        let (p, q) = (
                            curve.evaluate_with_endpoints(at(k), a, b),
                            curve.evaluate_with_endpoints(at(k + 1), a, b),
                        );
                        let mid = curve.evaluate_with_endpoints(0.5 * (at(k) + at(k + 1)), a, b);
                        slack = slack.max(2.0 * (mid - (p + (q - p) * 0.5)).length());
                        pieces.push(Boundary2::Segment(flat(p), flat(q)));
                    }
                }
                EdgeCurve::NurbsCurve(nurbs) => {
                    if nurbs.weights().iter().any(|&w| w <= 0.0) {
                        return None;
                    }
                    let (lo, hi) = (t0.min(t1), t0.max(t1));
                    let mut ends: Vec<f64> = nurbs
                        .knots()
                        .iter()
                        .copied()
                        .filter(|&k| k > lo && k < hi)
                        .collect();
                    ends.dedup();
                    ends.push(hi);
                    let mut cuts = vec![lo];
                    let mut from = lo;
                    for end in ends {
                        for j in 1..=8 {
                            cuts.push((end - from).madd(f64::from(j) / 8.0, from));
                        }
                        from = end;
                    }
                    for w in cuts.windows(2) {
                        let (ta, tb) = (w[0], w[1]);
                        let hull =
                            brepkit_math::nurbs::decompose::curve_bezier_between(nurbs, ta, tb)
                                .ok()?;
                        let (p, q) = (nurbs.evaluate(ta), nurbs.evaluate(tb));
                        for [wx, wy, wz, wt] in hull {
                            if wt <= 0.0 {
                                return None;
                            }
                            let c = Point3::new(wx / wt, wy / wt, wz / wt);
                            slack = slack.max(to_segment(c, p, q));
                        }
                        pieces.push(Boundary2::Segment(flat(p), flat(q)));
                    }
                }
            }
        }
    }
    Some((pieces, slack))
}

/// A full section circle's arcs, from `anchor` round, between the vertices of
/// a closed boundary circle of one of its two faces that coincides with it
/// and that the pave filler split (a tube's rim under a coaxial wall whose
/// seam crosses it at another angle). Every face the section bounds then
/// shares the rim's vertices. Empty unless that gives three vertices or more
/// (two arcs between the same two vertices would weld into one edge), each
/// arc under half a turn.
fn arcs_at_coincident_rim_vertices(
    topo: &Topology,
    arena: &GfaArena,
    curve_ds: &crate::ds::IntersectionCurveDS,
    circle: &brepkit_math::curves::Circle3D,
    anchor: Point3,
) -> Vec<(EdgeCurve, Point3, Point3)> {
    use std::f64::consts::TAU;
    let near = |p: Point3, q: Point3| (p - q).length() <= SEAM_ON_CIRCLE_TOL;
    let mut points = vec![anchor];
    for fid in [curve_ds.face_a, curve_ds.face_b] {
        let Ok(face) = topo.face(fid) else { continue };
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let Ok(wire) = topo.wire(wid) else { continue };
            for oe in wire.edges() {
                let Ok(edge) = topo.edge(oe.edge()) else {
                    continue;
                };
                let EdgeCurve::Circle(rim) = edge.curve() else {
                    continue;
                };
                if edge.start() != edge.end()
                    || (rim.radius() - circle.radius()).abs() > SEAM_ON_CIRCLE_TOL
                    || !near(rim.center(), circle.center())
                    || rim.normal().dot(circle.normal()).abs() < 1.0 - 1e-9
                {
                    continue;
                }
                let Some(blocks) = arena.edge_pave_blocks.get(&oe.edge()) else {
                    continue;
                };
                let leaves = arena.collect_leaf_pave_blocks(blocks);
                if leaves.len() < 2 {
                    continue;
                }
                for pb in leaves.iter().filter_map(|&id| arena.pave_blocks.get(id)) {
                    for pave in [pb.start, pb.end] {
                        if let Ok(v) = topo.vertex(arena.resolve_vertex(pave.vertex))
                            && !points.iter().any(|&q| near(q, v.point()))
                        {
                            points.push(v.point());
                        }
                    }
                }
            }
        }
    }
    if points.len() < 3 {
        return Vec::new();
    }
    let Ok(start) = brepkit_math::curves::Circle3D::new_with_ref(
        circle.center(),
        circle.normal(),
        circle.radius(),
        anchor - circle.center(),
    ) else {
        return Vec::new();
    };
    let mut along: Vec<(f64, Point3)> = points
        .iter()
        .map(|&p| (start.project(p).rem_euclid(TAU), p))
        .collect();
    along[0].0 = 0.0;
    along.sort_by(|a, b| a.0.total_cmp(&b.0));
    along.push((TAU, anchor));
    // An open arc's pcurve runs the short way round, so a piece past half a
    // turn would be read as its complement; keep the circle whole.
    if along
        .windows(2)
        .any(|w| w[1].0 - w[0].0 >= std::f64::consts::PI)
    {
        return Vec::new();
    }
    along
        .windows(2)
        .map(|w| (EdgeCurve::Circle(start.clone()), w[0].1, w[1].1))
        .collect()
}

/// Find the point on `circle` at the seam u of `face`'s periodic surface.
///
/// Returns `None` if the face has no non-degenerate seam Line edge, the
/// projections fail, or the seam point at the circle's v does not actually
/// lie on the circle (e.g. the circle is not a constant-v iso-curve).
fn seam_anchor_on_circle(
    topo: &Topology,
    face: &Face,
    circle: &brepkit_math::curves::Circle3D,
) -> Option<Point3> {
    let surface = face.surface();
    let wire = topo.wire(face.outer_wire()).ok()?;
    let mut seam_pt = None;
    for oe in wire.edges() {
        let Ok(edge) = topo.edge(oe.edge()) else {
            continue;
        };
        if matches!(edge.curve(), EdgeCurve::Line) {
            let sp = topo.vertex(edge.start()).ok()?.point();
            let ep = topo.vertex(edge.end()).ok()?.point();
            if (sp - ep).length() > SEAM_DEGENERATE_TOL {
                seam_pt = Some(sp);
                break;
            }
        }
    }
    let (seam_u, _) = surface.project_point(seam_pt?)?;
    let (_, v_circle) = surface.project_point(circle.evaluate(0.0))?;
    let anchor = surface.evaluate(seam_u, v_circle)?;
    let radial = anchor - circle.center();
    let on_circle = (radial.length() - circle.radius()).abs() < SEAM_ON_CIRCLE_TOL
        && radial.dot(circle.normal()).abs() < SEAM_ON_CIRCLE_TOL;
    on_circle.then_some(anchor)
}

fn build_section_map(topo: &Topology, arena: &GfaArena) -> HashMap<FaceId, Vec<SectionSource>> {
    if std::env::var("BK_PAVES").is_ok() {
        for (ci, curve) in arena.curves.iter().enumerate() {
            for &pb_id in &curve.pave_blocks {
                let Some(pb) = arena.pave_blocks.get(pb_id) else {
                    continue;
                };
                let sv = arena.resolve_vertex(pb.start.vertex);
                let ev = arena.resolve_vertex(pb.end.vertex);
                if let (Ok(s), Ok(e)) = (topo.vertex(sv), topo.vertex(ev)) {
                    let (sp, ep) = (s.point(), e.point());
                    log::debug!(
                        "PAVES curve#{ci} {} pb={pb_id:?} ({:.4},{:.4},{:.4})->({:.4},{:.4},{:.4}) extra={}",
                        curve.curve.type_tag(),
                        sp.x(),
                        sp.y(),
                        sp.z(),
                        ep.x(),
                        ep.y(),
                        ep.z(),
                        pb.extra_paves.len()
                    );
                }
            }
        }
    }
    let mut map: HashMap<FaceId, Vec<SectionSource>> = HashMap::new();
    // Section edges from FF intersection curves.
    // For non-Line curves (Circle, Ellipse, NURBS): use one Curve entry per curve
    // so the face splitter gets the complete geometric loop instead of fragments.
    // For Line curves: use individual PaveBlocks (the old approach) since
    // line segments work correctly with the face splitter.
    for (idx, curve) in arena.curves.iter().enumerate() {
        if curve.pave_blocks.is_empty() {
            continue;
        }
        let is_line = matches!(&curve.curve, brepkit_topology::edge::EdgeCurve::Line);
        if is_line {
            // Feed individual PaveBlocks — works correctly for Lines.
            for &pb_id in &curve.pave_blocks {
                if arena.section_blocks_off_face.contains(&pb_id) {
                    continue;
                }
                map.entry(curve.face_a)
                    .or_default()
                    .push(SectionSource::PaveBlock(pb_id, Some(curve.face_b)));
                if curve.face_b != curve.face_a {
                    map.entry(curve.face_b)
                        .or_default()
                        .push(SectionSource::PaveBlock(pb_id, Some(curve.face_a)));
                }
            }
        } else {
            // A section wholly off its B-spline face is a wall's own surface
            // carried on past the wall's edge: it cuts neither face.
            if curve
                .pave_blocks
                .iter()
                .all(|pb| arena.section_blocks_off_face.contains(pb))
            {
                continue;
            }
            // Feed the complete curve — critical for closed curves (circles).
            let skipped = arena.curve_skip_faces.get(&idx);
            let second = (curve.face_b != curve.face_a).then_some(curve.face_b);
            for face in std::iter::once(curve.face_a).chain(second) {
                if !skipped.is_some_and(|faces| faces.contains(&face)) {
                    map.entry(face).or_default().push(SectionSource::Curve(idx));
                }
            }
            for &face in arena.curve_extra_faces.get(&idx).into_iter().flatten() {
                map.entry(face).or_default().push(SectionSource::Curve(idx));
            }
        }
    }
    // IN edges from EF interferences, as individual PaveBlocks. On a face
    // that already has a curved (non-Line) FF curve, an IN PB lying along
    // one of its FF sections is that section again (28 arc fragments of the
    // one complete circle); an IN PB elsewhere on the face (a wall's seam
    // ruling across a coaxial corner, a NURBS face's edge in a plane) still
    // splits it.
    let ff_on_face: HashMap<usize, Vec<&SectionSource>> = map
        .iter()
        .filter(|(_, sources)| sources.iter().any(|s| matches!(s, SectionSource::Curve(_))))
        .map(|(fid, sources)| (fid.index(), sources.iter().collect()))
        .collect();
    let mut additions: Vec<(FaceId, PaveBlockId)> = Vec::new();
    for (&face_id, fi) in &arena.face_info {
        let ff = ff_on_face.get(&face_id.index());
        let lateral = topo
            .face(face_id)
            .is_ok_and(|f| matches!(f.surface(), FaceSurface::Cylinder(_) | FaceSurface::Cone(_)));
        // A plane cap disc (outer boundary is a single closed circle, e.g.
        // the cutting tool's own cap lying flush on a wall) needs no interior
        // splitting: its boundary already trims it. IN edges projected onto
        // such a cap from the wall's rectangle and other holes are spurious
        // arcs that fragment the clean disc into a many-sided polygon, which
        // then fails edge-set same-domain pairing with the wall's matching
        // cap disc and survives the cut as a stray face. Keep only IN edges
        // strictly inside the disc; drop those on or outside its boundary.
        let cap_disc = cap_disc_circle(topo, face_id);
        let mut kept = Vec::new();
        for &pb_id in &fi.pave_blocks_in {
            if let Some(circle) = &cap_disc
                && !pb_strictly_inside_circle(topo, arena, pb_id, circle)
            {
                continue;
            }
            // Off a cylinder or cone, the one IN edge a face with a section
            // keeps is a NURBS face's edge lying in a plane: no section runs
            // along it, the face-face phase having dropped that one.
            let stands_in = if lateral {
                pb_is_line_or_circle(topo, arena, pb_id)
            } else {
                arena
                    .pave_blocks
                    .get(pb_id)
                    .is_some_and(|pb| arena.plane_section_edges.contains(&pb.original_edge))
            };
            if ff.is_some_and(|ff| !stands_in || pb_on_sections(topo, arena, pb_id, ff)) {
                continue;
            }
            kept.push(pb_id);
        }
        additions.extend(kept.into_iter().map(|pb_id| (face_id, pb_id)));
    }
    drop(ff_on_face);
    for (face_id, pb_id) in additions {
        map.entry(face_id)
            .or_default()
            .push(SectionSource::PaveBlock(pb_id, None));
    }
    map
}

fn pb_is_line_or_circle(topo: &Topology, arena: &GfaArena, pb_id: PaveBlockId) -> bool {
    arena
        .pave_blocks
        .get(pb_id)
        .and_then(|pb| topo.edge(pb.original_edge).ok())
        .is_some_and(|e| matches!(e.curve(), EdgeCurve::Line | EdgeCurve::Circle(_)))
}

/// Whether a pave block's midpoint lies on one of a face's FF sections.
fn pb_on_sections(
    topo: &Topology,
    arena: &GfaArena,
    pb_id: PaveBlockId,
    sections: &[&SectionSource],
) -> bool {
    let point_of = |pb_id: PaveBlockId, f: f64| -> Option<Point3> {
        let pb = arena.pave_blocks.get(pb_id)?;
        let edge = topo.edge(pb.original_edge).ok()?;
        let sp = topo.vertex(edge.start()).ok()?.point();
        let ep = topo.vertex(edge.end()).ok()?.point();
        let (t0, t1) = pb.parameter_range();
        Some(
            edge.curve()
                .evaluate_with_endpoints((t1 - t0).madd(f, t0), sp, ep),
        )
    };
    let Some(mid) = point_of(pb_id, 0.5) else {
        return false;
    };
    let near = |q: Point3| (q - mid).length() <= SEAM_ON_CIRCLE_TOL;
    sections.iter().any(|section| match section {
        SectionSource::Curve(idx) => arena.curves.get(*idx).is_some_and(|c| match &c.curve {
            EdgeCurve::Circle(circle) => near(circle.evaluate(circle.project(mid))),
            EdgeCurve::Ellipse(ellipse) => near(ellipse.evaluate(ellipse.project(mid))),
            EdgeCurve::NurbsCurve(nurbs) => {
                brepkit_math::nurbs::projection::project_point_to_curve(nurbs, mid, 1e-9)
                    .is_ok_and(|p| p.distance <= SEAM_ON_CIRCLE_TOL)
            }
            EdgeCurve::Line => false,
        }),
        SectionSource::PaveBlock(other, _) => {
            let (Some(a), Some(b)) = (point_of(*other, 0.0), point_of(*other, 1.0)) else {
                return false;
            };
            let ab = b - a;
            let w = if ab.dot(ab) > 0.0 {
                ((mid - a).dot(ab) / ab.dot(ab)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            near(a + ab * w)
        }
    })
}

/// If `face_id` is a plane whose outer wire is a single closed circular edge
/// (a cap disc), return that circle; otherwise `None`.
fn cap_disc_circle(topo: &Topology, face_id: FaceId) -> Option<brepkit_math::curves::Circle3D> {
    let face = topo.face(face_id).ok()?;
    if !matches!(face.surface(), FaceSurface::Plane { .. }) {
        return None;
    }
    let wire = topo.wire(face.outer_wire()).ok()?;
    if wire.edges().len() != 1 {
        return None;
    }
    let edge = topo.edge(wire.edges()[0].edge()).ok()?;
    match edge.curve() {
        EdgeCurve::Circle(c) => Some(c.clone()),
        _ => None,
    }
}

/// Whether the pave block's edge midpoint lies strictly inside (not on) the
/// disc bounded by `circle` — its in-plane distance from the centre is below
/// the radius by more than tolerance.
fn pb_strictly_inside_circle(
    topo: &Topology,
    arena: &GfaArena,
    pb_id: crate::ds::PaveBlockId,
    circle: &brepkit_math::curves::Circle3D,
) -> bool {
    let Some(pb) = arena.pave_blocks.get(pb_id) else {
        return false;
    };
    let Ok(edge) = topo.edge(pb.original_edge) else {
        return false;
    };
    let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
        return false;
    };
    let (sp, ep) = (sv.point(), ev.point());
    let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
    let mid = edge
        .curve()
        .evaluate_with_endpoints(0.5 * (t0 + t1), sp, ep);
    let radial = mid - circle.center();
    let in_plane = radial - circle.normal() * radial.dot(circle.normal());
    in_plane.length() < circle.radius() - SEAM_ON_CIRCLE_TOL
}

/// Parametric span below which a chord-collapsed arc section is treated as
/// degenerate: ~2 orders above the observed remnant span (~5e-8) and ~6 below a
/// quarter-arc (π/2), so it rejects a coincident-fuse arc remnant while
/// preserving a genuine full circle (span ~2π).
const DEGENERATE_ARC_SPAN: f64 = 1e-6;

/// Convert section sources to `SectionEdge` entries.
///
/// For intersection curves, uses the complete curve geometry (not individual
/// PaveBlock fragments). For IN edges, uses the individual PaveBlock edge.
/// `None` where a curve's pieces on the face's boundary cannot be read apart
/// from the rest (see [`section_runs`]).
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn build_section_edges(
    topo: &Topology,
    arena: &GfaArena,
    face_id: FaceId,
    section_map: &HashMap<FaceId, Vec<SectionSource>>,
    seam_anchors: &BTreeMap<usize, SeamAnchor>,
    adjacency: &InputAdjacency<'_>,
    face_loops: &FaceLoopsCache,
    op_tol: Tolerance,
) -> Option<Vec<SectionEdge>> {
    use brepkit_math::vec::Point3;
    let tol = op_tol.linear;

    let sources = match section_map.get(&face_id) {
        Some(s) => s,
        None => return Some(Vec::new()),
    };

    let face = match topo.face(face_id) {
        Ok(f) => f,
        Err(_) => return Some(Vec::new()),
    };

    // Pre-compute wire points for PCurve (needed for plane frame).
    let wire_pts: Vec<Point3> = topo
        .wire(face.outer_wire())
        .ok()
        .map(|w| {
            w.edges()
                .iter()
                .filter_map(|oe| {
                    topo.edge(oe.edge())
                        .ok()
                        .and_then(|e| topo.vertex(e.start()).ok())
                        .map(brepkit_topology::vertex::Vertex::point)
                })
                .collect()
        })
        .unwrap_or_default();

    let mut sections = Vec::new();
    // The common blocks this face takes from its curve sections: a block two
    // sections share is one edge, taken once.
    let mut taken: std::collections::HashSet<crate::ds::CommonBlockId> =
        std::collections::HashSet::new();

    for source in sources {
        match source {
            SectionSource::Curve(curve_idx) => {
                // Use the COMPLETE intersection curve, not individual PBs.
                // The face splitter needs whole curves to form proper loops.
                let curve_ds = match arena.curves.get(*curve_idx) {
                    Some(c) => c,
                    None => continue,
                };

                // A closed section curve that coincides with one of this
                // face's own closed boundary edges does not split the face —
                // it lies entirely on the boundary. Feeding it to the face
                // splitter would corrupt the wire (the boundary circle gets
                // re-split against its own geometry).
                //
                // This only holds when the circle is genuinely redundant: it
                // bounds a region that lies fully on the partner FF face (a
                // flush coplanar cap sitting inside a wall). When the circle
                // is a real section larger than the partner — e.g. a cylinder
                // rim where another, narrower cylinder's cap plane slices the
                // lateral — keeping the lateral whole drops the split the
                // cut/fuse needs and yields invalid topology. Require the
                // partner face to host the full circle within its extent
                // before treating the coincidence as a pure self-boundary.
                let partner = if curve_ds.face_a == face_id {
                    curve_ds.face_b
                } else {
                    curve_ds.face_a
                };
                if closed_curve_coincides_with_boundary(topo, face_id, &curve_ds.curve, tol)
                    && circle_inside_face(topo, partner, &curve_ds.curve, tol)
                {
                    continue;
                }
                // A partner's rim circle lying wholly in one of this plane
                // face's holes, or past its outline, splits nothing here.
                if closed_conic_off_plane_face(topo, face_id, &curve_ds.curve, tol) {
                    continue;
                }

                // A section in pieces that share their edge with this face's
                // own boundary edges, or with a block the face took from
                // another section, lies on that edge: the face takes only
                // its other pieces, and none where every piece is such.
                let blocks = curve_blocks(arena, curve_ds);
                match section_runs(topo, arena, curve_ds, face_id, &taken, tol) {
                    SectionRuns::Unread => return None,
                    SectionRuns::Nothing => continue,
                    SectionRuns::Whole => taken.extend(blocks),
                    SectionRuns::Pieces(runs) => {
                        taken.extend(blocks);
                        for (curve_3d, start, end) in runs {
                            let pcurve = super::pcurve_compute::compute_pcurve_on_surface(
                                &curve_3d,
                                start,
                                end,
                                face.surface(),
                                &wire_pts,
                                None,
                            );
                            let is_closed = (start - end).length() < tol * 100.0;
                            let (start_uv_pt, end_uv_pt) = section_end_uv_hints(
                                &curve_3d,
                                start,
                                is_closed,
                                face.surface(),
                                &pcurve,
                            );
                            sections.push(SectionEdge {
                                curve_3d,
                                pcurve_a: pcurve.clone(),
                                pcurve_b: pcurve,
                                start,
                                end,
                                start_uv_a: start_uv_pt,
                                end_uv_a: end_uv_pt,
                                start_uv_b: start_uv_pt,
                                end_uv_b: end_uv_pt,
                                target_face: None,
                                pave_block_id: None,
                            });
                        }
                        continue;
                    }
                }

                // Find start/end 3D points by evaluating the curve at its
                // parametric endpoints. For closed curves (circles), start ≈ end.
                let (start, end) = curve_endpoints(topo, arena, curve_ds);
                let (start, end) = match (start, end) {
                    (Some(s), Some(e)) => (s, e),
                    _ => continue,
                };

                // An OPEN section that re-traces PART of one of this face's
                // EXISTING boundary edges (outer or inner wire) adds no interior
                // split — that partition is already in the arrangement.
                // Threading it makes the planar arrangement weave a degenerate
                // region: a zero-area annulus over a hole ring (the 2×1/1×2
                // stacking-lip fuse failure, where the lip's bottom annulus sits
                // flush on the body's top and the FF intersection re-traces the
                // annulus's own opening ring), or a multiply-traversed snake
                // wire over the outer corner arcs (the tilted-divider lip fuse,
                // where the body's corner cylinders meet the lip's bottom plane
                // exactly at its flush outer rim). Sample the section by its own
                // parametric range (precise arc direction) and drop it when
                // every interior sample lies on a boundary edge — EXCEPT when it
                // duplicates a single existing edge exactly (see the exemption
                // in `section_on_existing_boundary`).
                if section_on_existing_boundary(
                    topo,
                    face_id,
                    &sample_curve_interior(curve_ds),
                    Some((start, end)),
                    tol,
                ) {
                    // Salvage the parts of a straight section that extend past
                    // the collinear boundary edge it rides — see the PaveBlock
                    // arm below for the full rationale (label-tab corner
                    // crescents).
                    if matches!(curve_ds.curve, EdgeCurve::Line) {
                        for (es, ee) in
                            line_section_boundary_extensions(topo, face_id, start, end, tol)
                        {
                            push_plain_line_section(&mut sections, face, es, ee);
                        }
                    }
                    continue;
                }

                // Skip a degenerate curved intersection curve: a non-Line curve
                // whose 3D chord has collapsed to a point AND whose parametric
                // span is near-zero (the `!Line` filter matches the PaveBlock
                // sibling below so a degenerate NurbsCurve section is covered too;
                // the chord test is the universal degeneracy signal and a genuine
                // section always has a non-tiny chord). The FF intersection of two coaxial corner
                // cylinders at a shared rim can emit such a remnant on one of two
                // mismatched-segmentation corner patches (gridfinity 3×3
                // stacking-lip fuse: one body eighth received a clean π/4 split
                // arc, its twin received that arc PLUS this zero-span remnant at
                // the lip-corner vertex). Threading it wove an out-and-back spur
                // and a degenerate self-loop into that face's wire, so the patch
                // never split into its lower/upper bands and the shell stayed
                // open. This mirrors the PaveBlock-branch guard below; the span
                // test (`curve_ds.t_range`) preserves a genuine full circle
                // (~2π span) and a genuine partial arc (~π/4 span).
                if !matches!(curve_ds.curve, EdgeCurve::Line)
                    && (end - start).length() < tol * 100.0
                {
                    let (ct0, ct1) = curve_ds.t_range;
                    if (ct1 - ct0).abs() < DEGENERATE_ARC_SPAN {
                        continue;
                    }
                }

                // Seam-anchored closed circles: re-parameterize so the
                // circle starts at the periodic face's seam point. Both
                // faces of the pair receive the same anchored geometry.
                let spans: Vec<(EdgeCurve, Point3, Point3)> = match seam_anchors.get(curve_idx) {
                    Some(seam) if !seam.pieces.is_empty() => seam
                        .pieces
                        .iter()
                        .map(|(piece, from, to)| (piece.clone(), *from, *to))
                        .collect(),
                    Some(SeamAnchor {
                        anchor,
                        rotated: Some(rotated),
                        ..
                    }) => vec![(EdgeCurve::NurbsCurve(rotated.clone()), *anchor, *anchor)],
                    Some(&SeamAnchor {
                        anchor,
                        rotated: None,
                        ..
                    }) => {
                        let reanchored = if let EdgeCurve::Circle(c) = &curve_ds.curve {
                            brepkit_math::curves::Circle3D::new_with_ref(
                                c.center(),
                                c.normal(),
                                c.radius(),
                                anchor - c.center(),
                            )
                            .ok()
                            .map(EdgeCurve::Circle)
                        } else {
                            None
                        };
                        vec![match reanchored {
                            Some(c) => (c, anchor, anchor),
                            None => (curve_ds.curve.clone(), start, end),
                        }]
                    }
                    None => {
                        let curve_3d = match window_curve(
                            &curve_ds.curve,
                            curve_ds.t_range,
                            (start, end),
                            tol,
                        ) {
                            SectionWindow::Whole => curve_ds.curve.clone(),
                            SectionWindow::Cut(window) => window,
                            SectionWindow::Unread => return None,
                        };
                        vec![(curve_3d, start, end)]
                    }
                };

                for (curve_3d, start, end) in spans {
                    let pcurve = super::pcurve_compute::compute_pcurve_on_surface(
                        &curve_3d,
                        start,
                        end,
                        face.surface(),
                        &wire_pts,
                        None,
                    );

                    let is_closed = (start - end).length() < tol * 100.0;
                    let (start_uv_pt, end_uv_pt) =
                        section_end_uv_hints(&curve_3d, start, is_closed, face.surface(), &pcurve);

                    sections.push(SectionEdge {
                        curve_3d,
                        pcurve_a: pcurve.clone(),
                        pcurve_b: pcurve,
                        start,
                        end,
                        start_uv_a: start_uv_pt,
                        end_uv_a: end_uv_pt,
                        start_uv_b: start_uv_pt,
                        end_uv_b: end_uv_pt,
                        target_face: None,
                        pave_block_id: None,
                    });
                }
            }
            SectionSource::PaveBlock(pb_id, opposing_face) => {
                // Individual PaveBlock edge — use the old Line2D pcurve approach.
                // This preserves the existing behavior for Line section edges
                // that the face splitter already handles correctly.
                use brepkit_math::curves2d::{Curve2D, Line2D};
                use brepkit_math::vec::{Point2, Vec2};

                let pb = match arena.pave_blocks.get(*pb_id) {
                    Some(pb) => pb,
                    None => continue,
                };
                if along_own_seam(topo, arena, face, *pb_id) {
                    continue;
                }
                let edge_id = match pb.split_edge {
                    Some(eid) => eid,
                    None => continue,
                };
                let edge = match topo.edge(edge_id) {
                    Ok(e) => e,
                    Err(_) => continue,
                };
                let raw_start = match topo.vertex(edge.start()) {
                    Ok(v) => v.point(),
                    Err(_) => continue,
                };
                let raw_end = match topo.vertex(edge.end()) {
                    Ok(v) => v.point(),
                    Err(_) => continue,
                };

                let intervals: Vec<(Point3, Point3)> =
                    if matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line) {
                        // The coplanar phase gives a partner's curved edge
                        // as its chord, as a section of both faces: a chord
                        // along a curved edge of either face is that edge,
                        // and splits nothing.
                        let coplanar = opposing_face.is_some_and(|of| {
                            match (
                                face.surface(),
                                topo.face(of).map(brepkit_topology::face::Face::surface),
                            ) {
                                (
                                    FaceSurface::Plane { normal, d },
                                    Ok(FaceSurface::Plane {
                                        normal: other,
                                        d: other_d,
                                    }),
                                ) => {
                                    let same = normal.dot(*other);
                                    (same.abs() - 1.0).abs() <= 1e-9
                                        && (d - same.signum() * other_d).abs() <= tol
                                }
                                _ => false,
                            }
                        });
                        let along_partner_edge = opposing_face.is_some_and(|of| {
                            runs_along_a_straight_edge_of(topo, of, raw_start, raw_end, tol)
                        });
                        // An end at a loose boundary edge's vertex lies off
                        // a B-spline face by up to that edge's tolerance, or
                        // by the vertex's own where the section was cut there.
                        let reach = if matches!(face.surface(), FaceSurface::Nurbs(_)) {
                            [edge.start(), edge.end()]
                                .into_iter()
                                .filter_map(|v| {
                                    crate::pave_filler::section_tolerance::end_reach(
                                        topo, arena, face_id, v,
                                    )
                                })
                                .fold(0.0, f64::max)
                        } else {
                            0.0
                        };
                        let Some(clipped_list) = clip_section_to_face_boundary(
                            topo,
                            face_id,
                            raw_start,
                            raw_end,
                            tol,
                            reach,
                            face_loops,
                            None,
                            coplanar,
                            along_partner_edge,
                        ) else {
                            continue;
                        };
                        // Also clip each piece to the OPPOSING FF face so a wide
                        // face does not extend the section past the narrower
                        // face's boundary. Adopt an opposing-clip endpoint ONLY
                        // where it genuinely tightens (moves by > tol): a
                        // flush/coincident opposing face re-derives the SAME
                        // endpoint with sub-tolerance float noise, and snapping
                        // to that noisy value shifts the section off the shared
                        // corner vertex this face's clip landed on exactly (the
                        // stacking-lip fuse regression). Interior split points
                        // from a multi-window opposing clip are genuine and kept
                        // as-is.
                        // A ruling split at a notch's mouth arrives in
                        // windows along the curved face's whole band; a
                        // window the planar partner's outline does not reach
                        // belongs to no section of the pair.
                        let windowed = clipped_list.len() > 1
                            && matches!(
                                face.surface(),
                                FaceSurface::Cylinder(_) | FaceSurface::Cone(_)
                            )
                            && opposing_face.is_some_and(|of| {
                                topo.face(of).is_ok_and(|f| {
                                    matches!(f.surface(), FaceSurface::Plane { .. })
                                        && f.inner_wires().is_empty()
                                })
                            });
                        let clipped_list: Vec<(Point3, Point3)> = match opposing_face {
                            Some(of) => clipped_list
                                .into_iter()
                                .flat_map(|(cs, ce)| {
                                    split_runs_across_holes(topo, face_id, *of, cs, ce, tol)
                                })
                                .collect(),
                            None => clipped_list,
                        };
                        let mut finals = Vec::new();
                        for (cs, ce) in clipped_list {
                            match opposing_face.and_then(|of| {
                                // A run along the opposing face's own
                                // edge is still a section where the face
                                // across that edge lies on this curved face
                                // (a knuckle's cylinder on a bracket's cove,
                                // beside the tilted face that meets it): no
                                // phase traces where a curved coincident
                                // pair parts, while the coplanar phase does
                                // for planes.
                                let curved = !matches!(face.surface(), FaceSurface::Plane { .. });
                                // So is a run along the opposing face's edge
                                // where that face itself lies on this one (a
                                // tool's B-spline side flush on a part's
                                // wall): its outline is where the wall parts.
                                let of_on_this = match (
                                    face.surface(),
                                    topo.face(of).map(brepkit_topology::face::Face::surface),
                                ) {
                                    (FaceSurface::Nurbs(this), Ok(FaceSurface::Nurbs(other))) => {
                                        crate::builder::same_domain::nurbs_patch_lies_on(
                                            this,
                                            other,
                                            &this.aabb(),
                                            &other.aabb(),
                                        )
                                    }
                                    _ => false,
                                };
                                let across_on_this = |e: EdgeId| {
                                    of_on_this
                                        || curved
                                            && adjacency.get(topo).is_some_and(|adj| {
                                                face_across_lies_on(
                                                    topo,
                                                    adj,
                                                    e,
                                                    of,
                                                    face.surface(),
                                                    op_tol,
                                                )
                                            })
                                };
                                clip_line_to_face_boundary(
                                    topo,
                                    of,
                                    cs,
                                    ce,
                                    tol,
                                    face_loops,
                                    Some(&across_on_this),
                                    coplanar,
                                )
                            }) {
                                Some(subs) => {
                                    let n = subs.len();
                                    for (i, (ss, ee)) in subs.into_iter().enumerate() {
                                        let s = if i == 0 && (ss - cs).length() <= tol {
                                            cs
                                        } else {
                                            ss
                                        };
                                        let e = if i + 1 == n && (ee - ce).length() <= tol {
                                            ce
                                        } else {
                                            ee
                                        };
                                        finals.push((s, e));
                                    }
                                }
                                None if windowed => {}
                                None => finals.push((cs, ce)),
                            }
                        }
                        finals
                    } else {
                        vec![(raw_start, raw_end)]
                    };
                let mut work: Vec<(Point3, Point3)> = intervals;
                let mut work_i = 0;
                while work_i < work.len() {
                    let (start, end) = work[work_i];
                    work_i += 1;
                    // Skip a degenerate curved section: a Circle/Ellipse PaveBlock
                    // fragment whose arc has collapsed to a point (3D chord below
                    // tolerance AND a near-zero parametric span). A coincident-edge
                    // fuse can split a rounded corner's arc so that one fragment
                    // carries the whole quarter-arc and its twin is a ~1e-7-long
                    // remnant; the remnant has no boundary to contribute, but
                    // threading it into the face wire makes the builder weave an
                    // out-and-back spur (the over-shared depth-wall edge of the
                    // 2×1/1×2 stacking-lip fuse). The Line path already rejects
                    // zero-length sections inside `clip_line_to_face_boundary`; this
                    // guards the curved path, which uses the raw endpoints unclipped.
                    // The span test preserves a genuine full circle (coincident
                    // endpoints but a ~2π span); the chord test uses the
                    // weld-scale band (100·tol) because the remnant's endpoints are
                    // the same near-coincident vertices the assembler later welds.
                    if !matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line)
                        && (end - start).length() < tol * 100.0
                    {
                        let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
                        if (t1 - t0).abs() < DEGENERATE_ARC_SPAN {
                            continue;
                        }
                    }

                    // A straight section riding a collinear boundary edge for PART
                    // of its span (a bore cap's tail base running along the pin
                    // hole's base edge and out past its corner) would thread the
                    // shared run as a second copy of that edge. Keep only the
                    // uncovered runs; a section the boundary covers entirely, or
                    // not at all, takes the re-trace test below unchanged. An
                    // uncovered run must exceed the re-trace exemption's endpoint
                    // band: a whole-edge duplicate whose end a grazing solver
                    // mislocated by microns past the corner is that exemption's
                    // case, not a partial ride.
                    let ride_band = tol * 1e5;
                    if matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line)
                        && let Some(pieces) =
                            line_section_uncovered_pieces(topo, face_id, start, end, tol)
                        && pieces.iter().any(|(a, b)| (*b - *a).length() > ride_band)
                    {
                        work.extend(pieces);
                        continue;
                    }

                    // Same boundary-re-trace rejection as the Curve arm above: a
                    // PaveBlock section whose interior lies entirely on one of this
                    // face's existing boundary edges contributes no interior split.
                    // Keeping such sections made the arrangement of the lip bottom
                    // ring weave a degenerate region wherever the body's inner-wall
                    // planes intersect the lip plane exactly along its flush inner
                    // rim, and the whole fuse fell back to the mesh boolean (the
                    // top-row-merged compartment bin).
                    let interior_samples: Vec<Point3> = {
                        const SAMPLES: usize = 9;
                        let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
                        (1..SAMPLES)
                            .map(|k| {
                                #[allow(clippy::cast_precision_loss)]
                                let frac = k as f64 / SAMPLES as f64;
                                edge.curve().evaluate_with_endpoints(
                                    (t1 - t0).madd(frac, t0),
                                    start,
                                    end,
                                )
                            })
                            .collect()
                    };
                    if section_on_existing_boundary(
                        topo,
                        face_id,
                        &interior_samples,
                        Some((start, end)),
                        tol,
                    ) {
                        // A straight section can ride a collinear boundary edge
                        // for most of its span yet extend past it at one or both
                        // ends (the label-tab corner: the tab's back-plane chord
                        // rides the cavity's back line but juts 2.55mm into each
                        // rounded-corner crescent). The interior samples all land
                        // on the covered middle, so the whole section reads as a
                        // re-trace and the crescent is never split off. Salvage
                        // the uncovered extensions — they carry the genuine
                        // interior split. Exact interval math, not sampling: the
                        // extension fraction can be arbitrarily small.
                        if matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line) {
                            for ext in
                                line_section_boundary_extensions(topo, face_id, start, end, tol)
                            {
                                work.push(ext);
                            }
                        }
                        continue;
                    }

                    // Project start/end to UV using surface projection (original approach).
                    let start_uv = face.surface().project_point(start);
                    let end_uv = face.surface().project_point(end);
                    let make_pcurve = |s: Option<(f64, f64)>, e: Option<(f64, f64)>| -> Curve2D {
                        let s2 = s.map_or(Point2::new(0.0, 0.0), |(u, v)| Point2::new(u, v));
                        let e2 = e.map_or(Point2::new(1.0, 0.0), |(u, v)| Point2::new(u, v));
                        let dir = e2 - s2;
                        let len = dir.length();
                        let direction = if len > 1e-12 {
                            Vec2::new(dir.x() / len, dir.y() / len)
                        } else {
                            Vec2::new(1.0, 0.0)
                        };
                        #[allow(clippy::expect_used)]
                        let line = Line2D::new(s2, direction)
                            .or_else(|_| Line2D::new(s2, Vec2::new(1.0, 0.0)))
                            .expect("unit direction (1,0) is always valid");
                        Curve2D::Line(line)
                    };
                    let pcurve = make_pcurve(start_uv, end_uv);

                    sections.push(SectionEdge {
                        curve_3d: edge.curve().clone(),
                        pcurve_a: pcurve.clone(),
                        pcurve_b: pcurve,
                        start,
                        end,
                        start_uv_a: start_uv.map(|(u, v)| Point2::new(u, v)),
                        end_uv_a: end_uv.map(|(u, v)| Point2::new(u, v)),
                        start_uv_b: start_uv.map(|(u, v)| Point2::new(u, v)),
                        end_uv_b: end_uv.map(|(u, v)| Point2::new(u, v)),
                        target_face: None,
                        pave_block_id: Some(pb_id.index()),
                    });
                }
            }
        }
    }

    // Deduplicate: remove section edges that are subsets of longer
    // collinear edges. This happens when both the FF phase and the
    // coplanar phase create section edges on the same line — the FF
    // edge spans the full face, the coplanar edge spans the inner
    // region only. Keeping both creates degenerate face splits.
    dedup_collinear_sections(&mut sections, tol);

    Some(sections)
}

/// The end UVs a section hands the face splitter, or none for the splitter
/// to recover from the pcurve.
fn section_end_uv_hints(
    curve_3d: &EdgeCurve,
    start: Point3,
    is_closed: bool,
    surface: &FaceSurface,
    pcurve: &brepkit_math::curves2d::Curve2D,
) -> (
    Option<brepkit_math::vec::Point2>,
    Option<brepkit_math::vec::Point2>,
) {
    // A closed section's pcurve ends where it starts, so a loop round the axis
    // of a periodic face takes its end UV from its run in u, and a loop round
    // a torus's tube from its run in v, which makes the face splitter see a
    // full-width cut.
    let (u_per, _v_per) = super::pcurve_compute::surface_periods(surface);
    if let Some((s, e)) = u_per
        .filter(|_| is_closed)
        .and_then(|period| closed_section_end_uvs(curve_3d, start, surface, period))
    {
        return (Some(s), Some(e));
    }
    if matches!(pcurve, brepkit_math::curves2d::Curve2D::Line(_)) {
        // Line2D pcurves use arc-length parameterization, so
        // `evaluate(1.0)` is one UV unit along the line, not the
        // endpoint (e.g. a horizontal circle on a cylinder maps
        // to a Line2D spanning the angular extent). Leave the
        // endpoints unset; downstream consumers fall back to
        // `uv_endpoints_from_pcurve`, which measures the true
        // 2D length.
        (None, None)
    } else {
        (Some(pcurve.evaluate(0.0)), Some(pcurve.evaluate(1.0)))
    }
}

/// The UVs at the ends of a closed section on a face periodic in `u`. The
/// end lies past the start by the section's run in `u`: one period for a loop
/// round the axis, either way, and none for a loop on one side of it. On a
/// torus `v` runs round the tube, and the end lies past the start by the
/// section's run in `v` too: one period for a loop round the tube, and none
/// for a loop round the axis or on one side of the tube. `None` when the
/// loop passes through the axis, or a torus's core circle, where `u` or `v`
/// has no value.
fn closed_section_end_uvs(
    curve_3d: &EdgeCurve,
    start: Point3,
    surface: &FaceSurface,
    period: f64,
) -> Option<(brepkit_math::vec::Point2, brepkit_math::vec::Point2)> {
    use brepkit_math::vec::{Point2, Vec3};
    let (su, sv) = surface.project_point(start)?;
    let v_period = super::pcurve_compute::surface_periods(surface).1;
    let conic_turns = |center: Point3, a: (Vec3, f64), b: (Vec3, f64)| -> Option<(f64, f64)> {
        let u = conic_turns_about_u_axis(surface, center, a, b)?;
        let v = match v_period {
            Some(_) => conic_turns_round_tube(surface, center, a, b)?,
            None => 0.0,
        };
        Some((u, v))
    };
    let (turns_u, turns_v) = match curve_3d {
        EdgeCurve::Line => return None,
        EdgeCurve::Circle(c) => conic_turns(
            c.center(),
            (c.u_axis(), c.radius()),
            (c.v_axis(), c.radius()),
        )?,
        EdgeCurve::Ellipse(e) => conic_turns(
            e.center(),
            (e.u_axis(), e.semi_major()),
            (e.v_axis(), e.semi_minor()),
        )?,
        EdgeCurve::NurbsCurve(n) => {
            let (run_u, run_v) = spline_run(n, n.domain(), surface)?;
            (
                (run_u / period).round(),
                v_period.map_or(0.0, |p| (run_v / p).round()),
            )
        }
    };
    let end_u = period.madd(turns_u, su);
    let end_v = v_period.map_or(sv, |p| p.madd(turns_v, sv));
    Some((Point2::new(su, sv), Point2::new(end_u, end_v)))
}

/// The frame `surface`'s `u` is read in: a point on its axis, and the axes
/// `u` runs from (`x`) and toward (`y`), so `u` is a point's angle about the
/// axis from `x`.
fn u_frame_of(
    surface: &FaceSurface,
) -> Option<(Point3, brepkit_math::vec::Vec3, brepkit_math::vec::Vec3)> {
    Some(match surface {
        FaceSurface::Cylinder(c) => (c.origin(), c.x_axis(), c.y_axis()),
        FaceSurface::Cone(c) => (c.apex(), c.x_axis(), c.y_axis()),
        FaceSurface::Sphere(s) => (s.center(), s.x_axis(), s.y_axis()),
        FaceSurface::Torus(t) => (t.center(), t.x_axis(), t.y_axis()),
        FaceSurface::Plane { .. } | FaceSurface::Nurbs(_) => return None,
    })
}

/// The turns a closed circle or ellipse makes about `surface`'s `u` axis, the
/// conic running from `a` toward `b` (each a unit axis with its radius). A
/// plane conic winds a line once when the line passes through the region it
/// bounds, and not at all otherwise. `None` when the conic comes within the
/// linear tolerance of the axis, where `u` has no value: there the count
/// turns on rounding. Clear of the axis, the count is exact: the axis then
/// meets the conic's plane at least that far from the conic, or lies too
/// near parallel to the plane to pass through the conic's region.
fn conic_turns_about_u_axis(
    surface: &FaceSurface,
    center: Point3,
    (a, ra): (brepkit_math::vec::Vec3, f64),
    (b, rb): (brepkit_math::vec::Vec3, f64),
) -> Option<f64> {
    let (on_axis, x, y) = u_frame_of(surface)?;
    let axis = x.cross(y).normalize().ok()?;
    let reach = (center - on_axis).length() + ra.max(rb);
    let tol = brepkit_math::tolerance::Tolerance::new().linear * reach.max(1.0);
    let normal = a.cross(b);
    let along = axis.dot(normal);
    if conic_axis_clearance(center, (a, ra), (b, rb), (on_axis, axis), along) <= tol
        && conic_axis_gap(center, (a, ra), (b, rb), on_axis, axis) <= tol
    {
        return None;
    }
    if along.abs() < 1e-12 {
        return Some(0.0);
    }
    let pierce = on_axis + axis * ((center - on_axis).dot(normal) / along);
    let d = pierce - center;
    let inside = (d.dot(a) / ra).powi(2) + (d.dot(b) / rb).powi(2);
    Some(if inside < 1.0 { along.signum() } else { 0.0 })
}

/// The turns a closed circle or ellipse makes round a torus's tube, the
/// angle `v`, the conic running from `a` toward `b` (each a unit axis with
/// its radius). A closed curve on the torus winds the tube as often as the
/// torus's core circle passes through the region it bounds, against the
/// conic's normal: a meridian circle once, a circle round the axis and a
/// small loop on the tube not at all. `None` on another surface, and when
/// the core comes within the linear tolerance of the conic, where `v` has
/// no value, or may: there the count turns on rounding.
fn conic_turns_round_tube(
    surface: &FaceSurface,
    center: Point3,
    (a, ra): (brepkit_math::vec::Vec3, f64),
    (b, rb): (brepkit_math::vec::Vec3, f64),
) -> Option<f64> {
    let FaceSurface::Torus(torus) = surface else {
        return None;
    };
    let (origin, x, y, big) = (
        torus.center(),
        torus.x_axis(),
        torus.y_axis(),
        torus.major_radius(),
    );
    let reach = (center - origin).length() + ra.max(rb) + big;
    let tol = brepkit_math::tolerance::Tolerance::new().linear * reach.max(1.0);
    let normal = a.cross(b);
    let core = |phi: f64| origin + (x * phi.cos() + y * phi.sin()) * big;
    // The core meets the conic's plane where `ca cos(phi) + cb sin(phi) =
    // -d`, at `psi -+ theta`. Along `phi` it crosses the plane with the
    // normal at `psi - theta`, and against it at `psi + theta`.
    let (ca, cb, d) = (
        big * normal.dot(x),
        big * normal.dot(y),
        normal.dot(origin - center),
    );
    let swing = ca.hypot(cb);
    let psi = cb.atan2(ca);
    if d.abs() + swing <= tol {
        // The core lies in the conic's plane, within the tolerance all
        // round: a circle of radius `big` about the foot of its centre. Each
        // point of the conic lies at least `near` from that foot and at most
        // `far` from it, exactly for a circle and as bounds for an ellipse.
        // The conic clears the core when those keep the tolerance from
        // `big` on one side, and then winds the tube nothing; else the two
        // may meet.
        let foot = origin - normal * d;
        let reach = (foot - center).length();
        let near = (reach - ra.max(rb)).max(ra.min(rb) - reach);
        let far = reach + ra.max(rb);
        return (near > big + tol || far < big - tol).then_some(0.0);
    }
    if swing <= d.abs() {
        // The core keeps to one side of the plane. Clear of it by more than
        // the tolerance, it cannot meet the conic. Nearer, it touches the
        // plane, and no clearance is proved.
        return (d.abs() - swing > tol).then_some(0.0);
    }
    let theta = (-d / swing).acos();
    let inside = |phi: f64| -> Option<bool> {
        let p = core(phi);
        if conic_axis_gap(center, (a, ra), (b, rb), p, normal) <= tol {
            return None;
        }
        let q = p - center;
        Some((q.dot(a) / ra).powi(2) + (q.dot(b) / rb).powi(2) < 1.0)
    };
    let against = f64::from(u8::from(inside(psi + theta)?));
    let along = f64::from(u8::from(inside(psi - theta)?));
    Some(against - along)
}

/// A lower bound on the distance from the conic `center + ra cos(t) a +
/// rb sin(t) b` to the line through `on_axis` along the unit `axis`, at no
/// more cost than a few products. Every point of the conic lies within `ra`
/// of its centre, and in its plane between `rb` and `ra` from the centre
/// (`ra >= rb` or the other way). A point of the plane `d` from where the axis
/// pierces it lies at least `d` times the sine of the axis's slope to the
/// plane (`along`, the axis on the plane's normal) from the axis.
fn conic_axis_clearance(
    center: Point3,
    (a, ra): (brepkit_math::vec::Vec3, f64),
    (b, rb): (brepkit_math::vec::Vec3, f64),
    (on_axis, axis): (Point3, brepkit_math::vec::Vec3),
    along: f64,
) -> f64 {
    let (near, far) = (ra.min(rb), ra.max(rb));
    let from_center = center - on_axis;
    let off_axis = (from_center - axis * from_center.dot(axis)).length() - far;
    if along.abs() < 1e-12 {
        return off_axis;
    }
    let normal = a.cross(b);
    let pierce = on_axis + axis * (from_center.dot(normal) / along);
    let spread = (pierce - center).length();
    let in_plane = (near - spread).max(spread - far);
    off_axis.max(in_plane * along.abs())
}

/// The least distance from the conic `center + ra cos(t) a + rb sin(t) b` to
/// the line through `on_axis` along the unit `axis`. Its square is a
/// trigonometric polynomial of degree two in `t`, with at most two minima:
/// each minimum among 256 samples is narrowed between its neighbours.
fn conic_axis_gap(
    center: Point3,
    (a, ra): (brepkit_math::vec::Vec3, f64),
    (b, rb): (brepkit_math::vec::Vec3, f64),
    on_axis: Point3,
    axis: brepkit_math::vec::Vec3,
) -> f64 {
    const SAMPLES: u32 = 256;
    let off = |v: brepkit_math::vec::Vec3| v - axis * v.dot(axis);
    let (c, a, b) = (off(center - on_axis), off(a) * ra, off(b) * rb);
    let square = |t: f64| {
        let (sin, cos) = t.sin_cos();
        (c + a * cos + b * sin).length_squared()
    };
    let step = std::f64::consts::TAU / f64::from(SAMPLES);
    let at = |k: u32| step * f64::from(k);
    let mut least = f64::INFINITY;
    for k in 0..SAMPLES {
        let here = square(at(k));
        least = least.min(here);
        let (before, after) = (square(at(k + SAMPLES - 1)), square(at(k + 1)));
        // A sample above either neighbour, or level with both, holds no
        // minimum to narrow.
        if here > before || here > after || !(here < before || here < after) {
            continue;
        }
        let (mut lo, mut hi) = (at(k) - step, at(k) + step);
        for _ in 0..100 {
            let third = (hi - lo) / 3.0;
            if square(lo + third) < square(hi - third) {
                hi -= third;
            } else {
                lo += third;
            }
        }
        least = least.min(square(0.5 * (lo + hi)));
    }
    least.sqrt()
}

/// The runs in `u`, and on a torus in `v`, along a spline from its parameter
/// `from` to its parameter `to`, in radians, proved piece by piece; the run in
/// `v` is `0` on another surface. A rational Bezier piece whose weights share
/// a sign lies in the hull of its control points. When that hull lies in an
/// open half-plane about the axis, seen along it, and keeps the linear
/// tolerance from it, the piece turns about the axis by the wrapped angle
/// between its ends. On a torus, when the hull's distances from the axis and
/// heights along it keep the tolerance to one side of the core circle's
/// point in each half-plane through the axis, the piece turns round the tube
/// by the wrapped angle between its ends too. Each span of the knots is
/// halved until its pieces pass. `None` when a piece still fails after many
/// halvings: the curve comes within the tolerance of the axis or the core,
/// where `u` or `v` has no value, or has a pole there.
pub(super) fn spline_run(
    curve: &brepkit_math::nurbs::curve::NurbsCurve,
    (from, to): (f64, f64),
    surface: &FaceSurface,
) -> Option<(f64, f64)> {
    use std::f64::consts::{PI, TAU};
    const MAX_HALVINGS: u32 = 48;
    let (on_axis, x, y) = u_frame_of(surface)?;
    let core = match surface {
        FaceSurface::Torus(t) => Some((t.major_radius(), t.z_axis())),
        FaceSurface::Plane { .. }
        | FaceSurface::Nurbs(_)
        | FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_) => None,
    };
    let wrap = |d: f64| TAU.madd(-(d / TAU).round(), d);
    let reach = curve
        .control_points()
        .iter()
        .map(|&p| (p - on_axis).length())
        .fold(1.0, f64::max);
    let tol = brepkit_math::tolerance::Tolerance::new().linear * reach;
    // How far the hull of points seen along the axis keeps from it: the
    // least distance to a segment between two of them, an edge of the hull
    // among them.
    let clearance = |pts: &[(f64, f64)]| {
        let mut least = f64::INFINITY;
        for (i, &(ax, ay)) in pts.iter().enumerate() {
            for &(bx, by) in &pts[i..] {
                let (ex, ey) = (bx - ax, by - ay);
                let len2 = ex.madd(ex, ey * ey);
                let f = if len2 > 0.0 {
                    (-(ax.madd(ex, ay * ey)) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                least = least.min(ex.madd(f, ax).hypot(ey.madd(f, ay)));
            }
        }
        least
    };
    // The wrapped turn from the first angle to the last, when every angle
    // lies within an open half-turn of the others.
    let turn_within_half = |angles: &[f64]| {
        let offsets: Vec<f64> = angles.iter().map(|&t| wrap(t - angles[0])).collect();
        let lo = offsets.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = offsets.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (hi - lo < PI - 1e-9).then(|| offsets[offsets.len() - 1])
    };
    let piece_turns = |hull: &[[f64; 4]]| -> Option<(f64, f64)> {
        let same_sign = hull.iter().all(|q| q[3] > 0.0) || hull.iter().all(|q| q[3] < 0.0);
        if !same_sign {
            return None;
        }
        // Each control point from the axis's point.
        let pts: Vec<brepkit_math::vec::Vec3> = hull
            .iter()
            .map(|q| Point3::new(q[0] / q[3], q[1] / q[3], q[2] / q[3]) - on_axis)
            .collect();
        // Seen along the axis.
        let seen: Vec<(f64, f64)> = pts.iter().map(|d| (d.dot(x), d.dot(y))).collect();
        let off_axis = clearance(&seen);
        if off_axis <= tol {
            return None;
        }
        let angles: Vec<f64> = seen.iter().map(|&(px, py)| py.atan2(px)).collect();
        let turn_u = turn_within_half(&angles)?;
        let Some((big, axis)) = core else {
            return Some((turn_u, 0.0));
        };
        // The hull lies clear of the axis in a half-plane, so its least
        // distance from the axis is its clearance, and its most, a convex
        // function's, at a control point; its height runs between its
        // control points' heights. The points of the half-plane through the
        // axis that it reaches lie in that box, and `v` is their angle about
        // the core's point there.
        let rho: Vec<f64> = seen.iter().map(|&(px, py)| px.hypot(py)).collect();
        let height: Vec<f64> = pts.iter().map(|d| d.dot(axis)).collect();
        let most = rho.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let low = height.iter().copied().fold(f64::INFINITY, f64::min);
        let high = height.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let clear = off_axis > big + tol || most < big - tol || low > tol || high < -tol;
        if !clear {
            return None;
        }
        let last = pts.len() - 1;
        let v = |k: usize| height[k].atan2(rho[k] - big);
        Some((turn_u, wrap(v(last) - v(0))))
    };
    let (lo, hi) = (from.min(to), from.max(to));
    let mut cuts = vec![lo];
    for &k in curve.knots() {
        if k > cuts[cuts.len() - 1] && k < hi {
            cuts.push(k);
        }
    }
    cuts.push(hi);
    let mut pieces: Vec<(f64, f64, u32)> = cuts
        .windows(2)
        .filter(|w| w[1] > w[0])
        .map(|w| (w[0], w[1], 0))
        .collect();
    let mut run = (0.0, 0.0);
    while let Some((a, b, halvings)) = pieces.pop() {
        let hull = brepkit_math::nurbs::decompose::curve_bezier_between(curve, a, b).ok()?;
        if let Some((du, dv)) = piece_turns(&hull) {
            run = (run.0 + du, run.1 + dv);
            continue;
        }
        if halvings == MAX_HALVINGS {
            return None;
        }
        let mid = 0.5 * (a + b);
        pieces.push((a, mid, halvings + 1));
        pieces.push((mid, b, halvings + 1));
    }
    Some(if to < from { (-run.0, -run.1) } else { run })
}

/// Whether the closed `curve` (a circle/ellipse) is contained within
/// `face`'s 3D extent (its outer-wire bounding box, expanded by tolerance).
///
/// Distinguishes a flush coplanar cap whose rim sits inside a wall (the
/// circle fits the wall → redundant, skip-safe) from a rim that extends
/// beyond a smaller partner face (e.g. a cylinder rim slicing a narrower
/// cylinder's cap → a real section that must split the partner, never skip).
fn circle_inside_face(
    topo: &Topology,
    face_id: FaceId,
    curve: &brepkit_topology::edge::EdgeCurve,
    tol: f64,
) -> bool {
    let Ok(face) = topo.face(face_id) else {
        return false;
    };
    let Ok(wire) = topo.wire(face.outer_wire()) else {
        return false;
    };
    let mut min = Point3::new(f64::MAX, f64::MAX, f64::MAX);
    let mut max = Point3::new(f64::MIN, f64::MIN, f64::MIN);
    let mut have = false;
    for oe in wire.edges() {
        let Ok(edge) = topo.edge(oe.edge()) else {
            return false;
        };
        let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
            return false;
        };
        let (sp, ep) = (sv.point(), ev.point());
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        for k in 0..=8 {
            #[allow(clippy::cast_precision_loss)]
            let frac = k as f64 / 8.0;
            let p = edge
                .curve()
                .evaluate_with_endpoints((t1 - t0).madd(frac, t0), sp, ep);
            min = Point3::new(min.x().min(p.x()), min.y().min(p.y()), min.z().min(p.z()));
            max = Point3::new(max.x().max(p.x()), max.y().max(p.y()), max.z().max(p.z()));
            have = true;
        }
    }
    if !have {
        return false;
    }

    // Closed Circle/Ellipse: evaluate_with_endpoints ignores the reference
    // points and dispatches to the parametric domain directly.
    let origin = Point3::new(0.0, 0.0, 0.0);
    let (t0, t1) = curve.domain_with_endpoints(origin, origin);
    for k in 0..16 {
        #[allow(clippy::cast_precision_loss)]
        let frac = k as f64 / 16.0;
        let p = curve.evaluate_with_endpoints((t1 - t0).madd(frac, t0), origin, origin);
        if p.x() < min.x() - tol
            || p.x() > max.x() + tol
            || p.y() < min.y() - tol
            || p.y() > max.y() + tol
            || p.z() < min.z() - tol
            || p.z() > max.z() + tol
        {
            return false;
        }
    }
    true
}

/// Check whether a closed section curve (Circle/Ellipse) coincides with
/// one of the face's own closed boundary edges.
fn closed_curve_coincides_with_boundary(
    topo: &Topology,
    face_id: FaceId,
    curve: &brepkit_topology::edge::EdgeCurve,
    tol: f64,
) -> bool {
    use brepkit_topology::edge::EdgeCurve;

    let circles_match = |a: &brepkit_math::curves::Circle3D, b: &brepkit_math::curves::Circle3D| {
        (a.center() - b.center()).length() < tol
            && (a.radius() - b.radius()).abs() < tol
            && a.normal().dot(b.normal()).abs() > 1.0 - 1e-9
    };
    let ellipses_match = |a: &brepkit_math::curves::Ellipse3D,
                          b: &brepkit_math::curves::Ellipse3D| {
        let geometry_matches = (a.center() - b.center()).length() < tol
            && (a.semi_major() - b.semi_major()).abs() < tol
            && (a.semi_minor() - b.semi_minor()).abs() < tol
            && a.normal().dot(b.normal()).abs() > 1.0 - 1e-9;
        if !geometry_matches {
            return false;
        }
        // When the semi-axes are equal the ellipse is a circle and the
        // major-axis direction is undefined, so only its length matters.
        if (a.semi_major() - a.semi_minor()).abs() < tol {
            return true;
        }
        // The major axis and its negation describe the same ellipse, so
        // compare directions up to sign.
        a.u_axis().dot(b.u_axis()).abs() > 1.0 - 1e-9
    };

    if !matches!(curve, EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_)) {
        return false;
    }

    let Ok(face) = topo.face(face_id) else {
        return false;
    };
    let wires: Vec<_> = std::iter::once(face.outer_wire())
        .chain(face.inner_wires().iter().copied())
        .collect();
    for wid in wires {
        let Ok(wire) = topo.wire(wid) else {
            continue;
        };
        for oe in wire.edges() {
            let Ok(edge) = topo.edge(oe.edge()) else {
                continue;
            };
            if edge.start() != edge.end() {
                continue;
            }
            let coincides = match (curve, edge.curve()) {
                (EdgeCurve::Circle(a), EdgeCurve::Circle(b)) => circles_match(a, b),
                (EdgeCurve::Ellipse(a), EdgeCurve::Ellipse(b)) => ellipses_match(a, b),
                _ => false,
            };
            if coincides {
                return true;
            }
        }
    }
    false
}

/// Whether the block `pb` of a section lies along the seam of `face`, a closed
/// B-spline wall: two walls flush all round meet in their common seam, which
/// the outline of each runs both ways already, and which splits neither.
fn along_own_seam(topo: &Topology, arena: &GfaArena, face: &Face, pb: PaveBlockId) -> bool {
    if !matches!(face.surface(), FaceSurface::Nurbs(_)) {
        return false;
    }
    let Ok(wire) = topo.wire(face.outer_wire()) else {
        return false;
    };
    arena
        .pb_to_cb
        .get(&pb)
        .and_then(|&cb| arena.common_blocks.get(cb))
        .is_some_and(|cb| {
            cb.pave_blocks.iter().any(|&other| {
                arena.pave_blocks.get(other).is_some_and(|o| {
                    let runs = wire.edges().iter();
                    runs.filter(|oe| oe.edge() == o.original_edge).count() > 1
                })
            })
        })
}

/// The common blocks the pieces of `curve_ds` lie in.
fn curve_blocks(
    arena: &GfaArena,
    curve_ds: &crate::ds::IntersectionCurveDS,
) -> Vec<crate::ds::CommonBlockId> {
    arena
        .collect_leaf_pave_blocks(&curve_ds.pave_blocks)
        .iter()
        .filter_map(|pb| arena.pb_to_cb.get(pb).copied())
        .collect()
}

/// What of a curve section a face takes.
enum SectionRuns {
    /// The whole curve.
    Whole,
    /// None of it.
    Nothing,
    /// Each run of pieces as its curve and its two ends.
    Pieces(Vec<(EdgeCurve, Point3, Point3)>),
    /// Some pieces lie on the face's boundary or on a block it took, and the
    /// rest cannot be read apart from them.
    Unread,
}

/// What of `curve_ds` the face `face_id` takes: the runs of its pieces that
/// lie in no common block with one of the face's own boundary edges and in
/// none of `taken`, each as the curve's window over the run between its end
/// vertices. Nothing where no piece is left, and the whole curve where every
/// piece is left. Where only some pieces are left, a closed piece, a missing
/// face, block or vertex, or a run with no window gives `Unread`.
fn section_runs(
    topo: &Topology,
    arena: &GfaArena,
    curve_ds: &crate::ds::IntersectionCurveDS,
    face_id: FaceId,
    taken: &std::collections::HashSet<crate::ds::CommonBlockId>,
    tol: f64,
) -> SectionRuns {
    use brepkit_topology::vertex::VertexId;
    let Ok(face) = topo.face(face_id) else {
        return SectionRuns::Unread;
    };
    let own: Vec<EdgeId> = std::iter::once(face.outer_wire())
        .chain(face.inner_wires().iter().copied())
        .filter_map(|wid| topo.wire(wid).ok())
        .flat_map(|wire| {
            wire.edges()
                .iter()
                .map(brepkit_topology::wire::OrientedEdge::edge)
                .collect::<Vec<_>>()
        })
        .collect();
    let mut pieces: Vec<(f64, f64, VertexId, VertexId, bool)> = Vec::new();
    for leaf in arena.collect_leaf_pave_blocks(&curve_ds.pave_blocks) {
        let Some(pb) = arena.pave_blocks.get(leaf) else {
            return SectionRuns::Unread;
        };
        // A piece off one of the curve's faces splits neither, as a piece
        // along the face's own edge does not.
        let on = arena.section_blocks_off_face.contains(&leaf)
            || arena.pb_to_cb.get(&leaf).is_some_and(|&cb| {
                taken.contains(&cb)
                    || arena.common_blocks.get(cb).is_some_and(|cb| {
                        cb.pave_blocks.iter().any(|&other| {
                            arena
                                .pave_blocks
                                .get(other)
                                .is_some_and(|o| own.contains(&o.original_edge))
                        })
                    })
            });
        let (a, b) = (
            arena.resolve_vertex(pb.start.vertex),
            arena.resolve_vertex(pb.end.vertex),
        );
        pieces.push(if pb.start.parameter <= pb.end.parameter {
            (pb.start.parameter, pb.end.parameter, a, b, on)
        } else {
            (pb.end.parameter, pb.start.parameter, b, a, on)
        });
    }
    if pieces.iter().all(|p| !p.4) {
        return SectionRuns::Whole;
    }
    if pieces.iter().all(|p| p.4) {
        return SectionRuns::Nothing;
    }
    if pieces.iter().any(|p| p.2 == p.3) {
        return SectionRuns::Unread;
    }
    pieces.sort_by(|x, y| x.0.total_cmp(&y.0));
    let point = |v: VertexId| {
        topo.vertex(v)
            .ok()
            .map(brepkit_topology::vertex::Vertex::point)
    };
    let mut runs = Vec::new();
    let mut k = 0;
    while k < pieces.len() {
        if pieces[k].4 {
            k += 1;
            continue;
        }
        let first = k;
        while k + 1 < pieces.len() && !pieces[k + 1].4 {
            k += 1;
        }
        let (lo, from) = (pieces[first].0, pieces[first].2);
        let (hi, to) = (pieces[k].1, pieces[k].3);
        let (Some(a), Some(b)) = (point(from), point(to)) else {
            return SectionRuns::Unread;
        };
        let Some(window) = run_window(&curve_ds.curve, (lo, hi), from != to, tol) else {
            return SectionRuns::Unread;
        };
        runs.push((window, a, b));
        k += 1;
    }
    SectionRuns::Pieces(runs)
}

/// The curve of a run of a section's pieces over `(t0, t1)`, to go with the
/// run's two end vertices. A line, circle or ellipse reads its span from those
/// ends, along its own way round, so it stands as it is where they are two
/// vertices. A NURBS curve is cut at the run's own parameters: read from its
/// ends it takes the whole window where one lies off it, and a window past
/// the run would give back the pieces beside it. It keeps a domain end only
/// where it is proved within `tol` of that end over the rest of the domain
/// there. `None` for a run of no length or past the curve's domain, for one
/// over the whole domain (it then holds every piece), and where a cut fails.
fn run_window(
    curve: &EdgeCurve,
    (t0, t1): (f64, f64),
    two_ends: bool,
    tol: f64,
) -> Option<EdgeCurve> {
    let EdgeCurve::NurbsCurve(n) = curve else {
        return two_ends.then(|| curve.clone());
    };
    let (d0, d1) = n.domain();
    if t1 <= t0 || t0 < d0 || t1 > d1 {
        return None;
    }
    let cut_start = t0 > d0 && !stays_within(n, (d0, t0), tol);
    let cut_end = t1 < d1 && !stays_within(n, (t1, d1), tol);
    if !cut_start && !cut_end {
        return None;
    }
    cut_window(n, (t0, t1), (cut_start, cut_end), tol).map(EdgeCurve::NurbsCurve)
}

/// The curve `n` cut at `t0` where `cut.0` and at `t1` where `cut.1`.
/// `None` where a cut fails, and where the cut curve is not the window: its
/// knots run back, or an end stands off the curve's point at that end of
/// the window by more than `tol`.
fn cut_window(
    n: &brepkit_math::nurbs::curve::NurbsCurve,
    (t0, t1): (f64, f64),
    (cut_start, cut_end): (bool, bool),
    tol: f64,
) -> Option<brepkit_math::nurbs::curve::NurbsCurve> {
    let tail = if cut_start {
        brepkit_math::nurbs::knot_ops::curve_split(n, t0).ok()?.1
    } else {
        n.clone()
    };
    let window = if cut_end {
        brepkit_math::nurbs::knot_ops::curve_split(&tail, t1)
            .ok()?
            .0
    } else {
        tail
    };
    let (d0, d1) = n.domain();
    let ends = (
        if cut_start { t0 } else { d0 },
        if cut_end { t1 } else { d1 },
    );
    window_holds(n, &window, ends, tol).then_some(window)
}

/// Whether `window` is the part of `n` between the parameters `ends`: its
/// knots never run back, and its two ends lie within `tol` of the points of
/// `n` at `ends`.
fn window_holds(
    n: &brepkit_math::nurbs::curve::NurbsCurve,
    window: &brepkit_math::nurbs::curve::NurbsCurve,
    (from, to): (f64, f64),
    tol: f64,
) -> bool {
    let (w0, w1) = window.domain();
    window.knots().windows(2).all(|k| k[0] <= k[1])
        && (window.evaluate(w0) - n.evaluate(from)).length() <= tol
        && (window.evaluate(w1) - n.evaluate(to)).length() <= tol
}

/// Whether the non-rational curve `n` stays within `tol` of its point at
/// `t0` over `(t0, t1)`: it moves no faster than the largest of its first
/// derivative's control points, so no farther than that speed times the
/// span. A knot of full multiplicity can break the curve there, past any
/// speed: one in the span holds the curve only where the two control points
/// it parts meet within rounding. A rational curve is never held so.
fn stays_within(
    n: &brepkit_math::nurbs::curve::NurbsCurve,
    (t0, t1): (f64, f64),
    tol: f64,
) -> bool {
    let Ok(p) = u32::try_from(n.degree()) else {
        return false;
    };
    if n.is_rational() || p == 0 {
        return false;
    }
    let (knots, points) = (n.knots(), n.control_points());
    let mut speed = 0.0_f64;
    for (i, pair) in points.windows(2).enumerate() {
        let (Some(&lo), Some(&hi)) = (knots.get(i + 1), knots.get(i + 1 + p as usize)) else {
            return false;
        };
        let step = (pair[1] - pair[0]).length();
        if hi > lo {
            speed = speed.max(step * f64::from(p) / (hi - lo));
        } else if lo >= t0 && lo <= t1 {
            let size = [pair[0], pair[1]]
                .iter()
                .map(|q| q.x().abs().max(q.y().abs()).max(q.z().abs()))
                .fold(0.0_f64, f64::max);
            if step > 8.0 * f64::EPSILON * size {
                return false;
            }
        }
    }
    speed * (t1 - t0) * (1.0 + 1e-9) <= tol
}

/// Whether a section sampled as `section_pts` (3D points along its interior)
/// lies entirely on one of `face`'s own boundary edges — i.e. it is a redundant
/// self-hole intersection that does not partition the face interior.
///
/// A section that rides one of the face's existing INNER-wire (hole) edges is
/// redundant: the hole boundary is already present, so re-tracing it adds no new
/// region. Threading it makes the planar arrangement weave a zero-area annulus
/// (a sub-face whose outer wire equals its inner wire), which over-shares every
/// ring edge and inverts the assembled shell — the 2×1/1×2 stacking-lip fuse
/// failure, where the lip's bottom annulus sits flush on the body's top and the
/// FF intersection re-traces the annulus's own opening ring.
///
/// Both wire kinds are tested. An inner-wire (hole) re-trace weaves a zero-area
/// annulus (the case above). An OUTER-wire re-trace is just as destructive: the
/// body's corner cylinders meet the lip's bottom plane exactly at its flush
/// outer rim, so the FF intersection arcs re-trace the lip ring's own outer
/// corner arcs; threading them makes the wire builder weave a snake wire that
/// multiply-traverses the rim, which saturates the shell flood-fill's edge
/// counts and orphans every face across the junction (the tilted-divider lip
/// fuse collapsed to the 14-face body exterior). Sections that only PARTLY ride
/// a boundary edge keep their pave — the all-interior-samples rule keeps any
/// section that enters face material, so a genuinely needed seam section (one
/// that crosses INTO the face) is never dropped.
fn section_on_existing_boundary(
    topo: &Topology,
    face_id: FaceId,
    section_pts: &[Point3],
    sec_endpoints: Option<(Point3, Point3)>,
    tol: f64,
) -> bool {
    if section_pts.is_empty() {
        return false;
    }
    let Ok(face) = topo.face(face_id) else {
        return false;
    };
    'sample: for p in section_pts {
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let Ok(wire) = topo.wire(wid) else { continue };
            for oe in wire.edges() {
                let Ok(edge) = topo.edge(oe.edge()) else {
                    continue;
                };
                let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                    continue;
                };
                let (bs, be) = (sv.point(), ev.point());
                if point_on_edge(edge.curve(), bs, be, *p, tol) {
                    continue 'sample;
                }
            }
        }
        // This sample is off every boundary edge → the section is not a pure
        // boundary re-trace → keep it (it may split the interior or seam a
        // neighbour).
        return false;
    }

    // Exemption: an OPEN section that duplicates a single existing OUTER-wire
    // edge EXACTLY (endpoint pair matches within the weld band) is safe to
    // thread — the wire builder welds identical duplicates — and load-bearing:
    // threading it is what routes the face through the split/rebuild path,
    // aligning its boundary partition with the other solid's coincident faces
    // (the shelled cup's rim/lip-base corner arcs; dropping them left the
    // lip-bottom ring unsplit and its inner rim unpaired against the cup
    // walls). Only SUB-SPAN re-traces (a 45°-split half of a whole corner-arc
    // edge, a straight run split at a divider crossing) corrupt the
    // arrangement, because the coincident pieces partition the same curve
    // differently.
    //
    // The exemption deliberately excludes INNER (hole) wires and
    // closed/degenerate sections (start ≈ end): a hole ring is a complete
    // closed boundary already, so re-threading ANY of its edges — whole or
    // partial — recreates the zero-area annulus this guard exists for (the
    // 2×1/1×2 stacking-lip fuse).
    if let Some((ss, se)) = sec_endpoints {
        let weld = tol * 100.0;
        // Endpoint matching uses a wider band than the closed-section test: a
        // grazing/tangential intersection can mislocate a section endpoint by
        // microns ALONG the boundary curve (positional error ~ sqrt of the
        // solver residual — measured 3.1 µm on the lip-corner arc) while the
        // section still rides the edge within `tol`. Genuine sub-span split
        // points (a 45° arc midpoint, a divider crossing) sit millimetres from
        // the edge endpoints, so 10 µm keeps a 100× separation margin.
        let endpoint_band = (tol * 1e5).max(weld);
        if (ss - se).length() >= weld
            && let Ok(wire) = topo.wire(face.outer_wire())
        {
            for oe in wire.edges() {
                let Ok(edge) = topo.edge(oe.edge()) else {
                    continue;
                };
                let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                    continue;
                };
                let (bs, be) = (sv.point(), ev.point());
                let fwd = (ss - bs).length() < endpoint_band && (se - be).length() < endpoint_band;
                let rev = (ss - be).length() < endpoint_band && (se - bs).length() < endpoint_band;
                if fwd || rev {
                    return false;
                }
            }
        }
    }

    true
}

/// `sections` less those duplicating one of a curved face's outer-wire edges
/// end to end, when at least one section is not such a duplicate.
/// On a B-spline face, a section every point of which lies on the other
/// sections (the same edge reached from two face pairs, or an edge and the
/// same curve in two pieces) is dropped: a tool's outline flush on a part's
/// B-spline wall arrives once from each face it bounds and again from the
/// planes meeting it, and the loops through the copies never close.
fn drop_sections_covered_by_others(
    topo: &Topology,
    face_id: FaceId,
    mut sections: Vec<SectionEdge>,
) -> Vec<SectionEdge> {
    const GAP: f64 = 1e-5;
    if !topo
        .face(face_id)
        .is_ok_and(|f| matches!(f.surface(), FaceSurface::Nurbs(_)))
        || sections.len() < 2
    {
        return sections;
    }
    // Each section's parameter range, read once: on a B-spline section it
    // projects both ends on to the curve, and the test below reads every
    // section at a few hundred parameters for each point of every other.
    let mut domains: Vec<(f64, f64)> = sections
        .iter()
        .map(|sec| sec.curve_3d.domain_with_endpoints(sec.start, sec.end))
        .collect();
    let at = |sec: &SectionEdge, (t0, t1): (f64, f64), t: f64| {
        sec.curve_3d
            .evaluate_with_endpoints(t0 + (t1 - t0) * t, sec.start, sec.end)
    };
    let gap = |sec: &SectionEdge, domain: (f64, f64), p: Point3| -> f64 {
        const N: u32 = 64;
        let (mut best, mut k_best) = (f64::INFINITY, 0);
        for k in 0..=N {
            let d = (at(sec, domain, f64::from(k) / f64::from(N)) - p).length();
            if d < best {
                (best, k_best) = (d, k);
            }
        }
        let (mut lo, mut hi) = (
            f64::from(k_best.saturating_sub(1)) / f64::from(N),
            f64::from((k_best + 1).min(N)) / f64::from(N),
        );
        for _ in 0..60 {
            let (a, b) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
            if (at(sec, domain, a) - p).length() <= (at(sec, domain, b) - p).length() {
                hi = b;
            } else {
                lo = a;
            }
        }
        best.min((at(sec, domain, 0.5 * (lo + hi)) - p).length())
    };
    let mut i = 0;
    while i < sections.len() {
        let covered = (0..=8).all(|k| {
            let p = at(&sections[i], domains[i], f64::from(k) / 8.0);
            sections
                .iter()
                .zip(&domains)
                .enumerate()
                .any(|(j, (other, &domain))| j != i && gap(other, domain, p) <= GAP)
        }) && (sections[i].start - sections[i].end).length() > GAP;
        if covered {
            sections.remove(i);
            domains.remove(i);
        } else {
            i += 1;
        }
    }
    sections
}

/// `sections` less each open circle or ellipse arc whose whole conic is
/// proved one curve, within `tol`, with a closed circle or ellipse among
/// them. A coplanar cap's rim lying flush on a plane arrives whole from the
/// wall it bounds and again, cut into arcs, from the coplanar phase; traced
/// twice, the disc it bounds came out twice and the cut kept the part whole
/// (a zome's pin sockets).
///
/// A section is closed only where its ends read it as a whole turn, as the
/// splitter reads it (`domain_with_endpoints`): a short arc whose ends lie
/// close holds no other arc of its curve.
fn drop_arcs_on_closed_sections(mut sections: Vec<SectionEdge>, tol: f64) -> Vec<SectionEdge> {
    use std::f64::consts::TAU;
    let conic = |c: &EdgeCurve| matches!(c, EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_));
    let whole = |s: &SectionEdge| {
        let (t0, t1) = s.curve_3d.domain_with_endpoints(s.start, s.end);
        (t1 - t0).abs() >= TAU - 1e-12
    };
    let closed: Vec<EdgeCurve> = sections
        .iter()
        .filter(|s| conic(&s.curve_3d) && whole(s))
        .map(|s| s.curve_3d.clone())
        .collect();
    if closed.is_empty() {
        return sections;
    }
    sections.retain(|s| {
        if !conic(&s.curve_3d) || whole(s) {
            return true;
        }
        !closed.iter().any(|c| {
            whole_conics_apart(&s.curve_3d, c) <= tol
                || super::face_splitter::conic_spans_one_curve(
                    (&s.curve_3d, (0.0, TAU)),
                    (c, (0.0, TAU)),
                    tol,
                ) == Some(true)
        })
    });
    sections
}

/// A bound on how far apart two whole circles or ellipses lie, each read
/// as `c + a cos t U + b sin t V` with its axes as stored, of any length.
/// The second is read from `t = phase`, either way round, where its two
/// semi-axes come nearest the first's: a flat ellipse's own parameter runs
/// far for a small step along it, and a nearly round one's axes turn far for
/// a small change of shape. Its point there stands from the first's at `t` by
/// the centres' gap plus `cos t A + sin t B`, at most `hypot(|A|, |B|)`, `A`
/// and `B` the gaps between the semi-axes so read. NaN for any other curve.
/// The splitter's bounds read a conic in a unit frame, which an ellipse whose
/// axes a file rounded off unit lacks. Two conics of one definition stand 0
/// apart however far from the origin, where the rounding alone would part them.
pub(super) fn whole_conics_apart(a: &EdgeCurve, b: &EdgeCurve) -> f64 {
    use brepkit_math::vec::Vec3;
    let form = |e: &EdgeCurve| -> Option<(Point3, f64, f64, Vec3, Vec3)> {
        match e {
            EdgeCurve::Circle(c) => {
                Some((c.center(), c.radius(), c.radius(), c.u_axis(), c.v_axis()))
            }
            EdgeCurve::Ellipse(el) => Some((
                el.center(),
                el.semi_major(),
                el.semi_minor(),
                el.u_axis(),
                el.v_axis(),
            )),
            EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => None,
        }
    };
    let (Some(first), Some(second)) = (form(a), form(b)) else {
        return f64::NAN;
    };
    if first == second {
        return 0.0;
    }
    let ((ca, aa, ba, ua, va), (cb, ab, bb, ub, vb)) = (first, second);
    let size = |p: Point3| p.x().abs().max(p.y().abs()).max(p.z().abs());
    let reach = |s: f64, u: Vec3, t: f64, v: Vec3| s.madd(u.length(), t * v.length());
    let rounding =
        16.0 * f64::EPSILON * (size(ca) + size(cb) + reach(aa, ua, ba, va) + reach(ab, ub, bb, vb));
    let centres = (ca - cb).length();
    let (ua, va) = (ua * aa, va * ba);
    let [with, against] = [1.0, -1.0].map(|way| {
        let (ub, vb) = (ub * ab, vb * (way * bb));
        let phase = (ua.dot(vb) - va.dot(ub)).atan2(ua.dot(ub) + va.dot(vb));
        let (sin, cos) = phase.sin_cos();
        let (major, minor) = (ub * cos + vb * sin - ua, vb * cos - ub * sin - va);
        major.length().hypot(minor.length())
    });
    centres + with.min(against) + rounding
}

fn drop_boundary_duplicates_beside_real_sections(
    topo: &Topology,
    face_id: FaceId,
    sections: Vec<SectionEdge>,
    tol: f64,
) -> Vec<SectionEdge> {
    let Ok(face) = topo.face(face_id) else {
        return sections;
    };
    if matches!(face.surface(), FaceSurface::Plane { .. }) || sections.len() < 2 {
        return sections;
    }
    let Ok(wire) = topo.wire(face.outer_wire()) else {
        return sections;
    };
    let band = (tol * 1e5).max(tol * 100.0);
    let duplicate = |s: &SectionEdge| {
        if (s.start - s.end).length() < band {
            return false;
        }
        let (t0, t1) = s.curve_3d.domain_with_endpoints(s.start, s.end);
        let mid = s
            .curve_3d
            .evaluate_with_endpoints(0.5 * (t0 + t1), s.start, s.end);
        wire.edges().iter().any(|oe| {
            let Ok(edge) = topo.edge(oe.edge()) else {
                return false;
            };
            let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                return false;
            };
            let (bs, be) = (sv.point(), ev.point());
            let ends = ((s.start - bs).length() < band && (s.end - be).length() < band)
                || ((s.start - be).length() < band && (s.end - bs).length() < band);
            ends && point_on_edge(edge.curve(), bs, be, mid, tol * 100.0)
        })
    };
    let flags: Vec<bool> = sections.iter().map(duplicate).collect();
    if flags.iter().all(|&d| d) || !flags.iter().any(|&d| d) {
        return sections;
    }
    sections
        .into_iter()
        .zip(flags)
        .filter_map(|(s, d)| (!d).then_some(s))
        .collect()
}

/// Whether `p` lies on the edge's true geometry within `tol` (perpendicular
/// distance for a Line; in-plane + radial distance with an arc-span containment
/// test for a Circle/Ellipse). NURBS edges are not boundary candidates here.
fn point_on_edge(
    curve: &brepkit_topology::edge::EdgeCurve,
    start: Point3,
    end: Point3,
    p: Point3,
    tol: f64,
) -> bool {
    use brepkit_topology::edge::EdgeCurve;
    match curve {
        EdgeCurve::Line => point_to_segment_dist_3d(p, start, end) < tol,
        EdgeCurve::Circle(c) => {
            // True 3D distance from p to the circle is the hypotenuse of the
            // off-plane and radial errors; checking the two independently
            // (each < tol) would admit a point up to √2·tol off the curve and
            // could drop a non-redundant section.
            let radial = p - c.center();
            let off_plane = radial.dot(c.normal());
            let in_plane = radial - c.normal() * off_plane;
            let radial_err = in_plane.length() - c.radius();
            if off_plane.hypot(radial_err) > tol {
                return false;
            }
            // p is on the full circle; confirm its angle lies within the arc
            // span [t0, t1] derived from the edge's endpoints. `c.project`
            // returns the angle in the circle's frame; compare via the same
            // CCW-delta convention `domain_with_endpoints` uses.
            arc_param_contains(c.project(p), c.project(start), c.project(end), start, end)
        }
        EdgeCurve::Ellipse(e) => {
            let radial = p - e.center();
            let off_plane = radial.dot(e.normal());
            if off_plane.abs() > tol {
                return false;
            }
            // On-ellipse test: the evaluated point at p's projected angle must
            // match p (the ellipse radius varies with angle, so a fixed-radius
            // test does not apply).
            let ang = e.project(p);
            if (e.evaluate(ang) - p).length() > tol {
                return false;
            }
            arc_param_contains(ang, e.project(start), e.project(end), start, end)
        }
        EdgeCurve::NurbsCurve(_) => false,
    }
}

/// Whether angle `a` lies within the CCW arc span from `a0` to `a1`, matching
/// the convention `EdgeCurve::domain_with_endpoints` uses (a closed full circle
/// when the endpoints coincide). Angles are in radians in the curve's frame.
fn arc_param_contains(a: f64, a0: f64, a1: f64, start: Point3, end: Point3) -> bool {
    use std::f64::consts::TAU;
    if (start - end).length() < 1e-9 {
        return true; // full closed circle/ellipse
    }
    let span = (a1 - a0).rem_euclid(TAU);
    let span = if span < 1e-12 { TAU } else { span };
    let rel = (a - a0).rem_euclid(TAU);
    // `rel` is the CCW offset from the start, so the start (rel == 0) is
    // inherently inclusive; the `+ 1e-6` keeps the end inclusive against
    // round-off (a point just past the start wraps to rel ≈ TAU and stays out).
    rel <= span + 1e-6
}

/// Sample interior 3D points along an intersection curve using its OWN
/// parametric range (`curve_ds.t_range`). The endpoints are excluded — they
/// always coincide with the face boundary where the section meets it; only the
/// interior reveals whether the section enters the face material or rides a
/// boundary edge. Used by [`section_on_existing_boundary`].
fn sample_curve_interior(curve_ds: &crate::ds::IntersectionCurveDS) -> Vec<Point3> {
    use brepkit_math::vec::Point3;
    const SAMPLES: usize = 9;
    let (t0, t1) = curve_ds.t_range;
    let dummy = Point3::new(0.0, 0.0, 0.0);
    let mut pts = Vec::with_capacity(SAMPLES - 1);
    for k in 1..SAMPLES {
        #[allow(clippy::cast_precision_loss)]
        let frac = k as f64 / SAMPLES as f64;
        pts.push(
            curve_ds
                .curve
                .evaluate_with_endpoints((t1 - t0).madd(frac, t0), dummy, dummy),
        );
    }
    pts
}

/// Find the overall 3D start/end points of an intersection curve
/// by evaluating at the curve's parametric endpoints.
///
/// This function is only called for non-Line curves (Circle, Ellipse, NURBS).
/// For these types, `evaluate_with_endpoints` ignores the start/end reference
/// points entirely — they dispatch to `ParametricCurve::evaluate(t)`.
fn curve_endpoints(
    topo: &Topology,
    arena: &GfaArena,
    curve_ds: &crate::ds::IntersectionCurveDS,
) -> (Option<Point3>, Option<Point3>) {
    use brepkit_math::vec::Point3;

    let (t0, t1) = curve_ds.t_range;
    // Non-Line curves evaluate directly at their parametric endpoints.
    // The dummy reference points are unused by Circle/Ellipse/NURBS evaluation.
    let dummy = Point3::new(0.0, 0.0, 0.0);
    let start_3d = curve_ds.curve.evaluate_with_endpoints(t0, dummy, dummy);
    let end_3d = curve_ds.curve.evaluate_with_endpoints(t1, dummy, dummy);
    // A marched/fitted curve evaluates off the exact junction its mint
    // snapped the pave vertices to (boundary-foot anchors); downstream boundary
    // splitters gate on the exact 1e-7 tolerance, so hand back the VERTEX
    // positions when they are the same endpoints: never a repositioning,
    // only the exact-snap variant of the same point. The band is the junction
    // registry's weld (1000x the linear tolerance): a fitted cylinder x NURBS
    // window end lands 1.03e-5 off the triple junction that a plane x NURBS
    // section trimmed at the same edge ends on exactly. An end FF landed on
    // where a boundary edge of one face crosses the other is that crossing,
    // up to the adoption ceiling: a fitted edge's crossing stands 1.4e-4 off
    // the pair's fitted curve.
    if curve_ds.pave_blocks.len() == 1
        && !matches!(curve_ds.curve, brepkit_topology::edge::EdgeCurve::Line)
        && let Some(pb) = arena.pave_blocks.get(curve_ds.pave_blocks[0])
        && let (Ok(sv), Ok(ev)) = (topo.vertex(pb.start.vertex), topo.vertex(pb.end.vertex))
    {
        let bounds = |face: brepkit_topology::face::FaceId, edge| {
            topo.face(face).is_ok_and(|f| {
                std::iter::once(f.outer_wire())
                    .chain(f.inner_wires().iter().copied())
                    .filter_map(|w| topo.wire(w).ok())
                    .any(|w| w.edges().iter().any(|oe| oe.edge() == edge))
            })
        };
        // The section's end vertex is minted at the crossing's position, so
        // the crossing is found where it lies, not by id.
        let crossing = |v: brepkit_topology::vertex::VertexId| {
            let Ok(at) = topo.vertex(v).map(brepkit_topology::vertex::Vertex::point) else {
                return false;
            };
            arena.interference.ef.iter().any(|interf| {
                matches!(
                    interf,
                    crate::ds::Interference::EF {
                        edge,
                        face,
                        new_vertex: Some(nv),
                        ..
                    } if topo
                        .vertex(arena.resolve_vertex(*nv))
                        .is_ok_and(|x| (x.point() - at).length() <= 1e-7)
                        && ((*face == curve_ds.face_a && bounds(curve_ds.face_b, *edge))
                            || (*face == curve_ds.face_b && bounds(curve_ds.face_a, *edge)))
                )
            })
        };
        // Phase FF ends a section at a crossing as far off as ten times the
        // crossing vertex's tolerance and grows the tolerance to hold the
        // end: within that tolerance, the vertex is the end.
        let within = |gap: f64, v: brepkit_topology::vertex::VertexId| {
            gap <= 1e-4
                || (gap
                    <= topo
                        .vertex(v)
                        .map_or(0.0, brepkit_topology::vertex::Vertex::tolerance)
                        .max(1e-3)
                    && crossing(v))
        };
        let (svp, evp) = (sv.point(), ev.point());
        if within((svp - start_3d).length(), pb.start.vertex)
            && within((evp - end_3d).length(), pb.end.vertex)
        {
            return (Some(svp), Some(evp));
        }
    }
    (Some(start_3d), Some(end_3d))
}

/// A section's NURBS curve cut to its window when an end vertex lies off
/// it. An edge reads its span by projecting its vertices, and a vertex
/// snapped onto a boundary junction a few 1e-5 off the curve fails that
/// reading, which then takes the whole curve: a section window on a band
/// read as its marched curve end to end, and the face splitter cut it at
/// its own start. Cut to the window, the whole curve is the window. Split
/// operand edges keep their shared curve, which coincident faces pair on.
///
/// A window of a closed curve is cut out too. Its two ends split the loop
/// into two arcs, and the edge run from end to start cannot tell which one
/// it is: past half the loop it read the whole loop, through its own ends.
///
/// The cut is at the range's own parameters. A domain end stays only where
/// the curve is proved within `tol` of it over the rest of the domain there
/// ([`stays_within`]).
fn window_curve(
    curve: &EdgeCurve,
    (t0, t1): (f64, f64),
    (start, end): (brepkit_math::vec::Point3, brepkit_math::vec::Point3),
    tol: f64,
) -> SectionWindow {
    // The span reading's own on-curve band.
    const ON_CURVE: f64 = 1e-5;
    let EdgeCurve::NurbsCurve(n) = curve else {
        return SectionWindow::Whole;
    };
    let (d0, d1) = n.domain();
    let off = |p: brepkit_math::vec::Point3| {
        brepkit_math::nurbs::projection::project_point_to_curve(n, p, 1e-9)
            .map_or(true, |c| c.distance >= ON_CURVE)
    };
    let closed = (n.evaluate(d0) - n.evaluate(d1)).length() < ON_CURVE;
    if !closed && !off(start) && !off(end) {
        return SectionWindow::Whole;
    }
    if t1 <= t0 || t0 < d0 || t1 > d1 {
        return SectionWindow::Unread;
    }
    let cut_start = t0 > d0 && !stays_within(n, (d0, t0), tol);
    let cut_end = t1 < d1 && !stays_within(n, (t1, d1), tol);
    if !cut_start && !cut_end {
        return SectionWindow::Whole;
    }
    cut_window(n, (t0, t1), (cut_start, cut_end), tol).map_or(SectionWindow::Unread, |w| {
        SectionWindow::Cut(EdgeCurve::NurbsCurve(w))
    })
}

/// What a section's edge takes of its curve over the section's range.
enum SectionWindow {
    /// The whole curve: its ends lie on an open curve, which reads the range
    /// from them, or the range is the curve's whole domain within `tol`.
    Whole,
    /// The curve cut to the range.
    Cut(EdgeCurve),
    /// A range the curve is not cut to where it must be: past the domain, of
    /// no length, or a cut that fails.
    Unread,
}

/// Sub-intervals of the straight section `start..end` NOT covered by any
/// collinear boundary Line edge of `face_id` (outer or inner wires).
///
/// A section flagged as a boundary re-trace can still extend past the edge it
/// rides at one or both ends; those extensions are genuine interior splitters
/// (the label-tab back-plane chord riding the cavity back line but jutting
/// into each rounded-corner crescent). Coverage is computed with exact
/// interval arithmetic so an arbitrarily small extension survives. Extensions
/// shorter than the weld band (100·tol) are noise and skipped.
fn line_section_boundary_extensions(
    topo: &Topology,
    face_id: FaceId,
    start: Point3,
    end: Point3,
    tol: f64,
) -> Vec<(Point3, Point3)> {
    line_section_uncovered_pieces(topo, face_id, start, end, tol).unwrap_or_default()
}

/// [`line_section_boundary_extensions`] that also says whether any collinear
/// boundary edge covers part of the section: `None` when nothing does (the
/// section is not riding a boundary edge at all), `Some(pieces)` otherwise,
/// empty when the boundary covers all of it.
fn line_section_uncovered_pieces(
    topo: &Topology,
    face_id: FaceId,
    start: Point3,
    end: Point3,
    tol: f64,
) -> Option<Vec<(Point3, Point3)>> {
    let weld = tol * 100.0;
    let dir = end - start;
    let len = dir.length();
    if len <= weld {
        return None;
    }
    let u = dir * (1.0 / len);
    let face = topo.face(face_id).ok()?;
    let mut cover: Vec<(f64, f64)> = Vec::new();
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        let Ok(wire) = topo.wire(wid) else { continue };
        for oe in wire.edges() {
            let Ok(edge) = topo.edge(oe.edge()) else {
                continue;
            };
            if !matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line) {
                continue;
            }
            let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                continue;
            };
            let (bs, be) = (sv.point(), ev.point());
            let off0 = ((bs - start) - u * (bs - start).dot(u)).length();
            let off1 = ((be - start) - u * (be - start).dot(u)).length();
            if off0 > weld || off1 > weld {
                continue;
            }
            let t0 = (bs - start).dot(u);
            let t1 = (be - start).dot(u);
            let (lo, hi) = (t0.min(t1).max(0.0), t0.max(t1).min(len));
            if hi - lo > tol {
                cover.push((lo, hi));
            }
        }
    }
    if cover.is_empty() {
        return None;
    }
    cover.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut exts = Vec::new();
    let mut cur = 0.0_f64;
    for &(lo, hi) in &cover {
        if lo > cur + weld {
            exts.push((cur, lo));
        }
        cur = cur.max(hi);
    }
    if len > cur + weld {
        exts.push((cur, len));
    }
    Some(
        exts.into_iter()
            .map(|(a, b)| (start + u * a, start + u * b))
            .collect(),
    )
}

/// Push a plain straight section with a Line2D pcurve (the PaveBlock-arm
/// construction) — used for salvaged boundary-extension segments.
fn push_plain_line_section(
    sections: &mut Vec<SectionEdge>,
    face: &brepkit_topology::face::Face,
    start: Point3,
    end: Point3,
) {
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use brepkit_math::vec::{Point2, Vec2};

    let start_uv = face.surface().project_point(start);
    let end_uv = face.surface().project_point(end);
    let s2 = start_uv.map_or(Point2::new(0.0, 0.0), |(u, v)| Point2::new(u, v));
    let e2 = end_uv.map_or(Point2::new(1.0, 0.0), |(u, v)| Point2::new(u, v));
    let d = e2 - s2;
    let dl = d.length();
    let direction = if dl > 1e-12 {
        Vec2::new(d.x() / dl, d.y() / dl)
    } else {
        Vec2::new(1.0, 0.0)
    };
    let Ok(line) = Line2D::new(s2, direction).or_else(|_| Line2D::new(s2, Vec2::new(1.0, 0.0)))
    else {
        return;
    };
    let pcurve = Curve2D::Line(line);
    sections.push(SectionEdge {
        curve_3d: brepkit_topology::edge::EdgeCurve::Line,
        pcurve_a: pcurve.clone(),
        pcurve_b: pcurve,
        start,
        end,
        start_uv_a: start_uv.map(|(u, v)| Point2::new(u, v)),
        end_uv_a: end_uv.map(|(u, v)| Point2::new(u, v)),
        start_uv_b: start_uv.map(|(u, v)| Point2::new(u, v)),
        end_uv_b: end_uv.map(|(u, v)| Point2::new(u, v)),
        target_face: None,
        pave_block_id: None,
    });
}

/// Remove section edges that are subsets of longer collinear edges.
fn dedup_collinear_sections(sections: &mut Vec<SectionEdge>, tol: f64) {
    if sections.len() < 2 {
        return;
    }

    let n = sections.len();
    let mut to_remove = vec![false; n];

    // A section whose ends (nearly) meet, a closed rim, takes no part: as the
    // first of a pair its chord is too short to give a line, and as the
    // second its interval along any line is shorter than the overlap the
    // test needs. A face cut by many holes carries one rim per hole. Nor does
    // a circle or ellipse arc: it never runs along a line, and the line along
    // its chord (a circle crossed by a line) bounds the segment between them.
    let open: Vec<usize> = (0..n)
        .filter(|&k| {
            (sections[k].end - sections[k].start).length() >= tol * 0.5
                && !matches!(
                    sections[k].curve_3d,
                    EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_)
                )
        })
        .collect();
    for (a, &i) in open.iter().enumerate() {
        if to_remove[i] {
            continue;
        }
        for &j in &open[a + 1..] {
            if to_remove[j] {
                continue;
            }

            let si = &sections[i];
            let sj = &sections[j];

            // Check collinearity: direction vectors must be parallel
            let di = sj.end - sj.start;
            let dj = si.end - si.start;
            let cross = di.cross(dj);
            if cross.length() > tol * 10.0 {
                continue;
            }

            // Check if on the same line: distance from si.start to line(sj)
            let to_sj = si.start - sj.start;
            let dj_len = dj.length();
            if dj_len < tol {
                continue;
            }
            let dj_unit = dj * (1.0 / dj_len);
            let perp = to_sj - dj_unit * to_sj.dot(dj_unit);
            if perp.length() > tol * 10.0 {
                continue;
            }

            // Collinear and on the same infinite line, but possibly DISJOINT or
            // merely ADJACENT:
            //  - DISJOINT: two notches on opposite walls cut the same rim along
            //    the same x = ±cut_hw line, yet their cut segments sit at
            //    opposite ends of the face and must both survive.
            //  - ADJACENT: two PaveBlock fragments of one wall meeting end-to-end
            //    at a shared junction vertex (e.g. a wall split into two faces by
            //    a wall cutout). The junction carries sub-tolerance float noise,
            //    so the two intervals overlap by a tiny sliver (~1e-3, well above
            //    the 1e-7 linear tol) — but neither is a subset of the other and
            //    dropping the shorter one deletes a genuine boundary piece (the
            //    honeycomb-cut cap corner cell then never closes → open shell).
            // Only treat the shorter section as a redundant subset when it is
            // (nearly) FULLY CONTAINED in the longer one (a coplanar inner-region
            // edge nested in the full-face FF edge): the overlap must cover
            // essentially the whole shorter segment, not just a junction sliver.
            // Project both segments onto the shared line and compare intervals.
            let proj = |p: Point3, origin: Point3| (p - origin).dot(dj_unit);
            let (ia0, ia1) = (proj(si.start, sj.start), proj(si.end, sj.start));
            let (ib0, ib1) = (proj(sj.start, sj.start), proj(sj.end, sj.start));
            let (ia_lo, ia_hi) = (ia0.min(ia1), ia0.max(ia1));
            let (ib_lo, ib_hi) = (ib0.min(ib1), ib0.max(ib1));
            let overlap = ia_hi.min(ib_hi) - ia_lo.max(ib_lo);
            if overlap <= tol {
                continue;
            }

            let len_i = (si.end - si.start).length();
            let len_j = (sj.end - sj.start).length();
            let shorter_len = len_i.min(len_j);
            // Containment guard: the shorter segment is a redundant subset only
            // when the overlap spans (almost) its entire length. An adjacent pair
            // sharing a noisy junction overlaps by far less than the shorter
            // length, so it falls through and both survive.
            if overlap < shorter_len - tol * 10.0 {
                continue;
            }

            // Overlapping collinear sections, shorter fully contained — remove it.
            if len_i < len_j - tol {
                to_remove[i] = true;
            } else if len_j < len_i - tol {
                to_remove[j] = true;
            }
            // If equal length, keep both (they might be distinct edges)
        }
    }

    let removed = to_remove.iter().filter(|&&r| r).count();
    if removed > 0 {
        let mut idx = 0;
        sections.retain(|_| {
            let keep = !to_remove[idx];
            idx += 1;
            keep
        });
        log::debug!("dedup_collinear_sections: removed {removed} subset edges");
    }
}

/// Intersect a section line with a curved boundary edge's TRUE geometry,
/// keeping only crossings that fall on the actual arc span (between the edge's
/// start/end vertices, on the side through its midpoint) — not the full circle.
///
/// `edge_start`/`edge_end` are the wire-oriented endpoints; `forward` says
/// whether that order is the edge's stored order, which fixes the arc: a
/// circle edge runs counter-clockwise from its stored start to its stored
/// end, so a major arc (a rim remainder above a half turn) is the long way
/// round and its short complement must not admit crossings.
///
/// Returns the 3D crossing points (with the edge's angle, unused by callers).
#[allow(clippy::too_many_arguments)]
fn arc_segment_crossings(
    curve: &EdgeCurve,
    edge_start: Point3,
    edge_end: Point3,
    closed: bool,
    forward: bool,
    line_start: Point3,
    line_end: Point3,
    tol: f64,
    plane_normal: Option<brepkit_math::vec::Vec3>,
) -> Vec<(Point3, f64)> {
    let (stored_start, stored_end) = if forward {
        (edge_start, edge_end)
    } else {
        (edge_end, edge_start)
    };
    let circle = match curve {
        EdgeCurve::Circle(c) => c,
        // An ellipse arc (a tilted earlier cut's trace on a cylinder) puts
        // the signed side ((C(t) - S) x D) . n = A + B cos t + E sin t, whose
        // roots solve exactly: sampling the side loses both crossings of a
        // run that passes just inside the ellipse between two samples.
        EdgeCurve::Ellipse(e) => {
            let Some(n) = plane_normal else {
                return Vec::new();
            };
            let w = (line_end - line_start).cross(n);
            let a = (e.center() - line_start).dot(w);
            let b = e.semi_major() * e.u_axis().dot(w);
            let c = e.semi_minor() * e.v_axis().dot(w);
            let reach = b.hypot(c);
            if !a.is_finite() || !reach.is_finite() || a.abs() >= reach {
                return Vec::new();
            }
            let (phase, half) = (c.atan2(b), (-a / reach).acos());
            let (t0, t1) = curve.domain_with_endpoints(stored_start, stored_end);
            let eps = 1e-6;
            let mut hits: Vec<(Point3, f64)> = Vec::new();
            for t in [phase - half, phase + half] {
                let rel = (t - t0).rem_euclid(std::f64::consts::TAU);
                let p = e.evaluate(t);
                if (closed || rel <= t1 - t0 + eps || rel >= std::f64::consts::TAU - eps)
                    && hits.iter().all(|(q, _)| (*q - p).length() >= tol)
                {
                    hits.push((p, t));
                }
            }
            return hits;
        }
        // A NURBS boundary edge (e.g. a revolve's arc, which serializes as
        // NurbsCurve rather than Circle) is intersected with the section line
        // by sampled sign-change bisection in the face plane: the signed side
        // function s(t) = ((C(t) - S) x D) . n has a root at each crossing.
        // Bounded cost (33 evaluations plus ~48 bisection steps per root);
        // the bezier-clipping variant decomposed the same boundary edge once
        // per section and regressed the honeycomb fixture 150x. On a cylinder
        // or cone the caller passes the surface normal along the ruling; any
        // other curved face keeps the chord fallback. Clipping such an edge
        // by its CHORD
        // put a coaxial revolve cut's section endpoints 0.75 mm inside the
        // face, where the splitter could not anchor them and declined every
        // split.
        EdgeCurve::NurbsCurve(_) => {
            let Some(n) = plane_normal else {
                return Vec::new();
            };
            let dir = line_end - line_start;
            let side = |p: Point3| (p - line_start).cross(dir).dot(n);
            let eval = super::pcurve_compute::edge_point_at(curve, stored_start, stored_end);
            let mut hits = Vec::new();
            let mut prev_f = 0.0_f64;
            let mut prev_s = side(eval(0.0));
            for i in 1..=32 {
                let f = f64::from(i) / 32.0;
                let sv = side(eval(f));
                if prev_s == 0.0 || (prev_s < 0.0) != (sv < 0.0) {
                    let (mut lo, mut hi, mut slo) = (prev_f, f, prev_s);
                    for _ in 0..48 {
                        let mid = 0.5 * (lo + hi);
                        let sm = side(eval(mid));
                        if (slo < 0.0) == (sm < 0.0) {
                            lo = mid;
                            slo = sm;
                        } else {
                            hi = mid;
                        }
                    }
                    hits.push((eval(0.5 * (lo + hi)), 0.0));
                }
                prev_f = f;
                prev_s = sv;
            }
            if std::env::var("BK_ARC").is_ok() {
                log::debug!(
                    "ARC nurbs hits={} s0={:.4} sN={:.4} es=({:.3},{:.3},{:.3}) ee=({:.3},{:.3},{:.3})",
                    hits.len(),
                    side(eval(0.0)),
                    side(eval(1.0)),
                    edge_start.x(),
                    edge_start.y(),
                    edge_start.z(),
                    edge_end.x(),
                    edge_end.y(),
                    edge_end.z()
                );
            }
            return hits;
        }
        // A Line has no true-arc geometry and falls back to the chord
        // (handled by the line-line crossing in the caller).
        EdgeCurve::Line => return Vec::new(),
    };
    let hits = circle.intersect_segment(line_start, line_end, tol);
    if hits.is_empty() {
        return hits;
    }
    // A CLOSED rim edge (vertex identity, per the caller) covers the whole
    // circle: every hit is on the arc.
    if closed {
        return hits;
    }
    // The edge's native span: counter-clockwise in the circle's own
    // parameter from its stored start to its stored end. A hit is on the
    // arc when its angle, taken counter-clockwise from the start, does not
    // exceed that span; both endpoints are inclusive. A directed interval
    // is what settles a half-turn edge (an unsigned angular distance cannot
    // tell its two semicircles apart) and keeps a hit that lands exactly on
    // an endpoint of a major arc.
    let (t0, t1) = curve.domain_with_endpoints(stored_start, stored_end);
    let span = t1 - t0;
    let eps = 1e-6;
    let on_arc = |a: f64| -> bool {
        let rel = (a - t0).rem_euclid(std::f64::consts::TAU);
        rel <= span + eps || rel >= std::f64::consts::TAU - eps
    };
    hits.into_iter().filter(|(_, t)| on_arc(*t)).collect()
}

/// A plane x plane section line on `face_id`, split at the middle of each run
/// it makes across a round hole of the opposing plane face: between two
/// crossings with one circle or ellipse edge of the hole's rim. The section is
/// left whole across the opposing face's holes, so this face alone holds that
/// run, and the run shares both ends with the rim's arc between them, which
/// the assembler's endpoint-keyed merge would weld it to.
fn split_runs_across_holes(
    topo: &Topology,
    face_id: FaceId,
    opposing: FaceId,
    start: Point3,
    end: Point3,
    tol: f64,
) -> Vec<(Point3, Point3)> {
    /// Points closer than the band the assembler welds at are one point, and
    /// a run within it of its arc is that arc.
    const WELD: f64 = 1e-5;

    let whole = vec![(start, end)];
    let (Ok(face), Ok(partner)) = (topo.face(face_id), topo.face(opposing)) else {
        return whole;
    };
    let (FaceSurface::Plane { .. }, FaceSurface::Plane { normal, d }) =
        (face.surface(), partner.surface())
    else {
        return whole;
    };
    let seg = end - start;
    let len = seg.length();
    let scale = normal.length().max(f64::MIN_POSITIVE);
    let off_plane = |p: Point3| {
        (normal.dot(brepkit_math::vec::Vec3::new(p.x(), p.y(), p.z())) - d).abs() / scale
    };
    if partner.inner_wires().is_empty()
        || len <= 2.0 * WELD
        || off_plane(start) > WELD
        || off_plane(end) > WELD
    {
        return whole;
    }
    let frame = crate::builder::plane_frame::PlaneFrame::from_normal_and_point(*normal, start);
    let mut middles: Vec<f64> = Vec::new();
    for &hole in partner.inner_wires() {
        let Ok(wire) = topo.wire(hole) else {
            return whole;
        };
        let mut runs: Vec<f64> = Vec::new();
        for oe in wire.edges() {
            let Ok(edge) = topo.edge(oe.edge()) else {
                return whole;
            };
            let (center, reach) = match edge.curve() {
                EdgeCurve::Circle(c) => (c.center(), c.radius()),
                EdgeCurve::Ellipse(e) => (e.center(), e.semi_major().max(e.semi_minor())),
                EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => continue,
            };
            let to_center = center - start;
            if (to_center - seg * (to_center.dot(seg) / (len * len))).length() >= reach {
                continue;
            }
            let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                return whole;
            };
            let mut hits: Vec<f64> = arc_segment_crossings(
                edge.curve(),
                sv.point(),
                ev.point(),
                edge.start() == edge.end(),
                true,
                start,
                end,
                tol,
                Some(*normal),
            )
            .into_iter()
            .map(|(p, _)| (p - start).dot(seg) / (len * len))
            .filter(|&f| f * len > WELD && (1.0 - f) * len > WELD)
            .collect();
            hits.sort_by(f64::total_cmp);
            hits.dedup_by(|b, a| (*b - *a) * len <= WELD);
            let &[fa, fb] = hits.as_slice() else {
                continue;
            };
            let f = 0.5 * (fa + fb);
            let middle = start + seg * f;
            let on_rim = match edge.curve() {
                EdgeCurve::Circle(c) => c.evaluate(c.project(middle)),
                EdgeCurve::Ellipse(e) => e.evaluate(e.project(middle)),
                EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => continue,
            };
            if (on_rim - middle).length() > WELD {
                runs.push(f);
            }
        }
        if runs.is_empty() {
            continue;
        }
        let Ok(Some(rim)) = brepkit_topology::planar::wire_boundary_2d(
            topo,
            hole,
            frame.origin(),
            frame.u_axis(),
            frame.v_axis(),
        ) else {
            continue;
        };
        middles.extend(runs.into_iter().filter(|&f| {
            brepkit_math::region2d::point_in_region(&rim, frame.project(start + seg * f), WELD)
                == Some(true)
        }));
    }
    if middles.is_empty() {
        return whole;
    }
    middles.sort_by(f64::total_cmp);
    let mut bounds = vec![start];
    bounds.extend(middles.into_iter().map(|f| start + seg * f));
    bounds.push(end);
    bounds.windows(2).map(|w| (w[0], w[1])).collect()
}

/// Each input face's loops in its own parameter space, sampled the first
/// time a section clip needs them, and each plane face's hole polygons in
/// the frame of its outline, as [`hole_loops_along_line`] samples them.
#[derive(Default)]
struct FaceLoopsCache(
    std::cell::RefCell<HashMap<FaceId, Option<std::rc::Rc<crate::classifier::FaceLoops2d>>>>,
    std::cell::RefCell<HashMap<FaceId, HolePolygons>>,
);

/// A plane face's hole polygons in the frame of its outline.
type HolePolygons = std::rc::Rc<Vec<Vec<brepkit_math::vec::Point2>>>;

impl FaceLoopsCache {
    fn get(
        &self,
        topo: &Topology,
        face: FaceId,
    ) -> Option<std::rc::Rc<crate::classifier::FaceLoops2d>> {
        self.0
            .borrow_mut()
            .entry(face)
            .or_insert_with(|| {
                crate::classifier::FaceLoops2d::new(topo, face)
                    .ok()
                    .map(std::rc::Rc::new)
            })
            .clone()
    }
}

/// Which input faces share each input edge, built the first time a section
/// needs it.
struct InputAdjacency<'a> {
    faces: &'a [FaceId],
    index: std::cell::OnceCell<Option<brepkit_topology::adjacency::AdjacencyIndex>>,
}

impl InputAdjacency<'_> {
    fn get(&self, topo: &Topology) -> Option<&brepkit_topology::adjacency::AdjacencyIndex> {
        self.index
            .get_or_init(|| {
                brepkit_topology::adjacency::AdjacencyIndex::build_from_faces(topo, self.faces).ok()
            })
            .as_ref()
    }
}

/// Whether a face other than `of` that shares edge `e` lies on `surface`.
fn face_across_lies_on(
    topo: &Topology,
    adjacency: &brepkit_topology::adjacency::AdjacencyIndex,
    e: EdgeId,
    of: FaceId,
    surface: &FaceSurface,
    tol: Tolerance,
) -> bool {
    adjacency.faces_for_edge(e).iter().any(|&g| {
        g != of
            && topo.face(g).is_ok_and(|gf| {
                crate::builder::same_domain::surfaces_same_domain(gf.surface(), surface, tol)
                    .is_some()
            })
    })
}

/// A curved boundary edge of the face being clipped: its curve, the
/// wire-oriented endpoints, whether it is closed by vertex identity, and
/// whether the wire walks it in stored order.
struct BoundaryArc {
    curve: EdgeCurve,
    start: Point3,
    end: Point3,
    closed: bool,
    forward: bool,
}

/// A straight section along a whole cylinder wall's axis (a wall with no
/// holes, bounded by its two rims and the seam): `Some(true)` when both
/// ends lie between the rims, so the line lies on the wall end to end;
/// `Some(false)` when it runs past a rim. `None` for any other face or
/// line, which the boundary clip reads. A ruling inside the band crosses no
/// boundary, and the planar polygon test the clip falls back on means
/// nothing on a curved wall: a parallel cylinder's wall crossing a ring of
/// small holes lost every such line, and the wall never split.
fn ruling_inside_band(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
    line_start: Point3,
    line_end: Point3,
    tol: f64,
) -> Option<bool> {
    let FaceSurface::Cylinder(cyl) = face.surface() else {
        return None;
    };
    if !face.inner_wires().is_empty() {
        return None;
    }
    let axis = cyl.axis().normalize().ok()?;
    let span = line_end - line_start;
    if span.length() <= tol || span.normalize().ok()?.cross(axis).length() > 1e-9 {
        return None;
    }
    let off_axis = |p: Point3| {
        let w = p - cyl.origin();
        (w - axis * w.dot(axis)).length()
    };
    if (off_axis(line_start) - cyl.radius()).abs() > tol * 100.0 {
        return None;
    }
    // The band: two closed circular rims and seam lines, nothing else.
    let mut rims: Vec<f64> = Vec::new();
    for oe in topo.wire(face.outer_wire()).ok()?.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let at = topo.vertex(edge.start()).ok()?.point();
        match edge.curve() {
            EdgeCurve::Circle(_) if edge.start() == edge.end() => {
                rims.push((at - cyl.origin()).dot(axis));
            }
            EdgeCurve::Line => {}
            _ => return None,
        }
    }
    let [a, b] = rims[..] else {
        return None;
    };
    let (lo, hi) = (a.min(b), a.max(b));
    let along = |p: Point3| (p - cyl.origin()).dot(axis);
    let inside = |p: Point3| along(p) >= lo - tol && along(p) <= hi + tol;
    Some(inside(line_start) && inside(line_end))
}

impl BoundaryArc {
    /// Whether `p` is on the edge's own curve, within `tol`.
    fn holds(&self, p: Point3, tol: f64) -> bool {
        use brepkit_math::nurbs::knot_ops::curve_split;
        use brepkit_math::nurbs::projection::project_point_to_curve;
        use brepkit_math::traits::ParametricCurve;
        let (start, end) = if self.forward {
            (self.start, self.end)
        } else {
            (self.end, self.start)
        };
        match &self.curve {
            EdgeCurve::Line => point_to_segment_dist_3d(p, self.start, self.end) < tol,
            curve @ (EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_)) => {
                point_on_edge(curve, start, end, p, tol)
            }
            curve @ EdgeCurve::NurbsCurve(whole) => {
                // The edge can run on a part of its curve, in either
                // direction. The rest of the curve is not the edge.
                let (t0, t1) = curve.domain_with_endpoints(start, end);
                let (lo, hi) = (t0.min(t1), t0.max(t1));
                let (d0, d1) = ParametricCurve::domain(whole);
                let slack = 1e-9 * (d1 - d0);
                let mut span = whole.clone();
                if lo > d0 + slack {
                    let Ok((_, rest)) = curve_split(&span, lo) else {
                        return false;
                    };
                    span = rest;
                }
                if hi < d1 - slack {
                    let Ok((kept, _)) = curve_split(&span, hi) else {
                        return false;
                    };
                    span = kept;
                }
                project_point_to_curve(&span, p, tol * 1e-3).is_ok_and(|hit| hit.distance < tol)
            }
        }
    }
}

/// A place on a hole's loop: an edge's index and a fraction along it, in
/// steps of 1e-9.
type LoopPlace = (usize, i64);

/// Clip a 3D line segment to a face's boundary polygon.
///
/// Collects the outer wire vertices as line segments, then finds where
/// the section line enters and exits the polygon. Returns the trimmed
/// Every in-face `(start, end)` interval of the line (a section can cross a
/// face in multiple material windows), or `None` when nothing lies inside.
/// A piece lying on one of the face's boundary edges is dropped unless
/// `keep_run_along` accepts that edge. A piece along a curved edge's chord
/// lies on the edge only where its middle is on the curve too, unless
/// `chords_are_edges`: a coplanar partner's section stands for a curved
/// edge of this face by its chord.
#[allow(clippy::too_many_arguments)]
fn clip_line_to_face_boundary(
    topo: &Topology,
    face_id: FaceId,
    line_start: Point3,
    line_end: Point3,
    tol: f64,
    face_loops: &FaceLoopsCache,
    keep_run_along: Option<&dyn Fn(EdgeId) -> bool>,
    chords_are_edges: bool,
) -> Option<Vec<(Point3, Point3)>> {
    clip_section_to_face_boundary(
        topo,
        face_id,
        line_start,
        line_end,
        tol,
        0.0,
        face_loops,
        keep_run_along,
        chords_are_edges,
        false,
    )
}

/// Whether the segment `a`-`b` lies along one of `face_id`'s straight edges.
fn runs_along_a_straight_edge_of(
    topo: &Topology,
    face_id: FaceId,
    a: Point3,
    b: Point3,
    tol: f64,
) -> bool {
    let Ok(face) = topo.face(face_id) else {
        return false;
    };
    std::iter::once(face.outer_wire())
        .chain(face.inner_wires().iter().copied())
        .filter_map(|w| topo.wire(w).ok())
        .flat_map(|w| w.edges().to_vec())
        .filter_map(|oe| topo.edge(oe.edge()).ok())
        .filter(|e| matches!(e.curve(), EdgeCurve::Line))
        .any(|e| {
            let (Ok(s), Ok(t)) = (topo.vertex(e.start()), topo.vertex(e.end())) else {
                return false;
            };
            let (s, t) = (s.point(), t.point());
            point_to_segment_dist_3d(a, s, t) <= tol && point_to_segment_dist_3d(b, s, t) <= tol
        })
}

/// [`clip_line_to_face_boundary`], told whether the section runs along a
/// straight edge of the face it is a section with: such a section is that
/// face's own outline lying on this one, which the coplanar phase traces,
/// and how far off a B-spline face the section may lie (`reach`: the
/// tolerance of the boundary edges it ends at).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn clip_section_to_face_boundary(
    topo: &Topology,
    face_id: FaceId,
    line_start: Point3,
    line_end: Point3,
    tol: f64,
    reach: f64,
    face_loops: &FaceLoopsCache,
    keep_run_along: Option<&dyn Fn(EdgeId) -> bool>,
    chords_are_edges: bool,
    along_partner_edge: bool,
) -> Option<Vec<(Point3, Point3)>> {
    let face = topo.face(face_id).ok()?;
    let wire = topo.wire(face.outer_wire()).ok()?;

    if let Some(inside) = ruling_inside_band(topo, face, line_start, line_end, tol) {
        return inside.then(|| vec![(line_start, line_end)]);
    }
    // A line lying on a B-spline face, inside its outline in (u, v) (a
    // tool's edge flush on a part's wall): the chord clip below reads the
    // face's outline in 3D, which a curved wall's is not.
    if matches!(face.surface(), FaceSurface::Nurbs(_))
        && let Some(loops) = face_loops.get(topo, face_id)
        && (1..8).all(|k| {
            let p = line_start + (line_end - line_start) * (f64::from(k) / 8.0);
            loops
                .distance_to_surface(p)
                .is_some_and(|d| d <= reach.max(1e-6))
                && loops.to_uv(p).is_some_and(|q| loops.contains(q))
        })
    {
        return Some(vec![(line_start, line_end)]);
    }

    // Collect boundary edges as line segments (vertex positions in traversal
    // order); for curved edges keep the geometry so the section line can be
    // clipped to the TRUE arc rather than its chord.
    let edges = wire.edges();
    let mut boundary_segments: Vec<(Point3, Point3)> = Vec::with_capacity(edges.len());
    let mut boundary_edge_ids: Vec<EdgeId> = Vec::with_capacity(edges.len());
    let mut boundary_arcs: Vec<Option<BoundaryArc>> = Vec::with_capacity(edges.len());
    for oe in edges {
        let edge = topo.edge(oe.edge()).ok()?;
        let sp = topo.vertex(oe.oriented_start(edge)).ok()?.point();
        let ep = topo.vertex(oe.oriented_end(edge)).ok()?.point();
        boundary_segments.push((sp, ep));
        boundary_edge_ids.push(oe.edge());
        match edge.curve() {
            EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => {
                let closed = oe.oriented_start(edge) == oe.oriented_end(edge);
                boundary_arcs.push(Some(BoundaryArc {
                    curve: edge.curve().clone(),
                    start: sp,
                    end: ep,
                    closed,
                    forward: oe.is_forward(),
                }));
            }
            // A straight edge already equals its chord and contributes no
            // beyond-the-chord crossing; the chord segment in
            // `boundary_segments` covers it.
            EdgeCurve::Line => boundary_arcs.push(None),
        }
    }

    let line_dir = line_end - line_start;
    let line_len = line_dir.length();
    if line_len < tol {
        return None;
    }

    // Find all intersection parameters (t) of the section line with boundary segments.
    // The section line is: P(t) = line_start + t * line_dir, t in [0, 1].
    let mut crossings: Vec<f64> = Vec::new();
    let mut crossings_ext: Vec<f64> = Vec::new();

    for (seg_idx, (seg_start, seg_end)) in boundary_segments.iter().enumerate() {
        // Set when this segment's TRUE arc geometry was hit within the
        // section's own range; the chord crossing is then a phantom border.
        let mut arc_hit_here = false;
        // For a curved boundary edge, also record the crossing with the TRUE
        // arc geometry. A convex rounded corner bulges OUTWARD past its chord,
        // so the arc crossing extends the section to where it actually exits
        // the face (e.g. a notch corner that straddles a wall's top edge clips
        // to x=±13.236, not the chord's x=±12). The crossings are merged below;
        // the outermost pair is taken, so adding the arc crossing never drops a
        // chord crossing the existing cases rely on — it only reaches farther
        // out when the arc genuinely does. Arcs the line misses contribute
        // nothing (the lip-cut sections that graze a corner chord keep working).
        if let Some(BoundaryArc {
            curve,
            start: asp,
            end: aep,
            closed,
            forward,
        }) = &boundary_arcs[seg_idx]
        {
            // Intersect the arc with the EXTENDED line, not just the segment: a
            // section whose FF-clipped endpoint lies in the sliver between a
            // convex arc and its chord (the slot walls crossing a socket-edge
            // half-disc) has its true arc crossing slightly OUTSIDE the
            // segment; rejecting it leaves only the chord crossings, clipping
            // the section to the chord triangle 0.65 short of the corner. The
            // outermost-pair clamp to [0, 1] below bounds the result to the
            // original segment, so extension can never grow the section.
            let ext_start = line_start - line_dir;
            let ext_end = line_end + line_dir;
            // A straight section on a cylinder or cone is a ruling, and the
            // surface normal along it plays the plane normal's part: a curved
            // boundary crosses the ruling where it passes through the plane
            // of the ruling and the axis, which also holds the ruling across
            // the axis (filtered below).
            let clip_plane_normal = match face.surface() {
                FaceSurface::Plane { normal, .. } => Some(*normal),
                surface @ (FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) => {
                    let mid = line_start + line_dir * 0.5;
                    surface
                        .project_point(mid)
                        .map(|(u, v)| surface.normal(u, v))
                        .and_then(|n| n.normalize().ok())
                }
                _ => None,
            };
            let on_ruling = |p: Point3| {
                matches!(face.surface(), FaceSurface::Plane { .. })
                    || (p - line_start).cross(line_dir).length() <= 1e-3 * line_len
            };
            let arc_hits = arc_segment_crossings(
                curve,
                *asp,
                *aep,
                *closed,
                *forward,
                ext_start,
                ext_end,
                tol,
                clip_plane_normal,
            );
            for (p, _) in arc_hits.into_iter().filter(|&(p, _)| on_ruling(p)) {
                let t = (p - line_start).dot(line_dir) / (line_len * line_len);
                crossings_ext.push(t);
                // The historical outermost path only ever saw crossings ON the
                // segment; keep its input unchanged.
                if (-1e-9..=1.0 + 1e-9).contains(&t) {
                    crossings.push(t);
                    arc_hit_here = true;
                }
            }
        }
        let seg_dir = *seg_end - *seg_start;
        let seg_len = seg_dir.length();

        // Scaled tolerance for parallel/determinant checks — proportional to
        // both vector magnitudes, consistent with the project tolerance framework.
        let parallel_tol = line_len * seg_len * tol;

        // For two coplanar 3D line segments, project to the dominant 2D plane.
        let normal = line_dir.cross(seg_dir);
        let ax = normal.x().abs();
        let ay = normal.y().abs();
        let az = normal.z().abs();

        // If lines are parallel (cross product near zero), skip
        if ax < parallel_tol && ay < parallel_tol && az < parallel_tol {
            continue;
        }

        let d = *seg_start - line_start;

        let (t, s) = if az >= ax && az >= ay {
            let det = line_dir.x() * seg_dir.y() - line_dir.y() * seg_dir.x();
            if det.abs() < parallel_tol {
                continue;
            }
            let t = (d.x() * seg_dir.y() - d.y() * seg_dir.x()) / det;
            let s = (d.x() * line_dir.y() - d.y() * line_dir.x()) / det;
            (t, s)
        } else if ay >= ax {
            let det = line_dir.x() * seg_dir.z() - line_dir.z() * seg_dir.x();
            if det.abs() < parallel_tol {
                continue;
            }
            let t = (d.x() * seg_dir.z() - d.z() * seg_dir.x()) / det;
            let s = (d.x() * line_dir.z() - d.z() * line_dir.x()) / det;
            (t, s)
        } else {
            let det = line_dir.y() * seg_dir.z() - line_dir.z() * seg_dir.y();
            if det.abs() < parallel_tol {
                continue;
            }
            let t = (d.y() * seg_dir.z() - d.z() * seg_dir.y()) / det;
            let s = (d.y() * line_dir.z() - d.z() * line_dir.y()) / det;
            (t, s)
        };

        // Boundary segment parameter must be within [0, 1] (with tolerance).
        // When this segment's TRUE arc geometry was hit, its chord crossing is
        // a phantom border: the chord is not the boundary, and keeping it
        // splits the section at an interior point the splitter cannot anchor
        // (the coaxial wedge's section arrived pre-split at the old chord
        // crossing even after its endpoints reached the true arcs). The chord
        // stays only as the conservative fallback when the arc was missed.
        let s_tol = tol / seg_dir.length().max(tol);
        if s >= -s_tol && s <= 1.0 + s_tol && !arc_hit_here {
            crossings.push(t);
        }
    }

    // A single boundary crossing is legitimate when a section ENDPOINT lies
    // INSIDE the face: the material window runs from that crossing to the
    // interior endpoint, not between two crossings. A box corner biting a
    // cylinder cap disc is the canonical case — each of the two chords runs
    // from the interior corner vertex out to the rim, crossing the boundary
    // circle exactly once. The midpoint-classification path below admits the
    // section endpoints (t=0/t=1) as interval borders and keeps only the
    // truly-inside window, so one crossing suffices there, and so does NONE:
    // a section with both endpoints inside the face (a keyhole's slot wall
    // on a knuckle's end disc, closing a loop with the bore arcs) is kept
    // whole when its midpoint is inside, and one lying outside is rejected
    // by the same test. The non-plane / holed fallback still selects an
    // outermost crossing PAIR, so it keeps requiring two.
    let single_crossing_ok = crossings.len() <= 1
        && face.inner_wires().is_empty()
        && matches!(face.surface(), FaceSurface::Plane { .. });
    // A holed planar face can also be reached from INSIDE its outer wire: a
    // section that runs from outside the rim, through the ring and on into
    // the hole (a bracket plane's trace across a barrel's end annulus, ending
    // on the axis) crosses the outer wire once, and the outermost pair has
    // nothing to bound. Those sections are classified below against the
    // outer wire and the holes together.
    //
    // So is a section whose line meets the outer wire only beyond one of its
    // ends: it lies wholly inside the outer wire, or wholly outside it (a
    // block's end across a ring, a chord beside the ring's hole). The
    // outermost pair clamps such crossings to an empty window and drops it.
    let beyond_one_end = |t: f64| t >= 1.0 - 1e-9;
    let before_one_end = |t: f64| t <= 1e-9;
    //
    // Not a coplanar partner's outline, though, nor a section along a
    // straight edge of the face it comes from: those lie inside the face
    // where the partner's outline does (a gear's cap flush on a plate, and
    // its walls' feet), and the coplanar phase traces them.
    let crossed_beyond_one_end = !chords_are_edges
        && !along_partner_edge
        && !crossings.is_empty()
        && (crossings
            .iter()
            .chain(&crossings_ext)
            .all(|&t| beyond_one_end(t))
            || crossings
                .iter()
                .chain(&crossings_ext)
                .all(|&t| before_one_end(t)));
    let holed_plane_partial = (crossings.len() < 2 || crossed_beyond_one_end)
        && !face.inner_wires().is_empty()
        && matches!(face.surface(), FaceSurface::Plane { .. });
    // A ruling of a cylinder or cone that starts inside the face, where
    // another section crosses it, and runs to the rim crosses the boundary
    // once (a block's side meeting a disc's wall from the circle where a
    // coaxial cone stands on it). The face's own loops read its windows.
    //
    // So do they for any ruling on a cylinder with no holes (a holed face's
    // sections feed the hole weave whole), unless it runs along one of the
    // wall's lines. A ruling lies on the surface, and a chord of a curved
    // edge cuts inside it, so the two meet only at the chord's ends. Read
    // in the plane the two directions span, they cross wherever their
    // shadows do, which turns with the pose, and two such crossings behind
    // a ruling inside a wall leave it no window. A cone keeps the chord
    // reading: a pointed cone halved through its axis needs it.
    let lateral = matches!(
        face.surface(),
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_)
    );
    let ruling_on_holeless_cylinder = matches!(face.surface(), FaceSurface::Cylinder(_))
        && face.inner_wires().is_empty()
        && {
            let mid = line_start + line_dir * 0.5;
            face.surface()
                .project_point(mid)
                .and_then(|(u, v)| face.surface().evaluate(u, v))
                .is_some_and(|foot| (foot - mid).length() <= 100.0 * tol)
        }
        && !boundary_segments
            .iter()
            .zip(&boundary_arcs)
            .any(|(&(a, b), arc)| {
                let off = |p: Point3| (p - line_start).cross(line_dir).length() / line_len;
                arc.is_none() && off(a) <= tol && off(b) <= tol
            });
    let lateral_partial = lateral && (crossings.len() < 2 || ruling_on_holeless_cylinder);
    if crossings.len() < 2 && !single_crossing_ok && !holed_plane_partial && !lateral_partial {
        return None;
    }

    crossings.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if *TRACE_CLIP {
        // Crossings are reported as 3D points as well as raw t: a chord-short
        // clip is only recognisable once you can read the coordinate it stops
        // at against the face's real boundary (#1510).
        let at = |t: f64| {
            let p = line_start + line_dir * t;
            (t, p.x(), p.y(), p.z())
        };
        log::debug!(
            "CLIP face={face_id:?} holed={} line=({:.3},{:.3},{:.3})->({:.3},{:.3},{:.3}) crossings={:?} ext={:?}",
            !face.inner_wires().is_empty(),
            line_start.x(),
            line_start.y(),
            line_start.z(),
            line_end.x(),
            line_end.y(),
            line_end.z(),
            crossings.iter().map(|&t| at(t)).collect::<Vec<_>>(),
            crossings_ext.iter().map(|&t| at(t)).collect::<Vec<_>>()
        );
    }

    // Select the in-face interval by MIDPOINT CLASSIFICATION rather than the
    // outermost crossing pair. Outermost-pair is only right when every arc
    // bulges OUTWARD (a convex rounded corner extending the face past its
    // chord). A boundary arc that bulges INWARD — a socket-bite circle carving
    // the face, as on the plate-edge junction web between two socket corners —
    // makes the chord crossings OVERSHOOT the true material: the delivered
    // section then extends into the bite (air on this face), the splitter
    // weaves a wrong region, and the cut falls to a mesh fallback (the
    // snap-slot hole cuts). Classify each candidate sub-interval's midpoint
    // against the arc-true boundary polygon and keep EVERY interval that is
    // actually inside the face (a section can cross the face in multiple
    // material windows).
    let plane_frame = match face.surface() {
        FaceSurface::Plane { normal, .. } => {
            let pts: Vec<Point3> = boundary_segments.iter().map(|&(s, _)| s).collect();
            Some(crate::builder::plane_frame::PlaneFrame::from_plane_face(
                *normal, &pts,
            ))
        }
        _ => None,
    };
    let poly: Option<Vec<brepkit_math::vec::Point2>> = plane_frame.as_ref().map(|frame| {
        let mut poly = Vec::new();
        for (seg_idx, (sp, ep)) in boundary_segments.iter().enumerate() {
            poly.push(frame.project(*sp));
            if let Some(BoundaryArc {
                curve,
                start: asp,
                end: aep,
                closed,
                forward,
            }) = &boundary_arcs[seg_idx]
            {
                // Dense sampling: at 12 samples an r=4 quarter-arc's chord
                // sagitta is ~0.14 — larger than the ~0.1 mm groove-mouth
                // slivers this polygon must classify. 96 samples keep the
                // polygon error well under the features decided by it.
                //
                // A CLOSED rim edge (a disc rim: the same seam vertex at both
                // ends) has a degenerate endpoint span — `evaluate_edge_at_t`
                // would collapse every sample to the seam and the polygon to
                // a point, so everything but the seam neighbourhood
                // classified outside (the lite pad top-disc's wall chords).
                // Sample its full period from the seam angle instead.
                // Closedness is vertex IDENTITY, so a genuine open arc with
                // near-coincident endpoints keeps the span sampling.
                if *closed && let EdgeCurve::Circle(c) = curve {
                    let a_seam = c.project(*asp);
                    for k in 1..96 {
                        let a = std::f64::consts::TAU.madd(f64::from(k) / 96.0, a_seam);
                        poly.push(frame.project(c.evaluate(a)));
                    }
                } else if *closed && let EdgeCurve::Ellipse(el) = curve {
                    let a_seam = el.project(*asp);
                    for k in 1..96 {
                        let a = std::f64::consts::TAU.madd(f64::from(k) / 96.0, a_seam);
                        poly.push(frame.project(el.evaluate(a)));
                    }
                } else {
                    // Native span (stored start to stored end): a major
                    // boundary arc must sample the long way round, not its
                    // short complement. Walk it in wire order.
                    let (ss, se) = if *forward { (*asp, *aep) } else { (*aep, *asp) };
                    let (t0, t1) = curve.domain_with_endpoints(ss, se);
                    for k in 1..96 {
                        let f = f64::from(k) / 96.0;
                        let f = if *forward { f } else { 1.0 - f };
                        let p3 = curve.evaluate_with_endpoints((t1 - t0).madd(f, t0), ss, se);
                        poly.push(frame.project(p3));
                    }
                }
            }
            let _ = ep;
        }
        poly
    });

    // A window's midpoint is read against the face's curves first: the
    // sampled polygon misses the sliver between each chord and its arc,
    // 0.13 deep on a radius-249 rim, and a section across a ring a quarter
    // wide lies in that sliver whole. The polygon reads only a midpoint
    // within `margin` of the boundary, as it did before.
    let region = std::cell::OnceCell::new();
    let exact_side = |q: brepkit_math::vec::Point2, margin: f64| {
        region
            .get_or_init(|| {
                plane_frame.as_ref().and_then(|frame| {
                    brepkit_topology::planar::face_region_2d(
                        topo,
                        face_id,
                        frame.origin(),
                        frame.u_axis(),
                        frame.v_axis(),
                        tol,
                    )
                    .ok()
                    .flatten()
                })
            })
            .as_ref()
            .and_then(|r| r.side(q, margin))
    };

    // Midpoint classification only steers hole-free faces: a holed face's
    // sections are the hole weave's input, and that machinery (promotion,
    // coincidence splitting, re-trace discriminants) is calibrated on WHOLE
    // sections — pre-splitting them here breaks its bookkeeping (the groove
    // chain regressed). Hole-free faces have no weave; their concave bites
    // live on the OUTER wire where the outermost-pair heuristic overshoots.
    let t_intervals: Vec<(f64, f64)> = if face.inner_wires().is_empty()
        && let (Some(frame), Some(poly)) = (plane_frame.as_ref(), poly.as_ref())
    {
        let eps = crate::builder::classify_2d::boundary_eps(poly);
        // Every in-face sub-interval, not just one: a section can cross the
        // face in MULTIPLE material windows (the slot's z=-1.2 closer runs
        // across the socket bite, leaving material on both sides), and every
        // window is a real section piece the splitter chain needs.
        let mut borders: Vec<f64> = crossings
            .iter()
            .chain(crossings_ext.iter())
            .map(|t| t.clamp(0.0, 1.0))
            .chain([0.0, 1.0])
            .collect();
        borders.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        borders.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        borders
            .windows(2)
            .filter_map(|w| {
                let mid_uv = frame.project(line_start + line_dir * f64::midpoint(w[0], w[1]));
                // Boundary-coincident midpoints count as in-face: a section
                // that re-traces a boundary edge (the load-bearing
                // whole-edge duplicate of the shelled-cup lip fuses) has
                // every midpoint ON the polygon, where the even-odd test
                // is unreliable.
                let inside = exact_side(mid_uv, eps).unwrap_or_else(|| {
                    crate::builder::classify_2d::point_in_polygon_2d(mid_uv, poly)
                        || crate::builder::classify_2d::distance_to_polygon_boundary(mid_uv, poly)
                            <= eps
                });
                inside.then_some((w[0], w[1]))
            })
            .collect()
    } else if holed_plane_partial
        && let (Some(frame), Some(poly)) = (plane_frame.as_ref(), poly.as_ref())
    {
        // Fewer than two outer crossings: the section starts or ends inside
        // the outer wire, in material or over a hole. Keep the sub-intervals
        // whose midpoint is inside the outer polygon and outside every hole,
        // splitting at the hole crossings as well as the outer ones. The
        // whole-section hole weave never sees these sections (it needs two
        // outer crossings), so trimming them here takes nothing from it.
        // The holes' polygons are the face's own, sampled once: only the
        // crossings are the line's.
        let cached = face_loops.1.borrow().get(&face_id).cloned();
        let (sampled, hole_crossings) = hole_loops_along_line(
            topo,
            face,
            frame,
            line_start,
            line_end,
            tol,
            cached.is_none(),
        );
        let hole_polys = cached.unwrap_or_else(|| {
            let polys = std::rc::Rc::new(sampled);
            face_loops.1.borrow_mut().insert(face_id, polys.clone());
            polys
        });
        let mut borders: Vec<f64> = crossings
            .iter()
            .chain(crossings_ext.iter())
            .chain(hole_crossings.iter())
            .map(|t| t.clamp(0.0, 1.0))
            .chain([0.0, 1.0])
            .collect();
        borders.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        borders.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        let eps = crate::builder::classify_2d::boundary_eps(poly);
        borders
            .windows(2)
            .filter_map(|w| {
                let mid_uv = frame.project(line_start + line_dir * f64::midpoint(w[0], w[1]));
                let inside = exact_side(mid_uv, eps).unwrap_or_else(|| {
                    crate::builder::classify_2d::point_in_polygon_2d(mid_uv, poly)
                        && !hole_polys
                            .iter()
                            .any(|h| crate::builder::classify_2d::point_in_polygon_2d(mid_uv, h))
                });
                inside.then_some((w[0], w[1]))
            })
            .collect()
    } else if lateral_partial {
        let loops = face_loops
            .get(topo, face_id)
            .filter(|l| l.outer.len() >= 3)?;
        // Where the ruling crosses a hole's edges, read on the edges' own
        // curves: the sampled loops place a crossing on a curved edge's
        // chords, off the edge the run must end on. The crossings also say
        // which runs lie in a hole: the ruling's line, run on past the hole
        // both ways, crosses each hole's loop an odd number of times after a
        // point inside it. The sampled outer loop still reads the rest.
        let normal = face
            .surface()
            .project_point(line_start + line_dir * 0.5)
            .map(|(u, v)| face.surface().normal(u, v))
            .and_then(|n| n.normalize().ok());
        let mut hole_hits: Vec<Vec<f64>> = Vec::new();
        for &hole in face.inner_wires() {
            let wire = topo.wire(hole).ok()?;
            let mut reach = line_len;
            for oe in wire.edges() {
                let edge = topo.edge(oe.edge()).ok()?;
                let (a, b) = (
                    topo.vertex(edge.start()).ok()?.point(),
                    topo.vertex(edge.end()).ok()?.point(),
                );
                let (d0, d1) = edge.curve().domain_with_endpoints(a, b);
                for k in 0..=8 {
                    let t = (d1 - d0).madd(f64::from(k) / 8.0, d0);
                    let p = edge.curve().evaluate_with_endpoints(t, a, b);
                    reach = reach.max(2.0 * (p - line_start).length());
                }
            }
            // Past every point sampled on the hole by twice its distance: an
            // edge bulges past its samples by less than that.
            let far = line_dir * (reach / line_len);
            let mut hits: Vec<(usize, Point3)> = Vec::new();
            for (k, oe) in wire.edges().iter().enumerate() {
                let edge = topo.edge(oe.edge()).ok()?;
                if matches!(edge.curve(), EdgeCurve::Line) {
                    // A straight edge on a cylinder or cone is a ruling too,
                    // which another ruling meets only at a cone's apex.
                    continue;
                }
                let (sp, ep) = (
                    topo.vertex(oe.oriented_start(edge)).ok()?.point(),
                    topo.vertex(oe.oriented_end(edge)).ok()?.point(),
                );
                let found = arc_segment_crossings(
                    edge.curve(),
                    sp,
                    ep,
                    oe.oriented_start(edge) == oe.oriented_end(edge),
                    oe.is_forward(),
                    line_start - far,
                    line_end + far,
                    tol,
                    normal,
                );
                for (p, _) in found {
                    if (p - line_start).cross(line_dir).length() <= 1e-3 * line_len {
                        hits.push((k, p));
                    }
                }
            }
            // A hit is a crossing only where the hole's loop passes from one
            // side of the ruling to the other. Each side is read where the
            // loop first stands clear of the ruling by more than the
            // tolerance, walking back and on from the hit: a loop that turns
            // back at a tip, or leaves along the ruling and bends away, only
            // touches it. Hits between the same two clear points are one
            // passage.
            let side = |p: Point3| {
                normal.map_or(0.0, |n| (p - line_start).cross(line_dir).dot(n) / line_len)
            };
            let loop_edges: Vec<_> = wire.edges().to_vec();
            let count = loop_edges.len();
            let mut spans: Vec<(Point3, Point3, f64, f64)> = Vec::with_capacity(count);
            for oe in &loop_edges {
                let edge = topo.edge(oe.edge()).ok()?;
                let (a, b) = (
                    topo.vertex(edge.start()).ok()?.point(),
                    topo.vertex(edge.end()).ok()?.point(),
                );
                let (d0, d1) = edge.curve().domain_with_endpoints(a, b);
                spans.push((a, b, d0, d1));
            }
            // The point at fraction `f` of edge `k`, along the loop.
            let point_at = |k: usize, f: f64| -> Option<Point3> {
                let oe = &loop_edges[k];
                let edge = topo.edge(oe.edge()).ok()?;
                let (a, b, d0, d1) = spans[k];
                let f = if oe.is_forward() { f } else { 1.0 - f };
                Some(
                    edge.curve()
                        .evaluate_with_endpoints((d1 - d0).madd(f, d0), a, b),
                )
            };
            // Where along the loop the first point clear of the ruling lies,
            // from fraction `f` of edge `k`, walking on (`ahead`) or back,
            // and its side. `None` when the whole loop lies on the ruling.
            let clear_of = |k: usize, f: f64, ahead: bool| -> Option<(usize, i64, f64)> {
                let (mut k, mut f) = (k, f);
                for _ in 0..=count {
                    let mut step = 1e-9;
                    loop {
                        let g = if ahead {
                            (f + step).min(1.0)
                        } else {
                            (f - step).max(0.0)
                        };
                        let s = side(point_at(k, g)?);
                        if s.abs() > tol {
                            #[allow(clippy::cast_possible_truncation)]
                            return Some((k, (g * 1e9).round() as i64, s.signum()));
                        }
                        if (ahead && g >= 1.0) || (!ahead && g <= 0.0) {
                            break;
                        }
                        step *= 2.0;
                    }
                    if ahead {
                        (k, f) = ((k + 1) % count, 0.0);
                    } else {
                        (k, f) = ((k + count - 1) % count, 1.0);
                    }
                }
                None
            };
            // Each hit's place on its edge: the loop's vertices on the ruling,
            // and the arc hits off them.
            let fraction_on = |k: usize, p: Point3| -> Option<f64> {
                let mut best = (0.0, f64::INFINITY);
                for i in 0..=64 {
                    let f = f64::from(i) / 64.0;
                    let d = (point_at(k, f)? - p).length();
                    if d < best.1 {
                        best = (f, d);
                    }
                }
                let (mut lo, mut hi) = (
                    (best.0 - 1.0 / 64.0).max(0.0),
                    (best.0 + 1.0 / 64.0).min(1.0),
                );
                for _ in 0..60 {
                    let (m1, m2) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
                    if (point_at(k, m1)? - p).length() < (point_at(k, m2)? - p).length() {
                        hi = m2;
                    } else {
                        lo = m1;
                    }
                }
                Some(f64::midpoint(lo, hi))
            };
            let mut places: Vec<(usize, f64, Point3)> = Vec::new();
            for k in 0..count {
                let at = point_at(k, 0.0)?;
                if side(at).abs() <= tol
                    && (at - line_start).cross(line_dir).length() <= 1e-3 * line_len
                {
                    places.push((k, 0.0, at));
                }
            }
            for &(k, p) in &hits {
                if places.iter().any(|&(_, _, q)| (q - p).length() <= tol) {
                    continue;
                }
                places.push((k, fraction_on(k, p)?, p));
            }
            // A passage: where the loop is clear of the ruling before and
            // after it, whether it crosses, and a hit in it.
            let mut passages: Vec<(LoopPlace, LoopPlace, bool, Point3)> = Vec::new();
            for (k, f, p) in places {
                let (Some(before), Some(after)) = (clear_of(k, f, false), clear_of(k, f, true))
                else {
                    // The hole lies along the ruling: the hit stands.
                    passages.push(((k, 0), (k, 0), true, p));
                    continue;
                };
                let key = ((before.0, before.1), (after.0, after.1));
                if passages.iter().any(|q| (q.0, q.1) == key) {
                    continue;
                }
                passages.push((key.0, key.1, before.2 * after.2 < 0.0, p));
            }
            let mut hits: Vec<f64> = passages
                .into_iter()
                .filter(|q| q.2)
                .map(|q| (q.3 - line_start).dot(line_dir) / (line_len * line_len))
                .collect();
            hits.sort_by(f64::total_cmp);
            hits.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
            hole_hits.push(hits);
        }
        let hole_crossings = hole_hits
            .iter()
            .flatten()
            .copied()
            .filter(|t| (0.0..=1.0).contains(t));
        let mut borders: Vec<f64> = crossings
            .iter()
            .chain(crossings_ext.iter())
            .copied()
            .chain(hole_crossings)
            .map(|t| t.clamp(0.0, 1.0))
            .chain([0.0, 1.0])
            .collect();
        borders.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        borders.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        let eps = crate::builder::classify_2d::boundary_eps(&loops.outer);
        let in_hole = |t: f64| {
            hole_hits
                .iter()
                .any(|hits| hits.iter().filter(|&&h| h > t).count() % 2 == 1)
        };
        let in_face = |t: f64| {
            !in_hole(t)
                && loops.to_uv(line_start + line_dir * t).is_some_and(|q| {
                    crate::builder::classify_2d::point_in_polygon_2d(q, &loops.outer)
                        || crate::builder::classify_2d::distance_to_polygon_boundary(
                            q,
                            &loops.outer,
                        ) <= eps
                })
        };
        let mut windows: Vec<(f64, f64)> = Vec::new();
        for w in borders.windows(2) {
            if !in_face(f64::midpoint(w[0], w[1])) {
                continue;
            }
            match windows.last_mut() {
                Some(last) if (last.1 - w[0]).abs() < 1e-9 => last.1 = w[1],
                _ => windows.push((w[0], w[1])),
            }
        }
        windows
    } else if matches!(
        face.surface(),
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_)
    ) && boundary_segments
        .iter()
        .zip(&boundary_arcs)
        .any(|(&(a, b), arc)| {
            let off = |p: Point3| (p - line_start).cross(line_dir).length() / line_len;
            arc.is_none() && off(a) <= tol && off(b) <= tol
        })
        && let Some(loops) = face_loops.get(topo, face_id)
        && loops.outer.len() >= 3
    {
        // A ruling along one of a cylinder's or cone's boundary lines leaves
        // the face where a notch cut from that boundary takes the material
        // beside it: the piece across the notch's mouth bounds no region of
        // the face.
        // Keep the windows whose midpoint is inside the outer wire or on it;
        // a window over a hole stays, as the hole weave takes whole sections.
        let mut borders: Vec<f64> = crossings
            .iter()
            .chain(crossings_ext.iter())
            .map(|t| t.clamp(0.0, 1.0))
            .collect();
        borders.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        borders.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        let eps = crate::builder::classify_2d::boundary_eps(&loops.outer);
        let in_face = |t: f64| {
            loops.to_uv(line_start + line_dir * t).is_none_or(|q| {
                crate::builder::classify_2d::point_in_polygon_2d(q, &loops.outer)
                    || crate::builder::classify_2d::distance_to_polygon_boundary(q, &loops.outer)
                        <= eps
            })
        };
        let mut windows: Vec<(f64, f64)> = Vec::new();
        for w in borders.windows(2) {
            if !in_face(f64::midpoint(w[0], w[1])) {
                continue;
            }
            match windows.last_mut() {
                Some(last) if (last.1 - w[0]).abs() < 1e-9 => last.1 = w[1],
                _ => windows.push((w[0], w[1])),
            }
        }
        windows
    } else {
        // Non-plane fallback: the historical outermost pair — but over the
        // TRUE-arc crossings as well as the chord ones. A chord crossing sits
        // a sagitta inside its arc, so on a face whose boundary corners are
        // arcs the pair alone stops short of the real boundary and the section
        // never reaches the face edge (#1510: 39.200 is where the outer corner
        // chord meets y=40.550; the arc meets it at 40.7495, and a cut ending
        // at the chord cannot separate the piece beyond it).
        let outer = crossings
            .iter()
            .chain(crossings_ext.iter())
            .map(|t| t.clamp(0.0, 1.0));
        let lo = outer
            .clone()
            .fold(f64::INFINITY, |a: f64, b| if b < a { b } else { a });
        let hi = outer.fold(f64::NEG_INFINITY, |a: f64, b| if b > a { b } else { a });
        vec![(lo, hi)]
    };

    let t_tol = tol / line_len;
    let mut out: Vec<(Point3, Point3)> = Vec::new();
    'interval: for (t0, t1) in t_intervals {
        if (t1 - t0).abs() < t_tol {
            continue;
        }
        let clipped_start = line_start + line_dir * t0;
        let clipped_end = line_start + line_dir * t1;
        // Discard pieces that lie entirely ON a single face boundary edge
        // (an adjacent coplanar face's FF section coinciding with a boundary
        // edge contributes no split).
        for (k, (seg_start, seg_end)) in boundary_segments.iter().enumerate() {
            let start_dist = point_to_segment_dist_3d(clipped_start, *seg_start, *seg_end);
            let end_dist = point_to_segment_dist_3d(clipped_end, *seg_start, *seg_end);
            // The chord stands for a straight edge only. A piece between the
            // ends of a spline edge lies on its chord, and across the face
            // (the chord of an aerofoil cap, from its nose to its trailing
            // edge), unless its middle is on the curve too; so does a
            // diameter between the two halves of a disc's rim. A circle's or
            // an ellipse's chord is still read as the edge where the section
            // is the partner's own straight edge: it runs between the arc's
            // own split vertices, cut there by the partner (a D's flat across
            // a disc's rim), and kept, it split the disc a second time.
            let on_edge = || {
                chords_are_edges
                    || boundary_arcs[k].as_ref().is_none_or(|arc| {
                        along_partner_edge && !matches!(arc.curve, EdgeCurve::NurbsCurve(_))
                            || arc.holds(clipped_start + (clipped_end - clipped_start) * 0.5, tol)
                    })
            };
            if start_dist < tol
                && end_dist < tol
                && on_edge()
                && !keep_run_along.is_some_and(|keep| keep(boundary_edge_ids[k]))
            {
                continue 'interval;
            }
        }
        out.push((clipped_start, clipped_end));
    }
    if out.is_empty() { None } else { Some(out) }
}

/// The inner wires of a planar `face` as arc-sampled polygons in `frame`,
/// plus the parameters along `line_start -> line_end` where the line crosses
/// a hole edge (true arcs for circles, chords for the rest).
fn hole_loops_along_line(
    topo: &Topology,
    face: &Face,
    frame: &crate::builder::plane_frame::PlaneFrame,
    line_start: Point3,
    line_end: Point3,
    tol: f64,
    sample_polygons: bool,
) -> (Vec<Vec<brepkit_math::vec::Point2>>, Vec<f64>) {
    use brepkit_math::vec::Point2;
    let line_dir = line_end - line_start;
    let line_len2 = line_dir.dot(line_dir);
    let plane_normal = match face.surface() {
        FaceSurface::Plane { normal, .. } => Some(*normal),
        _ => None,
    };
    let l0 = frame.project(line_start);
    let l1 = frame.project(line_end);
    let mut polys = Vec::new();
    let mut crossings = Vec::new();
    for &wid in face.inner_wires() {
        let Ok(wire) = topo.wire(wid) else {
            continue;
        };
        let mut poly: Vec<Point2> = Vec::new();
        for oe in wire.edges() {
            let Ok(edge) = topo.edge(oe.edge()) else {
                continue;
            };
            let (Ok(sv), Ok(ev)) = (
                topo.vertex(oe.oriented_start(edge)),
                topo.vertex(oe.oriented_end(edge)),
            ) else {
                continue;
            };
            let (sp, ep) = (sv.point(), ev.point());
            if sample_polygons {
                poly.push(frame.project(sp));
            }
            let closed = oe.oriented_start(edge) == oe.oriented_end(edge);
            match edge.curve() {
                EdgeCurve::Line => {
                    let (h0, h1) = (frame.project(sp), frame.project(ep));
                    let (rx, ry) = (l1.x() - l0.x(), l1.y() - l0.y());
                    let (sx, sy) = (h1.x() - h0.x(), h1.y() - h0.y());
                    let denom = rx.madd(sy, -(ry * sx));
                    let scale = (rx.hypot(ry) * sx.hypot(sy)).max(f64::MIN_POSITIVE);
                    if denom.abs() > 1e-9 * scale {
                        let (qx, qy) = (h0.x() - l0.x(), h0.y() - l0.y());
                        let t = qx.madd(sy, -(qy * sx)) / denom;
                        let u = qx.madd(ry, -(qy * rx)) / denom;
                        if (-1e-9..=1.0 + 1e-9).contains(&t) && (-1e-6..=1.0 + 1e-6).contains(&u) {
                            crossings.push(t);
                        }
                    }
                }
                curve @ (EdgeCurve::Circle(_)
                | EdgeCurve::Ellipse(_)
                | EdgeCurve::NurbsCurve(_)) => {
                    for (p, _) in arc_segment_crossings(
                        curve,
                        sp,
                        ep,
                        closed,
                        oe.is_forward(),
                        line_start,
                        line_end,
                        tol,
                        plane_normal,
                    ) {
                        if line_len2 > 0.0 {
                            let t = (p - line_start).dot(line_dir) / line_len2;
                            if (-1e-9..=1.0 + 1e-9).contains(&t) {
                                crossings.push(t);
                            }
                        }
                    }
                    if sample_polygons
                        && closed
                        && let EdgeCurve::Circle(c) = curve
                    {
                        let a_seam = c.project(sp);
                        for k in 1..96 {
                            let a = std::f64::consts::TAU.madd(f64::from(k) / 96.0, a_seam);
                            poly.push(frame.project(c.evaluate(a)));
                        }
                    } else if sample_polygons
                        && closed
                        && let EdgeCurve::Ellipse(el) = curve
                    {
                        let a_seam = el.project(sp);
                        for k in 1..96 {
                            let a = std::f64::consts::TAU.madd(f64::from(k) / 96.0, a_seam);
                            poly.push(frame.project(el.evaluate(a)));
                        }
                    } else if sample_polygons {
                        // Walk the edge's NATIVE span (`domain_with_endpoints`
                        // is the arc from the stored start to the stored end),
                        // then restore traversal order: a rim piece past 180
                        // degrees walked by the shorter-arc convention would
                        // trace its complement and fold the polygon.
                        let (ns, ne) = if oe.is_forward() { (sp, ep) } else { (ep, sp) };
                        let (t0, t1) = curve.domain_with_endpoints(ns, ne);
                        let mut samples: Vec<Point2> = (1..96)
                            .map(|k| {
                                let t = (t1 - t0).madd(f64::from(k) / 96.0, t0);
                                frame.project(curve.evaluate_with_endpoints(t, ns, ne))
                            })
                            .collect();
                        if !oe.is_forward() {
                            samples.reverse();
                        }
                        poly.extend(samples);
                    }
                }
            }
        }
        if poly.len() >= 3 {
            polys.push(poly);
        }
    }
    (polys, crossings)
}

/// Distance from a 3D point to a line segment.
fn point_to_segment_dist_3d(pt: Point3, a: Point3, b: Point3) -> f64 {
    let ab = b - a;
    let len_sq = ab.dot(ab);
    if len_sq < 1e-30 {
        return (pt - a).length();
    }
    let t = ((pt - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + ab * t;
    (pt - proj).length()
}

/// Angular u-extent of a face's outer wire on a u-periodic surface,
/// measured as the period minus the largest angular gap between boundary
/// samples (robust against the 2pi wrap).
fn face_u_span(topo: &Topology, face: &brepkit_topology::face::Face) -> Option<f64> {
    face_parameter_span(topo, face, false)
}

/// The arc of one angular parameter (`v` when `along_v`) the face's outer
/// wire covers: a turn less the largest gap between its samples.
fn face_parameter_span(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
    along_v: bool,
) -> Option<f64> {
    const TAU: f64 = std::f64::consts::TAU;
    let surface = face.surface();
    let wire = topo.wire(face.outer_wire()).ok()?;
    let mut us: Vec<f64> = Vec::new();
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let sp = topo.vertex(edge.start()).ok()?.point();
        let ep = topo.vertex(edge.end()).ok()?.point();
        let at = super::pcurve_compute::edge_point_at(edge.curve(), sp, ep);
        for i in 0..=8 {
            #[allow(clippy::cast_precision_loss)]
            let t = f64::from(i) / 8.0;
            let p = at(t);
            if let Some((u, v)) = surface.project_point(p) {
                us.push(if along_v { v } else { u }.rem_euclid(TAU));
            }
        }
    }
    if us.len() < 2 {
        return None;
    }
    us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut max_gap = TAU - (us[us.len() - 1] - us[0]);
    for w in us.windows(2) {
        max_gap = max_gap.max(w[1] - w[0]);
    }
    Some(TAU - max_gap)
}

/// Build `SurfaceInfo` for a face (periodicity flags).
fn build_surface_info(topo: &Topology, face_id: FaceId) -> Option<SurfaceInfo> {
    let face = topo.face(face_id).ok()?;
    // A partial angular band (e.g. a quarter-cylinder corner of an extruded
    // rounded rectangle) must not be treated as u-periodic: the periodic
    // wire-builder normalizes u into [0, 2pi) and rejects "seam-crossing"
    // loop closures, both of which corrupt loops on faces that merely touch
    // u = 2pi without wrapping.
    // Only quarter-or-less bands are demoted: half-cylinder faces (common
    // after a box cut) still rely on the periodic seam machinery for their
    // own splits, and the wrap-corner unwrap in `split_face_2d` handles
    // sub-half bands without it.
    let u_wraps = || face_u_span(topo, face).is_none_or(|span| span > std::f64::consts::PI + 0.05);
    match face.surface() {
        FaceSurface::Plane { .. } => None,
        FaceSurface::Cylinder(_) => Some(SurfaceInfo::Parametric {
            u_periodic: u_wraps(),
            v_periodic: false,
        }),
        FaceSurface::Cone(_) => Some(SurfaceInfo::Parametric {
            u_periodic: u_wraps(),
            v_periodic: false,
        }),
        FaceSurface::Sphere(_) => Some(SurfaceInfo::Parametric {
            u_periodic: true,
            v_periodic: false,
        }),
        // A torus patch no more than a half turn in either angle (a fillet's
        // corner quarter) is a partial band both ways: as periodic its tube
        // angle reads the outer equator at 0 beside a bottom at 3pi/2, and
        // the outline covers the other three quarters of the tube.
        FaceSurface::Torus(_) => {
            let small = |along_v| {
                face.inner_wires().is_empty()
                    && face_parameter_span(topo, face, along_v)
                        .is_some_and(|span| span <= std::f64::consts::PI + 0.05)
            };
            let partial = small(false) && small(true);
            // A band round the axis over part of the tube (a groove's inner
            // half) has no seam across its tube: read periodic in v, a
            // section running more than half a turn of v across it runs the
            // short way round, through the part of the tube the face leaves
            // out.
            let tube_window = || {
                crate::pave_filler::phase_ff::face_tube_window(topo, face_id, face.surface())
                    .is_some()
            };
            Some(SurfaceInfo::Parametric {
                u_periodic: !partial,
                v_periodic: !partial && !tube_window(),
            })
        }
        FaceSurface::Nurbs(_) => Some(SurfaceInfo::Parametric {
            u_periodic: false,
            v_periodic: false,
        }),
    }
}

/// Compute quantized position pair for CommonBlock edge lookup.
///
/// When the edge has a `pave_block_id`, uses the PaveBlock's resolved vertex
/// positions (authoritative, from PaveFiller). Otherwise falls back to the
/// edge's `start_3d`/`end_3d` (UV→3D converted, may have floating-point noise).
///
/// Returns `None` if the PaveBlock or vertex lookup fails.
#[allow(dead_code)] // Used by rebuild_face_with_cb_edges; disabled for split sub-faces
fn cb_quantize_pair(
    topo: &Topology,
    arena: &crate::ds::GfaArena,
    edge: &super::split_types::OrientedPCurveEdge,
    scale: f64,
) -> Option<CbEdgeKey> {
    let qpt = |p: Point3| -> (i64, i64, i64) {
        (
            (p.x() * scale).round() as i64,
            (p.y() * scale).round() as i64,
            (p.z() * scale).round() as i64,
        )
    };

    // Prefer PaveBlock vertex positions when available.
    // pave_block_id is the raw arena index of the PaveBlock.
    let (sp, ep) = if let Some(pb_idx) = edge.pave_block_id {
        let pb_id = arena.pave_blocks.id_from_index(pb_idx);
        let pb = pb_id.and_then(|id| arena.pave_blocks.get(id));
        if let Some(pb) = pb {
            let sv = arena.resolve_vertex(pb.start.vertex);
            let ev = arena.resolve_vertex(pb.end.vertex);
            let sp = topo.vertex(sv).ok()?.point();
            let ep = topo.vertex(ev).ok()?.point();
            (sp, ep)
        } else {
            (edge.start_3d, edge.end_3d)
        }
    } else {
        (edge.start_3d, edge.end_3d)
    };

    let qs = qpt(sp);
    let qe = qpt(ep);
    Some(if qs <= qe { (qs, qe) } else { (qe, qs) })
}

/// Build a topology `Face` from a `SplitSubFace`.
///
/// Creates vertices at each 3D endpoint (deduplicating by position),
/// edges between consecutive vertices, a wire from the edges, and
/// a face with the split's surface.
/// Resolve vertices for a wire edge, using PaveBlock identity when available.
///
/// For section edges (with `pave_block_id`): looks up the PaveBlock's
/// start/end vertices from the arena. These are the authoritative vertices
/// created by the PaveFiller, ensuring consistent vertex identity across faces.
///
/// For boundary edges (without `pave_block_id`): falls back to position-based
/// cache lookup, creating new vertices only when none exists at the position.
/// Resolve a quantized vertex key against the layered vertex pools without
/// copying the shared pools into a per-sub-face map.
///
/// Lookup order reproduces the former seeded-cache semantics exactly: a vertex
/// already created during THIS sub-face (`local`) wins, then the VV-merged
/// `seed`, then the rank `pool`; only a genuine miss runs `fallback` (which
/// creates or registry-resolves the vertex) and records it in `local`. Cloning
/// `seed` and copying `pool` into a fresh map for every sub-face was O(pool)
/// per call — quadratic on faces that end up with many inner wires (holes).
fn layered_vertex(
    local: &mut BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>,
    seed: &BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>,
    pool: Option<&BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>>,
    key: (i64, i64, i64),
    fallback: impl FnOnce() -> brepkit_topology::vertex::VertexId,
) -> brepkit_topology::vertex::VertexId {
    if let Some(&v) = local.get(&key) {
        return v;
    }
    if let Some(&v) = seed.get(&key) {
        return v;
    }
    if let Some(&v) = pool.and_then(|p| p.get(&key)) {
        return v;
    }
    let v = fallback();
    crate::perf::bump_local_vertex_insert();
    local.insert(key, v);
    v
}

/// Traversal-direction comparison for two coincident CLOSED edges: their
/// parameter frames are independent (a closed circle's `domain_with_endpoints`
/// is anchored at the curve's own reference direction, not the shared start
/// vertex), so quarter-point evaluation compares unrelated angles. Compare
/// tangents at the shared 3D point instead. `None` when either curve's
/// direction at the point cannot be derived (non-conic closed curves).
pub(super) fn closed_curves_same_direction(
    a: &EdgeCurve,
    b: &EdgeCurve,
    at: Point3,
) -> Option<bool> {
    let tangent_at = |curve: &EdgeCurve| -> Option<brepkit_math::vec::Vec3> {
        match curve {
            EdgeCurve::Circle(c) => Some(c.tangent(c.project(at))),
            EdgeCurve::Ellipse(e) => Some(e.tangent(e.project(at))),
            _ => None,
        }
    };
    Some(tangent_at(a)?.dot(tangent_at(b)?) > 0.0)
}

/// Wire vertices this build has resolved or minted, by position, in the
/// order they arrived. A grid with cells as wide as the weld's reach answers
/// the weld and the duplicate check from the entries near a point instead of
/// every entry: a face cut by many holes mints a vertex per hole rim.
struct WireVertexPool {
    cell: f64,
    entries: Vec<(Point3, brepkit_topology::vertex::VertexId)>,
    cells: HashMap<(i64, i64, i64), Vec<usize>>,
}

impl WireVertexPool {
    fn new(tol: Tolerance) -> Self {
        Self {
            cell: Self::weld_reach(tol).max(f64::MIN_POSITIVE),
            entries: Vec::new(),
            cells: HashMap::new(),
        }
    }

    /// The distance past which an entry cannot change the weld's answer: it
    /// takes the nearest entry within its band only when the next nearest is
    /// at least ten times as far (squared), so nothing past `√10 · band`
    /// counts.
    fn weld_reach(tol: Tolerance) -> f64 {
        tol.linear * 250.0 * 10.0_f64.sqrt() * (1.0 + 1e-9)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn key(&self, p: Point3) -> (i64, i64, i64) {
        (
            (p.x() / self.cell).floor() as i64,
            (p.y() / self.cell).floor() as i64,
            (p.z() / self.cell).floor() as i64,
        )
    }

    fn push(&mut self, p: Point3, vid: brepkit_topology::vertex::VertexId) {
        let key = self.key(p);
        self.cells.entry(key).or_default().push(self.entries.len());
        self.entries.push((p, vid));
    }

    /// Every entry within `reach` of `p` (and possibly some farther), in the
    /// order they arrived.
    fn near(
        &self,
        p: Point3,
        reach: f64,
    ) -> impl Iterator<Item = (Point3, brepkit_topology::vertex::VertexId)> + '_ {
        let lo = self.key(Point3::new(p.x() - reach, p.y() - reach, p.z() - reach));
        let hi = self.key(Point3::new(p.x() + reach, p.y() + reach, p.z() + reach));
        let mut found = Vec::new();
        for x in lo.0..=hi.0 {
            for y in lo.1..=hi.1 {
                for z in lo.2..=hi.2 {
                    if let Some(at) = self.cells.get(&(x, y, z)) {
                        found.extend_from_slice(at);
                    }
                }
            }
        }
        found.sort_unstable();
        found.into_iter().map(|i| self.entries[i])
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_edge_vertices(
    topo: &mut Topology,
    local: &mut BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>,
    seed: &BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>,
    pool: Option<&BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>>,
    pb_registry: &mut BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>,
    wire_pool: &mut WireVertexPool,
    edge: &super::split_types::OrientedPCurveEdge,
    arena: &crate::ds::GfaArena,
    quantize: &dyn Fn(Point3) -> (i64, i64, i64),
    tol: Tolerance,
) -> (
    brepkit_topology::vertex::VertexId,
    brepkit_topology::vertex::VertexId,
) {
    // Try PaveBlock-based vertex lookup for SHARED section edges only.
    // Only use split-edge vertices when the PB belongs to a CommonBlock
    // (shared across input solids). Non-CB section edges are local to
    // one solid and don't need vertex identity sharing.
    if let Some(pb_idx) = edge.pave_block_id {
        let pb_id = arena.pave_blocks.id_from_index(pb_idx);
        let is_cb = pb_id.is_some_and(|id| arena.pb_to_cb.contains_key(&id));
        let pb = pb_id.and_then(|id| arena.pave_blocks.get(id));
        if let Some(pb) = pb
            && let (true, Some(split_edge)) = (is_cb, pb.split_edge)
        {
            // Use the split edge's actual vertices — these are the topology
            // entities created by MakeSplitEdges and shared via CommonBlocks.
            if let Ok(se) = topo.edge(split_edge) {
                let se_start = se.start();
                let se_end = se.end();

                // Verify position match (section edges can be forward or reversed)
                let start_pos = topo
                    .vertex(se_start)
                    .ok()
                    .map(brepkit_topology::vertex::Vertex::point);
                let end_pos = topo
                    .vertex(se_end)
                    .ok()
                    .map(brepkit_topology::vertex::Vertex::point);

                if let (Some(sp), Some(ep)) = (start_pos, end_pos) {
                    let fwd_match = (sp - edge.start_3d).length() < tol.linear
                        && (ep - edge.end_3d).length() < tol.linear;
                    let rev_match = (sp - edge.end_3d).length() < tol.linear
                        && (ep - edge.start_3d).length() < tol.linear;

                    if fwd_match {
                        let qs = quantize(edge.start_3d);
                        let qe = quantize(edge.end_3d);
                        // Use fresh vertex from cache/registry if available
                        // (from rank pool or CB pre-pass). Fall back to
                        // the split_edge's actual vertex only if no fresh
                        // vertex exists. This prevents topology connections
                        // between the GFA result and the PaveFiller's
                        // intermediate split edges.
                        let vs = layered_vertex(local, seed, pool, qs, || {
                            *pb_registry.entry(qs).or_insert(se_start)
                        });
                        let ve = layered_vertex(local, seed, pool, qe, || {
                            *pb_registry.entry(qe).or_insert(se_end)
                        });
                        return (vs, ve);
                    }
                    if rev_match {
                        let qs = quantize(edge.start_3d);
                        let qe = quantize(edge.end_3d);
                        let vs = layered_vertex(local, seed, pool, qs, || {
                            *pb_registry.entry(qs).or_insert(se_end)
                        });
                        let ve = layered_vertex(local, seed, pool, qe, || {
                            *pb_registry.entry(qe).or_insert(se_start)
                        });
                        return (vs, ve);
                    }
                }
            }
        }
    }

    // Fallback: position-based cache lookup.
    // Consult the PB registry first — if another face's PaveBlock
    // vertex was registered at this position, reuse it to ensure
    // cross-face vertex sharing. Then the wire-vertex pool with a
    // weld-scale band: another face's wire may have minted this junction
    // from its own drifted endpoint (~1e-5 apart), and adopting it is what
    // lets merge_duplicate_edges collapse the coincident seam copies.
    // Guarded by the 10x ambiguity rule so dense junction clusters never
    // adopt across genuinely distinct vertices.
    let weld = |wire_pool: &WireVertexPool,
                p: brepkit_math::vec::Point3|
     -> Option<brepkit_topology::vertex::VertexId> {
        let band = (tol.linear * 250.0) * (tol.linear * 250.0);
        let mut best: Option<(f64, brepkit_topology::vertex::VertexId)> = None;
        let mut second = f64::INFINITY;
        for (q, vid) in wire_pool.near(p, WireVertexPool::weld_reach(tol)) {
            let d = (q - p).length_squared();
            match best {
                Some((bd, _)) if d < bd => {
                    second = bd;
                    best = Some((d, vid));
                }
                Some(_) => second = second.min(d),
                None => best = Some((d, vid)),
            }
        }
        let (d1, vid) = best?;
        (d1 <= band && second >= d1 * 10.0).then_some(vid)
    };
    let mut resolve_end =
        |topo: &mut Topology,
         local: &mut BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>,
         p: brepkit_math::vec::Point3|
         -> brepkit_topology::vertex::VertexId {
            let key = quantize(p);
            let welded = pb_registry
                .get(&key)
                .copied()
                .or_else(|| weld(wire_pool, p));
            let vid = layered_vertex(local, seed, pool, key, || {
                welded.unwrap_or_else(|| topo.add_vertex(Vertex::new(p, tol.linear)))
            });
            if let Ok(v) = topo.vertex(vid) {
                let q = v.point();
                if !wire_pool
                    .near(q, tol.linear)
                    .any(|(r, rv)| rv == vid && (r - q).length() < tol.linear)
                {
                    wire_pool.push(q, vid);
                }
            }
            vid
        };
    let start_vid = resolve_end(topo, local, edge.start_3d);
    let end_vid = resolve_end(topo, local, edge.end_3d);
    (start_vid, end_vid)
}

#[allow(
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::too_many_arguments
)]
fn build_topology_face(
    topo: &mut Topology,
    split: &super::split_types::SplitSubFace,
    tol: Tolerance,
    parent_face_id: FaceId,
    _shared_edge_cache: &mut HashMap<(usize, usize), brepkit_topology::edge::EdgeId>,
    _cb_qpair_edges: &HashMap<CbEdgeKey, Vec<brepkit_topology::edge::EdgeId>>,
    vv_vertex_seed: &BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>,
    rank_pool: Option<&BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>>,
    pb_vertex_registry: &mut BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>,
    wire_vertex_pool: &mut WireVertexPool,
    arena: &crate::ds::GfaArena,
) -> Option<FaceId> {
    if split.outer_wire.is_empty() {
        return None;
    }

    // Step 1: Create/find vertices for each unique 3D endpoint.
    // Existing vertices are resolved by reference from the VV-merged seed and
    // this rank's fresh-vertex pool (see `layered_vertex`); only vertices
    // created during THIS sub-face land in `local_vertices`. Seeding a fresh
    // per-sub-face map from those shared pools was O(pool) × O(sub-faces) —
    // quadratic on a face that ends up with many inner wires (holes).
    let mut local_vertices: BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId> =
        BTreeMap::new();

    let quantize = |p: Point3| -> (i64, i64, i64) {
        (
            (p.x() * VERTEX_DEDUP_SCALE).round() as i64,
            (p.y() * VERTEX_DEDUP_SCALE).round() as i64,
            (p.z() * VERTEX_DEDUP_SCALE).round() as i64,
        )
    };

    // Step 2: Create edges and oriented edges for the outer wire.
    let mut oriented_edges = Vec::with_capacity(split.outer_wire.len());

    if TRACE_SPLIT_FACE
        .as_deref()
        .is_some_and(|v| v == parent_face_id.index().to_string())
    {
        for e in &split.outer_wire {
            log::debug!(
                "STRACE-OUT face={parent_face_id:?} {} fwd={} ({:.4},{:.4},{:.4})->({:.4},{:.4},{:.4}) uv=({:.4},{:.4})->({:.4},{:.4})",
                e.curve_3d.type_tag(),
                e.forward,
                e.start_3d.x(),
                e.start_3d.y(),
                e.start_3d.z(),
                e.end_3d.x(),
                e.end_3d.y(),
                e.end_3d.z(),
                e.start_uv.x(),
                e.start_uv.y(),
                e.end_uv.x(),
                e.end_uv.y()
            );
        }
    }

    for pcurve_edge in &split.outer_wire {
        // Vertex resolution priority:
        // 1. PaveBlock vertex identity (section edges from FF intersection)
        // 2. Position-based cache (boundary edges, degenerate edges)
        let (start_vid, end_vid) = resolve_edge_vertices(
            topo,
            &mut local_vertices,
            vv_vertex_seed,
            rank_pool,
            pb_vertex_registry,
            wire_vertex_pool,
            pcurve_edge,
            arena,
            &quantize,
            tol,
        );

        // Edge sharing priority:
        // 0. CommonBlock position match — ONLY for edges with pave_block_id
        //    (section edges from FF intersection). Boundary edges must NOT
        //    use CB lookup because the global cb_qpair_edges map can match
        //    CB edges from unrelated face pairs at the same position
        //    (e.g., edge (1,0,0)→(1,0,1) exists on y=0, y=1, z=0, z=1 planes).
        // 1. pave_block_id cache (cross-face, from FF intersection)
        // 2. source_edge_idx cache (within-face, from forward+reverse loops)
        // 3. New edge (no sharing)
        // Edge sharing for split sub-faces uses pave_block_id cache (cross-face
        // sharing from FF intersection) and source_edge_idx cache (within-face
        // sharing from forward+reverse loops). The global cb_qpair_edges map is
        // NOT used here because it can match CB edges from unrelated face pairs
        // at the same position (e.g., edge at (1,0,0)→(1,0,1) exists on y=0,
        // z=0, and x=1 planes). cb_qpair_edges is only used by
        // rebuild_face_with_cb_edges for unsplit faces.
        // Each sub-face creates its OWN edges with its own per-call vertices.
        // No edge sharing between sub-faces — different sub-faces have
        // different per-call vertex caches, so shared edges would have wrong
        // VertexId connections at wire junctions.
        // merge_duplicate_edges in BuilderSolid handles cross-face sharing.
        let (edge_id, forward) = instantiate_wire_edge(topo, start_vid, end_vid, pcurve_edge);
        oriented_edges.push(OrientedEdge::new(edge_id, forward));
    }

    if oriented_edges.is_empty() {
        return None;
    }

    // Step 3: Build wire. A torus sub-face bounded only by the collapsed
    // seam pair is the whole ring less its holes: it keeps the parent's
    // seams, each one edge used twice, which fresh zero-length edges at one
    // point could not tell apart.
    let collapsed_seams = matches!(split.surface, FaceSurface::Torus(_))
        && split.outer_wire.iter().all(|e| {
            matches!(e.curve_3d, EdgeCurve::Line) && (e.start_3d - e.end_3d).length() < tol.linear
        });
    let wire_id = if collapsed_seams {
        topo.face(parent_face_id).ok()?.outer_wire()
    } else {
        topo.add_wire(Wire::new(oriented_edges, true).ok()?)
    };

    // Step 4: Build inner wires (holes). A hole the splitter reaches twice
    // (woven into the arrangement and attached whole) is one opening: a second
    // copy would put each of its edges on three faces.
    let mut inner_wire_ids = Vec::new();
    let mut hole_keys: std::collections::HashSet<Vec<HoleEdgeKey>> =
        std::collections::HashSet::new();
    for inner in &split.inner_wires {
        if !hole_keys.insert(hole_key(inner)) {
            continue;
        }
        let mut inner_oriented = Vec::with_capacity(inner.len());
        for pcurve_edge in inner {
            let (start_vid, end_vid) = resolve_edge_vertices(
                topo,
                &mut local_vertices,
                vv_vertex_seed,
                rank_pool,
                pb_vertex_registry,
                wire_vertex_pool,
                pcurve_edge,
                arena,
                &quantize,
                tol,
            );
            let (edge_id, forward) = instantiate_wire_edge(topo, start_vid, end_vid, pcurve_edge);
            inner_oriented.push(OrientedEdge::new(edge_id, forward));
        }
        if let Ok(inner_wire) = Wire::new(inner_oriented, true) {
            inner_wire_ids.push(topo.add_wire(inner_wire));
        }
    }

    // Step 5: Build face.
    let mut face = Face::new(wire_id, inner_wire_ids, split.surface.clone());
    if split.reversed {
        face.set_reversed(true);
    }
    let face_id = topo.add_face(face);

    Some(face_id)
}

/// One hole edge: its unordered endpoints and its curve's type and geometry.
type HoleEdgeKey = (
    super::builder_solid::QPos,
    super::builder_solid::QPos,
    (u8, super::builder_solid::QPos, i64, i64),
);

/// An inner wire's edges, read at the duplicate-edge merge's own quantization
/// so a copy that merge would collapse keys alike, with each curve's geometry
/// so two closed circles sharing a seam point stay apart.
fn hole_key(inner: &[super::split_types::OrientedPCurveEdge]) -> Vec<HoleEdgeKey> {
    use super::builder_solid::{MERGE_TOL, quantize_point};
    let q = |p: Point3| quantize_point(p, MERGE_TOL);
    #[allow(clippy::cast_possible_truncation)]
    let len = |x: f64| (x / MERGE_TOL).round() as i64;
    let mut key: Vec<HoleEdgeKey> = inner
        .iter()
        .map(|e| {
            let (a, b) = (q(e.start_3d), q(e.end_3d));
            let (a, b) = if a <= b { (a, b) } else { (b, a) };
            let curve = match &e.curve_3d {
                EdgeCurve::Line => (0, (0, 0, 0), 0, 0),
                EdgeCurve::Circle(c) => (1, q(c.center()), len(c.radius()), 0),
                EdgeCurve::Ellipse(el) => (
                    2,
                    q(el.center()),
                    len(el.semi_major()),
                    len(el.semi_minor()),
                ),
                EdgeCurve::NurbsCurve(n) => {
                    let cps = n.control_points();
                    let mid = cps.get(cps.len() / 2).map_or((0, 0, 0), |&p| q(p));
                    (3, mid, i64::try_from(cps.len()).unwrap_or(i64::MAX), 0)
                }
            };
            (a, b, curve)
        })
        .collect();
    key.sort_unstable();
    key
}

/// Create a topology edge for a wire's pcurve edge, returning the edge id
/// and the oriented-edge forward flag for the wire traversal.
///
/// Open Line edges encode the traversal in their vertex order and are
/// always forward. Open Circle/Ellipse edges must keep their vertex order
/// aligned with the curve parameterization — an open arc edge implicitly
/// spans the CCW range from its start vertex to its end vertex, so storing
/// traversal order for a reverse-traversed arc would flip the geometry to
/// the complementary arc. A piece of a closed NURBS curve is the same: its
/// vertices in traversal order would read the rest of the loop. Closed
/// curved edges (start == end) cannot encode direction via vertices and
/// keep the pcurve flag for winding.
fn instantiate_wire_edge(
    topo: &mut Topology,
    start_vid: brepkit_topology::vertex::VertexId,
    end_vid: brepkit_topology::vertex::VertexId,
    pcurve_edge: &super::split_types::OrientedPCurveEdge,
) -> (brepkit_topology::edge::EdgeId, bool) {
    let is_arc = match &pcurve_edge.curve_3d {
        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => true,
        EdgeCurve::NurbsCurve(n) => {
            let (d0, d1) = n.domain();
            (n.evaluate(d0) - n.evaluate(d1)).length() < 1e-5
                || runs_against(topo, n, start_vid, end_vid)
        }
        EdgeCurve::Line => false,
    };
    if is_arc && start_vid != end_vid && !pcurve_edge.forward {
        let edge_id = topo.add_edge(Edge::new(end_vid, start_vid, pcurve_edge.curve_3d.clone()));
        (edge_id, false)
    } else {
        let edge_id = topo.add_edge(Edge::new(start_vid, end_vid, pcurve_edge.curve_3d.clone()));
        (edge_id, start_vid != end_vid || pcurve_edge.forward)
    }
}

/// Whether an open B-spline runs from `end` to `start`: its own start lies
/// at `end` and its end at `start`, each nearer that vertex than the other.
/// Such a curve is a section's piece cut to its span and walked backwards;
/// with its vertices in the walk's order, its domain reads as running from
/// the vertex its curve ends at, and the edge misses both its vertices by
/// its length.
fn runs_against(
    topo: &Topology,
    curve: &brepkit_math::nurbs::curve::NurbsCurve,
    start: brepkit_topology::vertex::VertexId,
    end: brepkit_topology::vertex::VertexId,
) -> bool {
    let (Ok(s), Ok(e)) = (topo.vertex(start), topo.vertex(end)) else {
        return false;
    };
    let (s, e) = (s.point(), e.point());
    let (d0, d1) = curve.domain();
    let (c0, c1) = (curve.evaluate(d0), curve.evaluate(d1));
    let span = (s - e).length();
    let near = 1e-3 * span;
    (c0 - e).length() <= near
        && (c1 - s).length() <= near
        && (c0 - s).length() > near
        && (c1 - e).length() > near
}

/// Pre-split sections at registered split points that lie on their curves.
///
/// A plane face's arrangement can split a section at a true interior crossing;
/// a curved face sharing the same FF curve must split at the identical 3D
/// point or the two faces' partitions desynchronize and the shared pieces
/// pair with nothing. Curved faces' marched sections carry no pave block id,
/// so registered points are matched GEOMETRICALLY: a point cuts a section
/// when it lies on the section's curve within the weld band and strictly
/// inside its span. Pieces drop the parent's pave block id (vertex resolution
/// would snap both halves to the un-split PaveBlock endpoints) and clear UV
/// hints so consumers re-derive them.
fn presplit_sections_at_registry(
    sections: &[crate::builder::split_types::SectionEdge],
    registry: &std::collections::HashMap<usize, Vec<brepkit_math::vec::Point3>>,
    tol: f64,
) -> Vec<crate::builder::split_types::SectionEdge> {
    // Sections on curved faces arrive without pave-block ids, so match
    // registered points GEOMETRICALLY: a point splits a section when it lies
    // on the section's curve within the weld band (the two faces' copies of
    // one FF curve agree to fit error). Dense sampling pre-locates; a local
    // ternary refine certifies the distance.
    let weld = tol * 100.0;
    let on_curve =
        |s: &crate::builder::split_types::SectionEdge, p: brepkit_math::vec::Point3| -> bool {
            const N: usize = 64;
            let (d0, d1) = s.curve_3d.domain_with_endpoints(s.start, s.end);
            let mut best_k = 0;
            let mut best = f64::MAX;
            for k in 0..=N {
                #[allow(clippy::cast_precision_loss)]
                let t = d0 + (d1 - d0) * (k as f64 / N as f64);
                let d = (s.curve_3d.evaluate_with_endpoints(t, s.start, s.end) - p).length();
                if d < best {
                    best = d;
                    best_k = k;
                }
            }
            if best <= weld {
                return true;
            }
            #[allow(clippy::cast_precision_loss)]
            let mut lo = d0 + (d1 - d0) * ((best_k.saturating_sub(1)) as f64 / N as f64);
            #[allow(clippy::cast_precision_loss)]
            let mut hi = d0 + (d1 - d0) * (((best_k + 1).min(N)) as f64 / N as f64);
            for _ in 0..40 {
                let m1 = lo + (hi - lo) / 3.0;
                let m2 = hi - (hi - lo) / 3.0;
                let f1 = (s.curve_3d.evaluate_with_endpoints(m1, s.start, s.end) - p).length();
                let f2 = (s.curve_3d.evaluate_with_endpoints(m2, s.start, s.end) - p).length();
                if f1 < f2 {
                    hi = m2;
                } else {
                    lo = m1;
                }
            }
            let tm = 0.5 * (lo + hi);
            (s.curve_3d.evaluate_with_endpoints(tm, s.start, s.end) - p).length() <= weld
        };
    let all_points: Vec<brepkit_math::vec::Point3> = registry.values().flatten().copied().collect();
    let mut out = Vec::with_capacity(sections.len());
    for s in sections {
        let chord = s.end - s.start;
        let cl2 = chord.dot(chord);
        if cl2 <= tol * tol {
            out.push(s.clone());
            continue;
        }
        let guard = tol * 10.0;
        let mut cuts: Vec<(f64, brepkit_math::vec::Point3)> = all_points
            .iter()
            .filter(|p| ((**p) - s.start).length() > guard && ((**p) - s.end).length() > guard)
            .filter(|p| on_curve(s, **p))
            .map(|p| (((*p) - s.start).dot(chord) / cl2, *p))
            .filter(|(t, _)| *t > 0.0 && *t < 1.0)
            .collect();
        if cuts.is_empty() {
            out.push(s.clone());
            continue;
        }
        cuts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        cuts.dedup_by(|a, b| (a.1 - b.1).length() < guard);
        let mut prev = s.start;
        for (_, p) in &cuts {
            let mut piece = s.clone();
            piece.start = prev;
            piece.end = *p;
            piece.start_uv_a = None;
            piece.end_uv_a = None;
            piece.start_uv_b = None;
            piece.end_uv_b = None;
            piece.pave_block_id = None;
            out.push(piece);
            prev = *p;
        }
        let mut last = s.clone();
        last.start = prev;
        last.start_uv_a = None;
        last.end_uv_a = None;
        last.start_uv_b = None;
        last.end_uv_b = None;
        last.pave_block_id = None;
        out.push(last);
    }
    out
}

#[cfg(test)]
mod clip_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::{FaceLoopsCache, clip_line_to_face_boundary};
    use brepkit_math::curves::Circle3D;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceId, FaceSurface};
    use brepkit_topology::topology::Topology;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    fn disc_face(topo: &mut Topology, r: f64) -> FaceId {
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), r).unwrap();
        let seam = topo.add_vertex(Vertex::new(circle.evaluate(0.0), 1e-7));
        let e = topo.add_edge(Edge::new(seam, seam, EdgeCurve::Circle(circle)));
        let wire = Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap();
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

    /// A ruling across a quarter cylinder whose top is a tilted plane's
    /// ellipse ends on the ellipse, not on its chord.
    #[test]
    fn a_ruling_clips_to_a_curved_boundary_on_a_cylinder() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::surfaces::CylindricalSurface;
        let mut topo = Topology::new();
        let r = 3.75;
        let z_axis = Vec3::new(0.0, 0.0, 1.0);
        let top_z = |x: f64| 10.0 + 0.5 * x;
        let corners = [
            Point3::new(r, 0.0, 0.0),
            Point3::new(0.0, r, 0.0),
            Point3::new(0.0, r, top_z(0.0)),
            Point3::new(r, 0.0, top_z(r)),
        ];
        let v = corners.map(|c| topo.add_vertex(Vertex::new(c, 1e-7)));
        let bottom = Circle3D::new(Point3::new(0.0, 0.0, 0.0), z_axis, r).unwrap();
        let top = Ellipse3D::new_with_ref(
            Point3::new(0.0, 0.0, 10.0),
            Vec3::new(-0.5, 0.0, 1.0),
            r * 1.25_f64.sqrt(),
            r,
            Vec3::new(1.0, 0.0, 0.5),
        )
        .unwrap();
        let e_bottom = topo.add_edge(Edge::new(v[0], v[1], EdgeCurve::Circle(bottom)));
        let e_left = topo.add_edge(Edge::new(v[1], v[2], EdgeCurve::Line));
        let e_top = topo.add_edge(Edge::new(v[3], v[2], EdgeCurve::Ellipse(top)));
        let e_right = topo.add_edge(Edge::new(v[0], v[3], EdgeCurve::Line));
        let wire = Wire::new(
            vec![
                OrientedEdge::new(e_bottom, true),
                OrientedEdge::new(e_left, true),
                OrientedEdge::new(e_top, false),
                OrientedEdge::new(e_right, false),
            ],
            true,
        )
        .unwrap();
        let wid = topo.add_wire(wire);
        let cyl = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z_axis, r).unwrap();
        let face = topo.add_face(Face::new(wid, vec![], FaceSurface::Cylinder(cyl)));
        let c = r * std::f64::consts::FRAC_1_SQRT_2;
        let out = clip_line_to_face_boundary(
            &topo,
            face,
            Point3::new(c, c, -1.0),
            Point3::new(c, c, 20.0),
            1e-7,
            &FaceLoopsCache::default(),
            None,
            false,
        )
        .expect("the ruling crosses the face");
        let high = out
            .iter()
            .flat_map(|&(a, b)| [a.z(), b.z()])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!((high - top_z(c)).abs() < 1e-9, "{out:?}");
    }

    /// A ruling along a quarter cylinder's straight side crosses the mouth
    /// of a notch cut into that side, where the face has no material.
    #[test]
    fn a_ruling_along_a_notched_side_skips_the_notch() {
        use brepkit_math::surfaces::CylindricalSurface;
        let mut topo = Topology::new();
        let r = 3.75;
        let z_axis = Vec3::new(0.0, 0.0, 1.0);
        let at = |u: f64, z: f64| Point3::new(r * u.cos(), r * u.sin(), z);
        let notch = 0.05 / r;
        let quarter = std::f64::consts::FRAC_PI_2;
        let corners = [
            at(0.0, 0.0),
            at(quarter, 0.0),
            at(quarter, 10.0),
            at(0.0, 10.0),
            at(0.0, 4.0),
            at(notch, 4.0),
            at(notch, 2.0),
            at(0.0, 2.0),
        ];
        let v = corners.map(|c| topo.add_vertex(Vertex::new(c, 1e-7)));
        let arc = |topo: &mut Topology, a: usize, b: usize, z: f64| {
            let circle = Circle3D::new(Point3::new(0.0, 0.0, z), z_axis, r).unwrap();
            topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Circle(circle)))
        };
        let line = |topo: &mut Topology, a: usize, b: usize| {
            topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Line))
        };
        let edges = [
            arc(&mut topo, 0, 1, 0.0),
            line(&mut topo, 1, 2),
            arc(&mut topo, 3, 2, 10.0),
            line(&mut topo, 4, 3),
            arc(&mut topo, 4, 5, 4.0),
            line(&mut topo, 6, 5),
            arc(&mut topo, 7, 6, 2.0),
            line(&mut topo, 0, 7),
        ];
        let forward = [true, true, false, false, true, false, false, false];
        let wire = Wire::new(
            edges
                .iter()
                .zip(forward)
                .map(|(&e, fwd)| OrientedEdge::new(e, fwd))
                .collect(),
            true,
        )
        .unwrap();
        let wid = topo.add_wire(wire);
        let cyl = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z_axis, r).unwrap();
        let face = topo.add_face(Face::new(wid, vec![], FaceSurface::Cylinder(cyl)));
        let out = clip_line_to_face_boundary(
            &topo,
            face,
            at(0.0, -1.0),
            at(0.0, 11.0),
            1e-7,
            &FaceLoopsCache::default(),
            None,
            false,
        );
        assert!(
            out.iter()
                .flatten()
                .all(|&(a, b)| a.z().max(b.z()) <= 2.0 + 1e-9 || a.z().min(b.z()) >= 4.0 - 1e-9),
            "{out:?}"
        );
    }

    /// A ruling that starts inside a cylinder's whole band and runs out
    /// through its top rim crosses the boundary once, and on its way crosses
    /// a window cut through the band: it keeps the two runs beside the
    /// window.
    #[test]
    fn a_ruling_from_inside_the_band_skips_a_window() {
        use brepkit_math::surfaces::CylindricalSurface;
        let mut topo = Topology::new();
        let r = 3.75;
        let z_axis = Vec3::new(0.0, 0.0, 1.0);
        let at = |u: f64, z: f64| Point3::new(r * u.cos(), r * u.sin(), z);
        let (w0, w1) = (0.6, 1.0);
        let corners = [
            at(0.0, 0.0),
            at(0.0, 10.0),
            at(w0, 5.0),
            at(w1, 5.0),
            at(w1, 7.0),
            at(w0, 7.0),
        ];
        let v = corners.map(|c| topo.add_vertex(Vertex::new(c, 1e-7)));
        let arc = |topo: &mut Topology, a: usize, b: usize, z: f64| {
            let circle = Circle3D::new(Point3::new(0.0, 0.0, z), z_axis, r).unwrap();
            topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Circle(circle)))
        };
        let line = |topo: &mut Topology, a: usize, b: usize| {
            topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Line))
        };
        let seam = line(&mut topo, 0, 1);
        let outer = [
            (arc(&mut topo, 0, 0, 0.0), true),
            (seam, true),
            (arc(&mut topo, 1, 1, 10.0), false),
            (seam, false),
        ];
        let window = [
            (line(&mut topo, 2, 5), true),
            (arc(&mut topo, 5, 4, 7.0), true),
            (line(&mut topo, 3, 4), false),
            (arc(&mut topo, 2, 3, 5.0), false),
        ];
        let wire = |topo: &mut Topology, edges: &[(brepkit_topology::edge::EdgeId, bool)]| {
            let w = Wire::new(
                edges
                    .iter()
                    .map(|&(e, fwd)| OrientedEdge::new(e, fwd))
                    .collect(),
                true,
            )
            .unwrap();
            topo.add_wire(w)
        };
        let (wid, hole) = (wire(&mut topo, &outer), wire(&mut topo, &window));
        let cyl = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z_axis, r).unwrap();
        let face = topo.add_face(Face::new(wid, vec![hole], FaceSurface::Cylinder(cyl)));
        let u = 0.8;
        let out = clip_line_to_face_boundary(
            &topo,
            face,
            at(u, 3.0),
            at(u, 12.0),
            1e-7,
            &FaceLoopsCache::default(),
            None,
            false,
        )
        .expect("the ruling runs in the face beside the window");
        let mut runs: Vec<(f64, f64)> = out
            .iter()
            .map(|&(a, b)| (a.z().min(b.z()), a.z().max(b.z())))
            .collect();
        runs.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_eq!(runs.len(), 2, "{out:?}");
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        assert!(near(runs[0].0, 3.0) && near(runs[0].1, 5.0), "{out:?}");
        assert!(near(runs[1].0, 7.0) && near(runs[1].1, 10.0), "{out:?}");
    }

    /// [`a_ruling_from_inside_the_band_skips_a_window`] with the window's top
    /// cut by the plane z = 7 + x, an ellipse on the band: the ruling's run
    /// past the window starts on the ellipse itself.
    #[test]
    fn a_ruling_from_inside_the_band_meets_a_windows_curved_top_on_it() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::surfaces::CylindricalSurface;
        let mut topo = Topology::new();
        let r = 3.75;
        let z_axis = Vec3::new(0.0, 0.0, 1.0);
        let at = |u: f64, z: f64| Point3::new(r * u.cos(), r * u.sin(), z);
        let top_of = |u: f64| 7.0 + r * u.cos();
        let (w0, w1) = (0.6, 1.0);
        let corners = [
            at(0.0, 0.0),
            at(0.0, 14.0),
            at(w0, 5.0),
            at(w1, 5.0),
            at(w1, top_of(w1)),
            at(w0, top_of(w0)),
        ];
        let v = corners.map(|c| topo.add_vertex(Vertex::new(c, 1e-7)));
        let arc = |topo: &mut Topology, a: usize, b: usize, z: f64| {
            let circle = Circle3D::new(Point3::new(0.0, 0.0, z), z_axis, r).unwrap();
            topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Circle(circle)))
        };
        let line = |topo: &mut Topology, a: usize, b: usize| {
            topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Line))
        };
        let seam = line(&mut topo, 0, 1);
        let outer = [
            (arc(&mut topo, 0, 0, 0.0), true),
            (seam, true),
            (arc(&mut topo, 1, 1, 14.0), false),
            (seam, false),
        ];
        let top = Ellipse3D::new_with_ref(
            Point3::new(0.0, 0.0, 7.0),
            Vec3::new(-1.0, 0.0, 1.0),
            r * std::f64::consts::SQRT_2,
            r,
            Vec3::new(1.0, 0.0, 1.0),
        )
        .unwrap();
        let top = topo.add_edge(Edge::new(v[5], v[4], EdgeCurve::Ellipse(top)));
        let window = [
            (line(&mut topo, 2, 5), true),
            (top, true),
            (line(&mut topo, 3, 4), false),
            (arc(&mut topo, 2, 3, 5.0), false),
        ];
        let wire = |topo: &mut Topology, edges: &[(brepkit_topology::edge::EdgeId, bool)]| {
            let w = Wire::new(
                edges
                    .iter()
                    .map(|&(e, fwd)| OrientedEdge::new(e, fwd))
                    .collect(),
                true,
            )
            .unwrap();
            topo.add_wire(w)
        };
        let (wid, hole) = (wire(&mut topo, &outer), wire(&mut topo, &window));
        let cyl = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z_axis, r).unwrap();
        let face = topo.add_face(Face::new(wid, vec![hole], FaceSurface::Cylinder(cyl)));
        let u = 0.8125;
        let out = clip_line_to_face_boundary(
            &topo,
            face,
            at(u, 3.0),
            at(u, 16.0),
            1e-7,
            &FaceLoopsCache::default(),
            None,
            false,
        )
        .expect("the ruling runs in the face beside the window");
        let mut runs: Vec<(f64, f64)> = out
            .iter()
            .map(|&(a, b)| (a.z().min(b.z()), a.z().max(b.z())))
            .collect();
        runs.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_eq!(runs.len(), 2, "{out:?}");
        let near = |a: f64, b: f64| (a - b).abs() < 1e-7;
        assert!(near(runs[0].0, 3.0) && near(runs[0].1, 5.0), "{out:?}");
        assert!(
            near(runs[1].0, top_of(u)) && near(runs[1].1, 14.0),
            "{out:?}: the top is at {}",
            top_of(u)
        );
    }

    /// [`a_ruling_from_inside_the_band_meets_a_windows_curved_top_on_it`] with
    /// a short ruling that starts 0.0001 below the window's elliptic top,
    /// inside the window: it keeps only its run above the top.
    #[test]
    fn a_short_ruling_from_just_inside_a_curved_window_starts_on_its_top() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::surfaces::CylindricalSurface;
        let mut topo = Topology::new();
        let r = 3.75;
        let z_axis = Vec3::new(0.0, 0.0, 1.0);
        let at = |u: f64, z: f64| Point3::new(r * u.cos(), r * u.sin(), z);
        let top_of = |u: f64| 7.0 + r * u.cos();
        let (w0, w1) = (0.6, 1.0);
        let corners = [
            at(0.0, 0.0),
            at(0.0, 14.0),
            at(w0, 5.0),
            at(w1, 5.0),
            at(w1, top_of(w1)),
            at(w0, top_of(w0)),
        ];
        let v = corners.map(|c| topo.add_vertex(Vertex::new(c, 1e-7)));
        let arc = |topo: &mut Topology, a: usize, b: usize, z: f64| {
            let circle = Circle3D::new(Point3::new(0.0, 0.0, z), z_axis, r).unwrap();
            topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Circle(circle)))
        };
        let line = |topo: &mut Topology, a: usize, b: usize| {
            topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Line))
        };
        let seam = line(&mut topo, 0, 1);
        let outer = [
            (arc(&mut topo, 0, 0, 0.0), true),
            (seam, true),
            (arc(&mut topo, 1, 1, 14.0), false),
            (seam, false),
        ];
        let top = Ellipse3D::new_with_ref(
            Point3::new(0.0, 0.0, 7.0),
            Vec3::new(-1.0, 0.0, 1.0),
            r * std::f64::consts::SQRT_2,
            r,
            Vec3::new(1.0, 0.0, 1.0),
        )
        .unwrap();
        let top = topo.add_edge(Edge::new(v[5], v[4], EdgeCurve::Ellipse(top)));
        let window = [
            (line(&mut topo, 2, 5), true),
            (top, true),
            (line(&mut topo, 3, 4), false),
            (arc(&mut topo, 2, 3, 5.0), false),
        ];
        let wire = |topo: &mut Topology, edges: &[(brepkit_topology::edge::EdgeId, bool)]| {
            let w = Wire::new(
                edges
                    .iter()
                    .map(|&(e, fwd)| OrientedEdge::new(e, fwd))
                    .collect(),
                true,
            )
            .unwrap();
            topo.add_wire(w)
        };
        let (wid, hole) = (wire(&mut topo, &outer), wire(&mut topo, &window));
        let cyl = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z_axis, r).unwrap();
        let face = topo.add_face(Face::new(wid, vec![hole], FaceSurface::Cylinder(cyl)));
        let u = 0.8125;
        let out = clip_line_to_face_boundary(
            &topo,
            face,
            at(u, top_of(u) - 0.0001),
            at(u, top_of(u) + 0.1),
            1e-7,
            &FaceLoopsCache::default(),
            None,
            false,
        )
        .expect("the ruling runs in the face past the window's top");
        assert_eq!(out.len(), 1, "{out:?}");
        let (a, b) = out[0];
        let (lo, hi) = (a.z().min(b.z()), a.z().max(b.z()));
        assert!(
            (lo - top_of(u)).abs() < 1e-7 && (hi - (top_of(u) + 0.1)).abs() < 1e-9,
            "{out:?}: the top is at {}",
            top_of(u)
        );
    }

    /// A whole cylinder band of radius `r`, its seam at u = pi, with one hole
    /// of the edges `hole` (from, to, curve or a line, whether the wire runs
    /// it from to to), between the points `corners`, and the runs in z of the
    /// ruling at `u` from z = 3 to 16.
    fn band_runs_past_a_hole(
        r: f64,
        corners: &[Point3],
        hole: &[(usize, usize, Option<EdgeCurve>, bool)],
        u: f64,
    ) -> Vec<(f64, f64)> {
        use brepkit_math::surfaces::CylindricalSurface;
        let mut topo = Topology::new();
        let z_axis = Vec3::new(0.0, 0.0, 1.0);
        let at = |u: f64, z: f64| Point3::new(r * u.cos(), r * u.sin(), z);
        let mut points = vec![
            at(std::f64::consts::PI, 0.0),
            at(std::f64::consts::PI, 14.0),
        ];
        points.extend_from_slice(corners);
        let v: Vec<_> = points
            .iter()
            .map(|&c| topo.add_vertex(Vertex::new(c, 1e-7)))
            .collect();
        let rim = |topo: &mut Topology, a: usize, z: f64| {
            let circle = Circle3D::new(Point3::new(0.0, 0.0, z), z_axis, r).unwrap();
            topo.add_edge(Edge::new(v[a], v[a], EdgeCurve::Circle(circle)))
        };
        let seam = topo.add_edge(Edge::new(v[0], v[1], EdgeCurve::Line));
        let outer = vec![
            OrientedEdge::new(rim(&mut topo, 0, 0.0), true),
            OrientedEdge::new(seam, true),
            OrientedEdge::new(rim(&mut topo, 1, 14.0), false),
            OrientedEdge::new(seam, false),
        ];
        let inner: Vec<OrientedEdge> = hole
            .iter()
            .map(|(a, b, curve, forward)| {
                let curve = curve.clone().unwrap_or(EdgeCurve::Line);
                OrientedEdge::new(
                    topo.add_edge(Edge::new(v[a + 2], v[b + 2], curve)),
                    *forward,
                )
            })
            .collect();
        let wid = topo.add_wire(Wire::new(outer, true).unwrap());
        let hid = topo.add_wire(Wire::new(inner, true).unwrap());
        let cyl = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z_axis, r).unwrap();
        let face = topo.add_face(Face::new(wid, vec![hid], FaceSurface::Cylinder(cyl)));
        let out = clip_line_to_face_boundary(
            &topo,
            face,
            at(u, 3.0),
            at(u, 16.0),
            1e-7,
            &FaceLoopsCache::default(),
            None,
            false,
        )
        .unwrap_or_default();
        let mut runs: Vec<(f64, f64)> = out
            .iter()
            .map(|&(a, b)| (a.z().min(b.z()), a.z().max(b.z())))
            .collect();
        runs.sort_by(|a, b| a.0.total_cmp(&b.0));
        runs
    }

    /// A lens on the band between z = 7 + x and z = 7 - x, x >= 0, turns
    /// back at (0, r, 7): a ruling through that tip only touches the hole,
    /// and runs on whole from z = 3 to the band's top rim.
    #[test]
    fn a_ruling_through_a_holes_tip_only_touches_it() {
        use brepkit_math::curves::Ellipse3D;
        let r = 3.75;
        let ellipse = |slope: f64| {
            Ellipse3D::new_with_ref(
                Point3::new(0.0, 0.0, 7.0),
                Vec3::new(-slope, 0.0, 1.0),
                r * std::f64::consts::SQRT_2,
                r,
                Vec3::new(1.0, 0.0, slope),
            )
            .map(EdgeCurve::Ellipse)
            .unwrap()
        };
        let corners = [Point3::new(0.0, -r, 7.0), Point3::new(0.0, r, 7.0)];
        let runs = band_runs_past_a_hole(
            r,
            &corners,
            &[
                (0, 1, Some(ellipse(1.0)), true),
                (0, 1, Some(ellipse(-1.0)), false),
            ],
            std::f64::consts::FRAC_PI_2,
        );
        assert_eq!(runs.len(), 1, "{runs:?}");
        assert!(
            (runs[0].0 - 3.0).abs() < 1e-9 && (runs[0].1 - 14.0).abs() < 1e-7,
            "{runs:?}"
        );
    }

    /// A window whose bottom and top each break at a vertex on the ruling:
    /// the ruling passes through both vertices into and out of the window,
    /// and keeps its runs below and above it.
    #[test]
    fn a_ruling_through_a_windows_vertices_crosses_it() {
        let r = 3.75;
        let at = |u: f64, z: f64| Point3::new(r * u.cos(), r * u.sin(), z);
        let (w0, wm, w1) = (0.6, 0.8, 1.0);
        let corners = [
            at(w0, 5.0),
            at(wm, 5.0),
            at(w1, 5.0),
            at(w1, 7.0),
            at(wm, 7.0),
            at(w0, 7.0),
        ];
        let arc = |z: f64| {
            Circle3D::new(Point3::new(0.0, 0.0, z), Vec3::new(0.0, 0.0, 1.0), r)
                .map(EdgeCurve::Circle)
                .unwrap()
        };
        let runs = band_runs_past_a_hole(
            r,
            &corners,
            &[
                (0, 1, Some(arc(5.0)), true),
                (1, 2, Some(arc(5.0)), true),
                (2, 3, None, true),
                (4, 3, Some(arc(7.0)), false),
                (5, 4, Some(arc(7.0)), false),
                (5, 0, None, true),
            ],
            wm,
        );
        assert_eq!(runs.len(), 2, "{runs:?}");
        let near = |a: f64, b: f64| (a - b).abs() < 1e-7;
        assert!(near(runs[0].0, 3.0) && near(runs[0].1, 5.0), "{runs:?}");
        assert!(near(runs[1].0, 7.0) && near(runs[1].1, 14.0), "{runs:?}");
    }

    /// A lens between two cubic splines on a band of radius `r`, from a tip
    /// on the ruling at u = pi/2, z = 7 to a tip at u = pi/2 - 0.25: both
    /// splines leave the first tip along the ruling (their second control
    /// points lie straight above and below it) and bend away to the same
    /// side, so the ruling only touches the hole there.
    fn runs_past_a_tangent_lens(r: f64) -> Vec<(f64, f64)> {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let at = |u: f64, z: f64| Point3::new(r * u.cos(), r * u.sin(), z);
        let half = std::f64::consts::FRAC_PI_2;
        let (tip, far) = (at(half, 7.0), at(half - 0.25, 7.0));
        let side = |up: f64| {
            let poles = vec![
                tip,
                Point3::new(tip.x(), tip.y(), 7.0 + 0.6 * up),
                {
                    let q = at(half - 0.2, 7.0 + 0.6 * up);
                    Point3::new(q.x(), q.y(), q.z())
                },
                far,
            ];
            EdgeCurve::NurbsCurve(
                NurbsCurve::new(
                    3,
                    vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                    poles,
                    vec![1.0; 4],
                )
                .unwrap(),
            )
        };
        band_runs_past_a_hole(
            r,
            &[tip, far],
            &[
                (0, 1, Some(side(1.0)), true),
                (0, 1, Some(side(-1.0)), false),
            ],
            half,
        )
    }

    /// [`a_ruling_through_a_holes_tip_only_touches_it`] on a band of radius
    /// 0.001: the hole's sides move off the ruling by less than the
    /// tolerance over a fixed short step, and still leave to one side.
    #[test]
    fn a_ruling_through_a_tiny_lenss_tip_only_touches_it() {
        use brepkit_math::curves::Ellipse3D;
        let r = 0.001;
        let ellipse = |slope: f64| {
            Ellipse3D::new_with_ref(
                Point3::new(0.0, 0.0, 7.0),
                Vec3::new(-slope, 0.0, 1.0),
                r * std::f64::consts::SQRT_2,
                r,
                Vec3::new(1.0, 0.0, slope),
            )
            .map(EdgeCurve::Ellipse)
            .unwrap()
        };
        let corners = [Point3::new(0.0, -r, 7.0), Point3::new(0.0, r, 7.0)];
        let runs = band_runs_past_a_hole(
            r,
            &corners,
            &[
                (0, 1, Some(ellipse(1.0)), true),
                (0, 1, Some(ellipse(-1.0)), false),
            ],
            std::f64::consts::FRAC_PI_2,
        );
        assert_eq!(runs.len(), 1, "{runs:?}");
        assert!(
            (runs[0].0 - 3.0).abs() < 1e-9 && (runs[0].1 - 14.0).abs() < 1e-7,
            "{runs:?}"
        );
    }

    /// A lens whose sides leave its tip along the ruling, on a band of radius
    /// 10: they move off the ruling only to second order, and the ruling
    /// still only touches the hole.
    #[test]
    fn a_ruling_along_a_lenss_tangent_tip_only_touches_it() {
        let runs = runs_past_a_tangent_lens(10.0);
        assert_eq!(runs.len(), 1, "{runs:?}");
        assert!(
            (runs[0].0 - 3.0).abs() < 1e-9 && (runs[0].1 - 14.0).abs() < 1e-7,
            "{runs:?}"
        );
    }

    /// An oval hole on a band of radius 10, its widest point on the ruling:
    /// the ruling touches the hole's edge there without crossing it, and
    /// runs on whole.
    #[test]
    fn a_ruling_tangent_to_a_holes_edge_only_touches_it() {
        use brepkit_math::nurbs::fitting::interpolate;
        let r = 10.0;
        let at = |u: f64, z: f64| Point3::new(r * u.cos(), r * u.sin(), z);
        let (centre, reach) = (std::f64::consts::FRAC_PI_2 - 0.1, 0.1);
        let pts: Vec<Point3> = (0..=48)
            .map(|k| {
                let a = std::f64::consts::FRAC_PI_2 + std::f64::consts::TAU * f64::from(k) / 48.0;
                at(centre + reach * a.cos(), 7.0 + 2.0 * a.sin())
            })
            .collect();
        let oval = EdgeCurve::NurbsCurve(interpolate(&pts, 3).unwrap());
        let runs = band_runs_past_a_hole(r, &[pts[0]], &[(0, 0, Some(oval), true)], centre + reach);
        assert_eq!(runs.len(), 1, "{runs:?}");
        assert!(
            (runs[0].0 - 3.0).abs() < 1e-9 && (runs[0].1 - 14.0).abs() < 1e-7,
            "{runs:?}"
        );
    }

    #[test]
    fn through_chord_far_from_seam_clips_to_rim_crossings() {
        // A chord crossing the disc well away from its seam vertex (the seam
        // sits at (+r, 0)). The rim is ONE closed circle edge; sampling it
        // through the endpoint span collapses every polygon vertex to the
        // seam, so the in-face interval's midpoint classified outside and the
        // whole chord was dropped (the lite pad top-disc's north wall chord —
        // its east twin only survived by passing within the boundary band of
        // the degenerate seam-point polygon).
        let mut topo = Topology::new();
        let face = disc_face(&mut topo, 4.45);
        let out = clip_line_to_face_boundary(
            &topo,
            face,
            Point3::new(-20.0, 4.4, 0.0),
            Point3::new(20.0, 4.4, 0.0),
            1e-7,
            &FaceLoopsCache::default(),
            None,
            false,
        );
        let segs = out.expect("a through-chord far from the seam must be kept");
        assert_eq!(segs.len(), 1);
        let (a, b) = segs[0];
        let half = (4.45_f64 * 4.45 - 4.4 * 4.4).sqrt();
        assert!((a.x().abs() - half).abs() < 1e-6, "start {a:?}");
        assert!((b.x().abs() - half).abs() < 1e-6, "end {b:?}");
        assert!((a.y() - 4.4).abs() < 1e-6 && (b.y() - 4.4).abs() < 1e-6);
    }

    #[test]
    fn single_crossing_interior_endpoint_chord_is_kept() {
        // A chord from an interior point out past the rim crosses the disc's
        // boundary circle exactly once. It must clip to [interior, rim], not be
        // dropped — the box-corner cap-disc bite, where each chord runs from the
        // interior corner vertex to the rim. Before the fix the `crossings < 2`
        // bail discarded it and the whole cap disc fell through unsplit.
        let mut topo = Topology::new();
        let face = disc_face(&mut topo, 8.0);
        let out = clip_line_to_face_boundary(
            &topo,
            face,
            Point3::new(5.0, 5.0, 0.0),
            Point3::new(12.0, 5.0, 0.0),
            1e-7,
            &FaceLoopsCache::default(),
            None,
            false,
        );
        let segs = out.expect("single-crossing interior→rim chord must be kept");
        assert_eq!(segs.len(), 1);
        let (s, e) = segs[0];
        let rim = 39.0_f64.sqrt();
        let eq = |p: Point3, q: Point3| (p - q).length() < 1e-6;
        assert!(
            (eq(s, Point3::new(5.0, 5.0, 0.0)) && eq(e, Point3::new(rim, 5.0, 0.0)))
                || (eq(e, Point3::new(5.0, 5.0, 0.0)) && eq(s, Point3::new(rim, 5.0, 0.0))),
            "clipped to interior→rim, got {s:?}..{e:?}"
        );
    }

    #[test]
    fn chord_entirely_outside_disc_is_dropped() {
        // The relaxed bail must still reject a segment with no material inside:
        // the midpoint classification returns no in-face window.
        let mut topo = Topology::new();
        let face = disc_face(&mut topo, 8.0);
        let out = clip_line_to_face_boundary(
            &topo,
            face,
            Point3::new(20.0, 20.0, 0.0),
            Point3::new(20.0, -20.0, 0.0),
            1e-7,
            &FaceLoopsCache::default(),
            None,
            false,
        );
        assert!(out.is_none());
    }
}

#[cfg(test)]
mod seam_run_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::seam_crossings_of_contractible_loop;
    use brepkit_math::curves::Circle3D;
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::surfaces::CylindricalSurface;
    use brepkit_math::vec::{Point3, Vec3};
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::topology::Topology;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    /// Where a loop crosses the seam of a wall of radius 5 and height 10, as
    /// `(y, h)`: `y` across the seam and `h` along it. The loop's `corners`
    /// are `(y, h, t)` in the plane that touches the wall along its seam,
    /// where a point at `y` is `y` from the seam meridian. Straight runs
    /// join the corners, and the last corner is the first.
    fn crossings_of(corners: &[(f64, f64, f64)]) -> Vec<(f64, f64)> {
        let mut topo = Topology::new();
        let z = Vec3::new(0.0, 0.0, 1.0);
        let wall = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z, 5.0).unwrap();
        let (bottom, top) = (
            topo.add_vertex(Vertex::new(wall.evaluate(0.0, 0.0), 1e-7)),
            topo.add_vertex(Vertex::new(wall.evaluate(0.0, 10.0), 1e-7)),
        );
        let rim = |topo: &mut Topology, h: f64, v| {
            let circle = Circle3D::new(Point3::new(0.0, 0.0, h), z, 5.0).unwrap();
            topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle)))
        };
        let (low, high) = (rim(&mut topo, 0.0, bottom), rim(&mut topo, 10.0, top));
        let seam = topo.add_edge(Edge::new(bottom, top, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(low, true),
                    OrientedEdge::new(seam, true),
                    OrientedEdge::new(high, false),
                    OrientedEdge::new(seam, false),
                ],
                true,
            )
            .unwrap(),
        );
        let face_id = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(wall.clone())));
        let base = wall.origin() + wall.x_axis() * wall.radius();
        let at = |y: f64, h: f64| base + wall.y_axis() * y + wall.axis() * h;
        let points: Vec<Point3> = corners.iter().map(|&(y, h, _)| at(y, h)).collect();
        let first = corners[0].2;
        let last = corners[corners.len() - 1].2;
        let knots: Vec<f64> = std::iter::once(first)
            .chain(corners.iter().map(|c| c.2))
            .chain(std::iter::once(last))
            .collect();
        let lp = NurbsCurve::new(1, knots, points, vec![1.0; corners.len()]).unwrap();
        let face = topo.face(face_id).unwrap();
        seam_crossings_of_contractible_loop(&topo, face, &lp)
            .into_iter()
            .map(|t| {
                assert!((first..last).contains(&t), "crossing {t} off the domain");
                let p = lp.evaluate(t);
                ((p - base).dot(wall.y_axis()), (p - base).dot(wall.axis()))
            })
            .collect()
    }

    /// A loop runs along the seam for a quarter of its length, from the left
    /// of the seam to the right of it: many samples in a row are on the seam.
    /// It crosses once there, and once more at its far end.
    #[test]
    fn a_run_along_the_seam_is_one_crossing() {
        let got = crossings_of(&[
            (-1.0, 2.0, 0.0),
            (0.0, 2.0, 0.15),
            (0.0, 8.0, 0.4),
            (1.0, 8.0, 0.5),
            (1.0, 0.0, 0.7),
            (-1.0, 0.0, 0.85),
            (-1.0, 2.0, 1.0),
        ]);
        assert_eq!(got.len(), 2, "{got:?}");
        assert!(got.iter().all(|&(y, _)| y.abs() < 1e-9), "{got:?}");
        assert!(got.iter().any(|&(_, h)| h.abs() < 1e-9), "{got:?}");
        assert!(
            got.iter().any(|&(_, h)| (2.0..=8.0).contains(&h)),
            "{got:?}"
        );
    }

    /// The same run, with the loop's domain starting in the middle of it.
    #[test]
    fn a_run_along_the_seam_over_the_loops_start_is_one_crossing() {
        let got = crossings_of(&[
            (0.0, 5.0, 0.0),
            (0.0, 8.0, 0.1),
            (1.0, 8.0, 0.2),
            (1.0, 0.0, 0.4),
            (-1.0, 0.0, 0.55),
            (-1.0, 2.0, 0.8),
            (0.0, 2.0, 0.9),
            (0.0, 5.0, 1.0),
        ]);
        assert_eq!(got.len(), 2, "{got:?}");
        assert!(got.iter().all(|&(y, _)| y.abs() < 1e-9), "{got:?}");
        assert!(got.iter().any(|&(_, h)| h.abs() < 1e-9), "{got:?}");
        assert!(
            got.iter().any(|&(_, h)| (2.0..=8.0).contains(&h)),
            "{got:?}"
        );
    }

    /// A loop that lies along the seam and goes back to the side it came
    /// from does not cross it.
    #[test]
    fn a_run_along_the_seam_that_returns_is_no_crossing() {
        let got = crossings_of(&[
            (-1.0, 2.0, 0.0),
            (0.0, 2.0, 0.2),
            (0.0, 8.0, 0.5),
            (-1.0, 8.0, 0.7),
            (-1.0, 2.0, 1.0),
        ]);
        assert!(got.is_empty(), "{got:?}");
    }

    /// A side of a loop crosses the seam half a micron from a sample, so
    /// that sample is on the seam: the crossing is found where it is, whether
    /// it comes before that sample or after it and whichever way the loop
    /// runs.
    #[test]
    fn a_crossing_next_to_a_snapped_sample_is_found_where_it_is() {
        for mirror in [1.0, -1.0] {
            for tip in [-1e-6, 1e-6] {
                let got = crossings_of(&[
                    (-mirror, 2.0, 0.0),
                    (-mirror, 8.0, 0.25),
                    (mirror * (1.0 + tip), 8.0, 0.5),
                    (mirror, 2.0, 0.7),
                    (-mirror, 2.0, 1.0),
                ]);
                assert_eq!(got.len(), 2, "mirror {mirror}, tip {tip}: {got:?}");
                assert!(
                    got.iter().all(|&(y, _)| y.abs() < 1e-9),
                    "mirror {mirror}, tip {tip}: {got:?}"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use brepkit_math::curves::Circle3D;
    use brepkit_math::vec::Vec3;

    /// An edge on the first two legs of a three-leg curve, whose third leg
    /// comes back to the middle of the edge's chord. That middle is on the
    /// curve and off the edge, in either direction of the edge.
    #[test]
    fn a_spline_edge_holds_only_points_of_its_own_span() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let at = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let curve = NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 2.0, 3.0, 3.0],
            vec![at(0.0, 0.0), at(5.0, 4.0), at(10.0, 0.0), at(5.0, 0.0)],
            vec![1.0; 4],
        )
        .unwrap();
        for forward in [true, false] {
            let (start, end) = if forward {
                (at(0.0, 0.0), at(10.0, 0.0))
            } else {
                (at(10.0, 0.0), at(0.0, 0.0))
            };
            let arc = BoundaryArc {
                curve: EdgeCurve::NurbsCurve(curve.clone()),
                start,
                end,
                closed: false,
                forward,
            };
            assert!(arc.holds(at(2.5, 2.0), 1e-7), "forward {forward}");
            assert!(arc.holds(at(7.5, 2.0), 1e-7), "forward {forward}");
            assert!(!arc.holds(at(5.0, 0.0), 1e-7), "forward {forward}");
        }
    }

    /// A loop round a cylinder that meets the face's seam exactly at one of
    /// the samples is anchored there, as it is when it meets the seam
    /// between two samples.
    #[test]
    fn a_winding_loop_on_the_seam_at_a_sample_is_anchored() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::surfaces::CylindricalSurface;
        use std::f64::consts::{PI, TAU};
        let mut topo = Topology::new();
        let z = Vec3::new(0.0, 0.0, 1.0);
        let wall = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z, 5.0).unwrap();
        let seam_point = |h: f64| wall.evaluate(0.0, h);
        let (bottom, top) = (
            topo.add_vertex(Vertex::new(seam_point(0.0), 1e-7)),
            topo.add_vertex(Vertex::new(seam_point(10.0), 1e-7)),
        );
        let rim = |topo: &mut Topology, h: f64, v| {
            let circle = Circle3D::new(Point3::new(0.0, 0.0, h), z, 5.0).unwrap();
            topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle)))
        };
        let (low, high) = (rim(&mut topo, 0.0, bottom), rim(&mut topo, 10.0, top));
        let seam = topo.add_edge(Edge::new(bottom, top, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(low, true),
                    OrientedEdge::new(seam, true),
                    OrientedEdge::new(high, false),
                    OrientedEdge::new(seam, false),
                ],
                true,
            )
            .unwrap(),
        );
        let face_id = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(wall.clone())));
        // A polygon round the wall at mid height from the far side, its
        // middle corner on the seam: the samples at 1/64 steps reach that
        // corner exactly at t = 1/2.
        let count = 16;
        for (offset, on_sample) in [(0.0, true), (0.01, false)] {
            #[allow(clippy::cast_precision_loss)]
            let mut corners: Vec<Point3> = (0..count)
                .map(|i| {
                    if i == count / 2 && on_sample {
                        seam_point(5.0)
                    } else {
                        wall.evaluate((TAU * i as f64).madd(1.0 / count as f64, PI + offset), 5.0)
                    }
                })
                .collect();
            corners.push(corners[0]);
            #[allow(clippy::cast_precision_loss)]
            let knots: Vec<f64> = std::iter::once(0.0)
                .chain((0..=count).map(|i| i as f64 / count as f64))
                .chain(std::iter::once(1.0))
                .collect();
            let lp = NurbsCurve::new(1, knots, corners, vec![1.0; count + 1]).unwrap();
            let face = topo.face(face_id).unwrap();
            let anchor = seam_anchor_on_winding_loop(&topo, face, &lp);
            assert!(anchor.is_some(), "offset {offset}: no anchor");
            let (at, t) = anchor.unwrap();
            let (u, _) = wall.project_point(at);
            let off = (u + PI).rem_euclid(TAU) - PI;
            assert!(
                off.abs() < 1e-12,
                "offset {offset}: anchor {off} off the seam"
            );
            assert!((lp.evaluate(t) - at).length() < 1e-12, "offset {offset}");
        }
    }

    /// A unit circle in a 4 by 4 square lies on it; with a notch 0.01 wide
    /// reaching to radius 0.97 between the circle's samples it meets the
    /// boundary; in a hole of radius 1.5 cut from the square it lies off it.
    #[test]
    fn a_circle_reads_on_off_or_across_a_plane_face() {
        let z = Vec3::new(0.0, 0.0, 1.0);
        let origin = Point3::new(0.0, 0.0, 0.0);
        let circle = Circle3D::new(origin, z, 1.0).unwrap();
        let curve = EdgeCurve::Circle(circle.clone());
        let square = |notch: bool| {
            let p = |x: f64, y: f64| Point3::new(x, y, 0.0);
            let mut pts = vec![p(-2.0, -2.0), p(2.0, -2.0)];
            if notch {
                // Midway between two of the sixteen samples.
                let at = circle.evaluate(std::f64::consts::PI / 16.0);
                let d = Vec3::new(at.x(), at.y(), 0.0);
                let n = Vec3::new(-d.y(), d.x(), 0.0) * 0.005;
                let (tip_a, tip_b) = (origin + d * 0.97 - n, origin + d * 0.97 + n);
                let out = |tip: Point3| tip + d * ((2.0 - tip.x()) / d.x());
                pts.extend([out(tip_a), tip_a, tip_b, out(tip_b)]);
            }
            pts.extend([p(2.0, 2.0), p(-2.0, 2.0)]);
            pts
        };
        for (notch, want) in [(false, Some(true)), (true, None)] {
            let mut topo = Topology::new();
            let wire =
                brepkit_topology::builder::make_polygon_wire(&mut topo, &square(notch), 1e-7)
                    .unwrap();
            let face = brepkit_topology::builder::make_face_from_wire(&mut topo, wire).unwrap();
            assert_eq!(
                conic_side_of_plane_face(&topo, face, &curve, 1e-7),
                want,
                "notch {notch}"
            );
        }
        let mut topo = Topology::new();
        let wire =
            brepkit_topology::builder::make_polygon_wire(&mut topo, &square(false), 1e-7).unwrap();
        let rim =
            brepkit_topology::builder::make_circle_edge(&mut topo, origin, z, 1.5, 1e-7).unwrap();
        let hole = topo.add_wire(
            brepkit_topology::wire::Wire::new(
                vec![brepkit_topology::wire::OrientedEdge::new(rim, false)],
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(
            wire,
            vec![hole],
            FaceSurface::Plane { normal: z, d: 0.0 },
        ));
        assert_eq!(
            conic_side_of_plane_face(&topo, face, &curve, 1e-7),
            Some(false)
        );
    }

    /// A square of half-width 2 with one side stored as a straight NURBS
    /// edge is read through chords: circles of radius 1.94 and 1.95 about
    /// its centre lie on it, and one of radius 2.5 meets its boundary.
    #[test]
    fn a_circle_reads_on_a_plane_face_with_a_nurbs_side() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let z = Vec3::new(0.0, 0.0, 1.0);
        let mut topo = Topology::new();
        let corners = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)];
        let verts: Vec<_> = corners
            .iter()
            .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
            .collect();
        let mut sides = Vec::new();
        for k in 0..4 {
            let (a, b) = (verts[k], verts[(k + 1) % 4]);
            let curve = if k == 1 {
                let (p, q) = (corners[1], corners[2]);
                EdgeCurve::NurbsCurve(
                    NurbsCurve::new(
                        1,
                        vec![0.0, 0.0, 1.0, 1.0],
                        vec![Point3::new(p.0, p.1, 0.0), Point3::new(q.0, q.1, 0.0)],
                        vec![1.0, 1.0],
                    )
                    .unwrap(),
                )
            } else {
                EdgeCurve::Line
            };
            let edge = topo.add_edge(Edge::new(a, b, curve));
            sides.push(brepkit_topology::wire::OrientedEdge::new(edge, true));
        }
        let wire = topo.add_wire(brepkit_topology::wire::Wire::new(sides, true).unwrap());
        let face = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane { normal: z, d: 0.0 },
        ));
        for (r, want) in [(1.94, Some(true)), (1.95, Some(true)), (2.5, None)] {
            let circle =
                EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, 0.0), z, r).unwrap());
            assert_eq!(
                conic_side_of_plane_face(&topo, face, &circle, 1e-7),
                want,
                "radius {r}"
            );
        }
    }

    /// A closed polyline face whose `k`th side is a degree-1 NURBS through
    /// `side`, the others lines, about the origin in the plane `z = 0`.
    fn square_with_a_nurbs_side(
        topo: &mut Topology,
        corners: &[(f64, f64)],
        k: usize,
        knots: Vec<f64>,
        side: &[(f64, f64)],
    ) -> brepkit_topology::wire::WireId {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let verts: Vec<_> = corners
            .iter()
            .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
            .collect();
        let mut sides = Vec::new();
        for i in 0..corners.len() {
            let (a, b) = (verts[i], verts[(i + 1) % corners.len()]);
            let curve = if i == k {
                EdgeCurve::NurbsCurve(
                    NurbsCurve::new(
                        1,
                        knots.clone(),
                        side.iter().map(|&(x, y)| Point3::new(x, y, 0.0)).collect(),
                        vec![1.0; side.len()],
                    )
                    .unwrap(),
                )
            } else {
                EdgeCurve::Line
            };
            let edge = topo.add_edge(Edge::new(a, b, curve));
            sides.push(brepkit_topology::wire::OrientedEdge::new(edge, true));
        }
        topo.add_wire(brepkit_topology::wire::Wire::new(sides, true).unwrap())
    }

    /// A NURBS side hiding a notch or a spike in three tiny knot spans: a
    /// unit circle crossing it meets the boundary, wherever uniform samples
    /// of the side would fall.
    #[test]
    fn a_circle_meets_a_notch_hidden_in_tiny_knot_spans() {
        let z = Vec3::new(0.0, 0.0, 1.0);
        let circle = EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, 0.0), z, 1.0).unwrap());
        let plane = FaceSurface::Plane { normal: z, d: 0.0 };
        // The outline's right side dents in to x = 0.97.
        let mut topo = Topology::new();
        let outer = square_with_a_nurbs_side(
            &mut topo,
            &[(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)],
            1,
            vec![0.0, 0.0, 0.5501, 0.5502, 0.5503, 1.0, 1.0],
            &[
                (2.0, -2.0),
                (2.0, 0.2004),
                (0.97, 0.2008),
                (2.0, 0.2012),
                (2.0, 2.0),
            ],
        );
        let face = topo.add_face(Face::new(outer, vec![], plane.clone()));
        assert_eq!(conic_side_of_plane_face(&topo, face, &circle, 1e-7), None);
        // A hole whose right side reaches material in to x = 0.9.
        let mut topo = Topology::new();
        let outer = brepkit_topology::builder::make_polygon_wire(
            &mut topo,
            &[
                Point3::new(-3.0, -3.0, 0.0),
                Point3::new(3.0, -3.0, 0.0),
                Point3::new(3.0, 3.0, 0.0),
                Point3::new(-3.0, 3.0, 0.0),
            ],
            1e-7,
        )
        .unwrap();
        let hole = square_with_a_nurbs_side(
            &mut topo,
            &[(-2.0, 2.0), (2.0, 2.0), (2.0, -2.0), (-2.0, -2.0)],
            1,
            vec![0.0, 0.0, 0.5371, 0.53715, 0.5372, 1.0, 1.0],
            &[
                (2.0, 2.0),
                (2.0, -0.1),
                (0.9, -0.1002),
                (2.0, -0.1004),
                (2.0, -2.0),
            ],
        );
        let face = topo.add_face(Face::new(outer, vec![hole], plane));
        assert_eq!(conic_side_of_plane_face(&topo, face, &circle, 1e-7), None);
    }

    /// A square whose sides are NURBS through 2,000 points each, their
    /// chords far shorter than the slack a small outward bump on the bottom
    /// side brings: a unit circle inside still reads on the face, the parity
    /// test counting every short chord.
    #[test]
    fn short_chords_still_count_beside_a_bulging_side() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let z = Vec3::new(0.0, 0.0, 1.0);
        let mut topo = Topology::new();
        let corners = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)];
        let verts: Vec<_> = corners
            .iter()
            .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
            .collect();
        let n = 2000_u32;
        // A clamped uniform NURBS of `degree` from `p` to `q` through `n`
        // control points along the side, the middle one moved by `bump`.
        let dense = |degree: usize, p: (f64, f64), q: (f64, f64), bump: (f64, f64)| {
            let spans = n as usize - degree;
            let mut knots = vec![0.0; degree + 1];
            #[allow(clippy::cast_precision_loss)]
            knots.extend((1..spans).map(|k| k as f64 / spans as f64));
            knots.extend(vec![1.0; degree + 1]);
            let points = (0..n)
                .map(|k| {
                    let f = f64::from(k) / f64::from(n - 1);
                    let (dx, dy) = if k == n / 2 { bump } else { (0.0, 0.0) };
                    Point3::new(p.0 + (q.0 - p.0) * f + dx, p.1 + (q.1 - p.1) * f + dy, 0.0)
                })
                .collect();
            NurbsCurve::new(degree, knots, points, vec![1.0; n as usize]).unwrap()
        };
        let mut sides = Vec::new();
        for k in 0..4 {
            let (p, q) = (corners[k], corners[(k + 1) % 4]);
            let curve = if k == 0 {
                dense(2, p, q, (0.0, -0.05))
            } else {
                dense(1, p, q, (0.0, 0.0))
            };
            let edge = topo.add_edge(Edge::new(
                verts[k],
                verts[(k + 1) % 4],
                EdgeCurve::NurbsCurve(curve),
            ));
            sides.push(brepkit_topology::wire::OrientedEdge::new(edge, true));
        }
        let wire = topo.add_wire(brepkit_topology::wire::Wire::new(sides, true).unwrap());
        let face = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane { normal: z, d: 0.0 },
        ));
        let circle = EdgeCurve::Circle(Circle3D::new(Point3::new(0.0, 0.0, 0.0), z, 1.0).unwrap());
        assert_eq!(
            conic_side_of_plane_face(&topo, face, &circle, 1e-7),
            Some(true)
        );
    }

    /// A chord shares both ends with the arc it subtends; only an edge that
    /// runs along the arc may stand in for it.
    #[test]
    fn a_chord_does_not_stand_in_for_its_arc() {
        let mut topo = Topology::new();
        let r = 3.75;
        let a = Point3::new(r, 0.0, 0.0);
        let b = Point3::new(r * 0.5_f64.cos(), r * 0.5_f64.sin(), 0.0);
        let va = topo.add_vertex(Vertex::new(a, 1e-7));
        let vb = topo.add_vertex(Vertex::new(b, 1e-7));
        let arc = EdgeCurve::Circle(
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), r).unwrap(),
        );
        let chord = topo.add_edge(Edge::new(va, vb, EdgeCurve::Line));
        let arc_edge = topo.add_edge(Edge::new(va, vb, arc.clone()));
        assert!(!cb_edge_runs_along(&topo, &arc, a, b, chord));
        assert!(cb_edge_runs_along(&topo, &arc, a, b, arc_edge));
        assert!(cb_edge_runs_along(&topo, &EdgeCurve::Line, a, b, chord));
        assert!(!cb_edge_runs_along(&topo, &EdgeCurve::Line, a, b, arc_edge));
    }

    /// A quarter circle and a rational quadratic tracing the same arc at a
    /// different pace (weights 1, sqrt 2, 4) run along each other, though
    /// the circle's midpoint falls between two of the quadratic's samples.
    #[test]
    fn a_reparameterized_arc_runs_along_its_circle() {
        let mut topo = Topology::new();
        let (a, b) = (Point3::new(1.0, 0.0, 0.0), Point3::new(0.0, 1.0, 0.0));
        let va = topo.add_vertex(Vertex::new(a, 1e-7));
        let vb = topo.add_vertex(Vertex::new(b, 1e-7));
        let quadratic = brepkit_math::nurbs::curve::NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![a, Point3::new(1.0, 1.0, 0.0), b],
            vec![1.0, std::f64::consts::SQRT_2, 4.0],
        )
        .unwrap();
        let along = topo.add_edge(Edge::new(va, vb, EdgeCurve::NurbsCurve(quadratic)));
        let arc = EdgeCurve::Circle(
            Circle3D::new_with_ref(
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                1.0,
                Vec3::new(1.0, 0.0, 0.0),
            )
            .unwrap(),
        );
        assert!(cb_edge_runs_along(&topo, &arc, a, b, along));
    }

    /// An arc of the circle of radius 2 about (5, 5) from 30 to 150 degrees
    /// and an arc of the ellipse about (5, 4) of semi-axes 3 along y and
    /// `3 root 3 / root 5` along x have the same ends and the same middle
    /// (5, 7) but part by more than 0.02 between: neither runs along the
    /// other. Nor does a whole circle along a whole ellipse that starts at
    /// the circle's start. Each runs along its own curve.
    #[test]
    fn arcs_through_one_middle_on_two_curves_do_not_run_along_each_other() {
        use brepkit_math::curves::Ellipse3D;
        let c30 = 0.75f64.sqrt();
        let sx = 3.0 * 3.0f64.sqrt() / 5.0f64.sqrt();
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let circle = EdgeCurve::Circle(
            Circle3D::with_axes(Point3::new(5.0, 5.0, 0.0), z, 2.0, x, y).unwrap(),
        );
        let ellipse = EdgeCurve::Ellipse(
            Ellipse3D::with_axes(Point3::new(5.0, 4.0, 0.0), z, 3.0, sx, y, -x).unwrap(),
        );
        let mut topo = Topology::new();
        let (a, b) = (
            Point3::new(2.0f64.madd(c30, 5.0), 6.0, 0.0),
            Point3::new((-2.0f64).madd(c30, 5.0), 6.0, 0.0),
        );
        let va = topo.add_vertex(Vertex::new(a, 1e-7));
        let vb = topo.add_vertex(Vertex::new(b, 1e-7));
        let on_circle = topo.add_edge(Edge::new(va, vb, circle.clone()));
        let on_ellipse = topo.add_edge(Edge::new(va, vb, ellipse.clone()));
        assert!(!cb_edge_runs_along(&topo, &circle, a, b, on_ellipse));
        assert!(!cb_edge_runs_along(&topo, &ellipse, a, b, on_circle));
        assert!(cb_edge_runs_along(&topo, &circle, a, b, on_circle));
        assert!(cb_edge_runs_along(&topo, &ellipse, a, b, on_ellipse));
        // Whole curves, each closed at (7, 5): the ellipse about (5, 5) of
        // semi-axes 2 along x and 1 along y.
        let start = Point3::new(7.0, 5.0, 0.0);
        let rim = EdgeCurve::Circle(
            Circle3D::with_axes(Point3::new(5.0, 5.0, 0.0), z, 2.0, x, y).unwrap(),
        );
        let oval = EdgeCurve::Ellipse(
            Ellipse3D::with_axes(Point3::new(5.0, 5.0, 0.0), z, 2.0, 1.0, x, y).unwrap(),
        );
        let vs = topo.add_vertex(Vertex::new(start, 1e-7));
        let whole_rim = topo.add_edge(Edge::new(vs, vs, rim.clone()));
        let whole_oval = topo.add_edge(Edge::new(vs, vs, oval.clone()));
        assert!(!cb_edge_runs_along(&topo, &rim, start, start, whole_oval));
        assert!(!cb_edge_runs_along(&topo, &oval, start, start, whole_rim));
        assert!(cb_edge_runs_along(&topo, &rim, start, start, whole_rim));
    }

    /// Two CommonBlock edges on one segment in one bucket: an edge that is
    /// the first of them keeps itself, the second takes the first, and an
    /// edge on another curve between the same ends takes neither.
    #[test]
    fn a_bucket_of_two_matching_edges_shares_its_first() {
        let mut topo = Topology::new();
        let (a, b) = (Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0));
        let va = topo.add_vertex(Vertex::new(a, 1e-7));
        let vb = topo.add_vertex(Vertex::new(b, 1e-7));
        let first = topo.add_edge(Edge::new(va, vb, EdgeCurve::Line));
        let second = topo.add_edge(Edge::new(va, vb, EdgeCurve::Line));
        let bucket = vec![first, second];
        let line = (&EdgeCurve::Line, a, b);
        assert_eq!(cb_edge_for(&topo, Some(&bucket), line, first), None);
        assert_eq!(cb_edge_for(&topo, Some(&bucket), line, second), Some(first));
        let arc = EdgeCurve::Circle(
            Circle3D::new_with_ref(
                Point3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                1.0,
                Vec3::new(1.0, 0.0, 0.0),
            )
            .unwrap(),
        );
        let arc_edge = topo.add_edge(Edge::new(vb, va, arc.clone()));
        assert_eq!(
            cb_edge_for(&topo, Some(&bucket), (&arc, b, a), arc_edge),
            None
        );
    }

    /// A plane sub-face whose hole the splitter reached twice (woven into
    /// the arrangement and attached whole) builds with that hole once, also
    /// when the copy is off by sub-tolerance noise, while two different holes
    /// through one point both stay.
    #[test]
    fn a_hole_reached_twice_is_built_once() {
        use super::super::split_types::{OrientedPCurveEdge, SplitSubFace};
        use crate::ds::Rank;
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::vec::{Point2, Vec2};

        let square = |lo: f64, hi: f64, ccw: bool| -> Vec<OrientedPCurveEdge> {
            let mut corners = [(lo, lo), (hi, lo), (hi, hi), (lo, hi)];
            if !ccw {
                corners.reverse();
            }
            (0..4)
                .map(|k| {
                    let (a, b) = (corners[k], corners[(k + 1) % 4]);
                    let (sa, sb) = (Point2::new(a.0, a.1), Point2::new(b.0, b.1));
                    let d = Vec2::new(b.0 - a.0, b.1 - a.1);
                    OrientedPCurveEdge {
                        curve_3d: EdgeCurve::Line,
                        pcurve: Curve2D::Line(Line2D::new(sa, d * (1.0 / d.length())).unwrap()),
                        start_uv: sa,
                        end_uv: sb,
                        start_3d: Point3::new(a.0, a.1, 0.0),
                        end_3d: Point3::new(b.0, b.1, 0.0),
                        forward: true,
                        source_edge_idx: None,
                        pave_block_id: None,
                    }
                })
                .collect()
        };
        let mut topo = Topology::new();
        let v0 = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            Point3::new(0.0, 0.0, 0.0),
            1e-7,
        ));
        let v1 = topo.add_vertex(brepkit_topology::vertex::Vertex::new(
            Point3::new(1.0, 0.0, 0.0),
            1e-7,
        ));
        let e = topo.add_edge(brepkit_topology::edge::Edge::new(v0, v1, EdgeCurve::Line));
        let w = topo.add_wire(
            brepkit_topology::wire::Wire::new(
                vec![brepkit_topology::wire::OrientedEdge::new(e, true)],
                false,
            )
            .unwrap(),
        );
        let parent = topo.add_face(brepkit_topology::face::Face::new(
            w,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        let mut holes_built = |inner_wires: Vec<Vec<OrientedPCurveEdge>>| -> usize {
            let split = SplitSubFace {
                surface: FaceSurface::Plane {
                    normal: Vec3::new(0.0, 0.0, 1.0),
                    d: 0.0,
                },
                outer_wire: square(0.0, 10.0, true),
                inner_wires,
                reversed: false,
                parent,
                rank: Rank::A,
                precomputed_interior: None,
            };
            let face = build_topology_face(
                &mut topo,
                &split,
                Tolerance::new(),
                parent,
                &mut HashMap::new(),
                &HashMap::new(),
                &BTreeMap::new(),
                None,
                &mut BTreeMap::new(),
                &mut WireVertexPool::new(Tolerance::new()),
                &crate::ds::GfaArena::new(),
            )
            .unwrap();
            topo.face(face).unwrap().inner_wires().len()
        };
        let hole = square(4.0, 6.0, false);
        assert_eq!(holes_built(vec![hole.clone(), hole.clone()]), 1);
        // A copy off by sub-tolerance noise is the same opening.
        let nudged: Vec<OrientedPCurveEdge> = hole
            .iter()
            .map(|e| {
                let mut e = e.clone();
                e.start_3d = e.start_3d + Vec3::new(1e-9, 0.0, 0.0);
                e.end_3d = e.end_3d + Vec3::new(1e-9, 0.0, 0.0);
                e
            })
            .collect();
        assert_eq!(holes_built(vec![hole, nudged]), 1);
        // Two closed circles through one seam point are two openings.
        let circle = |cx: f64, toward: f64| -> Vec<OrientedPCurveEdge> {
            let c = brepkit_math::curves::Circle3D::new_with_ref(
                Point3::new(cx, 5.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                1.0,
                Vec3::new(toward, 0.0, 0.0),
            )
            .unwrap();
            let seam = Point3::new(5.0, 5.0, 0.0);
            vec![OrientedPCurveEdge {
                curve_3d: EdgeCurve::Circle(c),
                pcurve: Curve2D::Circle(
                    brepkit_math::curves2d::Circle2D::new(Point2::new(cx, 5.0), 1.0).unwrap(),
                ),
                start_uv: Point2::new(5.0, 5.0),
                end_uv: Point2::new(5.0, 5.0),
                start_3d: seam,
                end_3d: seam,
                forward: true,
                source_edge_idx: None,
                pave_block_id: None,
            }]
        };
        assert_eq!(holes_built(vec![circle(4.0, 1.0), circle(6.0, -1.0)]), 2);
    }

    #[test]
    fn closed_rim_chord_crossing_keeps_seam_angle_hit() {
        // A diameter chord of a closed cap rim crosses it twice; one of the
        // crossings lands exactly at the rim's seam angle. The closed-rim
        // path must keep BOTH (the major-arc complement filter used to drop
        // the seam-angle hit, costing the cap its half-disc split).
        let circle =
            Circle3D::new(Point3::new(10.0, 10.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
        let seam = brepkit_math::traits::ParametricCurve::evaluate(&circle, 0.0);
        let hits = arc_segment_crossings(
            &EdgeCurve::Circle(circle),
            seam,
            seam,
            true,
            true,
            Point3::new(20.0, 10.0, 0.0),
            Point3::new(0.0, 10.0, 0.0),
            1e-7,
            None,
        );
        assert_eq!(hits.len(), 2, "both chord crossings must survive");
        let xs: Vec<f64> = hits.iter().map(|(p, _)| p.x()).collect();
        assert!(
            xs.iter().any(|&x| (x - 13.0).abs() < 1e-6)
                && xs.iter().any(|&x| (x - 7.0).abs() < 1e-6),
            "expected crossings at x=7 and x=13, got {xs:?}"
        );
    }

    #[test]
    fn major_arc_keeps_only_crossings_on_its_own_side() {
        // A rim remainder from 0 to 276 degrees (stored order), crossed by a
        // chord that meets the circle at 120 degrees (on the arc) and at 300
        // degrees (on the short complement). Only the 120 degree hit is a
        // boundary crossing, whichever way the wire traverses the edge.
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();
        let stored_start = circle.evaluate(0.0);
        let stored_end = circle.evaluate(276.0_f64.to_radians());
        let on_arc = circle.evaluate(120.0_f64.to_radians());
        let off_arc = circle.evaluate(300.0_f64.to_radians());
        let dir = off_arc - on_arc;
        let (line_start, line_end) = (on_arc - dir * 0.25, off_arc + dir * 0.25);
        for (a, b, forward) in [
            (stored_start, stored_end, true),
            (stored_end, stored_start, false),
        ] {
            let hits = arc_segment_crossings(
                &EdgeCurve::Circle(circle.clone()),
                a,
                b,
                false,
                forward,
                line_start,
                line_end,
                1e-7,
                None,
            );
            assert_eq!(hits.len(), 1, "forward={forward}: {hits:?}");
            assert!(
                (hits[0].0 - on_arc).length() < 1e-9,
                "forward={forward}: {hits:?}"
            );
        }
    }

    #[test]
    fn half_turn_arc_keeps_only_its_own_semicircle() {
        // Stored from 0 to 180 degrees in the circle's own parameter. A
        // diameter through the arc's midpoint (90 degrees, on) and its
        // antipode (270 degrees, off) meets both semicircles; an unsigned
        // angular distance cannot separate them.
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();
        let (stored_start, stored_end) =
            (circle.evaluate(0.0), circle.evaluate(std::f64::consts::PI));
        let on_arc = circle.evaluate(std::f64::consts::FRAC_PI_2);
        let off_arc = circle.evaluate(1.5 * std::f64::consts::PI);
        let dir = off_arc - on_arc;
        let (line_start, line_end) = (on_arc - dir * 0.25, off_arc + dir * 0.25);
        for (a, b, forward) in [
            (stored_start, stored_end, true),
            (stored_end, stored_start, false),
        ] {
            let hits = arc_segment_crossings(
                &EdgeCurve::Circle(circle.clone()),
                a,
                b,
                false,
                forward,
                line_start,
                line_end,
                1e-7,
                None,
            );
            assert_eq!(hits.len(), 1, "forward={forward}: {hits:?}");
            assert!(
                (hits[0].0 - on_arc).length() < 1e-9,
                "forward={forward}: {hits:?}"
            );
        }
    }

    /// On a cylinder of radius 2 about `z`, a closed section's end UVs lie a
    /// turn apart in `u` for a circle round the axis, either way round and
    /// from any start, and coincide for a loop on one side of the axis,
    /// across the seam or clear of it.
    #[test]
    fn a_closed_sections_end_uvs_differ_by_its_run_in_u() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::surfaces::CylindricalSurface;
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, TAU};
        let z = Vec3::new(0.0, 0.0, 1.0);
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z, 2.0).unwrap(),
        );
        let on_wall = |u: f64, v: f64| surface.evaluate(u, v).unwrap();
        let check = |curve: EdgeCurve, start: Point3, turns: f64| {
            let (s, e) = closed_section_end_uvs(&curve, start, &surface, TAU).unwrap();
            let (su, sv) = surface.project_point(start).unwrap();
            assert!(
                (s.x() - su).abs() < 1e-9 && (s.y() - sv).abs() < 1e-9,
                "{s:?}"
            );
            assert!((e.x() - s.x() - turns * TAU).abs() < 1e-9, "{s:?} {e:?}");
            assert!((e.y() - s.y()).abs() < 1e-9, "{s:?} {e:?}");
        };

        for (normal, turns) in [(z, 1.0), (-z, -1.0)] {
            let rim = Circle3D::new(Point3::new(0.0, 0.0, 1.0), normal, 2.0).unwrap();
            for from in [0.0, 1.0, 4.0] {
                check(EdgeCurve::Circle(rim.clone()), on_wall(from, 1.0), turns);
            }
        }

        for centre_u in [0.0, FRAC_PI_2] {
            let lobe =
                Circle3D::new(on_wall(centre_u, 1.0), surface.normal(centre_u, 1.0), 0.5).unwrap();
            let start = lobe.evaluate(0.3);
            check(EdgeCurve::Circle(lobe), start, 0.0);
        }

        let corners: Vec<Point3> = (0..=8)
            .map(|k| {
                let a = FRAC_PI_4 * f64::from(k % 8);
                on_wall(
                    0.3_f64.madd(a.sin(), 3.0 * FRAC_PI_2),
                    0.3_f64.madd(a.cos(), 4.7),
                )
            })
            .collect();
        let knots: Vec<f64> = std::iter::once(0.0)
            .chain((0..=8).map(f64::from))
            .chain(std::iter::once(8.0))
            .collect();
        let spline = NurbsCurve::new(1, knots, corners.clone(), vec![1.0; 9]).unwrap();
        check(EdgeCurve::NurbsCurve(spline), corners[0], 0.0);
    }

    /// A rational quadratic circle round a cylinder's axis whose first three
    /// quarters span 0.0001 of its knots each: its ends lie a turn apart in
    /// `u`, one way round as written and the other way reversed.
    #[test]
    fn a_spline_circle_with_short_quarter_spans_runs_a_turn() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::surfaces::CylindricalSurface;
        use std::f64::consts::{FRAC_1_SQRT_2, TAU};
        let z = Vec3::new(0.0, 0.0, 1.0);
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z, 2.0).unwrap(),
        );
        let corners: Vec<Point3> = [
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 0.0),
            (-1.0, -1.0),
            (0.0, -1.0),
            (1.0, -1.0),
            (1.0, 0.0),
        ]
        .into_iter()
        .map(|(x, y)| Point3::new(2.0 * x, 2.0 * y, 1.0))
        .collect();
        let weights: Vec<f64> = (0..9)
            .map(|k| if k % 2 == 1 { FRAC_1_SQRT_2 } else { 1.0 })
            .collect();
        let knots = vec![
            0.0, 0.0, 0.0, 0.0001, 0.0001, 0.0002, 0.0002, 0.0003, 0.0003, 1.0, 1.0, 1.0,
        ];
        let circle =
            EdgeCurve::NurbsCurve(NurbsCurve::new(2, knots, corners.clone(), weights).unwrap());
        let start = corners[0];
        for (curve, turns) in [(circle.reversed().unwrap(), -1.0), (circle, 1.0)] {
            let (s, e) = closed_section_end_uvs(&curve, start, &surface, TAU).unwrap();
            assert!(
                (e.x() - s.x() - turns * TAU).abs() < 1e-9,
                "turns {turns}: {s:?} {e:?}"
            );
            assert!((e.y() - s.y()).abs() < 1e-9, "{s:?} {e:?}");
        }
    }

    /// A rational quadratic circle round a cylinder's axis in two spans, the
    /// first 330 degrees (its middle weight negative) and the second 30, with
    /// the first span's homogeneous points scaled by 1, 1000 and 1,000,000 so
    /// that it runs almost all its turn in the first part of its knots: its
    /// ends lie a turn apart in `u`, one way round as written and the other
    /// way reversed.
    #[test]
    fn a_spline_circle_with_a_concentrated_span_runs_a_turn() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::surfaces::CylindricalSurface;
        use std::f64::consts::TAU;
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0)
                .unwrap(),
        );
        let at = |degrees: f64, r: f64| {
            let a = degrees.to_radians();
            Point3::new(r * a.cos(), r * a.sin(), 1.0)
        };
        let half = 15.0_f64.to_radians().cos();
        let (from, tip, to) = (at(0.0, 2.0), at(345.0, 2.0 / half), at(330.0, 2.0));
        let circle = EdgeCurve::NurbsCurve(
            NurbsCurve::new(
                2,
                vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
                vec![from, tip, to, tip, from],
                vec![1.0, -1000.0 * half, 1e6, 1e6 * half, 1e6],
            )
            .unwrap(),
        );
        for (curve, turns) in [(circle.reversed().unwrap(), -1.0), (circle, 1.0)] {
            let (s, e) = closed_section_end_uvs(&curve, from, &surface, TAU).unwrap();
            assert!(
                (e.x() - s.x() - turns * TAU).abs() < 1e-9,
                "turns {turns}: {s:?} {e:?}"
            );
            assert!((e.y() - s.y()).abs() < 1e-9, "{s:?} {e:?}");
        }
    }

    /// A rational quadratic circle round a cylinder's axis with every weight
    /// negated, which is the same circle: its end UVs lie a turn apart, one
    /// way round as written and the other way reversed, and never hold the
    /// end its line pcurve puts one unit along.
    #[test]
    fn a_spline_circle_with_negated_weights_runs_a_turn() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::surfaces::CylindricalSurface;
        use std::f64::consts::{FRAC_1_SQRT_2, TAU};
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0)
                .unwrap(),
        );
        let corners: Vec<Point3> = [
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 0.0),
            (-1.0, -1.0),
            (0.0, -1.0),
            (1.0, -1.0),
            (1.0, 0.0),
        ]
        .into_iter()
        .map(|(x, y)| Point3::new(2.0 * x, 2.0 * y, 1.0))
        .collect();
        let weights: Vec<f64> = (0..9)
            .map(|k| if k % 2 == 1 { -FRAC_1_SQRT_2 } else { -1.0 })
            .collect();
        let knots = vec![
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ];
        let circle =
            EdgeCurve::NurbsCurve(NurbsCurve::new(2, knots, corners.clone(), weights).unwrap());
        let start = corners[0];
        for (curve, turns) in [(circle.reversed().unwrap(), -1.0), (circle, 1.0)] {
            let pcurve = super::super::pcurve_compute::compute_pcurve_on_surface(
                &curve,
                start,
                start,
                &surface,
                &[],
                None,
            );
            let (s, e) = section_end_uv_hints(&curve, start, true, &surface, &pcurve);
            let (s, e) = (s.unwrap(), e.unwrap());
            assert!(
                (e.x() - s.x() - turns * TAU).abs() < 1e-9,
                "turns {turns}: {s:?} {e:?} from {pcurve:?}"
            );
            assert!((e.y() - s.y()).abs() < 1e-9, "{s:?} {e:?}");
        }
    }

    /// A closed spline whose weights change sign, so that it runs off to
    /// infinity and back, has no run in `u` to prove. Its line pcurve's end
    /// is left unset for the splitter to recover, not put one unit along.
    #[test]
    fn a_section_with_no_proved_run_leaves_a_line_pcurves_end_unset() {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_math::vec::{Point2, Vec2};
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0)
                .unwrap(),
        );
        let start = Point3::new(2.0, 0.0, 1.0);
        let curve = EdgeCurve::NurbsCurve(
            NurbsCurve::new(
                2,
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                vec![start, Point3::new(0.0, 2.0, 1.0), start],
                vec![1.0, -2.0, 1.0],
            )
            .unwrap(),
        );
        let (su, sv) = surface.project_point(start).unwrap();
        let line = Curve2D::Line(Line2D::new(Point2::new(su, sv), Vec2::new(1.0, 0.0)).unwrap());
        assert_eq!(
            closed_section_end_uvs(&curve, start, &surface, std::f64::consts::TAU),
            None
        );
        assert_eq!(
            section_end_uv_hints(&curve, start, true, &surface, &line),
            (None, None)
        );
    }

    #[test]
    fn a_whole_conic_lies_on_itself_however_far_out() {
        use brepkit_math::curves::Ellipse3D;
        let z = Vec3::new(0.0, 0.0, 1.0);
        let round = |x: f64, r: f64| {
            EdgeCurve::Circle(Circle3D::new(Point3::new(x, x, 0.0), z, r).unwrap())
        };
        let flat = |x: f64| {
            EdgeCurve::Ellipse(Ellipse3D::new(Point3::new(x, x, 0.0), z, 3.0, 2.0).unwrap())
        };
        for x in [0.0, 1e3, 1e9] {
            assert!(whole_conics_apart(&round(x, 2.0), &round(x, 2.0)) <= 0.0);
            assert!(whole_conics_apart(&flat(x), &flat(x)) <= 0.0);
            assert!(whole_conics_apart(&round(x, 2.0), &round(x, 2.1)) > 0.1);
        }
    }

    /// Circles on a unit ball whose planes nearly hold its axis, or that pass
    /// near a pole: a meridian through both poles and a circle through one
    /// touch the axis and give no count, and so do circles within 1e-12 and
    /// 1e-9 of a pole. Circles 1e-6 from a pole count a turn with the pole
    /// inside them and none with it outside, near either pole and either way
    /// round, and a great circle tilted 1e-6 off a meridian counts a turn.
    /// Each circle written as a rational spline reads the same. On a ring
    /// torus a meridian and a tilted one count none and a latitude one; on a
    /// horn torus a meridian touches the axis.
    #[test]
    fn a_conics_turns_about_the_axis_read_none_where_it_touches_the_axis() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::surfaces::{SphericalSurface, ToroidalSurface};
        use std::f64::consts::{FRAC_1_SQRT_2, TAU};
        let ball =
            FaceSurface::Sphere(SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 1.0).unwrap());
        let FaceSurface::Sphere(sphere) = &ball else {
            unreachable!()
        };
        let (z, x) = (sphere.z_axis(), sphere.x_axis());
        let origin = Point3::new(0.0, 0.0, 0.0);
        // The circle as a nine-point rational quadratic spline.
        let spline = |circle: &Circle3D| {
            let (c, r) = (circle.center(), circle.radius());
            let points: Vec<Point3> = (0..9_u32)
                .map(|k| {
                    let a = f64::from(k) * std::f64::consts::FRAC_PI_4;
                    let reach = if k % 2 == 1 { r / FRAC_1_SQRT_2 } else { r };
                    c + circle.u_axis() * (reach * a.cos()) + circle.v_axis() * (reach * a.sin())
                })
                .collect();
            let weights = (0..9)
                .map(|k| if k % 2 == 1 { FRAC_1_SQRT_2 } else { 1.0 })
                .collect();
            let knots = vec![
                0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
            ];
            EdgeCurve::NurbsCurve(NurbsCurve::new(2, knots, points, weights).unwrap())
        };
        let turns = |surface: &FaceSurface, circle: &Circle3D| {
            let exact = conic_turns_about_u_axis(
                surface,
                circle.center(),
                (circle.u_axis(), circle.radius()),
                (circle.v_axis(), circle.radius()),
            );
            let curve = spline(circle);
            let start = circle.evaluate(0.0);
            let proved = closed_section_end_uvs(&curve, start, surface, TAU)
                .map(|(s, e)| ((e.x() - s.x()) / TAU).round());
            assert_eq!(exact, proved, "the spline reads as the circle does");
            exact
        };
        // The circle of angular radius `rho` about the direction `polar` off
        // the pole `toward`, its normal along that direction or against it.
        let cap = |toward: Vec3, polar: f64, rho: f64, flip: bool| {
            let dir = toward * polar.cos() + x * polar.sin();
            let normal = if flip { -dir } else { dir };
            Circle3D::new(origin + dir * rho.cos(), normal, rho.sin()).unwrap()
        };
        let meridian = Circle3D::new(origin, x, 1.0).unwrap();
        assert_eq!(turns(&ball, &meridian), None, "meridian");
        for (tilt, want) in [(1e-12, None), (1e-6, Some(1.0)), (-1e-6, Some(-1.0))] {
            let normal = x + z * tilt;
            let great = Circle3D::new(origin, normal, 1.0).unwrap();
            assert_eq!(turns(&ball, &great), want, "great circle tilted {tilt}");
        }
        let rho = 0.5;
        for (toward, sign) in [(z, 1.0), (-z, -1.0)] {
            for flip in [false, true] {
                let way = if flip { -sign } else { sign };
                assert_eq!(
                    turns(&ball, &cap(toward, rho, rho, flip)),
                    None,
                    "through the pole"
                );
                for (gap, inside, outside) in [
                    (1e-12, None, None),
                    (1e-9, None, None),
                    (1e-6, Some(way), Some(0.0)),
                ] {
                    assert_eq!(
                        turns(&ball, &cap(toward, rho - gap, rho, flip)),
                        inside,
                        "pole {gap} inside, sign {sign}, flip {flip}"
                    );
                    assert_eq!(
                        turns(&ball, &cap(toward, rho + gap, rho, flip)),
                        outside,
                        "pole {gap} outside, sign {sign}, flip {flip}"
                    );
                }
            }
        }

        let ring = FaceSurface::Torus(ToroidalSurface::new(origin, 3.0, 1.0).unwrap());
        let FaceSurface::Torus(torus) = &ring else {
            unreachable!()
        };
        let (tz, tx, ty) = (torus.z_axis(), torus.x_axis(), torus.y_axis());
        let tube = Circle3D::new(origin + tx * 3.0, ty, 1.0).unwrap();
        assert_eq!(turns(&ring, &tube), Some(0.0), "meridian");
        let tilted = Circle3D::new(origin + tx * 3.0, ty + tz * 1e-9, 1.0).unwrap();
        assert_eq!(turns(&ring, &tilted), Some(0.0), "tilted meridian");
        let latitude = Circle3D::new(origin + tz, tz, 3.0).unwrap();
        assert_eq!(turns(&ring, &latitude), Some(1.0), "latitude");
        let horn = FaceSurface::Torus(ToroidalSurface::new(origin, 1.0, 1.0).unwrap());
        let FaceSurface::Torus(horn_torus) = &horn else {
            unreachable!()
        };
        let horn_tube =
            Circle3D::new(origin + horn_torus.x_axis(), horn_torus.y_axis(), 1.0).unwrap();
        assert_eq!(turns(&horn, &horn_tube), None, "horn meridian");
    }

    /// A piece that runs a section out and back holds it as a slit and
    /// separates nothing across it; a piece that runs it one way only, or
    /// runs another section back, is bounded by it.
    #[test]
    fn a_section_run_out_and_back_is_a_slit() {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::vec::{Point2, Vec2};
        let edge = |a: (f64, f64), b: (f64, f64), source: Option<usize>| {
            let (pa, pb) = (Point2::new(a.0, a.1), Point2::new(b.0, b.1));
            super::super::split_types::OrientedPCurveEdge {
                curve_3d: EdgeCurve::Line,
                pcurve: Curve2D::Line(Line2D::new(pa, Vec2::new(b.0 - a.0, b.1 - a.1)).unwrap()),
                start_uv: pa,
                end_uv: pb,
                start_3d: Point3::new(a.0, a.1, 0.0),
                end_3d: Point3::new(b.0, b.1, 0.0),
                forward: true,
                source_edge_idx: source,
                pave_block_id: None,
            }
        };
        let square = vec![
            edge((0.0, 0.0), (4.0, 0.0), None),
            edge((4.0, 0.0), (4.0, 4.0), None),
            edge((4.0, 4.0), (0.0, 4.0), None),
            edge((0.0, 4.0), (0.0, 0.0), None),
        ];
        assert!(sections_only_as_slits(&square, &[], 1e-7));
        let mut slit = square.clone();
        slit.insert(1, edge((4.0, 0.0), (2.0, 2.0), Some(0)));
        slit.insert(2, edge((2.0, 2.0), (4.0, 0.0), Some(0)));
        assert!(sections_only_as_slits(&slit, &[], 1e-7));
        let mut one_way = square.clone();
        one_way[1] = edge((4.0, 0.0), (0.0, 4.0), Some(0));
        one_way.remove(2);
        assert!(!sections_only_as_slits(&one_way, &[], 1e-7));
        let mut other = slit;
        other[2].source_edge_idx = Some(1);
        assert!(!sections_only_as_slits(&other, &[], 1e-7));
        assert!(!sections_only_as_slits(&square, &[one_way], 1e-7));
    }

    /// A closed section in a piece's wires once, as a hole's rim, bounds
    /// the piece: its two ends are one point, and it does not match itself
    /// as its own way back. Run once each way it is a slit; run twice the
    /// same way it is not.
    #[test]
    fn a_closed_section_run_once_is_no_slit() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::curves2d::{Circle2D, Curve2D, Line2D};
        use brepkit_math::vec::{Point2, Vec2};
        let line = |a: (f64, f64), b: (f64, f64)| {
            let (pa, pb) = (Point2::new(a.0, a.1), Point2::new(b.0, b.1));
            super::super::split_types::OrientedPCurveEdge {
                curve_3d: EdgeCurve::Line,
                pcurve: Curve2D::Line(Line2D::new(pa, Vec2::new(b.0 - a.0, b.1 - a.1)).unwrap()),
                start_uv: pa,
                end_uv: pb,
                start_3d: Point3::new(a.0, a.1, 0.0),
                end_3d: Point3::new(b.0, b.1, 0.0),
                forward: true,
                source_edge_idx: None,
                pave_block_id: None,
            }
        };
        let square = vec![
            line((0.0, 0.0), (4.0, 0.0)),
            line((4.0, 0.0), (4.0, 4.0)),
            line((4.0, 4.0), (0.0, 4.0)),
            line((0.0, 4.0), (0.0, 0.0)),
        ];
        let rim = |forward: bool| {
            let at = Point2::new(3.0, 2.0);
            super::super::split_types::OrientedPCurveEdge {
                curve_3d: EdgeCurve::Circle(
                    Circle3D::new(Point3::new(2.0, 2.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                        .unwrap(),
                ),
                pcurve: Curve2D::Circle(Circle2D::new(Point2::new(2.0, 2.0), 1.0).unwrap()),
                start_uv: at,
                end_uv: at,
                start_3d: Point3::new(3.0, 2.0, 0.0),
                end_3d: Point3::new(3.0, 2.0, 0.0),
                forward,
                source_edge_idx: Some(0),
                pave_block_id: None,
            }
        };
        assert!(!sections_only_as_slits(&square, &[vec![rim(false)]], 1e-7));
        let mut both = square.clone();
        both.extend([rim(true), rim(false)]);
        assert!(sections_only_as_slits(&both, &[], 1e-7));
        let mut twice = square;
        twice.extend([rim(false), rim(false)]);
        assert!(!sections_only_as_slits(&twice, &[], 1e-7));
    }

    /// Conics in the plane of a torus's core circle, radius 3: one that
    /// crosses the core has no turns round the tube to read, and gives no
    /// end UVs; one that keeps clear of it, inside or out, winds the tube
    /// nothing (an equator's ends lie a turn apart in `u` only). A unit
    /// circle about (3, 0, 0) crosses the core at x = 17/6, and a clearance
    /// read at one point of the core passed it.
    #[test]
    fn a_conic_in_the_cores_plane_crossing_it_has_no_turns() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::surfaces::ToroidalSurface;
        use std::f64::consts::TAU;
        let origin = Point3::new(0.0, 0.0, 0.0);
        let torus = FaceSurface::Torus(ToroidalSurface::new(origin, 3.0, 1.0).unwrap());
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let circle = |c: Point3, r: f64| {
            let turns = conic_turns_round_tube(&torus, c, (x, r), (y, r));
            let curve = EdgeCurve::Circle(Circle3D::new(c, z, r).unwrap());
            let start = c + x * r;
            (turns, closed_section_end_uvs(&curve, start, &torus, TAU))
        };
        let crossing = Point3::new(3.0, 0.0, 0.0);
        assert_eq!(
            circle(crossing, 1.0),
            (None, None),
            "a circle across the core"
        );
        for r in [4.0, 2.0] {
            let (turns, ends) = circle(origin, r);
            assert_eq!(turns, Some(0.0), "the equator of radius {r}");
            let (s, e) = ends.unwrap();
            assert!(
                (e.x() - s.x() - TAU).abs() < 1e-12 && (e.y() - s.y()).abs() < 1e-12,
                "the equator of radius {r}: {s:?} {e:?}"
            );
        }
        let ellipse = |c: Point3, ra: f64, rb: f64| {
            let e = Ellipse3D::new_with_ref(c, z, ra, rb, x).unwrap();
            conic_turns_round_tube(&torus, c, (e.u_axis(), ra), (e.v_axis(), rb))
        };
        assert_eq!(
            ellipse(crossing, 1.0, 0.5),
            None,
            "an ellipse across the core"
        );
        assert_eq!(
            ellipse(Point3::new(0.5, 0.0, 0.0), 1.5, 1.0),
            Some(0.0),
            "an ellipse inside the core"
        );
    }

    /// On a ring torus of radii 3 and 1 a closed section's end UVs differ by
    /// its turns in `u` and in `v`, each written as a circle and as a
    /// rational spline, each way round: a meridian circle winds the tube
    /// once and the axis not at all, a circle round the axis winds the axis
    /// once and the tube not at all, a Villarceau circle winds each once, and
    /// a small circle in the tube's tangent plane winds neither. A spline
    /// loop on the tube winds neither too. The turns agree with a walk of
    /// 20000 samples along each circle.
    #[test]
    fn a_closed_section_on_a_torus_runs_its_turns_in_v_too() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::surfaces::ToroidalSurface;
        use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, TAU};
        let origin = Point3::new(0.0, 0.0, 0.0);
        let surface = FaceSurface::Torus(ToroidalSurface::new(origin, 3.0, 1.0).unwrap());
        let on = |u: f64, v: f64| surface.evaluate(u, v).unwrap();
        // The circle as a nine-point rational quadratic spline.
        let spline = |c: &Circle3D| {
            let points: Vec<Point3> = (0..9_u32)
                .map(|k| {
                    let a = f64::from(k) * FRAC_PI_4;
                    let reach = if k % 2 == 1 {
                        c.radius() / FRAC_1_SQRT_2
                    } else {
                        c.radius()
                    };
                    c.center() + c.u_axis() * (reach * a.cos()) + c.v_axis() * (reach * a.sin())
                })
                .collect();
            let weights = (0..9)
                .map(|k| if k % 2 == 1 { FRAC_1_SQRT_2 } else { 1.0 })
                .collect();
            let knots = vec![
                0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
            ];
            EdgeCurve::NurbsCurve(NurbsCurve::new(2, knots, points, weights).unwrap())
        };
        // The turns of `u` and `v` along a walk of fine samples.
        let walk = |at: &dyn Fn(f64) -> Point3| {
            let steps = 20_000;
            let mut last = surface.project_point(at(0.0)).unwrap();
            let mut run = (0.0, 0.0);
            for k in 1..=steps {
                let now = surface
                    .project_point(at(f64::from(k) / f64::from(steps)))
                    .unwrap();
                let wrap = |d: f64| TAU.madd(-(d / TAU).round(), d);
                run = (run.0 + wrap(now.0 - last.0), run.1 + wrap(now.1 - last.1));
                last = now;
            }
            ((run.0 / TAU).round(), (run.1 / TAU).round())
        };
        let check = |curve: EdgeCurve, start: Point3, want: (f64, f64), what: &str| {
            let (s, e) = closed_section_end_uvs(&curve, start, &surface, TAU).unwrap();
            let (su, sv) = surface.project_point(start).unwrap();
            assert!(
                (s.x() - su).abs() < 1e-12 && (s.y() - sv).abs() < 1e-12,
                "{what}: {s:?}"
            );
            let got = ((e.x() - s.x()) / TAU, (e.y() - s.y()) / TAU);
            assert!(
                (got.0 - want.0).abs() < 1e-12 && (got.1 - want.1).abs() < 1e-12,
                "{what}: turns {got:?}, want {want:?}"
            );
        };
        let villarceau = {
            let tilt = (1.0_f64 / 3.0).asin();
            Circle3D::with_axes(
                Point3::new(0.0, 1.0, 0.0),
                Vec3::new(-tilt.sin(), 0.0, tilt.cos()),
                3.0,
                Vec3::new(tilt.cos(), 0.0, tilt.sin()),
                Vec3::new(0.0, 1.0, 0.0),
            )
            .unwrap()
        };
        let (u0, v0) = (0.7, 2.2);
        let radial = |u: f64| Vec3::new(u.cos(), u.sin(), 0.0);
        let top = on(0.0, 1.0);
        // Each circle with its turns in `u` and `v` as written.
        let circles = [
            (
                "meridian",
                Circle3D::new(
                    origin + radial(u0) * 3.0,
                    radial(u0 + 1.0) - radial(u0 - 1.0),
                    1.0,
                )
                .unwrap(),
                (0.0, -1.0),
            ),
            (
                "round the axis",
                Circle3D::new(
                    Point3::new(0.0, 0.0, top.z()),
                    Vec3::new(0.0, 0.0, 1.0),
                    top.x(),
                )
                .unwrap(),
                (1.0, 0.0),
            ),
            ("villarceau", villarceau, (1.0, -1.0)),
            (
                "small loop",
                Circle3D::new(on(u0, v0), surface.normal(u0, v0), 0.2).unwrap(),
                (0.0, 0.0),
            ),
        ];
        for (what, circle, turns) in circles {
            let EdgeCurve::Circle(back) = EdgeCurve::Circle(circle.clone()).reversed().unwrap()
            else {
                unreachable!()
            };
            for (c, way) in [(circle, 1.0), (back, -1.0)] {
                let want = (turns.0 * way, turns.1 * way);
                let start = c.evaluate(0.3);
                let walked = walk(&|f| c.evaluate(TAU.madd(f, 0.3)));
                assert!(
                    (walked.0 - want.0).abs() < 0.5 && (walked.1 - want.1).abs() < 0.5,
                    "{what}: the walk turns {walked:?}"
                );
                check(EdgeCurve::Circle(c.clone()), start, want, what);
                let curve = spline(&c);
                let walked = walk(&|f| curve.evaluate_with_endpoints(f, start, start));
                assert!(
                    (walked.0 - want.0).abs() < 0.5 && (walked.1 - want.1).abs() < 0.5,
                    "{what} as a spline: the walk turns {walked:?}"
                );
                check(curve, c.evaluate(0.0), want, &format!("{what} as a spline"));
            }
        }
        let corners: Vec<Point3> = (0..=8)
            .map(|k| {
                let a = FRAC_PI_4 * f64::from(k % 8);
                on(0.3_f64.madd(a.sin(), u0), 0.3_f64.madd(a.cos(), v0))
            })
            .collect();
        let knots: Vec<f64> = std::iter::once(0.0)
            .chain((0..=8).map(f64::from))
            .chain(std::iter::once(8.0))
            .collect();
        let polyline = EdgeCurve::NurbsCurve(
            NurbsCurve::new(1, knots, corners.clone(), vec![1.0; 9]).unwrap(),
        );
        check(polyline, corners[0], (0.0, 0.0), "small spline loop");
    }

    /// A run 0.001 inside the top of a closed ellipse seamed a 64th of a
    /// turn from its major axis: both crossings fall between two of 32
    /// samples taken from the seam, and both are found.
    #[test]
    fn a_shallow_run_across_a_seamed_ellipse_finds_both_crossings() {
        use brepkit_math::curves::Ellipse3D;
        let z = Vec3::new(0.0, 0.0, 1.0);
        let origin = Point3::new(0.0, 0.0, 0.0);
        let ellipse =
            Ellipse3D::new_with_ref(origin, z, 3.4, 1.7, Vec3::new(1.0, 0.0, 0.0)).unwrap();
        let seam = ellipse.evaluate(std::f64::consts::PI / 32.0);
        let top = ellipse.evaluate(std::f64::consts::FRAC_PI_2);
        let y = top.y() * (1.699 / 1.7);
        let hits = arc_segment_crossings(
            &EdgeCurve::Ellipse(ellipse),
            seam,
            seam,
            true,
            true,
            Point3::new(-4.0, y, 0.0),
            Point3::new(4.0, y, 0.0),
            1e-7,
            Some(z),
        );
        let x = 3.4 * (1.0 - (1.699_f64 / 1.7).powi(2)).sqrt();
        let mut xs: Vec<f64> = hits.iter().map(|(p, _)| p.x()).collect();
        xs.sort_by(f64::total_cmp);
        assert_eq!(xs.len(), 2, "{hits:?}");
        assert!(
            (xs[0] + x).abs() < 1e-9 && (xs[1] - x).abs() < 1e-9,
            "{xs:?}, want +-{x}"
        );
        assert!(
            hits.iter().all(|(p, _)| (p.y() - y).abs() < 1e-9),
            "{hits:?}"
        );
    }

    /// Half an ellipse, stored from 0 to pi, crossed by the line x = 1,
    /// which meets the whole ellipse on both halves: only the crossing on
    /// the stored half is kept, whichever way the wire runs the edge.
    #[test]
    fn a_half_ellipse_keeps_only_crossings_on_its_own_half() {
        use brepkit_math::curves::Ellipse3D;
        let z = Vec3::new(0.0, 0.0, 1.0);
        let origin = Point3::new(0.0, 0.0, 0.0);
        let ellipse =
            Ellipse3D::new_with_ref(origin, z, 3.0, 2.0, Vec3::new(1.0, 0.0, 0.0)).unwrap();
        let (start, end) = (
            ellipse.evaluate(0.0),
            ellipse.evaluate(std::f64::consts::PI),
        );
        let on_arc = ellipse.evaluate((1.0_f64 / 3.0).acos());
        for (a, b, forward) in [(start, end, true), (end, start, false)] {
            let hits = arc_segment_crossings(
                &EdgeCurve::Ellipse(ellipse.clone()),
                a,
                b,
                false,
                forward,
                Point3::new(1.0, -3.0, 0.0),
                Point3::new(1.0, 3.0, 0.0),
                1e-7,
                Some(z),
            );
            assert_eq!(hits.len(), 1, "forward={forward}: {hits:?}");
            assert!(
                (hits[0].0 - on_arc).length() < 1e-9,
                "forward={forward}: {hits:?}"
            );
        }
    }

    #[test]
    fn major_arc_keeps_a_hit_on_its_endpoint() {
        // A 276 degree arc from 0 degrees: a chord through the start point
        // and the arc's interior at 200 degrees keeps both hits, the endpoint
        // included.
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();
        let stored_start = circle.evaluate(0.0);
        let stored_end = circle.evaluate(276.0_f64.to_radians());
        let inner = circle.evaluate(200.0_f64.to_radians());
        let dir = inner - stored_start;
        let hits = arc_segment_crossings(
            &EdgeCurve::Circle(circle),
            stored_start,
            stored_end,
            false,
            true,
            stored_start - dir * 0.25,
            inner + dir * 0.25,
            1e-7,
            None,
        );
        assert_eq!(hits.len(), 2, "{hits:?}");
        assert!(
            hits.iter()
                .any(|(p, _)| (*p - stored_start).length() < 1e-9),
            "{hits:?}"
        );
        assert!(
            hits.iter().any(|(p, _)| (*p - inner).length() < 1e-9),
            "{hits:?}"
        );
    }
    /// A window whose end vertex was snapped a few 1e-5 off the curve is cut
    /// out of it, so the edge's whole curve is its window; a window whose
    /// ends lie on the curve keeps the shared curve.
    #[test]
    fn a_window_with_an_end_off_its_curve_is_cut_to_the_window() {
        let pts: Vec<brepkit_math::vec::Point3> = (0..=8)
            .map(|k| {
                let a = f64::from(k) * 0.3;
                brepkit_math::vec::Point3::new(4.0 * a.cos(), 4.0 * a.sin(), 0.5 * f64::from(k))
            })
            .collect();
        let n = brepkit_math::nurbs::fitting::interpolate(&pts, 3).unwrap();
        let (d0, d1) = n.domain();
        let (t0, t1) = (0.25_f64.madd(d1 - d0, d0), 0.6_f64.madd(d1 - d0, d0));
        let (a, b) = (n.evaluate(t0), n.evaluate(t1));
        let curve = EdgeCurve::NurbsCurve(n);
        assert!(matches!(
            window_curve(&curve, (t0, t1), (a, b), 1e-7),
            SectionWindow::Whole
        ));

        let off = b + brepkit_math::vec::Vec3::new(0.0, 0.0, 6e-5);
        let SectionWindow::Cut(EdgeCurve::NurbsCurve(w)) =
            window_curve(&curve, (t0, t1), (a, off), 1e-7)
        else {
            unreachable!()
        };
        let (w0, w1) = w.domain();
        assert!((w0 - t0).abs() < 1e-12 && (w1 - t1).abs() < 1e-12);
        assert!((w.evaluate(w0) - a).length() < 1e-9);
        assert!((w.evaluate(w1) - b).length() < 1e-9);
    }

    /// A window over more than half of a closed curve is cut out of it, so
    /// the edge run from its end back to its start reads the window, not the
    /// whole loop through its own ends.
    #[test]
    fn a_window_of_a_closed_curve_is_cut_to_the_window() {
        let pts: Vec<brepkit_math::vec::Point3> = (0..=12)
            .map(|k| {
                let a = std::f64::consts::TAU * f64::from(k) / 12.0;
                brepkit_math::vec::Point3::new(3.0 * a.cos(), 2.0 * a.sin(), 1.0)
            })
            .collect();
        let n = brepkit_math::nurbs::fitting::interpolate(&pts, 3).unwrap();
        let (d0, d1) = n.domain();
        let (t0, t1) = (0.2_f64.madd(d1 - d0, d0), 0.8_f64.madd(d1 - d0, d0));
        let (a, b) = (n.evaluate(t0), n.evaluate(t1));
        let middle = n.evaluate(f64::midpoint(t0, t1));
        let curve = EdgeCurve::NurbsCurve(n);
        let (r0, r1) = curve.domain_with_endpoints(b, a);
        assert!(
            (r0 - d0).abs() < 1e-12 && (r1 - d1).abs() < 1e-12,
            "the loop's own reversed reading is the whole loop: ({r0}, {r1})"
        );

        let SectionWindow::Cut(windowed) = window_curve(&curve, (t0, t1), (a, b), 1e-7) else {
            unreachable!()
        };
        let (w0, w1) = windowed.domain_with_endpoints(b, a);
        assert!(
            (w0 - t1).abs() < 1e-9 && (w1 - t0).abs() < 1e-9,
            "({w0}, {w1})"
        );
        let mid = windowed.evaluate_with_endpoints(f64::midpoint(w0, w1), b, a);
        assert!((mid - middle).length() < 1e-9, "{mid:?} against {middle:?}");
    }

    /// A section's range over 5e-10 to 0.5 of a degree-1 spline whose first
    /// knot span is 5e-10 long and 1 across, its start vertex 2e-5 off the
    /// curve: the section's curve is cut at the range's own start, so it
    /// starts where the range does and its first span stays out. A straight
    /// cubic whose range starts 1e-12 past its domain's start keeps that
    /// start, proved within the tolerance of it; a rational quarter circle
    /// never does. Upright, turned and mirrored.
    #[test]
    fn a_section_window_is_cut_at_its_own_parameters() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        for (name, origin, [u, v, w]) in run_poses() {
            let at = |a: f64, b: f64| origin + u * a + v * b;
            let steep = NurbsCurve::new(
                1,
                vec![0.0, 0.0, 5e-10, 1.0, 1.0],
                vec![at(0.0, 0.0), at(1.0, 0.0), at(2.0, 0.0)],
                vec![1.0; 3],
            )
            .unwrap();
            let straight = NurbsCurve::new(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                vec![at(0.0, 0.0), at(1.0, 0.0), at(2.0, 0.0), at(3.0, 0.0)],
                vec![1.0; 4],
            )
            .unwrap();
            let quarter = NurbsCurve::new(
                2,
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                vec![at(1.0, 0.0), at(1.0, 1.0), at(0.0, 1.0)],
                vec![1.0, std::f64::consts::FRAC_1_SQRT_2, 1.0],
            )
            .unwrap();
            for (what, spline, t0, keeps_start) in [
                ("steep", &steep, 5e-10, false),
                ("straight", &straight, 1e-12, true),
                ("rational", &quarter, 1e-12, false),
            ] {
                let t1 = 0.5;
                let start = spline.evaluate(t0) + w * 2e-5;
                let end = spline.evaluate(t1);
                let curve = EdgeCurve::NurbsCurve(spline.clone());
                let SectionWindow::Cut(EdgeCurve::NurbsCurve(window)) =
                    window_curve(&curve, (t0, t1), (start, end), 1e-7)
                else {
                    unreachable!("{name}, {what}: the window is not cut")
                };
                let (w0, w1) = window.domain();
                let want = if keeps_start { 0.0 } else { t0 };
                assert!(
                    (w0 - want).abs() <= f64::EPSILON && (w1 - t1).abs() <= f64::EPSILON,
                    "{name}, {what}: the window runs over ({w0:e}, {w1})"
                );
                assert!(
                    (window.evaluate(w0) - spline.evaluate(want)).length() < 1e-9,
                    "{name}, {what}: the window starts {:e} off the range's start",
                    (window.evaluate(w0) - spline.evaluate(want)).length()
                );
            }
        }
    }

    /// A degree-1 spline with a knot of full multiplicity at 1e-12, where it
    /// jumps from 0 to 100 along its line: a range from 2e-12 is cut there,
    /// as a section's window and as a run of its pieces, and never keeps the
    /// domain's start across the jump. The same spline with no jump, its two
    /// control points at the knot one point, keeps that start. Upright,
    /// turned and mirrored.
    #[test]
    fn a_window_keeps_no_domain_end_across_a_break() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        for (name, origin, [u, _, w]) in run_poses() {
            let at = |a: f64| origin + u * a;
            for (what, jump, keeps_start) in [("broken", 100.0, false), ("whole", 0.0, true)] {
                let spline = NurbsCurve::new(
                    1,
                    vec![0.0, 0.0, 1e-12, 1e-12, 1.0, 1.0],
                    vec![at(0.0), at(0.0), at(jump), at(jump + 1.0)],
                    vec![1.0; 4],
                )
                .unwrap();
                let (t0, t1) = (2e-12, 0.5);
                let want = if keeps_start { 0.0 } else { t0 };
                let curve = EdgeCurve::NurbsCurve(spline.clone());
                let start = spline.evaluate(t0) + w * 2e-5;
                let SectionWindow::Cut(EdgeCurve::NurbsCurve(window)) =
                    window_curve(&curve, (t0, t1), (start, spline.evaluate(t1)), 1e-7)
                else {
                    unreachable!("{name}, {what}: the window is not cut")
                };
                let Some(EdgeCurve::NurbsCurve(run)) = run_window(&curve, (t0, t1), true, 1e-7)
                else {
                    unreachable!("{name}, {what}: the run has no window")
                };
                for (kind, cut) in [("window", &window), ("run", &run)] {
                    let (c0, _) = cut.domain();
                    assert!(
                        (c0 - want).abs() <= f64::EPSILON,
                        "{name}, {what}: the {kind} starts at {c0:e}"
                    );
                    assert!(
                        (cut.evaluate(c0) - spline.evaluate(want)).length() < 1e-9,
                        "{name}, {what}: the {kind} starts {:e} off the range's start",
                        (cut.evaluate(c0) - spline.evaluate(want)).length()
                    );
                }
            }
        }
    }

    /// A cubic B-spline with a double knot, its coordinates up to 1e3, cut to
    /// windows of it: a window cut from it is held as its part; one cut from
    /// a copy 1e-6 away, or read against the wrong end, is not, and a window
    /// a few ulps wide is refused. Upright, turned and mirrored.
    #[test]
    fn a_window_that_is_not_its_curves_part_is_refused() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        for (name, origin, [u, v, w]) in run_poses() {
            let at = |a: f64, b: f64, c: f64| {
                origin + u * (a * 140.0) + v * (b * 140.0) + w * (c * 140.0)
            };
            let spline = |shift: f64| {
                NurbsCurve::new(
                    3,
                    vec![0.0, 0.0, 0.0, 0.0, 0.2, 0.45, 0.45, 0.7, 1.0, 1.0, 1.0, 1.0],
                    vec![
                        at(0.0, 0.0, 0.0),
                        at(1.0, 2.0, 0.5),
                        at(2.0, -1.0, 0.2),
                        at(3.0, 3.0, -0.4),
                        at(4.0, 0.5, 0.1),
                        at(5.0, 2.5, 0.0),
                        at(6.0, 0.0, 0.3),
                        at(7.0, 1.0, 0.0),
                    ]
                    .into_iter()
                    .map(|p| p + w * shift)
                    .collect(),
                    vec![1.0; 8],
                )
                .unwrap()
            };
            let (n, copy) = (spline(0.0), spline(1e-6));
            let window = cut_window(&n, (0.3, 0.6), (true, true), 1e-7);
            assert!(
                window
                    .as_ref()
                    .is_some_and(|c| window_holds(&n, c, (0.3, 0.6), 1e-7)),
                "{name}: a window cut from the curve"
            );
            let other = cut_window(&copy, (0.3, 0.6), (true, true), 1e-7).unwrap();
            assert!(
                !window_holds(&n, &other, (0.3, 0.6), 1e-7),
                "{name}: a window cut from a copy 1e-6 away"
            );
            assert!(
                !window_holds(&n, window.as_ref().unwrap(), (0.3, 0.61), 1e-7),
                "{name}: a window read against the wrong end"
            );
            let narrow = f64::from_bits(0.3_f64.to_bits() + 3);
            assert!(
                cut_window(&n, (0.3, narrow), (true, true), 1e-7).is_none(),
                "{name}: a window a few ulps wide"
            );
        }
    }

    /// The pool's grid must hand the weld every entry within its reach, in
    /// the order the entries arrived, as reading the whole pool does.
    #[test]
    fn wire_vertex_pool_finds_every_entry_within_reach_in_order() {
        let tol = Tolerance::new();
        let mut topo = Topology::new();
        let mut pool = WireVertexPool::new(tol);
        let reach = WireVertexPool::weld_reach(tol);
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        // Clusters a few reaches wide, exact duplicates, and points far from
        // the origin.
        let mut points = Vec::new();
        for k in 0..400 {
            let base = Point3::new(f64::from(k % 7) * 1e-3, 5e3, -2.5);
            let p = Point3::new(
                base.x() + next() * 3.0 * reach,
                base.y() + next() * 3.0 * reach,
                base.z() + next() * 3.0 * reach,
            );
            points.push(p);
            if k % 50 == 0 {
                points.push(p);
            }
        }
        for &p in &points {
            pool.push(p, topo.add_vertex(Vertex::new(p, tol.linear)));
        }
        for &q in points.iter().step_by(3) {
            for r in [reach, tol.linear] {
                let got: Vec<_> = pool.near(q, r).map(|e| e.1).collect();
                let want: Vec<_> = pool
                    .entries
                    .iter()
                    .filter(|e| (e.0 - q).length() <= r)
                    .map(|e| e.1)
                    .collect();
                let mut at = got.iter();
                for w in &want {
                    assert!(at.any(|g| g == w), "missing {w:?} near {q:?}");
                }
            }
        }
    }

    /// The collinear dedup must keep exactly what testing every pair keeps,
    /// with closed rims, near-closed sections either side of the tolerance,
    /// and collinear segments nested along shared lines.
    #[test]
    fn collinear_dedup_matches_every_pair() {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::vec::{Point2, Vec2};
        let tol = 1e-7;
        let section = |start: Point3, end: Point3| SectionEdge {
            curve_3d: EdgeCurve::Line,
            pcurve_a: Curve2D::Line(
                Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap(),
            ),
            pcurve_b: Curve2D::Line(
                Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap(),
            ),
            start,
            end,
            start_uv_a: None,
            end_uv_a: None,
            start_uv_b: None,
            end_uv_b: None,
            target_face: None,
            pave_block_id: None,
        };
        let mut state = 0x853c_49e6_748f_ea9b_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for round in 0..40 {
            let mut sections = Vec::new();
            for k in 0..60 {
                let y = f64::from(k % 3);
                let p = Point3::new(next() * 10.0, y, 0.0);
                let kind = (k + round) % 6;
                let q = match kind {
                    0 => p,
                    1 => Point3::new(p.x() + 0.4 * tol, y, 0.0),
                    2 => Point3::new(p.x() + 0.8 * tol, y, 0.0),
                    3 => Point3::new(p.x() + next() * 5.0, y, 0.0),
                    4 => Point3::new(p.x() + 4.0, y + 1e-9, 0.0),
                    _ => Point3::new(p.x(), y + next(), 0.0),
                };
                sections.push(section(p, q));
            }
            // Subsets of the first few segments, and exact copies.
            for k in 0..10 {
                let (a, b) = (sections[k].start, sections[k].end);
                let mid = Point3::new(0.5 * (a.x() + b.x()), a.y(), a.z());
                sections.push(section(a, mid));
                sections.push(section(a, b));
            }
            let mut fast = sections.clone();
            let mut slow = sections;
            dedup_collinear_sections(&mut fast, tol);
            all_pairs_reference(&mut slow, tol);
            let ends = |v: &[SectionEdge]| v.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>();
            assert_eq!(ends(&fast), ends(&slow), "round {round}");
        }
    }

    fn all_pairs_reference(sections: &mut Vec<SectionEdge>, tol: f64) {
        if sections.len() < 2 {
            return;
        }

        let n = sections.len();
        let mut to_remove = vec![false; n];

        for i in 0..n {
            if to_remove[i] {
                continue;
            }
            for j in (i + 1)..n {
                if to_remove[j] {
                    continue;
                }

                let si = &sections[i];
                let sj = &sections[j];

                // Check collinearity: direction vectors must be parallel
                let di = sj.end - sj.start;
                let dj = si.end - si.start;
                let cross = di.cross(dj);
                if cross.length() > tol * 10.0 {
                    continue;
                }

                // Check if on the same line: distance from si.start to line(sj)
                let to_sj = si.start - sj.start;
                let dj_len = dj.length();
                if dj_len < tol {
                    continue;
                }
                let dj_unit = dj * (1.0 / dj_len);
                let perp = to_sj - dj_unit * to_sj.dot(dj_unit);
                if perp.length() > tol * 10.0 {
                    continue;
                }

                // Collinear and on the same infinite line, but possibly DISJOINT or
                // merely ADJACENT:
                //  - DISJOINT: two notches on opposite walls cut the same rim along
                //    the same x = ±cut_hw line, yet their cut segments sit at
                //    opposite ends of the face and must both survive.
                //  - ADJACENT: two PaveBlock fragments of one wall meeting end-to-end
                //    at a shared junction vertex (e.g. a wall split into two faces by
                //    a wall cutout). The junction carries sub-tolerance float noise,
                //    so the two intervals overlap by a tiny sliver (~1e-3, well above
                //    the 1e-7 linear tol) — but neither is a subset of the other and
                //    dropping the shorter one deletes a genuine boundary piece (the
                //    honeycomb-cut cap corner cell then never closes → open shell).
                // Only treat the shorter section as a redundant subset when it is
                // (nearly) FULLY CONTAINED in the longer one (a coplanar inner-region
                // edge nested in the full-face FF edge): the overlap must cover
                // essentially the whole shorter segment, not just a junction sliver.
                // Project both segments onto the shared line and compare intervals.
                let proj = |p: Point3, origin: Point3| (p - origin).dot(dj_unit);
                let (ia0, ia1) = (proj(si.start, sj.start), proj(si.end, sj.start));
                let (ib0, ib1) = (proj(sj.start, sj.start), proj(sj.end, sj.start));
                let (ia_lo, ia_hi) = (ia0.min(ia1), ia0.max(ia1));
                let (ib_lo, ib_hi) = (ib0.min(ib1), ib0.max(ib1));
                let overlap = ia_hi.min(ib_hi) - ia_lo.max(ib_lo);
                if overlap <= tol {
                    continue;
                }

                let len_i = (si.end - si.start).length();
                let len_j = (sj.end - sj.start).length();
                let shorter_len = len_i.min(len_j);
                // Containment guard: the shorter segment is a redundant subset only
                // when the overlap spans (almost) its entire length. An adjacent pair
                // sharing a noisy junction overlaps by far less than the shorter
                // length, so it falls through and both survive.
                if overlap < shorter_len - tol * 10.0 {
                    continue;
                }

                // Overlapping collinear sections, shorter fully contained — remove it.
                if len_i < len_j - tol {
                    to_remove[i] = true;
                } else if len_j < len_i - tol {
                    to_remove[j] = true;
                }
                // If equal length, keep both (they might be distinct edges)
            }
        }

        let removed = to_remove.iter().filter(|&&r| r).count();
        if removed > 0 {
            let mut idx = 0;
            sections.retain(|_| {
                let keep = !to_remove[idx];
                idx += 1;
                keep
            });
        }
    }

    /// Three poses of a frame: upright, turned about a slant axis off the
    /// origin, and that turn mirrored.
    fn run_poses() -> [(&'static str, Point3, [Vec3; 3]); 3] {
        let axis = Vec3::new(1.0, 2.0, 3.0).normalize().unwrap();
        let (sin, cos) = 0.7f64.sin_cos();
        let turn = |e: Vec3| e * cos + axis.cross(e) * sin + axis * (axis.dot(e) * (1.0 - cos));
        let mirror = |e: Vec3| Vec3::new(-e.x(), e.y(), e.z());
        let o = Point3::new(3.0, -2.0, 5.0);
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        [
            ("upright", Point3::new(0.0, 0.0, 0.0), [x, y, z]),
            ("turned", o, [turn(x), turn(y), turn(z)]),
            (
                "mirrored",
                Point3::new(-o.x(), o.y(), o.z()),
                [mirror(turn(x)), mirror(turn(y)), mirror(turn(z))],
            ),
        ]
    }

    /// A section of a plane face in three pieces over `params`, from vertex 0
    /// to 1, 1 to 2 and `last` to 3, the middle piece in one common block with
    /// a block of an edge from vertex 1 to 2. That edge bounds the face where
    /// `own`; else the face is bounded by another edge. Gives the topology,
    /// the arena, the face and the middle piece's block.
    fn three_pieces(
        curve: &EdgeCurve,
        params: [f64; 4],
        points: [Point3; 4],
        normal: Vec3,
        own: bool,
        last: usize,
    ) -> (Topology, GfaArena, FaceId, crate::ds::CommonBlockId) {
        use crate::ds::{IntersectionCurveDS, Pave, PaveBlock};
        let mut topo = Topology::default();
        let v = points.map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
        let section = topo.add_edge(Edge::new(v[0], v[3], curve.clone()));
        let rim = topo.add_edge(Edge::new(v[1], v[2], EdgeCurve::Line));
        let other = topo.add_edge(Edge::new(v[0], v[3], EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![OrientedEdge::new(if own { rim } else { other }, true)],
                false,
            )
            .unwrap(),
        );
        let p = points[0];
        let face = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane {
                normal,
                d: normal.dot(Vec3::new(p.x(), p.y(), p.z())),
            },
        ));
        let mut arena = GfaArena::new();
        let root = arena.init_edge_pave_block(section, v[0], params[0], v[3], params[3]);
        let pieces: Vec<_> = [(0, 1), (1, 2), (last, 3)]
            .iter()
            .map(|&(s, e)| {
                arena.pave_blocks.alloc(PaveBlock::new(
                    section,
                    Pave::new(v[s], params[s]),
                    Pave::new(v[e], params[e]),
                ))
            })
            .collect();
        arena
            .pave_blocks
            .get_mut(root)
            .unwrap()
            .children
            .clone_from(&pieces);
        let rim_block = arena.init_edge_pave_block(rim, v[1], 0.0, v[2], 1.0);
        let cb = arena.create_common_block(vec![pieces[1], rim_block], 1e-7);
        arena.curves.push(IntersectionCurveDS {
            curve: curve.clone(),
            face_a: face,
            face_b: face,
            bbox: brepkit_math::aabb::Aabb3::from_points(points),
            pave_blocks: vec![root],
            t_range: (params[0], params[3]),
        });
        (topo, arena, face, cb)
    }

    /// A degree-1 spline whose first knot span is 5e-10 long and 1 across, in
    /// three pieces over 0, 5e-10, 0.5 and 1, its first and last pieces on the
    /// face's own boundary and its second vertex 2e-5 off the curve. The face
    /// takes the middle piece alone: the run's curve starts where that piece
    /// starts and ends where it ends, so its first piece, read from the run's
    /// ends, stays out. A straight cubic whose run starts 1e-12 past its
    /// domain's start keeps that start: the curve is proved within the
    /// tolerance of it there. Upright, turned and mirrored.
    #[test]
    fn a_spline_run_is_cut_at_its_own_parameters() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        for (name, origin, [u, v, w]) in run_poses() {
            let at = |a: f64, b: f64, c: f64| origin + u * a + v * b + w * c;
            let steep = NurbsCurve::new(
                1,
                vec![0.0, 0.0, 5e-10, 1.0, 1.0],
                vec![at(0.0, 0.0, 0.0), at(1.0, 0.0, 0.0), at(2.0, 0.0, 0.0)],
                vec![1.0; 3],
            )
            .unwrap();
            let straight = NurbsCurve::new(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                vec![
                    at(0.0, 0.0, 0.0),
                    at(1.0, 0.0, 0.0),
                    at(2.0, 0.0, 0.0),
                    at(3.0, 0.0, 0.0),
                ],
                vec![1.0; 4],
            )
            .unwrap();
            for (what, spline, params, off) in [
                ("steep", &steep, [0.0, 5e-10, 0.5, 1.0], 2e-5),
                ("straight", &straight, [0.0, 1e-12, 0.5, 1.0], 0.0),
            ] {
                let mut points = params.map(|t| spline.evaluate(t));
                points[1] = points[1] + v * off;
                let curve = EdgeCurve::NurbsCurve(spline.clone());
                let (topo, mut arena, face, cb) = three_pieces(&curve, params, points, w, true, 2);
                let leaves = arena.collect_leaf_pave_blocks(&arena.curves[0].pave_blocks);
                let rim_block = arena.common_blocks.get(cb).unwrap().pave_blocks[1];
                let rim = arena.pave_blocks.get(rim_block).unwrap().original_edge;
                arena.common_blocks.get_mut(cb).unwrap().pave_blocks = vec![leaves[0], rim_block];
                arena.pb_to_cb.remove(&leaves[1]);
                arena.pb_to_cb.insert(leaves[0], cb);
                let (r0, r1) = (
                    arena.pave_blocks.get(rim_block).unwrap().start.vertex,
                    arena.pave_blocks.get(rim_block).unwrap().end.vertex,
                );
                let second = arena.init_edge_pave_block(rim, r0, 0.0, r1, 1.0);
                arena.create_common_block(vec![leaves[2], second], 1e-7);

                let taken = std::collections::HashSet::new();
                let runs = match section_runs(&topo, &arena, &arena.curves[0], face, &taken, 1e-7) {
                    SectionRuns::Pieces(runs) => runs,
                    _ => Vec::new(),
                };
                assert_eq!(runs.len(), 1, "{name}, {what}: the runs the face takes");
                let windows: Vec<_> = runs
                    .iter()
                    .filter_map(|(c, ..)| match c {
                        EdgeCurve::NurbsCurve(n) => Some(n),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    windows.len(),
                    1,
                    "{name}, {what}: the run's curve is a spline"
                );
                let window = windows[0];
                let (d0, d1) = window.domain();
                let first = if what == "steep" {
                    spline.evaluate(params[1])
                } else {
                    spline.evaluate(0.0)
                };
                assert!(
                    (window.evaluate(d0) - first).length() < 1e-9,
                    "{name}, {what}: the run's curve starts {:e} off its first piece",
                    (window.evaluate(d0) - first).length()
                );
                assert!(
                    (window.evaluate(d1) - spline.evaluate(params[2])).length() < 1e-9,
                    "{name}, {what}: the run's curve ends off its piece"
                );
            }
        }
    }

    /// A kind of section curve: its name, the curve, its pieces' parameters
    /// and the curve's point at a parameter.
    type RunCase<'a> = (&'a str, EdgeCurve, [f64; 4], &'a dyn Fn(f64) -> Point3);

    /// A line, an arc of a circle and a cubic, each in three pieces with its
    /// middle piece on the face's own boundary edge or on a block the face
    /// took: the face takes the first and last pieces, each as a curve that
    /// reads its own piece between its two ends. Upright, turned and
    /// mirrored.
    #[test]
    fn a_face_takes_only_the_pieces_of_a_section_off_its_boundary() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        for (name, origin, [u, v, w]) in run_poses() {
            let at = |a: f64, b: f64, c: f64| origin + u * a + v * b + w * c;
            let circle = Circle3D::new(origin, w, 2.0).unwrap();
            let cubic = NurbsCurve::new(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                vec![
                    at(0.0, 0.0, 0.0),
                    at(3.0, 1.0, 0.0),
                    at(7.0, -1.0, 0.0),
                    at(10.0, 0.0, 0.0),
                ],
                vec![1.0; 4],
            )
            .unwrap();
            let line_at = |t: f64| at(t, 0.0, 0.0);
            let circle_at = |t: f64| circle.evaluate(t);
            let cubic_at = |t: f64| cubic.evaluate(t);
            let cases: [RunCase<'_>; 3] = [
                ("line", EdgeCurve::Line, [0.0, 1.0, 2.0, 3.0], &line_at),
                (
                    "arc",
                    EdgeCurve::Circle(circle.clone()),
                    [0.3, 1.1, 2.0, 2.9],
                    &circle_at,
                ),
                (
                    "cubic",
                    EdgeCurve::NurbsCurve(cubic.clone()),
                    [0.0, 0.3, 0.6, 1.0],
                    &cubic_at,
                ),
            ];
            for (kind, curve, params, point) in &cases {
                let points = params.map(point);
                for own in [true, false] {
                    let (topo, arena, face, cb) = three_pieces(curve, *params, points, w, own, 2);
                    let taken: std::collections::HashSet<_> =
                        if own { [].into() } else { [cb].into() };
                    let what = format!("{name}, {kind}, own {own}");
                    let runs =
                        match section_runs(&topo, &arena, &arena.curves[0], face, &taken, 1e-7) {
                            SectionRuns::Pieces(runs) => runs,
                            _ => Vec::new(),
                        };
                    assert_eq!(runs.len(), 2, "{what}: the runs the face takes");
                    for ((run, a, b), (i, j)) in runs.iter().zip([(0, 1), (2, 3)]) {
                        assert!(*a == points[i] && *b == points[j], "{what}: a run's ends");
                        let (s0, s1) = run.domain_with_endpoints(*a, *b);
                        let mid = run.evaluate_with_endpoints(0.5 * (s0 + s1), *a, *b);
                        let want = if matches!(curve, EdgeCurve::Line) {
                            Point3::new(
                                f64::midpoint(a.x(), b.x()),
                                f64::midpoint(a.y(), b.y()),
                                f64::midpoint(a.z(), b.z()),
                            )
                        } else {
                            point(0.5 * (params[i] + params[j]))
                        };
                        assert!(
                            (mid - want).length() < 1e-9,
                            "{what}: a run reads {:e} off its piece",
                            (mid - want).length()
                        );
                    }
                }
            }
        }
    }

    /// Sections whose pieces off the face's boundary cannot be read apart
    /// from the piece on it: a piece that closes on its own vertex, a run of
    /// an arc from a vertex back to it, a cubic's run of no length or past
    /// its domain, and a face or a vertex the topology does not hold. The face
    /// takes none of them whole. Upright, turned and mirrored.
    #[test]
    fn a_face_refuses_a_section_it_cannot_read_apart_from_its_boundary() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        for (name, origin, [u, v, w]) in run_poses() {
            let at = |a: f64, b: f64, c: f64| origin + u * a + v * b + w * c;
            let circle = Circle3D::new(origin, w, 2.0).unwrap();
            let cubic = NurbsCurve::new(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                vec![
                    at(0.0, 0.0, 0.0),
                    at(3.0, 1.0, 0.0),
                    at(7.0, -1.0, 0.0),
                    at(10.0, 0.0, 0.0),
                ],
                vec![1.0; 4],
            )
            .unwrap();
            let arc = EdgeCurve::Circle(circle.clone());
            let spline = EdgeCurve::NurbsCurve(cubic.clone());
            let arc_points = [0.3, 1.1, 2.0, 2.9].map(|t| circle.evaluate(t));
            let cubic_points = [0.0, 0.3, 0.6, 1.0].map(|t| cubic.evaluate(t));
            let unread =
                |what: &str, fixture: (Topology, GfaArena, FaceId, _), face: Option<FaceId>| {
                    let (topo, arena, own_face, _) = fixture;
                    let taken = std::collections::HashSet::new();
                    let runs = section_runs(
                        &topo,
                        &arena,
                        &arena.curves[0],
                        face.unwrap_or(own_face),
                        &taken,
                        1e-7,
                    );
                    assert!(
                        matches!(runs, SectionRuns::Unread),
                        "{name}, {what}: the face takes a piece of its own boundary"
                    );
                };
            // The last piece runs from vertex 3 to 3.
            unread(
                "a closed piece",
                three_pieces(&spline, [0.0, 0.3, 0.6, 1.0], cubic_points, w, true, 3),
                None,
            );
            // The middle piece on the boundary first: the run of the other
            // two goes from vertex 1 round to vertex 1.
            let (topo, mut arena, face, cb) =
                three_pieces(&arc, [0.3, 1.1, 2.0, 2.9], arc_points, w, true, 2);
            {
                use crate::ds::{Pave, PaveBlock};
                let leaves = arena.collect_leaf_pave_blocks(&arena.curves[0].pave_blocks);
                let section = arena.pave_blocks.get(leaves[0]).unwrap().original_edge;
                let vertex = |k: usize| arena.pave_blocks.get(leaves[k]).unwrap().start.vertex;
                let (v1, v2) = (vertex(1), vertex(2));
                let rewired = [(v2, 0.3, v1, 1.1), (v1, 1.1, v2, 2.0), (v2, 2.0, v1, 2.9)];
                for (&leaf, &(s, ts, e, te)) in leaves.iter().zip(&rewired) {
                    *arena.pave_blocks.get_mut(leaf).unwrap() =
                        PaveBlock::new(section, Pave::new(s, ts), Pave::new(e, te));
                }
                let cb_members = arena.common_blocks.get(cb).unwrap().pave_blocks.clone();
                arena.pb_to_cb.clear();
                arena.common_blocks.get_mut(cb).unwrap().pave_blocks =
                    vec![leaves[0], cb_members[1]];
                arena.pb_to_cb.insert(leaves[0], cb);
                arena.pb_to_cb.insert(cb_members[1], cb);
            }
            unread(
                "an arc's run round to its start",
                (topo, arena, face, cb),
                None,
            );
            unread(
                "a cubic's run of no length",
                three_pieces(&spline, [0.0, 0.0, 0.6, 1.0], cubic_points, w, true, 2),
                None,
            );
            unread(
                "a cubic's run past its domain",
                three_pieces(&spline, [0.0, 0.3, 0.6, 1.5], cubic_points, w, true, 2),
                None,
            );
            let mut elsewhere = Topology::default();
            let far_face = (0..4)
                .map(|_| {
                    let a = elsewhere.add_vertex(Vertex::new(origin, 1e-7));
                    let e = elsewhere.add_edge(Edge::new(a, a, EdgeCurve::Line));
                    let wire = elsewhere
                        .add_wire(Wire::new(vec![OrientedEdge::new(e, true)], false).unwrap());
                    elsewhere.add_face(Face::new(
                        wire,
                        vec![],
                        FaceSurface::Plane { normal: w, d: 0.0 },
                    ))
                })
                .last()
                .unwrap();
            unread(
                "a face it does not hold",
                three_pieces(&arc, [0.3, 1.1, 2.0, 2.9], arc_points, w, true, 2),
                Some(far_face),
            );
            let far_vertex = (0..8)
                .map(|_| elsewhere.add_vertex(Vertex::new(origin, 1e-7)))
                .last()
                .unwrap();
            let (topo, mut arena, face, cb) =
                three_pieces(&arc, [0.3, 1.1, 2.0, 2.9], arc_points, w, true, 2);
            let leaves = arena.collect_leaf_pave_blocks(&arena.curves[0].pave_blocks);
            arena.pave_blocks.get_mut(leaves[0]).unwrap().start.vertex = far_vertex;
            unread("a vertex it does not hold", (topo, arena, face, cb), None);
        }
    }

    /// A section along `curve` from its parameter `a` to `b` (one point
    /// where they are equal, a closed section).
    fn conic_section(curve: &EdgeCurve, a: f64, b: f64) -> SectionEdge {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::vec::{Point2, Vec2};
        let at = |t: f64| match curve {
            EdgeCurve::Circle(c) => c.evaluate(t),
            EdgeCurve::Ellipse(e) => e.evaluate(t),
            EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => unreachable!(),
        };
        let line = Curve2D::Line(Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap());
        SectionEdge {
            curve_3d: curve.clone(),
            pcurve_a: line.clone(),
            pcurve_b: line,
            start: at(a),
            end: at(b),
            start_uv_a: None,
            end_uv_a: None,
            start_uv_b: None,
            end_uv_b: None,
            target_face: None,
            pave_block_id: None,
        }
    }

    /// Arcs of a closed rim's own circle, on a frame turned over, are
    /// dropped. A half turn of a circle 5 tolerances wider, a quarter turn
    /// beside a short arc whose ends lie close (not a whole turn), and a
    /// half turn tilted so that it strays from the rim most between nine
    /// even samples, are kept.
    #[test]
    fn only_arcs_proved_on_a_closed_rim_are_dropped() {
        use std::f64::consts::{FRAC_PI_2, PI, TAU};
        let z = Vec3::new(0.0, 0.0, 1.0);
        let origin = Point3::new(0.0, 0.0, 0.0);
        let rim = EdgeCurve::Circle(Circle3D::new(origin, z, 1.0).unwrap());
        let closed = conic_section(&rim, 0.0, 0.0);
        let kept = |sections: Vec<SectionEdge>, tol: f64| {
            drop_arcs_on_closed_sections(sections, tol)
                .iter()
                .map(|s| (s.start, s.end))
                .collect::<Vec<_>>()
        };

        let over = EdgeCurve::Circle(
            Circle3D::with_axes(
                origin,
                -z,
                1.0,
                Vec3::new(-1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            )
            .unwrap(),
        );
        let arcs = [(0.0, 2.0), (2.0, 4.0), (4.0, TAU)].map(|(a, b)| conic_section(&over, a, b));
        let mut sections = vec![closed.clone()];
        sections.extend(arcs);
        let mut wrong = Vec::new();
        if kept(sections, 1e-7).len() != 1 {
            wrong.push("arcs of the rim itself");
        }

        let wider = EdgeCurve::Circle(Circle3D::new(origin, z, 1.0 + 5e-7).unwrap());
        let half = conic_section(&wider, 0.0, PI);
        if kept(vec![closed.clone(), half], 1e-7).len() != 2 {
            wrong.push("a half turn 5e-7 off the rim");
        }

        // An ellipse whose second axis a file rounded 2.6e-14 off unit, and
        // arcs of it on its axes turned round: the splitter's unit frame
        // reads no such ellipse, the axes as stored do.
        let (u, v) = (
            Vec3::new(0.6, 0.8, 0.0),
            Vec3::new(-0.8, 0.6, 0.0) * (1.0 + 2.6e-14),
        );
        let oval = |u: Vec3, v: Vec3| {
            EdgeCurve::Ellipse(
                brepkit_math::curves::Ellipse3D::with_axes(origin, z, 1.8, 1.0, u, v).unwrap(),
            )
        };
        let mut sections = vec![conic_section(&oval(u, v), 0.0, 0.0)];
        sections.extend(
            [(0.0, 2.0), (2.0, 4.0), (4.0, TAU)].map(|(a, b)| conic_section(&oval(-u, -v), a, b)),
        );
        if kept(sections, 1e-7).len() != 1 {
            wrong.push("arcs of an ellipse rim on axes off unit");
        }

        let short = conic_section(&rim, 0.0, 5e-7);
        let quarter = conic_section(&rim, FRAC_PI_2, PI);
        if kept(vec![short, quarter], 1e-7).len() != 2 {
            wrong.push("a short arc is not a closed rim");
        }

        // Tilted by 1.01e-6 about an axis a sixteenth of a turn from the
        // half turn's start, it lies within 0.99e-6 of the rim at each
        // eighth of its sweep, and 1.01e-6 off it a sixteenth past the
        // middle.
        let alpha = PI / 16.0;
        let tilt = 1.01e-6_f64.asin();
        let axis = Vec3::new(alpha.cos(), alpha.sin(), 0.0);
        let normal = z * tilt.cos() + axis.cross(z) * tilt.sin();
        let across = normal.cross(axis);
        let u = axis * alpha.cos() - across * alpha.sin();
        let v = axis * alpha.sin() + across * alpha.cos();
        let tilted = EdgeCurve::Circle(Circle3D::with_axes(origin, normal, 1.0, u, v).unwrap());
        let half = conic_section(&tilted, 0.0, PI);
        if kept(vec![closed, half], 1e-6).len() != 2 {
            wrong.push("a half turn 1.01e-6 off the rim between samples");
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }
}

/// Points of a face's sections that cross its interior rather than run along
/// its boundary (a quarter, half and three quarters along each section, kept
/// when clear of every boundary edge), and that clearance: a hundredth of the
/// face's extent. Boundary edges are sampled finely enough that a section
/// lying along one sits well within it; a seam, run twice by its wire, bounds
/// nothing and is skipped.
fn crossing_points(
    topo: &Topology,
    face_id: FaceId,
    sections: &[crate::builder::split_types::SectionEdge],
) -> (Vec<Point3>, f64) {
    let boundary = boundary_runs(topo, face_id, 64);
    let points: Vec<Point3> = boundary.iter().flatten().copied().collect();
    let Some(&first) = points.first() else {
        return (Vec::new(), 0.0);
    };
    let (lo, hi) = points.iter().fold((first, first), |(lo, hi), p| {
        (
            Point3::new(lo.x().min(p.x()), lo.y().min(p.y()), lo.z().min(p.z())),
            Point3::new(hi.x().max(p.x()), hi.y().max(p.y()), hi.z().max(p.z())),
        )
    });
    let clear = 0.01 * (hi - lo).length();
    let crossing = sections
        .iter()
        .flat_map(|s| {
            let (t0, t1) = s.curve_3d.domain_with_endpoints(s.start, s.end);
            [0.25, 0.5, 0.75].map(|f| {
                s.curve_3d
                    .evaluate_with_endpoints((t1 - t0).madd(f, t0), s.start, s.end)
            })
        })
        .filter(|&p| distance_to_runs(p, &boundary) > clear)
        .collect();
    (crossing, clear)
}

/// Each boundary edge of a face sampled at `samples` pieces along its own
/// span; a seam, run twice by its wire, bounds nothing and is skipped.
fn boundary_runs(topo: &Topology, face_id: FaceId, samples: u32) -> Vec<Vec<Point3>> {
    let Ok(face) = topo.face(face_id) else {
        return Vec::new();
    };
    let mut boundary: Vec<Vec<Point3>> = Vec::new();
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        let Ok(wire) = topo.wire(wid) else {
            continue;
        };
        for oe in wire.edges() {
            if wire
                .edges()
                .iter()
                .filter(|o| o.edge() == oe.edge())
                .count()
                > 1
            {
                continue;
            }
            let Ok(edge) = topo.edge(oe.edge()) else {
                continue;
            };
            let (Ok(a), Ok(b)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                continue;
            };
            let (sp, ep) = (a.point(), b.point());
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            boundary.push(
                (0..=samples)
                    .map(|k| {
                        edge.curve().evaluate_with_endpoints(
                            (t1 - t0).madd(f64::from(k) / f64::from(samples), t0),
                            sp,
                            ep,
                        )
                    })
                    .collect(),
            );
        }
    }
    boundary
}

/// Whether `p` lies on one of a wire's edges.
fn point_on_wire(
    topo: &Topology,
    wid: brepkit_topology::wire::WireId,
    p: Point3,
    band: f64,
) -> bool {
    let Ok(wire) = topo.wire(wid) else {
        return false;
    };
    wire.edges().iter().any(|oe| {
        let Ok(edge) = topo.edge(oe.edge()) else {
            return false;
        };
        let (Ok(a), Ok(b)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
            return false;
        };
        match edge.curve() {
            // A section's end stands off a fitted edge by that edge's own fit.
            EdgeCurve::NurbsCurve(n) => {
                let (t0, t1) = edge.curve().domain_with_endpoints(a.point(), b.point());
                let room = 1e-9 * (t1 - t0).abs();
                brepkit_math::nurbs::projection::project_point_to_curve(n, p, 1e-9).is_ok_and(
                    |foot| {
                        foot.distance <= crate::ds::shape_store::MAX_WIDEN
                            && foot.parameter >= t0.min(t1) - room
                            && foot.parameter <= t0.max(t1) + room
                    },
                )
            }
            curve => point_on_edge(curve, a.point(), b.point(), p, band),
        }
    })
}

/// Whether `p` lies by a wire's straight edges on a ball of this radius. They are
/// chords: a ball's seam runs on the ball, and a section's end on the seam stands
/// off the chord under it by as much as the chord's rise.
fn point_by_chords(
    topo: &Topology,
    wid: brepkit_topology::wire::WireId,
    p: Point3,
    radius: f64,
    band: f64,
) -> bool {
    let Ok(wire) = topo.wire(wid) else {
        return false;
    };
    wire.edges().iter().any(|oe| {
        let Ok(edge) = topo.edge(oe.edge()) else {
            return false;
        };
        let (Ok(a), Ok(b)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
            return false;
        };
        if !matches!(edge.curve(), EdgeCurve::Line) {
            return false;
        }
        let half = (b.point() - a.point()).length() / 2.0;
        let rise = radius - (radius * radius - half * half).max(0.0).sqrt();
        point_on_edge(edge.curve(), a.point(), b.point(), p, band + rise)
    })
}

/// `sections` without those on no cycle of the face's boundary and sections
/// taken together: with the same region on both sides they divide nothing (a
/// cut from a face's outline to a hole, and no other), and a face traced along
/// one holds a slit.
///
/// Each boundary wire reads as one point, since it is a cycle already, and a
/// section is broken where it meets another along the way. A section with a
/// loose end the splitter prunes for itself stays when the rest of it divides.
fn drop_sections_dividing_nothing(
    topo: &Topology,
    face_id: FaceId,
    sections: Vec<SectionEdge>,
    tol: f64,
) -> Vec<SectionEdge> {
    const CURVE_STEPS: u32 = 32;
    let Ok(face) = topo.face(face_id) else {
        return sections;
    };
    let band = tol * 1000.0;
    let wires: Vec<brepkit_topology::wire::WireId> = std::iter::once(face.outer_wire())
        .chain(face.inner_wires().iter().copied())
        .collect();
    let ball_radius = match face.surface() {
        FaceSurface::Sphere(ball) => Some(ball.radius()),
        _ => None,
    };
    let lines: Vec<Vec<Point3>> = sections
        .iter()
        .map(|s| {
            if matches!(s.curve_3d, EdgeCurve::Line) {
                return vec![s.start, s.end];
            }
            let (t0, t1) = s.curve_3d.domain_with_endpoints(s.start, s.end);
            (0..=CURVE_STEPS)
                .map(|k| {
                    let t = (t1 - t0).madd(f64::from(k) / f64::from(CURVE_STEPS), t0);
                    s.curve_3d.evaluate_with_endpoints(t, s.start, s.end)
                })
                .collect()
        })
        .collect();

    // Nodes: one per wire, then one per point sections meet at.
    let mut loose: Vec<Point3> = Vec::new();
    let node_at = |p: Point3, loose: &mut Vec<Point3>| -> i64 {
        let on_wire = wires.iter().position(|&w| {
            point_on_wire(topo, w, p, band)
                || ball_radius.is_some_and(|radius| point_by_chords(topo, w, p, radius, band))
        });
        let at = on_wire.unwrap_or_else(|| {
            let found = loose.iter().position(|&q| (q - p).length() <= band);
            wires.len()
                + found.unwrap_or_else(|| {
                    loose.push(p);
                    loose.len() - 1
                })
        });
        i64::try_from(at).unwrap_or(i64::MAX)
    };
    let mut stops: Vec<Vec<(f64, i64)>> = sections
        .iter()
        .map(|s| {
            vec![
                (0.0, node_at(s.start, &mut loose)),
                (1.0, node_at(s.end, &mut loose)),
            ]
        })
        .collect();
    for i in 0..sections.len() {
        for j in i + 1..sections.len() {
            for (spot, along_i, along_j) in polyline_meetings(&lines[i], &lines[j], band) {
                let node = node_at(spot, &mut loose);
                stops[i].push((along_i, node));
                stops[j].push((along_j, node));
            }
        }
    }

    let mut pieces: Vec<((i64, i64), (i64, i64))> = Vec::new();
    let mut owner: Vec<usize> = Vec::new();
    for (i, line_stops) in stops.iter_mut().enumerate() {
        line_stops.sort_by(|a, b| a.0.total_cmp(&b.0));
        for w in line_stops.windows(2) {
            // Two stops at one spot: a section ending where another does.
            if w[1].0 - w[0].0 > 1e-6 {
                pieces.push(((w[0].1, 0), (w[1].1, 0)));
                owner.push(i);
            }
        }
    }
    let bridge = super::face_splitter::bridge_edges(&pieces);
    let divides: Vec<bool> = (0..sections.len())
        .map(|i| {
            owner
                .iter()
                .zip(&bridge)
                .any(|(&piece_of, &is_bridge)| piece_of == i && !is_bridge)
        })
        .collect();
    sections
        .into_iter()
        .zip(divides)
        .filter_map(|(section, divides)| divides.then_some(section))
        .collect()
}

/// Where two polylines come within `band`, or within a curved one's chord
/// error: the spot and how far along each it lies, as a fraction.
fn polyline_meetings(a: &[Point3], b: &[Point3], band: f64) -> Vec<(Point3, f64, f64)> {
    // A curved section's steps turn by a fifth of a radian at most, so a chord
    // stands off its curve by no more than this share of its length.
    const CHORD_ERROR: f64 = 0.03;
    let reach = |line: &[Point3]| {
        if line.len() <= 2 {
            return band;
        }
        let longest = line
            .windows(2)
            .map(|w| (w[1] - w[0]).length())
            .fold(0.0, f64::max);
        band.max(CHORD_ERROR * longest)
    };
    let band = reach(a).max(reach(b));
    let bounds = |line: &[Point3]| {
        line.iter()
            .fold(([f64::MAX; 3], [f64::MIN; 3]), |(lo, hi), p| {
                let c = [p.x(), p.y(), p.z()];
                (
                    [lo[0].min(c[0]), lo[1].min(c[1]), lo[2].min(c[2])],
                    [hi[0].max(c[0]), hi[1].max(c[1]), hi[2].max(c[2])],
                )
            })
    };
    let ((alo, ahi), (blo, bhi)) = (bounds(a), bounds(b));
    if (0..3).any(|k| alo[k] > bhi[k] + band || blo[k] > ahi[k] + band) {
        return Vec::new();
    }
    let closest = |p0: Point3, p1: Point3, q0: Point3, q1: Point3| {
        let (d1, d2, r) = (p1 - p0, q1 - q0, p0 - q0);
        let (aa, ee, ff) = (d1.dot(d1), d2.dot(d2), d2.dot(r));
        if aa <= 0.0 || ee <= 0.0 {
            return (0.0, 0.0);
        }
        let (cc, bb) = (d1.dot(r), d1.dot(d2));
        let denom = aa.madd(ee, -(bb * bb));
        let s = if denom > 0.0 {
            ((bb * ff - cc * ee) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let t = ((bb * s + ff) / ee).clamp(0.0, 1.0);
        let s = ((bb * t - cc) / aa).clamp(0.0, 1.0);
        (s, t)
    };
    #[allow(clippy::cast_precision_loss)]
    let fraction = |k: usize, s: f64, n: usize| (k as f64 + s) / n.saturating_sub(1).max(1) as f64;
    let mut found: Vec<(Point3, f64, f64)> = Vec::new();
    for (i, u) in a.windows(2).enumerate() {
        for (j, v) in b.windows(2).enumerate() {
            let (s, t) = closest(u[0], u[1], v[0], v[1]);
            let (on_a, on_b) = (u[0] + (u[1] - u[0]) * s, v[0] + (v[1] - v[0]) * t);
            if (on_a - on_b).length() <= band && found.iter().all(|m| (m.0 - on_a).length() > band)
            {
                found.push((on_a, fraction(i, s, a.len()), fraction(j, t, b.len())));
            }
        }
    }
    found
}

/// Whether each section edge in the wires runs out and back, as a slit: the
/// same section, between the same two points, used a second time the other
/// way. A piece that holds its sections only so separates nothing across
/// them. The ends of a closed section are one point, so its way is its
/// `forward` flag, and once in the wires (a hole's rim) it bounds the piece.
fn sections_only_as_slits(
    outer: &[super::split_types::OrientedPCurveEdge],
    inner: &[Vec<super::split_types::OrientedPCurveEdge>],
    tol: f64,
) -> bool {
    let edges: Vec<&super::split_types::OrientedPCurveEdge> = std::iter::once(outer)
        .chain(inner.iter().map(Vec::as_slice))
        .flatten()
        .filter(|e| e.source_edge_idx.is_some())
        .collect();
    edges.iter().enumerate().all(|(i, e)| {
        let closed = (e.start_3d - e.end_3d).length() <= tol;
        edges.iter().enumerate().any(|(j, r)| {
            j != i
                && r.source_edge_idx == e.source_edge_idx
                && (r.start_3d - e.end_3d).length() <= tol
                && (r.end_3d - e.start_3d).length() <= tol
                && (!closed || r.forward != e.forward)
        })
    })
}

/// For each section that lies on a face, a point on either side of its
/// middle, both on the face and nearer that middle than anything else the
/// face holds in its own `(u, v)`: its wires, its other sections, and the
/// rest of the section beyond a sixteenth of it either side. The step from
/// one point to the other then crosses this section and nothing else, so
/// the two lie in the regions a split along it would separate, however
/// small the section or the face (an offset read off the face's wires alone
/// steps clean across a small loop). A section whose middle or either point
/// falls off the face (in a hole, or past a wire the section rides) gets no
/// points, and nor does one within a thousandth of the face's extent of its
/// wires, read on finely sampled boundary edges.
fn section_side_probes(
    topo: &Topology,
    face_id: FaceId,
    loops: &crate::classifier::FaceLoops2d,
    sections: &[SectionEdge],
) -> Vec<(Point3, Point3)> {
    use brepkit_math::vec::{Point2, Vec2};
    const SAMPLES: usize = 64;
    const NEAR: usize = SAMPLES / 16;
    let Ok(face) = topo.face(face_id) else {
        return Vec::new();
    };
    let (u_period, v_period) = super::pcurve_compute::surface_periods(face.surface());
    // A cap of a ball bounded by one circle of latitude has an outline of
    // no area in `(u, v)`: the face lies on the side its wire keeps.
    let reversed = face.is_reversed();
    // A step a period long or more wraps round the face, not along it.
    let wraps = |a: Point2, b: Point2| {
        u_period.is_some_and(|p| (b.x() - a.x()).abs() > 0.5 * p)
            || v_period.is_some_and(|p| (b.y() - a.y()).abs() > 0.5 * p)
    };
    let to_segment = |p: Point2, a: Point2, b: Point2| {
        let ab = b - a;
        let len2 = ab.x().madd(ab.x(), ab.y() * ab.y());
        let t = if len2 > 0.0 {
            ((p - a).x().madd(ab.x(), (p - a).y() * ab.y()) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (p - (a + ab * t)).length()
    };
    let polylines: Vec<Option<Vec<Point2>>> = sections
        .iter()
        .map(|s| {
            // An open arc section runs the short way round between its ends.
            let at = super::pcurve_compute::edge_point_at(&s.curve_3d, s.start, s.end);
            (0..=SAMPLES)
                .map(|k| {
                    #[allow(clippy::cast_precision_loss)]
                    loops.to_uv(at(k as f64 / SAMPLES as f64))
                })
                .collect()
        })
        .collect();
    let wires: Vec<Vec<Point2>> = std::iter::once(&loops.outer)
        .chain(loops.holes.iter())
        .filter(|l| l.len() >= 2)
        .map(|l| l.iter().copied().chain(l.first().copied()).collect())
        .collect();
    let boundary = boundary_runs(topo, face_id, 1024);
    let extent = {
        let points: Vec<Point3> = boundary.iter().flatten().copied().collect();
        let Some(&first) = points.first() else {
            return Vec::new();
        };
        let (lo, hi) = points.iter().fold((first, first), |(lo, hi), p| {
            (
                Point3::new(lo.x().min(p.x()), lo.y().min(p.y()), lo.z().min(p.z())),
                Point3::new(hi.x().max(p.x()), hi.y().max(p.y()), hi.z().max(p.z())),
            )
        });
        (hi - lo).length()
    };
    let mut probes = Vec::new();
    for (i, (s, line)) in sections.iter().zip(&polylines).enumerate() {
        let Some(line) = line else { continue };
        let middle_3d = super::pcurve_compute::evaluate_edge_at_t(&s.curve_3d, s.start, s.end, 0.5);
        if distance_to_runs(middle_3d, &boundary) <= 0.001 * extent {
            continue;
        }
        let mid = SAMPLES / 2;
        let m = line[mid];
        let (before, after) = (line[mid - 1], line[mid + 1]);
        if wraps(before, after) {
            continue;
        }
        let Ok(along) = (after - before).normalize() else {
            continue;
        };
        let across = Vec2::new(-along.y(), along.x());
        let mut clear = f64::INFINITY;
        for wire in &wires {
            for w in wire.windows(2) {
                clear = clear.min(to_segment(m, w[0], w[1]));
            }
        }
        for (j, other) in polylines.iter().enumerate() {
            let Some(other) = other else { continue };
            for (k, w) in other.windows(2).enumerate() {
                if (j == i && k + NEAR >= mid && k < mid + NEAR) || wraps(w[0], w[1]) {
                    continue;
                }
                clear = clear.min(to_segment(m, w[0], w[1]));
            }
        }
        let step = 0.5 * clear;
        if !step.is_finite() || step <= 1e-12 {
            continue;
        }
        let (p, q) = (m + across * step, m - across * step);
        let on_face = |x| loops.contains_over_pole(x, reversed);
        if !(on_face(m) && on_face(p) && on_face(q)) {
            continue;
        }
        if let (Some(p), Some(q)) = (loops.to_3d(p), loops.to_3d(q)) {
            probes.push((p, q));
        }
    }
    probes
}

/// For each section running across a face from boundary to boundary through
/// its interior, a point on either side of its middle, half its depth from
/// it in the face: the regions a split would separate there, however close
/// to the boundary the section stays (a slab skimming an oblique rim's peak).
/// Read on finely sampled boundary edges, to a thousandth of the face's
/// extent.
fn cut_across_probes(
    topo: &Topology,
    face_id: FaceId,
    sections: &[crate::builder::split_types::SectionEdge],
) -> Vec<(Point3, Point3)> {
    let Ok(face) = topo.face(face_id) else {
        return Vec::new();
    };
    let surface = face.surface().clone();
    let boundary = boundary_runs(topo, face_id, 1024);
    let points: Vec<Point3> = boundary.iter().flatten().copied().collect();
    let Some(&first) = points.first() else {
        return Vec::new();
    };
    let (lo, hi) = points.iter().fold((first, first), |(lo, hi), p| {
        (
            Point3::new(lo.x().min(p.x()), lo.y().min(p.y()), lo.z().min(p.z())),
            Point3::new(hi.x().max(p.x()), hi.y().max(p.y()), hi.z().max(p.z())),
        )
    });
    let band = 0.001 * (hi - lo).length();
    sections
        .iter()
        .filter_map(|s| {
            if (s.start - s.end).length() <= band
                || distance_to_runs(s.start, &boundary) > band
                || distance_to_runs(s.end, &boundary) > band
            {
                return None;
            }
            let (t0, t1) = s.curve_3d.domain_with_endpoints(s.start, s.end);
            let t_mid = 0.5 * (t0 + t1);
            let mid = s.curve_3d.evaluate_with_endpoints(t_mid, s.start, s.end);
            let depth = distance_to_runs(mid, &boundary);
            if depth <= band {
                return None;
            }
            let tangent = s.curve_3d.tangent_with_endpoints(t_mid, s.start, s.end);
            let normal = if let FaceSurface::Plane { normal, .. } = &surface {
                *normal
            } else {
                let (u, v) = surface.project_point(mid)?;
                surface.normal(u, v)
            };
            let side = normal.cross(tangent).normalize().ok()?;
            Some((mid + side * (0.5 * depth), mid - side * (0.5 * depth)))
        })
        .collect()
}

/// Distance from a point to the nearest of some sampled curves.
fn distance_to_runs(p: Point3, runs: &[Vec<Point3>]) -> f64 {
    let to_segment = |a: Point3, b: Point3| {
        let ab = b - a;
        let len2 = ab.dot(ab);
        let t = if len2 > 0.0 {
            ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (p - (a + ab * t)).length()
    };
    runs.iter()
        .flat_map(|run| run.windows(2).map(|w| to_segment(w[0], w[1])))
        .fold(f64::INFINITY, f64::min)
}

/// Whether every edge of the face's wires has another edge of them with the
/// same two ends (either way) and the same middle, within `tol`: wires that
/// run out and back along the same curves, bounding no area.
fn folded_sliver(topo: &Topology, face_id: FaceId, tol: f64) -> bool {
    let Ok(face) = topo.face(face_id) else {
        return false;
    };
    let mut edges: Vec<(
        brepkit_math::vec::Point3,
        brepkit_math::vec::Point3,
        brepkit_math::vec::Point3,
    )> = Vec::new();
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        let Ok(wire) = topo.wire(wid) else {
            return false;
        };
        for oe in wire.edges() {
            let Ok(edge) = topo.edge(oe.edge()) else {
                return false;
            };
            let (Ok(a), Ok(b)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                return false;
            };
            let (a, b) = (a.point(), b.point());
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            let mid = edge
                .curve()
                .evaluate_with_endpoints(f64::midpoint(t0, t1), a, b);
            edges.push((a, b, mid));
        }
    }
    if edges.len() < 2 || !edges.len().is_multiple_of(2) {
        return false;
    }
    let close =
        |p: brepkit_math::vec::Point3, q: brepkit_math::vec::Point3| (p - q).length() <= tol;
    let mut used = vec![false; edges.len()];
    for i in 0..edges.len() {
        if used[i] {
            continue;
        }
        let (a, b, m) = edges[i];
        let Some(j) = (0..edges.len()).find(|&j| {
            j != i
                && !used[j]
                && close(edges[j].2, m)
                && ((close(edges[j].0, a) && close(edges[j].1, b))
                    || (close(edges[j].0, b) && close(edges[j].1, a)))
        }) else {
            return false;
        };
        used[i] = true;
        used[j] = true;
    }
    true
}

#[cfg(test)]
mod side_point_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use brepkit_math::curves::Circle3D;
    use brepkit_math::vec::Vec3;

    /// A plane face in `z = 0` with the outline `outer` and the holes
    /// `holes`, each a polygon of lines, the holes run clockwise.
    fn polygon_face(topo: &mut Topology, outer: &[(f64, f64)], holes: &[&[(f64, f64)]]) -> FaceId {
        let mut wire = |corners: &[(f64, f64)]| {
            let verts: Vec<_> = corners
                .iter()
                .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
                .collect();
            let sides: Vec<OrientedEdge> = (0..verts.len())
                .map(|i| {
                    let e = topo.add_edge(Edge::new(
                        verts[i],
                        verts[(i + 1) % verts.len()],
                        EdgeCurve::Line,
                    ));
                    OrientedEdge::new(e, true)
                })
                .collect();
            topo.add_wire(Wire::new(sides, true).unwrap())
        };
        let outer = wire(outer);
        let holes: Vec<_> = holes.iter().map(|h| wire(h)).collect();
        topo.add_face(brepkit_topology::face::Face::new(
            outer,
            holes,
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ))
    }

    /// A closed section in `z = 0`: a circle of radius `r` about `(x, y)`.
    fn circle_section(x: f64, y: f64, r: f64) -> SectionEdge {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::vec::{Point2, Vec2};
        let circle = Circle3D::new(Point3::new(x, y, 0.0), Vec3::new(0.0, 0.0, 1.0), r).unwrap();
        let start = circle.evaluate(0.0);
        let line = Curve2D::Line(Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap());
        SectionEdge {
            curve_3d: EdgeCurve::Circle(circle),
            pcurve_a: line.clone(),
            pcurve_b: line,
            start,
            end: start,
            start_uv_a: None,
            end_uv_a: None,
            start_uv_b: None,
            end_uv_b: None,
            target_face: None,
            pave_block_id: None,
        }
    }

    /// A loop of radius 1 in the square `[-10, 10]` gets one point inside it
    /// and one outside, on the face: half the depth to the square's sides
    /// would step clean across the loop and leave both outside it.
    #[test]
    fn side_points_straddle_a_small_loop_in_a_large_face() {
        let mut topo = Topology::new();
        let square = [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)];
        let face = polygon_face(&mut topo, &square, &[]);
        let loops = crate::classifier::FaceLoops2d::new(&topo, face).unwrap();
        for (x, y) in [(0.0, 0.0), (6.0, -7.5)] {
            let probes = section_side_probes(&topo, face, &loops, &[circle_section(x, y, 1.0)]);
            assert_eq!(probes.len(), 1, "loop about ({x}, {y})");
            let (p, q) = probes[0];
            let from = |a: Point3| (a - Point3::new(x, y, 0.0)).length();
            assert!(
                from(p).min(from(q)) < 1.0 && from(p).max(from(q)) > 1.0,
                "loop about ({x}, {y}): {p:?} and {q:?} lie on one side"
            );
            assert!(p.z().abs() < 1e-12 && q.z().abs() < 1e-12);
        }
    }

    /// A loop in a hole of the face, or one whose point would fall in a
    /// hole, divides nothing on the face and gets no points.
    #[test]
    fn side_points_skip_a_loop_off_the_face() {
        let mut topo = Topology::new();
        let square = [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)];
        let hole = [(-8.0, -8.0), (-8.0, 8.0), (8.0, 8.0), (8.0, -8.0)];
        let face = polygon_face(&mut topo, &square, &[&hole]);
        let loops = crate::classifier::FaceLoops2d::new(&topo, face).unwrap();
        let probes = section_side_probes(&topo, face, &loops, &[circle_section(0.0, 0.0, 1.0)]);
        assert!(probes.is_empty(), "{probes:?}");
    }

    /// A cap of a ball above a circle of latitude, its wire a single closed
    /// circle, has an outline of no area in `(u, v)`. A circle of latitude
    /// nearer the pole still gets one point on each side of it on the cap.
    #[test]
    fn side_points_straddle_a_circle_across_a_ball_cap() {
        use brepkit_math::surfaces::SphericalSurface;
        let mut topo = Topology::new();
        let z = Vec3::new(0.0, 0.0, 1.0);
        let rim = Circle3D::new(Point3::new(0.0, 0.0, 1.0), z, 3.0_f64.sqrt()).unwrap();
        let at = topo.add_vertex(Vertex::new(rim.evaluate(0.0), 1e-7));
        let edge = topo.add_edge(Edge::new(at, at, EdgeCurve::Circle(rim)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap());
        let ball = SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 2.0).unwrap();
        let face = topo.add_face(brepkit_topology::face::Face::new(
            wire,
            vec![],
            FaceSurface::Sphere(ball),
        ));
        let loops = crate::classifier::FaceLoops2d::new(&topo, face).unwrap();
        let mut section = circle_section(0.0, 0.0, 1.2);
        let circle = Circle3D::new(Point3::new(0.0, 0.0, 1.6), z, 1.2).unwrap();
        section.start = circle.evaluate(0.0);
        section.end = section.start;
        section.curve_3d = EdgeCurve::Circle(circle);
        let probes = section_side_probes(&topo, face, &loops, &[section]);
        assert_eq!(probes.len(), 1, "{probes:?}");
        let (p, q) = probes[0];
        let (low, high) = if p.z() < q.z() { (p, q) } else { (q, p) };
        assert!(
            1.0 < low.z() && low.z() < 1.6 && high.z() > 1.6,
            "{low:?} and {high:?}"
        );
        for x in [p, q] {
            assert!(((x - Point3::new(0.0, 0.0, 0.0)).length() - 2.0).abs() < 1e-9);
        }
    }
}

/// Splits each piece whose outer wire runs a ring round a closed face as a
/// detour, the ring kept again as a hole of the same piece, into the two
/// bands the ring parts.
///
/// A closed section winding once round a periodic face and touching its seam
/// at a vertex (where the surface of a socket's mouth crosses a pin's wall
/// right round it) was walked into the outer wire from one copy of that
/// vertex to the other, a period along, and left as a hole too: each of its
/// edges used twice by one face. The band on one side of the ring takes the
/// wire from the ring's end round to where it reaches the ring's start, then
/// the ring; the band on the other side takes the rest of the wire and the
/// hole, which runs the ring the other way.
fn split_pieces_at_rings(pieces: Vec<SplitSubFace>, linear: f64) -> Vec<SplitSubFace> {
    let mut out = Vec::with_capacity(pieces.len());
    for piece in pieces {
        match split_at_ring(&piece, linear) {
            Some([one, two]) => out.extend([one, two]),
            None => out.push(piece),
        }
    }
    out
}

/// The two bands of [`split_pieces_at_rings`], or `None` when `piece` is
/// not such a piece.
fn split_at_ring(piece: &SplitSubFace, linear: f64) -> Option<[SplitSubFace; 2]> {
    let same = |a: Point3, b: Point3| (a - b).length() <= linear;
    let meets = |a: brepkit_math::vec::Point2, b: brepkit_math::vec::Point2| {
        (a.x() - b.x()).abs() <= 1e-9 && (a.y() - b.y()).abs() <= 1e-9
    };
    let twin = |o: &OrientedPCurveEdge, e: &OrientedPCurveEdge| {
        o.forward != e.forward
            && same(o.start_3d, e.end_3d)
            && same(o.end_3d, e.start_3d)
            && match (o.pave_block_id, e.pave_block_id) {
                (Some(a), Some(b)) => a == b,
                _ => o.source_edge_idx.is_some() && o.source_edge_idx == e.source_edge_idx,
            }
    };
    // A piece with other holes is left whole: they would need placing.
    let [hole] = piece.inner_wires.as_slice() else {
        return None;
    };
    let outer = &piece.outer_wire;
    let n = outer.len();
    if hole.is_empty() || hole.len() >= n {
        return None;
    }
    // The run of the outer wire that is the hole run backwards: the
    // hole's last edge first.
    let start = (0..n)
        .find(|&i| (0..hole.len()).all(|k| twin(&outer[(i + k) % n], &hole[hole.len() - 1 - k])))?;
    let ring: Vec<_> = (0..hole.len())
        .map(|k| outer[(start + k) % n].clone())
        .collect();
    let (ring_start, ring_end) = (ring[0].start_uv, ring[ring.len() - 1].end_uv);
    // A ring round the face starts and ends a period apart in (u, v).
    if meets(ring_start, ring_end) {
        return None;
    }
    let after = (start + hole.len()) % n;
    let rest: Vec<_> = (0..n - hole.len())
        .map(|k| outer[(after + k) % n].clone())
        .collect();
    // The first band runs from the ring's end until it reaches the
    // ring's start, then along the ring.
    let reach = rest.iter().position(|e| meets(e.end_uv, ring_start))?;
    if reach + 1 == rest.len() {
        return None;
    }
    let mut first: Vec<_> = rest[..=reach].to_vec();
    first.extend(ring);
    let mut second: Vec<_> = rest[reach + 1..].to_vec();
    second.extend(hole.iter().cloned());
    let closes = |wire: &[OrientedPCurveEdge]| {
        (0..wire.len()).all(|k| meets(wire[k].end_uv, wire[(k + 1) % wire.len()].start_uv))
    };
    if !closes(&first) || !closes(&second) {
        return None;
    }
    let band = |wire: Vec<OrientedPCurveEdge>| SplitSubFace {
        surface: piece.surface.clone(),
        outer_wire: wire,
        inner_wires: Vec::new(),
        reversed: piece.reversed,
        parent: piece.parent,
        rank: piece.rank,
        precomputed_interior: None,
    };
    Some([band(first), band(second)])
}

#[cfg(test)]
mod split_rim_tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::nurbs::knot_ops::curve_split;
    use brepkit_topology::edge::Edge;
    use brepkit_topology::vertex::Vertex;

    /// A disc and a ring round it share a closed B-spline rim four pieces of
    /// which are known, the ring holding its own copy. Whole in both, the rim
    /// stays whole; once a third face holds a piece, both take all four.
    #[test]
    fn a_closed_rim_is_split_only_where_a_face_was_cut_across_it() {
        let ring = [
            (1.0, 0.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
            (1.0, -1.0),
            (1.0, 0.0),
        ];
        let curve = NurbsCurve::new(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 0.3, 0.7, 1.0, 1.0, 1.0, 1.0],
            ring.map(|(x, y)| Point3::new(x, y, 0.0)).to_vec(),
            vec![1.0; 6],
        )
        .unwrap();
        for cut in [false, true] {
            let mut topo = Topology::new();
            let cuts = [0.2, 0.45, 0.8];
            let start = topo.add_vertex(Vertex::new(curve.evaluate(0.0), 1e-7));
            let mut at = vec![start];
            at.extend(cuts.map(|t| topo.add_vertex(Vertex::new(curve.evaluate(t), 1e-7))));
            at.push(start);
            let mut rest = curve.clone();
            let mut pieces = Vec::new();
            for (k, &t) in cuts.iter().enumerate() {
                let (piece, after) = curve_split(&rest, t).unwrap();
                let piece = EdgeCurve::NurbsCurve(piece);
                pieces.push(topo.add_edge(Edge::new(at[k], at[k + 1], piece)));
                rest = after;
            }
            pieces.push(topo.add_edge(Edge::new(at[3], at[4], EdgeCurve::NurbsCurve(rest))));
            let whole = || Edge::new(start, start, EdgeCurve::NurbsCurve(curve.clone()));
            let (rim, copy) = (topo.add_edge(whole()), topo.add_edge(whole()));
            let plane = || FaceSurface::Plane {
                normal: brepkit_math::vec::Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            };
            let mut loop_of = |edges: &[(EdgeId, bool)]| {
                let edges = edges.iter().map(|&(e, way)| OrientedEdge::new(e, way));
                topo.add_wire(Wire::new(edges.collect(), true).unwrap())
            };
            let wires = [
                loop_of(&[(rim, true)]),
                loop_of(&[(copy, false)]),
                loop_of(&[(pieces[1], true), (pieces[1], false)]),
            ];
            let mut subs: Vec<SubFace> = wires
                .iter()
                .take(if cut { 3 } else { 2 })
                .map(|&wire| {
                    let face_id = topo.add_face(Face::new(wire, Vec::new(), plane()));
                    SubFace {
                        face_id,
                        source_face: face_id,
                        classification: FaceClass::Unknown,
                        rank: Rank::A,
                        interior_point: None,
                        interior_unclear: false,
                    }
                })
                .collect();
            let images = HashMap::from([(rim, pieces.clone())]);
            share_split_rims(&mut topo, &mut subs, &images);
            let held = |k: usize| -> Vec<(EdgeId, bool)> {
                let wire = topo.face(subs[k].face_id).unwrap().outer_wire();
                let edges = topo.wire(wire).unwrap().edges().iter();
                edges.map(|oe| (oe.edge(), oe.is_forward())).collect()
            };
            if cut {
                let on: Vec<_> = pieces.iter().map(|&p| (p, true)).collect();
                let back: Vec<_> = pieces.iter().rev().map(|&p| (p, false)).collect();
                assert_eq!(held(0), on);
                assert_eq!(held(1), back);
            } else {
                assert_eq!(held(0), [(rim, true)]);
                assert_eq!(held(1), [(copy, false)]);
            }
        }
    }
}
