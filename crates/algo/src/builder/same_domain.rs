//! Same-domain face detection via edge-set hashing.
//!
//! When two faces from opposing solids share the same underlying surface
//! AND identical boundary edge sets (same vertex pairs), they are "same-domain"
//! faces. This module detects SD groups using edge-set hashing and union-find,
//! returning `SameDomainPair` records for downstream use.
//!
//! The SD pair list is used by [`crate::bop::select_faces`] to apply
//! operation-specific deduplication (fuse keeps one representative,
//! cut keeps B reversed, etc.) without encoding operation semantics
//! into the classification pipeline.
//!
//! **Note:** Representative replacement (substituting all group members'
//! images with a single representative face) is not yet implemented.
//! Currently only pairwise SD records are emitted.

use brepkit_math::madd::Madd;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasher;

use super::SubFace;
use crate::ds::{GfaArena, Rank};
use crate::error::AlgoError;
use brepkit_math::aabb::Aabb3;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::face::{FaceId, FaceSurface};

/// A detected same-domain face pair.
#[derive(Debug, Clone)]
pub struct SameDomainPair {
    /// Sub-face index from solid A.
    pub idx_a: usize,
    /// Sub-face index from solid B.
    pub idx_b: usize,
    /// `true` if the effective oriented normals (surface normal combined
    /// with face reversal) point the same direction, `false` if opposite.
    pub same_orientation: bool,
    /// `true` if this is a geometric-overlap pair — one face is contained in
    /// or partially over the other, so the two faces differ in extent. For
    /// edge-set matched (coextensive) faces both boundaries coincide, so this
    /// is `false`. Detection signal observed by tests; the BOP selector orders
    /// the pair via [`Self::representative`] (the larger face) rather than
    /// reading this flag directly.
    #[allow(dead_code)]
    pub geometric_overlap: bool,
    /// Sub-face index of the **larger** face of this pair by projected outer-
    /// wire area (see [`repr_face_area`] — planar faces in their plane,
    /// cylinder/cone faces in `(arc-length, axial)` space), used to keep
    /// representative selection order-independent.
    ///
    /// For coextensive (edge-set) pairs both faces span the same domain, so
    /// area ties and this is `idx_a` — matching historical behaviour. For a
    /// geometric-overlap pair (`geometric_overlap == true`) the two faces have
    /// **different extent**, so the larger is chosen by area rather than by
    /// which operand is A; `idx_a` flips with operand order, so an A-only rule
    /// would make the result order-dependent.
    ///
    /// "Larger" — not "containing": a geometric-overlap pair may be strict
    /// containment OR partial overlap ([`planar_faces_overlap`] and
    /// [`analytic_faces_overlap`] both accept either), so neither face
    /// necessarily contains the other. The consumer
    /// ([`crate::bop::select_faces`]) keeps this face for Fuse (it covers the
    /// most boundary) and the *other* (smaller) face for Intersect (whose
    /// footprint is bounded by both solids).
    pub representative: usize,
    /// Same-rank members of the group lying beside the pair's member of
    /// their rank rather than over it: pieces that tile one face. The
    /// selector's kept side carries its tiles, and the dropped side's go with
    /// it.
    pub tiles: Vec<usize>,
}

/// A within-rank duplicate sub-face: same edge set, same surface, same input
/// solid as another face. Issue #696: sequential boolean operations
/// (`booleanPipeline` in the consumer) accumulate stale coincident faces in
/// the input solid; when the next boolean splits its inputs into sub-faces,
/// these duplicates produce 3+-face junctions in the output topology that
/// tessellate as branching mesh edges. The `representative` is the sub-face of
/// the group that stands for the others: its pair member in a group of both
/// operands, else the largest face, or the lowest-indexed one when all have the
/// same boundary. `duplicate` should be excluded from the boolean result.
#[derive(Debug, Clone, Copy)]
pub struct WithinRankDuplicate {
    /// Sub-face index that stays in the result.
    pub representative: usize,
    /// Sub-face index that should be dropped.
    pub duplicate: usize,
}

/// Output of [`detect_same_domain`].
#[derive(Debug, Default, Clone)]
pub struct SameDomainResult {
    /// Cross-rank pairs (one face from A, one from B).
    pub pairs: Vec<SameDomainPair>,
    /// Within-rank duplicates (multiple faces from the same input solid
    /// occupying the same domain — boolean residue that needs removing
    /// before classification).
    pub within_rank_dups: Vec<WithinRankDuplicate>,
}

/// Number of points sampled along each outer-wire edge when building the
/// projected polygon for the coplanar containment / overlap / area tests.
/// Defined once so [`planar_faces_overlap`] and [`planar_face_area`] keep the
/// same density — an arc boundary must sample to the same polygon in both, or
/// the area-based representative pick could disagree with the overlap test.
const SD_EDGE_SAMPLES: usize = 8;

/// Samples along an edge for the planar polygons: [`SD_EDGE_SAMPLES`], or
/// for a circle or ellipse arc one per 64th of a turn it sweeps if that is
/// more. A whole circle in eight sags 7.6% of its radius, past the width of a
/// ring cut from a tube's rim, whose interior point then reads off its own
/// polygon and inside a neighbouring ring's.
fn sd_edge_samples(
    curve: &brepkit_topology::edge::EdgeCurve,
    start: brepkit_math::vec::Point3,
    end: brepkit_math::vec::Point3,
) -> usize {
    use brepkit_topology::edge::EdgeCurve;
    if !matches!(curve, EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_)) {
        return SD_EDGE_SAMPLES;
    }
    let (t0, t1) = curve.domain_with_endpoints(start, end);
    let per_turn = 64.0 * (t1 - t0).abs() / std::f64::consts::TAU;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = per_turn.ceil().min(64.0) as usize;
    n.max(SD_EDGE_SAMPLES)
}

/// Quantized 3D grid position — collision-free vertex identity.
type QVert = (i64, i64, i64);

/// Canonical representation of a face's edge set for SD detection.
///
/// Each edge is stored as a sorted quantized vertex pair `(min, max)`.
/// The set of pairs is sorted for deterministic comparison.
// Endpoint pair + weld-quantized curve midpoint. The midpoint discriminates
// co-endpoint edges with different geometry: the two halves of a chord-split
// cap disc share BOTH vertices (chord + arc), and endpoint-only sets made
// them false within-rank duplicates — the outside half was silently dropped
// as "SD residue". The midpoint bucket is 100x coarser than the endpoint
// bucket so marched/fitted geometry (~1e-6 off exact) cannot split a true
// duplicate pair across buckets.
type EdgeSet = Vec<(QVert, QVert, QVert)>;

/// Detect same-domain face pairs using edge-set hashing.
///
/// Algorithm:
/// 1. For each sub-face, compute its canonical edge set (sorted vertex pairs)
/// 2. Hash the edge set and group faces with identical sets
/// 3. Within each group, verify surface equivalence across opposing solids
/// 4. Build SD pairs via union-find for transitive closure
///
/// Returns a list of SD pairs WITHOUT modifying sub-face classifications.
/// The BOP selector uses these pairs for operation-specific handling.
#[allow(clippy::too_many_lines)]
/// Coincidence grouping shared by the 2-operand and N-way SD emissions.
///
/// `sd_groups` maps each union-find root to the coincident sub-face indices in
/// that group; `pair_data` maps a directly-unioned `(min, max)` pair to whether
/// the two faces share outward orientation; `geometric_overlap_groups` holds the
/// roots whose union came from the geometric-containment pass. The grouping is
/// rank-agnostic — the emission step interprets it per boolean operation.
struct SdGrouping {
    sd_groups: HashMap<usize, Vec<usize>>,
    pair_data: HashMap<(usize, usize), bool>,
    geometric_overlap_groups: HashSet<usize>,
    edge_sets: Vec<Option<EdgeSet>>,
}

/// Detect and union all coincident (same-domain) sub-faces.
fn build_sd_grouping(
    topo: &Topology,
    arena: &GfaArena,
    sub_faces: &[SubFace],
    tol: Tolerance,
) -> SdGrouping {
    let n = sub_faces.len();
    if n < 2 {
        return SdGrouping {
            sd_groups: HashMap::new(),
            pair_data: HashMap::new(),
            geometric_overlap_groups: HashSet::new(),
            edge_sets: Vec::new(),
        };
    }

    // Use quantized vertex positions (not VertexId) so that VV-merged
    // vertices from different solids that share the same position produce
    // matching edge sets.
    let scale = 1.0 / tol.linear;

    let edge_sets: Vec<Option<EdgeSet>> = sub_faces
        .iter()
        .map(|sf| compute_edge_set_quantized(topo, arena, sf.face_id, scale))
        .collect();

    // `BK_SD_SETS=1`: print every sub-face's quantized edge set (sorted), for
    // run-to-run determinism diffs of the SD grouping input.
    if std::env::var("BK_SD_SETS").is_ok() {
        let mut rows: Vec<String> = sub_faces
            .iter()
            .zip(edge_sets.iter())
            .map(|(sf, es)| {
                let set = es.as_ref().map_or_else(
                    || "-".to_string(),
                    |es| {
                        let mut items: Vec<String> = es.iter().map(|q| format!("{q:?}")).collect();
                        items.sort();
                        items.join(";")
                    },
                );
                format!(
                    "SDSET src={:?} rank={:?} set={set}",
                    sf.source_face, sf.rank
                )
            })
            .collect();
        rows.sort();
        for r in rows {
            log::debug!("{r}");
        }
    }

    // Key = edge set, Value = list of sub-face indices with that set.
    let mut groups: HashMap<EdgeSet, Vec<usize>> = HashMap::new();
    for (idx, edge_set) in edge_sets.iter().enumerate() {
        if let Some(es) = edge_set
            && !es.is_empty()
        {
            groups.entry(es.clone()).or_default().push(idx);
        }
    }

    let surfaces: Vec<Option<&FaceSurface>> = sub_faces
        .iter()
        .map(|sf| {
            topo.face(sf.face_id)
                .ok()
                .map(brepkit_topology::face::Face::surface)
        })
        .collect();

    // Surface normals alone don't define orientation: faces kept through a
    // Cut carry their original surface with a reversal flag, so the
    // effective normal is the surface normal flipped when reversed.
    let reversed: Vec<bool> = sub_faces
        .iter()
        .map(|sf| {
            topo.face(sf.face_id)
                .is_ok_and(brepkit_topology::face::Face::is_reversed)
        })
        .collect();

    let mut uf = UnionFind::new(n);
    let mut pair_data: HashMap<(usize, usize), bool> = HashMap::new(); // (min,max) → same_orientation
    // Tracks pairs unioned by the geometric containment pass (Step 3b).
    // Cross-rank groups containing such pairs are "overlapping" same-domain
    // faces (one face contained in / partially over the other) rather than
    // exactly coextensive. `geometric_overlap` records this so the BOP selector
    // can pick the larger face for Fuse and the smaller for Intersect; the two
    // faces always differ in extent for these pairs.
    let mut geometric_overlap_groups: HashSet<usize> = HashSet::new();

    for members in groups.values() {
        if members.len() < 2 {
            continue;
        }

        // Check all pairs within this edge-set group. Pairs can be cross-rank
        // (the classic SD case — same domain across two input solids) or
        // within-rank (issue #696 — boolean residue accumulated in one input
        // across sequential operations). Both unify into the same group; the
        // representative-emission step below splits them by rank composition.
        for (mi, &i) in members.iter().enumerate() {
            let Some(surf_i) = surfaces[i] else {
                continue;
            };

            for &j in &members[mi + 1..] {
                let Some(surf_j) = surfaces[j] else {
                    continue;
                };

                if let Some(same_dir) = surfaces_same_domain(surf_i, surf_j, tol) {
                    // Complementary partition regions of ONE input face's split
                    // (same source, distinct interiors — e.g. the in-tube and
                    // out-tube parts of a box wall cut by a torus) are never
                    // same-domain duplicates of each other. A genuine coincident
                    // same-source duplicate (same interior) is NOT excluded here.
                    if same_source_complementary_split(sub_faces, i, j, tol) {
                        continue;
                    }
                    // Two curved faces of the same underlying surface can share an
                    // outer-wire edge set yet cover DIFFERENT regions — e.g. the
                    // two hemisphere bands of a bored sphere share the equator
                    // polygon but lie on opposite halves. A genuine same-domain
                    // duplicate is coincident (same region → same interior
                    // sample); distinct glued patches have far-apart interiors.
                    // Skip the union when their interior samples disagree.
                    if !planar(surf_i) && distinct_curved_regions(sub_faces, i, j, tol) {
                        continue;
                    }
                    let same_orientation = same_dir ^ (reversed[i] != reversed[j]);
                    if complementary_regions_of_closed_surface(
                        topo,
                        arena,
                        sub_faces[i].face_id,
                        sub_faces[j].face_id,
                        scale,
                        same_orientation,
                    ) {
                        continue;
                    }
                    uf.union(i, j);
                    let key = (i.min(j), i.max(j));
                    if std::env::var("BK_SD_SEL").is_ok() {
                        log::debug!(
                            "SD pair (edge set) {:?} rev={} {:?} vs {:?} rev={} {:?}: same_dir={same_dir}",
                            sub_faces[i].face_id,
                            reversed[i],
                            surf_i,
                            sub_faces[j].face_id,
                            reversed[j],
                            surf_j
                        );
                    }
                    pair_data.insert(key, same_dir ^ (reversed[i] != reversed[j]));
                }
            }
        }
    }

    let sd_miss_trace = std::env::var("BK_SD_MISS").is_ok();

    // Step 3b (issue #696): geometric containment pass for planar faces.
    // Edge-set hashing alone misses the common boolean-residue pattern where
    // one face is fully contained inside another with a different boundary
    // (e.g., a stale nub-bottom face filling the hole in a slab-top face).
    // For planar faces with the same surface, test whether one's
    // pre-computed interior point lies inside the other's wire — if so, the
    // contained face is a duplicate. Limited to planar faces because the
    // analytic surfaces (cylinder/sphere/etc) produce well-defined trimmed
    // patches that rarely accumulate residue, and a 2D containment test on
    // their parametric domains needs surface-specific handling.
    {
        // Per planar face, from one outer-wire sampling: an AABB (drives the
        // grid broad-phase) and a tol-expanded OBB (tighter oriented reject in
        // the pair loop below). `planar_obbs` is indexed directly by sub-face
        // index — dense and hasher-free in the hot loop; an entry is `Some`
        // exactly for the faces that also entered `planar_aabbs`.
        let mut planar_aabbs: Vec<(usize, brepkit_math::aabb::Aabb3)> = Vec::new();
        let mut planar_obbs: Vec<Option<brepkit_math::obb::Obb3>> = vec![None; n];
        for (idx, surf) in surfaces.iter().enumerate() {
            let Some(FaceSurface::Plane { normal, .. }) = surf else {
                continue;
            };
            let pts = face_outer_wire_points(topo, sub_faces[idx].face_id);
            if pts.len() < 3 {
                continue;
            }
            // Thickness axis pinned to the plane normal, in-plane axes from PCA,
            // expanded by tol so a boundary-coincident pair still passes.
            let mut obb = brepkit_math::obb::Obb3::from_slice_with_normal(&pts, *normal);
            for e in &mut obb.half_extents {
                *e += tol.linear;
            }
            let Some(aabb) = brepkit_math::aabb::Aabb3::try_from_points(pts) else {
                continue;
            };
            planar_aabbs.push((idx, aabb));
            planar_obbs[idx] = Some(obb);
        }
        // Broad-phase: only test pairs whose AABBs overlap. Two planar faces
        // that don't share 3D space (expanded by tol for boundary-coincident
        // outlines) cannot pass `planar_faces_overlap`, so pruning them is
        // result-preserving while collapsing the former O(n²) scan to
        // O(near). Candidate pairs come back in ascending (i, j) order — the
        // same order the nested loop visited — so the union-find sequence (and
        // hence representative selection) is unchanged.
        let planar_samples_cache = PlanarSampleCache::new(n);
        for (i, j) in overlap_candidate_pairs(&planar_aabbs, tol.linear) {
            // Cheap surface-match guard first.
            let same_dir = match (surfaces[i], surfaces[j]) {
                (Some(si), Some(sj)) => surfaces_same_domain(si, sj, tol),
                _ => None,
            };
            let Some(same_dir) = same_dir else { continue };
            // Oriented-bound reject: an OBB conservatively contains its face
            // (both are tol-expanded), so OBB-disjoint means the faces cannot
            // share any point — no interior point of one can lie in the other,
            // so `planar_faces_overlap` would return false. Skipping the pair
            // is result-preserving and prunes the coplanar-but-disjoint lattice
            // pairs the axis-aligned box admits — a thin diagonal strut's AABB
            // is a large square overlapping every lattice member it crosses,
            // while its OBB hugs the strut. Both `i` and `j` come from
            // `planar_aabbs`, so their OBB entries are always `Some`.
            if let (Some(oi), Some(oj)) = (&planar_obbs[i], &planar_obbs[j])
                && !oi.intersects(oj)
            {
                continue;
            }
            // Complementary partition regions of one split (same source, distinct
            // interiors) are not overlapping duplicates; a coincident same-source
            // duplicate (same interior) still reaches `planar_faces_overlap`.
            if same_source_complementary_split(sub_faces, i, j, tol) {
                if sd_miss_trace {
                    log::debug!(
                        "SD skip complementary (planar): {:?} vs {:?}",
                        sub_faces[i].face_id,
                        sub_faces[j].face_id
                    );
                }
                continue;
            }
            if uf.find(i) == uf.find(j) {
                continue; // already grouped
            }
            if planar_faces_overlap(topo, sub_faces, &planar_samples_cache, i, j, tol) {
                uf.union(i, j);
                let key = (i.min(j), i.max(j));
                pair_data.insert(key, same_dir ^ (reversed[i] != reversed[j]));
                // Mark the post-union root so the emission code knows
                // this group came from geometric containment, not from
                // boundary-identical edge sets.
                geometric_overlap_groups.insert(uf.find(i));
            } else if sd_miss_trace {
                let probe = |idx: usize| {
                    let sf = &sub_faces[idx];
                    let d = topo.face(sf.face_id).ok().and_then(|f| {
                        if let FaceSurface::Plane { normal, d } = *f.surface() {
                            Some((normal.z(), d))
                        } else {
                            None
                        }
                    });
                    (sf.face_id, d, sf.interior_point)
                };
                log::debug!("SD miss (planar): {:?} vs {:?}", probe(i), probe(j));
            }
        }
    }

    // Step 3c: geometric-overlap pass for coaxial cylinder/cone faces.
    // Edge-set hashing pairs faces only when their boundaries coincide
    // exactly. Two operands can carry the SAME coincident curved wall with
    // MISMATCHED segmentation — e.g. a body whose rounded corner arrives split
    // into two angular eighth-cylinders against a lip whose corner is one
    // quarter-cylinder (gridfinity 3×3 stacking-lip fuse). The eighths and the
    // quarter share an identical infinite cylinder over an overlapping band but
    // no edge, so Step 1 misses them and the redundant interior pieces survive,
    // leaving the shell open. Test overlap in the surface's (arc-length, axial)
    // parameter space; the BOP selector then keeps the larger patch for Fuse /
    // the smaller for Intersect, exactly as for the planar geometric-overlap
    // pairs above.
    {
        let mut analytic_aabbs: Vec<(usize, brepkit_math::aabb::Aabb3)> = Vec::new();
        for (idx, surf) in surfaces.iter().enumerate() {
            if matches!(surf, Some(FaceSurface::Cylinder(_) | FaceSurface::Cone(_)))
                && let Some(bb) = face_outer_aabb(topo, sub_faces[idx].face_id)
            {
                analytic_aabbs.push((idx, bb));
            }
        }
        // Broad-phase: as with the planar pass, only test AABB-overlapping
        // candidate pairs. Two coaxial patches whose 3D AABBs are disjoint
        // (expanded by tol) cannot share a band, so pruning them preserves the
        // result. Candidate order is ascending (i, j), matching the former
        // nested loop, so the union-find sequence is unchanged.
        for (i, j) in overlap_candidate_pairs(&analytic_aabbs, tol.linear) {
            let same_dir = match (surfaces[i], surfaces[j]) {
                (Some(si), Some(sj)) => surfaces_same_domain(si, sj, tol),
                _ => None,
            };
            let Some(same_dir) = same_dir else {
                if sd_miss_trace {
                    log::debug!(
                        "SD gate none (analytic): {:?} {:?} vs {:?} {:?}",
                        sub_faces[i].face_id,
                        surfaces[i],
                        sub_faces[j].face_id,
                        surfaces[j]
                    );
                }
                continue;
            };
            // Complementary partition regions of one split (same source, distinct
            // interiors) are not overlapping duplicates; a coincident same-source
            // duplicate (same interior) still reaches `analytic_faces_overlap`.
            if same_source_complementary_split(sub_faces, i, j, tol) {
                if sd_miss_trace {
                    log::debug!(
                        "SD skip complementary (analytic): {:?} vs {:?}",
                        sub_faces[i].face_id,
                        sub_faces[j].face_id
                    );
                }
                continue;
            }
            if uf.find(i) == uf.find(j) {
                continue; // already grouped (e.g. identical edge sets)
            }
            if analytic_faces_overlap(topo, sub_faces, i, j, tol) {
                uf.union(i, j);
                let key = (i.min(j), i.max(j));
                if std::env::var("BK_SD_SEL").is_ok() {
                    log::debug!(
                        "SD pair (coaxial) {:?} rev={} {:?} vs {:?} rev={} {:?}: same_dir={same_dir}",
                        sub_faces[i].face_id,
                        reversed[i],
                        surfaces[i],
                        sub_faces[j].face_id,
                        reversed[j],
                        surfaces[j]
                    );
                }
                pair_data.insert(key, same_dir ^ (reversed[i] != reversed[j]));
                geometric_overlap_groups.insert(uf.find(i));
            } else if sd_miss_trace {
                log::debug!(
                    "SD miss (analytic): {:?} {:?} vs {:?} {:?}",
                    sub_faces[i].face_id,
                    surfaces[i],
                    sub_faces[j].face_id,
                    surfaces[j]
                );
            }
        }
    }

    // Collect all roots that participate in pairs (O(m) not O(n*m)).
    let mut active_roots: HashSet<usize> = HashSet::new();
    for &(a, b) in pair_data.keys() {
        active_roots.insert(uf.find(a));
        active_roots.insert(uf.find(b));
    }

    // Each group picks A's face with smallest index as representative.
    let mut sd_groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for idx in 0..n {
        let root = uf.find(idx);
        if active_roots.contains(&root) {
            sd_groups.entry(root).or_default().push(idx);
        }
    }

    SdGrouping {
        sd_groups,
        pair_data,
        geometric_overlap_groups,
        edge_sets,
    }
}

/// Two-operand same-domain detection: split each coincident group into a
/// cross-rank [`SameDomainPair`] plus within-rank duplicates for the BOP
/// selector. Behaviour is unchanged from before the grouping was extracted.
#[cfg(test)]
pub fn detect_same_domain<S: BuildHasher>(
    topo: &Topology,
    arena: &GfaArena,
    sub_faces: &[SubFace],
    face_ranks: &HashMap<FaceId, Rank, S>,
    tol: Tolerance,
) -> SameDomainResult {
    detect_same_domain_with_shells(topo, arena, sub_faces, face_ranks, tol, None)
}

/// [`detect_same_domain`] with the operands' face-to-shell membership.
///
/// `face_shells` maps each INPUT face to an ordinal unique per shell across
/// both operand solids. When present, a within-rank coincident pair whose
/// source faces live in DIFFERENT shells of their operand is NOT residue: a
/// valid solid can carry an internal void whose ceiling is coplanar with and
/// contained in the exterior top (a zero-thickness roof — the slotted no-lip
/// bin), and dropping the void face as a "duplicate" orphans the void walls
/// into an open hole shell. Sequential-boolean residue (#696, the honeycomb's
/// stacked caps) accumulates within one shell and still dedups.
pub fn detect_same_domain_with_shells<S: BuildHasher>(
    topo: &Topology,
    arena: &GfaArena,
    sub_faces: &[SubFace],
    _face_ranks: &HashMap<FaceId, Rank, S>,
    tol: Tolerance,
    face_shells: Option<&HashMap<FaceId, usize>>,
) -> SameDomainResult {
    let SdGrouping {
        sd_groups,
        pair_data,
        geometric_overlap_groups,
        edge_sets,
    } = build_sd_grouping(topo, arena, sub_faces, tol);

    let mut pairs = Vec::new();
    let mut within_rank_dups = Vec::new();

    // Within-rank "residue" (#696) accumulates within ONE shell (stacked caps
    // left by sequential booleans, possibly split differently across cuts —
    // orientation and extent both measure identically to the legitimate case,
    // so neither discriminates). A coincident same-rank pair whose SOURCE
    // faces live in DIFFERENT shells of their operand is structural, not
    // residue: the slotted no-lip bin's internal void has a ceiling coplanar
    // with and contained in the exterior top (a zero-thickness roof), and
    // dropping it as a duplicate orphans the void walls into an open hole
    // shell. Without shell information (`None`, the test-only path) every
    // pair keeps the historic dedup.
    // A second structural gate: a containment-matched duplicate whose edges
    // are load-bearing for sub-faces OUTSIDE its SD group is not residue —
    // it is a shim. The grouped-scoop pinch is the canonical case: a
    // zero-radius fillet's horn torus touches the pocket floor tangentially,
    // and the blend closes the tangent arc with a tiny corner face
    // coincident with (contained in) the unsplit floor. Its arc edge is
    // shared with the torus and its stub edges with the walls; dropping it
    // as a duplicate orphans all of them into free edges. True #696 residue
    // is either coextensive with its representative (identical quantized
    // edge set — the stacked-caps family, where the shared edges keep their
    // pairing through the representative) or boundary-isolated (its edges
    // serve no face outside the group), so both stay droppable.
    let mut edge_users: HashMap<brepkit_topology::edge::EdgeId, Vec<usize>> = HashMap::new();
    for (idx, sf) in sub_faces.iter().enumerate() {
        let Ok(face) = topo.face(sf.face_id) else {
            continue;
        };
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let Ok(wire) = topo.wire(wid) else { continue };
            for oe in wire.edges() {
                edge_users.entry(oe.edge()).or_default().push(idx);
            }
        }
    }
    let entangled_outside_group = |i: usize, members: &HashSet<usize>| -> bool {
        let Ok(face) = topo.face(sub_faces[i].face_id) else {
            return false;
        };
        let wire_ids: Vec<_> = std::iter::once(face.outer_wire())
            .chain(face.inner_wires().iter().copied())
            .collect();
        for wid in wire_ids {
            let Ok(wire) = topo.wire(wid) else { continue };
            for oe in wire.edges() {
                if edge_users
                    .get(&oe.edge())
                    .is_some_and(|users| users.iter().any(|u| !members.contains(u)))
                {
                    return true;
                }
            }
        }
        false
    };
    let in_other_shells = |i: usize, j: usize| {
        face_shells.is_some_and(|fs| {
            match (
                fs.get(&sub_faces[i].source_face),
                fs.get(&sub_faces[j].source_face),
            ) {
                (Some(si), Some(sj)) => si != sj,
                _ => false,
            }
        })
    };
    let is_residue = |i: usize, j: usize, members: &HashSet<usize>| -> bool {
        let cross_shell = in_other_shells(i, j);
        let coextensive = matches!(
            (&edge_sets[i], &edge_sets[j]),
            (Some(a), Some(b)) if a == b
        );
        let shim = !coextensive && entangled_outside_group(i, members);
        if std::env::var("BK_SD").is_ok() {
            log::debug!(
                "SD residue-gate i={i} face={:?} src={:?} j={j} face={:?} src={:?} cross_shell={cross_shell} coextensive={coextensive} shim={shim}",
                sub_faces[i].face_id,
                sub_faces[i].source_face,
                sub_faces[j].face_id,
                sub_faces[j].source_face
            );
        }
        !cross_shell && !shim
    };

    for (root, members) in &sd_groups {
        if members.len() < 2 {
            continue;
        }
        let member_set: HashSet<usize> = members.iter().copied().collect();

        let repr_a = members
            .iter()
            .filter(|&&idx| sub_faces[idx].rank == Rank::A)
            .min()
            .copied();
        let repr_b = members
            .iter()
            .filter(|&&idx| sub_faces[idx].rank == Rank::B)
            .min()
            .copied();

        // True if any pair in this group was unioned by the geometric
        // containment pass. Cross-rank groups flagged here have actual
        // interior overlap (one face contained in / partially over another),
        // not just a shared boundary, so the two faces differ in extent. The
        // BOP selector uses this to keep the larger face for Fuse and the
        // smaller for Intersect (see `representative` below).
        let geometric_overlap = geometric_overlap_groups.contains(root);

        match (repr_a, repr_b) {
            // Cross-rank: classic SD pair — emit for operation-specific selection.
            (Some(idx_a), Some(idx_b)) => {
                // A chain of overlaps can group two faces that were never
                // compared with each other.
                let key = (idx_a.min(idx_b), idx_a.max(idx_b));
                let same_orientation = pair_data
                    .get(&key)
                    .copied()
                    .or_else(|| {
                        let a = topo.face(sub_faces[idx_a].face_id).ok()?;
                        let b = topo.face(sub_faces[idx_b].face_id).ok()?;
                        let same_dir = surfaces_same_domain(a.surface(), b.surface(), tol)?;
                        Some(same_dir ^ (a.is_reversed() != b.is_reversed()))
                    })
                    .unwrap_or(true);

                let mut tiles: Vec<usize> = Vec::new();
                // The group may also contain additional same-rank members
                // (rare — a 3+ member group spanning both ranks). Treat those
                // as within-rank duplicates against the matching-rank repr.
                for &idx in members {
                    if idx == idx_a || idx == idx_b {
                        continue;
                    }
                    let (rep, opp) = if sub_faces[idx].rank == Rank::A {
                        (idx_a, idx_b)
                    } else {
                        (idx_b, idx_a)
                    };
                    if !is_residue(idx, rep, &member_set) {
                        continue;
                    }
                    // Demotion annihilates the member together with the
                    // cross-rank pair, which is only sound where the OPPOSITE
                    // side actually covers it. Sixteen disjoint foot tops
                    // coincident with one bin plate all land in one group via
                    // the shared partner; the piece under the plate's insert-
                    // pocket HOLE is not covered — it is the pocket's bottom
                    // cap and must survive to normal classification (#1517
                    // 4x4 row: dropping it left a 33-face open foot).
                    if planar_member_uncovered_by_opposite(topo, sub_faces, idx, opp) {
                        if std::env::var("BK_SD").is_ok() {
                            log::debug!(
                                "SD within-rank EXEMPT (uncovered by opposite) face={:?} src={:?}",
                                sub_faces[idx].face_id,
                                sub_faces[idx].source_face
                            );
                        }
                        continue;
                    }
                    // Residue lies over another piece of its own rank. Pieces
                    // that tile one face side by side join the group through
                    // the opposite face covering them all (a pin's end cap
                    // split into a disc and a lens, flush on a knuckle end), and
                    // none of them is a copy of another. Only a member whose
                    // region shares no area with any other member of its rank
                    // is a tile; a partial overlap stays a duplicate.
                    // Two halves of a corner cylinder split at its 45 degree
                    // line, under one quarter of the other rank, are tiles
                    // the same way as two plane pieces are.
                    let apart = |m: usize| match topo
                        .face(sub_faces[idx].face_id)
                        .map(|f| f.surface().is_planar())
                    {
                        Ok(true) => {
                            planar_regions_apart(topo, sub_faces[idx].face_id, sub_faces[m].face_id)
                        }
                        Ok(false) => analytic_regions_apart(
                            topo,
                            sub_faces[idx].face_id,
                            sub_faces[m].face_id,
                            tol,
                        ),
                        Err(_) => false,
                    };
                    let beside = members.iter().all(|&m| {
                        m == idx
                            || sub_faces[m].rank != sub_faces[idx].rank
                            || (edge_sets[idx].is_none() || edge_sets[idx] != edge_sets[m])
                                && apart(m)
                    });
                    if beside {
                        if std::env::var("BK_SD").is_ok() {
                            log::debug!(
                                "SD within-rank TILE (beside its rank) face={:?} src={:?}",
                                sub_faces[idx].face_id,
                                sub_faces[idx].source_face
                            );
                        }
                        tiles.push(idx);
                        continue;
                    }
                    within_rank_dups.push(WithinRankDuplicate {
                        representative: rep,
                        duplicate: idx,
                    });
                }

                // Record the LARGER side (by projected area) as the
                // representative, so the choice is geometry-based not rank-based.
                // Coextensive (edge-set) pairs share the same domain (area ties),
                // so A is a fine representative and matches historical behaviour.
                // A geometric-overlap pair has two faces of different extent;
                // tagging the larger lets the BOP selector keep it for Fuse and
                // the smaller for Intersect. Which face is A flips with operand
                // order, so deferring to area keeps the result order-independent.
                // A side is its pair member and the tiles of its rank, which
                // stand for the region together.
                let representative = if geometric_overlap || !tiles.is_empty() {
                    let side = |rank: Rank, member: usize| -> Option<f64> {
                        tiles
                            .iter()
                            .filter(|&&t| sub_faces[t].rank == rank)
                            .try_fold(
                                repr_face_area(topo, sub_faces[member].face_id)?,
                                |sum, &t| Some(sum + repr_face_area(topo, sub_faces[t].face_id)?),
                            )
                    };
                    match (side(Rank::A, idx_a), side(Rank::B, idx_b)) {
                        (Some(aa), Some(ab)) if ab > aa => idx_b,
                        _ => idx_a,
                    }
                } else {
                    idx_a
                };

                pairs.push(SameDomainPair {
                    idx_a,
                    idx_b,
                    same_orientation,
                    geometric_overlap,
                    representative,
                    tiles,
                });
            }
            // Within-rank only (A-only or B-only): cumulative boolean residue.
            // Keep one face of each source shell and mark the rest as
            // duplicates so the BOP selector can drop them before
            // classification (issue #696). Faces of one extent keep the lowest
            // index; of faces of different extent the largest stays, as it
            // covers the most of the group.
            (Some(_), None) | (None, Some(_)) => {
                let mut ranked: Vec<(f64, usize)> = members
                    .iter()
                    .map(|&m| {
                        let area = geometric_overlap
                            .then(|| repr_face_area(topo, sub_faces[m].face_id))
                            .flatten();
                        (area.unwrap_or(0.0), m)
                    })
                    .collect();
                ranked.sort_by(|(area_a, a), (area_b, b)| {
                    area_b.total_cmp(area_a).then_with(|| a.cmp(b))
                });
                for &idx in members {
                    let rep = ranked
                        .iter()
                        .find(|&&(_, m)| !in_other_shells(idx, m))
                        .map_or(idx, |&(_, m)| m);
                    if idx != rep && is_residue(idx, rep, &member_set) {
                        within_rank_dups.push(WithinRankDuplicate {
                            representative: rep,
                            duplicate: idx,
                        });
                    }
                }
            }
            (None, None) => {}
        }
    }

    // Sort outputs deterministically — `sd_groups.values()` iterates a
    // HashMap, so without sorting the pair order varies per run and
    // propagates into face ordering in the result shell (drove 100–500×
    // perf variance in `bench_boolean_64_holes`).
    pairs.sort_unstable_by_key(|p| (p.idx_a, p.idx_b));
    within_rank_dups.sort_unstable_by_key(|d| (d.representative, d.duplicate));

    log::debug!(
        "detect_same_domain: {} cross-rank pairs, {} within-rank duplicates (edge-set hash)",
        pairs.len(),
        within_rank_dups.len()
    );
    if std::env::var("BK_SD").is_ok() {
        for p in &pairs {
            log::debug!(
                "SD pair idx_a={} face_a={:?} src_a={:?} idx_b={} face_b={:?} src_b={:?} geo={} rep={}",
                p.idx_a,
                sub_faces[p.idx_a].face_id,
                sub_faces[p.idx_a].source_face,
                p.idx_b,
                sub_faces[p.idx_b].face_id,
                sub_faces[p.idx_b].source_face,
                p.geometric_overlap,
                p.representative
            );
        }
        for d in &within_rank_dups {
            log::debug!(
                "SD within-rank rep={} face={:?} src={:?} dup={} face={:?} src={:?}",
                d.representative,
                sub_faces[d.representative].face_id,
                sub_faces[d.representative].source_face,
                d.duplicate,
                sub_faces[d.duplicate].face_id,
                sub_faces[d.duplicate].source_face
            );
        }
    }

    SameDomainResult {
        pairs,
        within_rank_dups,
    }
}

/// N-way FUSE same-domain decisions over coincident face groups.
pub struct FuseNSameDomain {
    /// Every sub-face that belongs to a coincident group. These are handled
    /// here and excluded from the caller's normal inside/outside classification.
    pub grouped: HashSet<usize>,
    /// For each SAME-oriented (shared-exterior) group, its single kept
    /// representative paired with the set of source indices in that group. The
    /// caller keeps the representative only if it is also outside every source
    /// NOT in the group (a third solid could still cover it). Opposite-oriented
    /// (internal-interface) groups contribute members to `grouped` only — all
    /// dropped.
    pub keep_reprs: Vec<(usize, HashSet<usize>)>,
}

/// Resolve coincident faces for an N-way FUSE.
///
/// Reuses the rank-agnostic [`build_sd_grouping`] and decides each group by the
/// effective outward normals of its members (planar only):
///
/// - **All aligned** — the faces bound the union on the same side; it is an
///   exterior boundary, so keep exactly one (the lowest-indexed member) and drop
///   the coincident duplicates.
/// - **Mixed** — material lies on both sides of the shared plane, so the region
///   is interior to the union; drop every member.
///
/// `source[i]` is the global source index of sub-face `i`.
///
/// # Errors
///
/// Returns [`AlgoError`] on a coincident group with a non-planar member, whose
/// orientation is not a single vector — the caller should fall back to the
/// sequential path.
pub fn detect_same_domain_fuse_n(
    topo: &Topology,
    arena: &GfaArena,
    sub_faces: &[SubFace],
    source: &[usize],
    tol: Tolerance,
) -> Result<FuseNSameDomain, AlgoError> {
    let SdGrouping { sd_groups, .. } = build_sd_grouping(topo, arena, sub_faces, tol);

    let mut grouped = HashSet::new();
    let mut keep_reprs = Vec::new();

    for members in sd_groups.values() {
        if members.len() < 2 {
            continue;
        }

        let mut normals = Vec::with_capacity(members.len());
        for &m in members {
            let normal = topo
                .face(sub_faces[m].face_id)?
                .effective_plane_normal()
                .ok_or_else(|| {
                    AlgoError::AssemblyFailed(
                        "N-way fuse: non-planar coincident face; sequential fallback".into(),
                    )
                })?;
            normals.push(normal);
        }

        for &m in members {
            grouped.insert(m);
        }

        let reference = normals[0];
        let all_aligned = normals.iter().all(|n| n.dot(reference) > 0.0);
        if all_aligned {
            // Shared exterior boundary — keep exactly one representative.
            let repr = members.iter().copied().min().unwrap_or(members[0]);
            let group_sources: HashSet<usize> = members.iter().map(|&m| source[m]).collect();
            keep_reprs.push((repr, group_sources));
        }
        // Mixed orientation → interior interface → drop all (members already in
        // `grouped`, none pushed to `keep_reprs`).
    }

    Ok(FuseNSameDomain {
        grouped,
        keep_reprs,
    })
}

/// Compute the canonical edge set for a face using quantized vertex positions.
///
/// Each edge in the outer wire is represented as a sorted pair of quantized
/// 3D positions. The pairs are sorted for deterministic comparison.
/// Using quantized positions instead of `VertexId` ensures that vertices
/// from different solids that share the same position (merged by VV phase)
/// produce matching edge sets.
///
/// Only the outer wire is considered. Inner wires (holes) are intentionally
/// excluded: SD faces in boolean operations share the same outer boundary
/// but may differ in holes (which are handled by the BOP selector).
fn compute_edge_set_quantized(
    topo: &Topology,
    arena: &GfaArena,
    face_id: FaceId,
    scale: f64,
) -> Option<EdgeSet> {
    use brepkit_topology::vertex::VertexId;

    let face = topo.face(face_id).ok()?;
    let wire = topo.wire(face.outer_wire()).ok()?;

    let mut pairs: Vec<(QVert, QVert, QVert)> = Vec::with_capacity(wire.edges().len());

    // Cache resolved vertex positions to avoid redundant resolve_vertex() calls
    // when the same vertex appears in multiple edges.
    let mut vertex_cache: HashMap<VertexId, QVert> = HashMap::new();
    let mut resolve_and_quantize = |vid: VertexId| -> Option<QVert> {
        if let Some(&cached) = vertex_cache.get(&vid) {
            return Some(cached);
        }
        let resolved = arena.resolve_vertex(vid);
        let pos = topo.vertex(resolved).ok()?.point();
        let q = quantize_point(pos, scale);
        vertex_cache.insert(vid, q);
        Some(q)
    };

    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;

        let qs = resolve_and_quantize(edge.start())?;
        let qe = resolve_and_quantize(edge.end())?;

        let sp = topo
            .vertex(arena.resolve_vertex(edge.start()))
            .ok()?
            .point();
        let ep = topo.vertex(arena.resolve_vertex(edge.end())).ok()?.point();
        // The midpoint is evaluated in STORED order deliberately: arcs
        // follow the CCW start-to-end convention, so (A,B) and (B,A) are
        // complementary arcs — different geometry that must hash apart
        // (they are exactly the two halves this discriminator separates).
        // Identical geometry always stores identical direction under that
        // convention, so a true duplicate pair cannot hash apart here.
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        let mid = edge
            .curve()
            .evaluate_with_endpoints(0.5_f64.madd(t1 - t0, t0), sp, ep);
        // quantize_point MULTIPLIES by the scale, so the 100x-coarser
        // midpoint bucket (fit-error tolerance for marched geometry) needs
        // scale / 100, not scale * 100.
        let qmid = quantize_point(mid, scale / 100.0);

        // Canonical ordering: smaller first
        let pair = if qs <= qe {
            (qs, qe, qmid)
        } else {
            (qe, qs, qmid)
        };
        pairs.push(pair);
    }

    pairs.sort_unstable();
    Some(pairs)
}

/// Test whether two planar sub-faces are geometrically coincident or one
/// is fully contained inside the other.
///
/// Returns `true` only when ALL outer-wire vertices of one face lie inside
/// or on the boundary of the other face's outer polygon (and the interior
/// sample point confirms it). A weaker "interior-only" containment test was
/// tried and rejected: adjacent coplanar faces with concave geometry could
/// have an interior point that happens to land inside a neighbor's polygon
/// without the faces actually overlapping. Requiring whole-wire containment
/// is the conservative criterion that catches boolean residue (issue #696)
/// — typically a small "filling" face inside a larger face's outer
/// boundary — without firing on legitimate adjacent face pairs.
/// A planar face's outer loop and holes in a plane frame, with the largest
/// distance between a sampled chord and its curve.
struct PlanarRegion {
    outer: Vec<brepkit_math::vec::Point2>,
    holes: Vec<Vec<brepkit_math::vec::Point2>>,
    chord_error: f64,
}

/// A face's outer loop and holes sampled in 3D (curved edges at 32 chords),
/// with the farthest any chord stands off its curve.
fn face_loop_samples(
    topo: &Topology,
    fid: FaceId,
) -> Option<(
    Vec<brepkit_math::vec::Point3>,
    Vec<Vec<brepkit_math::vec::Point3>>,
    f64,
)> {
    use brepkit_math::vec::Point3;
    let wire_samples = |wid: brepkit_topology::wire::WireId| -> Option<(Vec<Point3>, f64)> {
        let wire = topo.wire(wid).ok()?;
        let (mut pts, mut chord_error) = (Vec::new(), 0.0_f64);
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge()).ok()?;
            let (sp, ep) = (
                topo.vertex(edge.start()).ok()?.point(),
                topo.vertex(edge.end()).ok()?.point(),
            );
            if matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line) {
                pts.push(if oe.is_forward() { sp } else { ep });
                continue;
            }
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            let at = |k: f64| {
                let f = k / 32.0;
                let f = if oe.is_forward() { f } else { 1.0 - f };
                edge.curve()
                    .evaluate_with_endpoints((t1 - t0).madd(f, t0), sp, ep)
            };
            for k in 0..32 {
                let (p, q, m) = (
                    at(f64::from(k)),
                    at(f64::from(k + 1)),
                    at(f64::from(k) + 0.5),
                );
                chord_error = chord_error.max((m - (p + (q - p) * 0.5)).length());
                pts.push(p);
            }
        }
        Some((pts, chord_error))
    };
    {
        let face = topo.face(fid).ok()?;
        let (outer, mut err) = wire_samples(face.outer_wire())?;
        let mut holes = Vec::new();
        for &w in face.inner_wires() {
            let (h, e) = wire_samples(w)?;
            err = err.max(e);
            holes.push(h);
        }
        Some((outer, holes, err))
    }
}

/// Whether two coplanar planar faces' material regions share no area. Each
/// face is probed just inside every boundary segment and on a 16 x 16 grid
/// over its box, no probe of either may lie in the other, and their
/// boundaries may not cross where both faces' material meets. Outlines are
/// sampled 32 times along each curved edge, and a probe counts as inside the
/// other face only past that face's own chord error, so a tile beside it on a
/// shared arc split differently does not read as overlapping. `false` when
/// either outline cannot be read or yields no probe, which keeps the member a
/// duplicate.
fn planar_regions_apart(topo: &Topology, a: FaceId, b: FaceId) -> bool {
    use brepkit_math::vec::Point3;

    let Ok(face_a) = topo.face(a) else {
        return false;
    };
    let FaceSurface::Plane { normal, .. } = *face_a.surface() else {
        return false;
    };
    let (Some(sa), Some(sb)) = (face_loop_samples(topo, a), face_loop_samples(topo, b)) else {
        return false;
    };
    if sa.0.len() < 3 || sb.0.len() < 3 {
        return false;
    }
    let frame = super::plane_frame::PlaneFrame::from_plane_face(normal, &sa.0);
    let region =
        |(outer, holes, chord_error): &(Vec<Point3>, Vec<Vec<Point3>>, f64)| PlanarRegion {
            outer: outer.iter().map(|&p| frame.project(p)).collect(),
            holes: holes
                .iter()
                .filter(|h| h.len() >= 3)
                .map(|h| h.iter().map(|&p| frame.project(p)).collect())
                .collect(),
            chord_error: *chord_error,
        };
    regions_apart(&region(&sa), &region(&sb))
}

/// Whether two regions of one surface's parameter plane share no area. Each
/// is probed just inside every boundary segment and on a 16 x 16 grid over
/// its box, no probe of either may lie in the other, and their boundaries
/// may not cross where both regions' material meets.
fn regions_apart(ra: &PlanarRegion, rb: &PlanarRegion) -> bool {
    use super::classify_2d::{boundary_eps, distance_to_polygon_boundary, point_in_polygon_2d};
    use brepkit_math::vec::Point2;

    type Region = PlanarRegion;

    // Inside a region clear of its boundary by `margin`.
    let clear_inside = |q: Point2, r: &Region, margin: f64| -> bool {
        let eps = boundary_eps(&r.outer).max(margin);
        point_in_polygon_2d(q, &r.outer)
            && distance_to_polygon_boundary(q, &r.outer) > eps
            && r.holes
                .iter()
                .all(|h| !point_in_polygon_2d(q, h) && distance_to_polygon_boundary(q, h) > eps)
    };
    // Probes clear inside a region: a step inward from each boundary
    // segment's middle (a thin frame round a wide hole has these where a grid
    // has none), past the region's own chord error, then a grid over its box.
    let probes = |r: &Region| -> Vec<Point2> {
        let (lo, hi) = r.outer.iter().fold(
            (
                Point2::new(f64::INFINITY, f64::INFINITY),
                Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
            ),
            |(lo, hi), p| {
                (
                    Point2::new(lo.x().min(p.x()), lo.y().min(p.y())),
                    Point2::new(hi.x().max(p.x()), hi.y().max(p.y())),
                )
            },
        );
        let diag = (hi.x() - lo.x()).hypot(hi.y() - lo.y());
        let reach = (1e-4 * diag).max(2.0 * r.chord_error);
        let mut out = Vec::new();
        for (lp, is_hole) in
            std::iter::once((&r.outer, false)).chain(r.holes.iter().map(|h| (h, true)))
        {
            let n = lp.len();
            let twice_area: f64 = (0..n)
                .map(|i| {
                    lp[i]
                        .x()
                        .madd(lp[(i + 1) % n].y(), -(lp[(i + 1) % n].x() * lp[i].y()))
                })
                .sum();
            // Material lies left of a counter-clockwise outer loop and of a
            // clockwise hole.
            let left = (twice_area > 0.0) != is_hole;
            for i in 0..n {
                let (p, q) = (lp[i], lp[(i + 1) % n]);
                let (dx, dy) = (q.x() - p.x(), q.y() - p.y());
                let len = dx.hypot(dy);
                if len < 1e-12 {
                    continue;
                }
                let step = reach / len;
                let (nx, ny) = if left { (-dy, dx) } else { (dy, -dx) };
                let m = Point2::new(
                    nx.madd(step, 0.5 * (p.x() + q.x())),
                    ny.madd(step, 0.5 * (p.y() + q.y())),
                );
                if clear_inside(m, r, 0.0) {
                    out.push(m);
                }
            }
        }
        let f = |k: i32| (f64::from(k) + 0.5) / 16.0;
        out.extend(
            (0..16)
                .flat_map(|i| (0..16).map(move |j| (i, j)))
                .map(|(i, j)| {
                    Point2::new(
                        (hi.x() - lo.x()).madd(f(i), lo.x()),
                        (hi.y() - lo.y()).madd(f(j), lo.y()),
                    )
                })
                .filter(|&q| clear_inside(q, r, 0.0)),
        );
        out
    };
    let bounds = |r: &Region| {
        r.outer.iter().fold(
            (
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ),
            |(x0, y0, x1, y1), p| (x0.min(p.x()), y0.min(p.y()), x1.max(p.x()), y1.max(p.y())),
        )
    };
    let (ba, bb) = (bounds(ra), bounds(rb));
    let (x0, y0, x1, y1) = (
        ba.0.max(bb.0),
        ba.1.max(bb.1),
        ba.2.min(bb.2),
        ba.3.min(bb.3),
    );
    let pad = boundary_eps(&ra.outer).max(boundary_eps(&rb.outer));
    if x0 > x1 + pad || y0 > y1 + pad {
        return true;
    }
    for (from, into) in [(ra, rb), (rb, ra)] {
        let ps = probes(from);
        let margin = 1.5 * into.chord_error;
        if ps.is_empty() || ps.iter().any(|&q| clear_inside(q, into, margin)) {
            return false;
        }
    }
    !boundaries_cross(ra, rb, (x0 - pad, y0 - pad, x1 + pad, y1 + pad), &|q| {
        clear_inside(q, ra, 1.5 * ra.chord_error) && clear_inside(q, rb, 1.5 * rb.chord_error)
    })
}

/// Whether two regions' boundaries cross where both regions' material
/// meets: a proper crossing of two boundary segments inside `window`, beside
/// which one of four points a short step off along the segments lies in
/// both (`in_both`). Two differently sampled copies of one shared arc cross
/// each other back and forth, but their faces lie on opposite sides of it.
/// Segments are bucketed on a 32 x 32 grid over the window.
fn boundaries_cross(
    ra: &PlanarRegion,
    rb: &PlanarRegion,
    (x0, y0, x1, y1): (f64, f64, f64, f64),
    in_both: &dyn Fn(brepkit_math::vec::Point2) -> bool,
) -> bool {
    use brepkit_math::vec::Point2;
    const CELLS: usize = 32;
    let segments = |r: &PlanarRegion| -> Vec<(Point2, Point2)> {
        std::iter::once(&r.outer)
            .chain(r.holes.iter())
            .flat_map(|lp| (0..lp.len()).map(move |i| (lp[i], lp[(i + 1) % lp.len()])))
            .filter(|(p, q)| {
                p.x().max(q.x()) >= x0
                    && p.x().min(q.x()) <= x1
                    && p.y().max(q.y()) >= y0
                    && p.y().min(q.y()) <= y1
            })
            .collect()
    };
    let (sa, sb) = (segments(ra), segments(rb));
    if sa.is_empty() || sb.is_empty() {
        return false;
    }
    let (w, h) = ((x1 - x0).max(1e-12), (y1 - y0).max(1e-12));
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let cell = |x: f64, y: f64| -> (usize, usize) {
        let cx = (((x - x0) / w) * CELLS as f64).clamp(0.0, (CELLS - 1) as f64) as usize;
        let cy = (((y - y0) / h) * CELLS as f64).clamp(0.0, (CELLS - 1) as f64) as usize;
        (cx, cy)
    };
    let mut grid: Vec<Vec<usize>> = vec![Vec::new(); CELLS * CELLS];
    for (k, (p, q)) in sb.iter().enumerate() {
        let (a, b) = (
            cell(p.x().min(q.x()), p.y().min(q.y())),
            cell(p.x().max(q.x()), p.y().max(q.y())),
        );
        for cx in a.0..=b.0 {
            for cy in a.1..=b.1 {
                grid[cy * CELLS + cx].push(k);
            }
        }
    }
    let side = |a: Point2, b: Point2, c: Point2| {
        (b.x() - a.x()).madd(c.y() - a.y(), -((b.y() - a.y()) * (c.x() - a.x())))
    };
    let mut seen: Vec<usize> = Vec::new();
    for &(p, q) in &sa {
        let (a, b) = (
            cell(p.x().min(q.x()), p.y().min(q.y())),
            cell(p.x().max(q.x()), p.y().max(q.y())),
        );
        seen.clear();
        for cx in a.0..=b.0 {
            for cy in a.1..=b.1 {
                seen.extend_from_slice(&grid[cy * CELLS + cx]);
            }
        }
        seen.sort_unstable();
        seen.dedup();
        for &k in &seen {
            let (u, v) = sb[k];
            let (d1, d2, d3, d4) = (side(p, q, u), side(p, q, v), side(u, v, p), side(u, v, q));
            if !(d1 * d2 < 0.0 && d3 * d4 < 0.0) {
                continue;
            }
            let t = d3 / (d3 - d4);
            let x = Point2::new(
                (q.x() - p.x()).madd(t, p.x()),
                (q.y() - p.y()).madd(t, p.y()),
            );
            let unit = |a: Point2, b: Point2| {
                let (dx, dy) = (b.x() - a.x(), b.y() - a.y());
                let l = dx.hypot(dy).max(1e-300);
                (dx / l, dy / l)
            };
            let ((ax, ay), (bx, by)) = (unit(p, q), unit(u, v));
            let step = 1e-4 * w.hypot(h);
            for (sa_, sb_) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                let m = Point2::new(
                    (sa_ * ax + sb_ * bx).madd(step, x.x()),
                    (sa_ * ay + sb_ * by).madd(step, x.y()),
                );
                if in_both(m) {
                    return true;
                }
            }
        }
    }
    false
}

/// Whether a planar sub-face's interior lies OUTSIDE the opposite-rank
/// representative's material region (outside its outer polygon or inside one
/// of its holes). Such a member is not annihilated by the coincident overlap
/// and must not be demoted to a within-rank duplicate. Conservative: any
/// failure to build the polygons or find an interior point returns `false`
/// (historical demotion behavior).
fn planar_member_uncovered_by_opposite(
    topo: &Topology,
    sub_faces: &[SubFace],
    idx: usize,
    opp_idx: usize,
) -> bool {
    let trace = std::env::var("BK_SD").is_ok();
    let Some(ip) = sub_faces[idx].interior_point else {
        if trace {
            log::debug!(
                "SD uncovered? {:?}: no interior point",
                sub_faces[idx].face_id
            );
        }
        return false;
    };
    let Ok(face) = topo.face(sub_faces[idx].face_id) else {
        return false;
    };
    if !matches!(face.surface(), FaceSurface::Plane { .. }) {
        return false;
    }
    let polys = crate::classifier::planar_face_polygons(topo, sub_faces[opp_idx].face_id);
    let Ok(Some((opp_outer, opp_holes, opp_normal))) = polys else {
        if trace {
            log::debug!(
                "SD uncovered? {:?}: opposite {:?} polygons unavailable",
                sub_faces[idx].face_id,
                sub_faces[opp_idx].face_id
            );
        }
        return false;
    };
    let covered =
        crate::classifier::point_in_planar_region(ip, &opp_outer, &opp_holes, &opp_normal);
    if trace {
        log::debug!(
            "SD uncovered? {:?} ip=({:.3},{:.3},{:.3}) vs {:?} (holes={}): covered={covered}",
            sub_faces[idx].face_id,
            ip.x(),
            ip.y(),
            ip.z(),
            sub_faces[opp_idx].face_id,
            opp_holes.len()
        );
    }
    !covered
}

/// A planar sub-face's wires sampled for [`planar_faces_overlap`]: its outer
/// wire, then each inner wire.
struct PlanarSamples {
    outer: Vec<brepkit_math::vec::Point3>,
    holes: Vec<Vec<brepkit_math::vec::Point3>>,
}

/// Sample a wire into several points along each edge's curve, not just the
/// start vertex. A closed wire built from a single circular edge (a circular
/// hole left by an earlier cut) has one start vertex, so a vertex-only polygon
/// collapses to a single point and the hole containment test silently treats
/// the hole as absent, letting a coincident coplanar face be wrongly cancelled
/// through the hole.
fn sample_sd_wire(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
) -> Vec<brepkit_math::vec::Point3> {
    let mut pts = Vec::new();
    let Ok(wire) = topo.wire(wire_id) else {
        return pts;
    };
    for oe in wire.edges() {
        let Ok(edge) = topo.edge(oe.edge()) else {
            continue;
        };
        let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
            continue;
        };
        let (sp, ep) = (sv.point(), ev.point());
        // Sample the edge's NATIVE arc (counter-clockwise in the circle's
        // own parameter from stored start to end): a rim split at two
        // paves leaves a major-arc piece (a disc's 276 degree remainder
        // beside a flush slot bar), and the shorter-arc evaluator traced
        // its short complement, so the remainder's polygon became the
        // bar's rectangle, the remainder paired with the bar's overlap
        // piece and the real overlap piece was dropped as an unpaired
        // On face.
        super::pcurve_compute::sample_edge_uniform_native(
            edge.curve(),
            sp,
            ep,
            sd_edge_samples(edge.curve(), sp, ep),
            oe.is_forward(),
            &mut pts,
        );
    }
    pts
}

fn planar_samples(topo: &Topology, face_id: brepkit_topology::face::FaceId) -> PlanarSamples {
    let Ok(face) = topo.face(face_id) else {
        return PlanarSamples {
            outer: Vec::new(),
            holes: Vec::new(),
        };
    };
    PlanarSamples {
        outer: sample_sd_wire(topo, face.outer_wire()),
        holes: face
            .inner_wires()
            .iter()
            .map(|&w| sample_sd_wire(topo, w))
            .collect(),
    }
}

/// Planar faces' wire samples, computed once per sub-face: a coplanar
/// lattice or mesh puts hundreds of thousands of candidate pairs through
/// [`planar_faces_overlap`], each of which would otherwise resample both.
struct PlanarSampleCache(Vec<std::cell::OnceCell<PlanarSamples>>);

impl PlanarSampleCache {
    fn new(n: usize) -> Self {
        Self((0..n).map(|_| std::cell::OnceCell::new()).collect())
    }

    fn get(&self, topo: &Topology, sub_faces: &[SubFace], idx: usize) -> &PlanarSamples {
        self.0[idx].get_or_init(|| planar_samples(topo, sub_faces[idx].face_id))
    }
}

fn planar_faces_overlap(
    topo: &Topology,
    sub_faces: &[SubFace],
    samples: &PlanarSampleCache,
    i: usize,
    j: usize,
    tol: Tolerance,
) -> bool {
    let Ok(face_i) = topo.face(sub_faces[i].face_id) else {
        return false;
    };
    let Ok(face_j) = topo.face(sub_faces[j].face_id) else {
        return false;
    };
    let FaceSurface::Plane {
        normal: normal_i, ..
    } = *face_i.surface()
    else {
        return false;
    };

    let (samples_i, samples_j) = (
        samples.get(topo, sub_faces, i),
        samples.get(topo, sub_faces, j),
    );
    let (pts_i, pts_j) = (&samples_i.outer, &samples_j.outer);
    if pts_i.len() < 3 || pts_j.len() < 3 {
        return false;
    }
    let frame = super::plane_frame::PlaneFrame::from_plane_face(normal_i, pts_i);
    let poly_i: Vec<_> = pts_i.iter().map(|&p| frame.project(p)).collect();
    let poly_j: Vec<_> = pts_j.iter().map(|&p| frame.project(p)).collect();
    if convex_outlines_apart(&poly_i, &poly_j, tol.linear) {
        return false;
    }

    // Passthrough faces arrive without a pre-computed interior point;
    // derive one from the projected outer polygon so coincident-outline
    // pairs (split disc vs. unsplit opposing cap) are still testable.
    let p_i_2d = sub_faces[i].interior_point.map_or_else(
        || super::classify_2d::sample_interior_point(&poly_i),
        |p| frame.project(p),
    );
    let p_j_2d = sub_faces[j].interior_point.map_or_else(
        || super::classify_2d::sample_interior_point(&poly_j),
        |p| frame.project(p),
    );

    // Strict containment: every vertex of `verts` lies inside `poly` by the
    // ray-cast test, no boundary tolerance.
    let all_inside_strict =
        |verts: &[brepkit_math::vec::Point2], poly: &[brepkit_math::vec::Point2]| -> bool {
            verts
                .iter()
                .all(|&v| super::classify_2d::point_in_polygon_2d(v, poly))
        };

    // Boundary-tolerant containment: a coincident-outline pair (e.g. a
    // section-loop disc vs. the opposing solid's cap with differently split
    // boundary edges) has every vertex exactly ON the container's polygon,
    // where the strict ray-cast is unpredictable.
    let all_inside_tol =
        |verts: &[brepkit_math::vec::Point2], poly: &[brepkit_math::vec::Point2]| -> bool {
            let boundary_eps = super::classify_2d::boundary_eps(poly);
            verts.iter().all(|&v| {
                super::classify_2d::point_in_polygon_2d(v, poly)
                    || super::classify_2d::distance_to_polygon_boundary(v, poly) <= boundary_eps
            })
        };

    // Two coplanar faces that tile disjoint side-by-side regions share a
    // boundary segment, so every vertex of one lands ON the other's polygon
    // and `all_inside_tol` reports a false containment in a single direction.
    // A genuine coincident-outline pair (the case boundary tolerance exists
    // for) instead has BOTH faces' interior points mutually inside, because
    // the outlines coincide. Require that mutual containment before trusting
    // a boundary-tolerant match; strict containment needs no such guard.
    let ip_i_in_j = super::classify_2d::point_in_polygon_2d(p_i_2d, &poly_j);
    let ip_j_in_i = super::classify_2d::point_in_polygon_2d(p_j_2d, &poly_i);
    let outlines_coincide = ip_i_in_j && ip_j_in_i;
    let all_inside =
        |verts: &[brepkit_math::vec::Point2], poly: &[brepkit_math::vec::Point2]| -> bool {
            all_inside_strict(verts, poly) || (outlines_coincide && all_inside_tol(verts, poly))
        };

    // A point landing inside one of the container's inner wires sits in a
    // hole, not on the face — e.g. a frame face whose hole exactly hosts
    // the candidate. Containment through a hole is not overlap.
    let in_hole = |p: brepkit_math::vec::Point2, face: &PlanarSamples| -> bool {
        face.holes.iter().any(|pts| {
            if pts.len() < 3 {
                return false;
            }
            let poly: Vec<_> = pts.iter().map(|&q| frame.project(q)).collect();
            super::classify_2d::point_in_polygon_2d(p, &poly)
        })
    };

    // A single interior sample can miss the hole for a non-convex candidate
    // straddling a hole boundary: the sample may land on solid material while
    // the candidate's footprint actually sits entirely over the container's
    // holes. As an additional (not replacement) suppressor, also reject when
    // EVERY sampled point of the candidate that lies inside the container's
    // outer boundary falls inside one of the container's holes. This keeps
    // the common case (interior sample alone) identical and only fires extra
    // for footprints fully over holes.
    let footprint_in_holes = |sample: brepkit_math::vec::Point2,
                              verts: &[brepkit_math::vec::Point2],
                              outer: &[brepkit_math::vec::Point2],
                              face: &PlanarSamples|
     -> bool {
        if face.holes.is_empty() {
            return false;
        }
        std::iter::once(sample)
            .chain(verts.iter().copied())
            .filter(|&p| super::classify_2d::point_in_polygon_2d(p, outer))
            .all(|p| in_hole(p, face))
    };

    // i fully contained in j: every vertex of i (plus its interior sample)
    // is inside j's polygon.
    if ip_i_in_j
        && all_inside(&poly_i, &poly_j)
        && !in_hole(p_i_2d, samples_j)
        && !footprint_in_holes(p_i_2d, &poly_i, &poly_j, samples_j)
    {
        return true;
    }
    // j fully contained in i.
    if ip_j_in_i
        && all_inside(&poly_j, &poly_i)
        && !in_hole(p_j_2d, samples_i)
        && !footprint_in_holes(p_j_2d, &poly_j, &poly_i, samples_i)
    {
        return true;
    }

    // Partial overlap. Two coplanar faces can share a genuine 2D area without
    // either being fully contained in the other — e.g. a faceted scoop ramp's
    // staircase-shaped wall sub-face lying against a rectangular ramp side
    // facet. Full-containment misses these; the result is a coincident face
    // pair that survives the boolean and goes non-manifold.
    //
    // Detect it by the intersection AREA of the projected polygons. A positive
    // intersection area means real overlap; faces that merely tile side-by-side
    // (sharing only a boundary segment) have zero intersection area, so this
    // does not reintroduce the side-by-side false positive the containment
    // guards above defend against. Require the overlap to cover a meaningful
    // fraction of the smaller face so a sliver of numerical overlap along a
    // shared edge does not pair disjoint faces.
    if face_j.inner_wires().is_empty() && face_i.inner_wires().is_empty() {
        let area_i = super::classify_2d::signed_area_2d(&poly_i).abs();
        let area_j = super::classify_2d::signed_area_2d(&poly_j).abs();
        let smaller = area_i.min(area_j);
        // The polygon intersection is contained in the overlap of the two 2D
        // bounding boxes, so `area(poly∩poly) ≤ area(bbox∩bbox)`. The exact
        // (and costly) polygon clip can only clear the 50%-of-smaller threshold
        // below when the box overlap already does — so gate the clip on the
        // cheap box test. This skips the clip for the common touching /
        // side-by-side coplanar pairs (e.g. stacked wall-piece bands) without
        // changing the result. `smaller`/`overlap` are areas, so the degenerate
        // guard compares against the squared linear tolerance.
        if smaller > tol.linear_sq() && bbox2d_overlap_area(&poly_i, &poly_j) > smaller * 0.5 {
            crate::perf::bump_sd_poly_clip();
            let inter = brepkit_math::polygon_boolean::polygon_boolean(
                &poly_i,
                &poly_j,
                brepkit_math::polygon_boolean::BooleanOp::Intersection,
                tol.linear,
            );
            if std::env::var("BK_SD_AREA").is_ok() {
                log::debug!(
                    "SD area {:?}x{:?}: area_i={area_i:.3} area_j={area_j:.3} inter={:.3} thresh={:.3}",
                    sub_faces[i].face_id,
                    sub_faces[j].face_id,
                    inter.area().abs(),
                    smaller * 0.5
                );
            }
            if inter.area().abs() > smaller * 0.5 {
                return true;
            }
        }
    }
    false
}

/// Whether two convex outlines provably share no area that
/// [`planar_faces_overlap`] would count: an edge of either separates them to
/// within `tol`, each spans more than `tol` across it (so neither can lie
/// inside the other), and the band they can share is under half the smaller
/// area. Adjacent coplanar triangles of a meshed solid, which only touch
/// along an edge, are the common case.
fn convex_outlines_apart(
    a: &[brepkit_math::vec::Point2],
    b: &[brepkit_math::vec::Point2],
    tol: f64,
) -> bool {
    use brepkit_math::vec::Point2;
    // The outlines carry every edge sampled at several points, so straight
    // edges arrive as runs of collinear points; keep only the corners. A
    // point counts as collinear only within `slack` of its neighbours' line
    // in LINEAR distance (an angular cutoff can drop a real apex on a long
    // edge), and the separation below allows for that slack on both sides.
    let slack = tol * 1e-3;
    let corners = |poly: &[Point2]| -> Vec<Point2> {
        let n = poly.len();
        (0..n)
            .filter(|&k| {
                let (p, q, r) = (poly[(k + n - 1) % n], poly[k], poly[(k + 1) % n]);
                let (u, w) = (r - p, q - p);
                let len = u.length();
                len <= slack || u.x().madd(w.y(), -(u.y() * w.x())).abs() > slack * len
            })
            .map(|k| poly[k])
            .collect()
    };
    let (a, b) = (corners(a), corners(b));
    let convex = |poly: &[Point2]| -> bool {
        let n = poly.len();
        n >= 3
            && (0..n)
                .map(|k| {
                    let (p, q, r) = (poly[k], poly[(k + 1) % n], poly[(k + 2) % n]);
                    let cross =
                        (q.x() - p.x()).madd(r.y() - q.y(), -((q.y() - p.y()) * (r.x() - q.x())));
                    cross > 0.0
                })
                .try_fold(None, |turn: Option<bool>, left| {
                    (turn.is_none() || turn == Some(left)).then_some(Some(left))
                })
                .is_some()
    };
    if !convex(&a) || !convex(&b) {
        return false;
    }
    let (a, b) = (a.as_slice(), b.as_slice());
    let area = |poly: &[Point2]| super::classify_2d::signed_area_2d(poly).abs();
    let smaller = area(a).min(area(b));
    let diameter = |poly: &[Point2]| {
        poly.iter()
            .flat_map(|p| poly.iter().map(move |q| (*p - *q).length()))
            .fold(0.0_f64, f64::max)
    };
    let reach = diameter(a).max(diameter(b));
    let range = |poly: &[Point2], ax: f64, ay: f64| {
        poly.iter().fold((f64::MAX, f64::MIN), |(lo, hi), p| {
            let d = p.x().madd(ax, p.y() * ay);
            (lo.min(d), hi.max(d))
        })
    };
    for poly in [a, b] {
        let n = poly.len();
        for k in 0..n {
            let (p, q) = (poly[k], poly[(k + 1) % n]);
            let (ex, ey) = (q.x() - p.x(), q.y() - p.y());
            let len = ex.hypot(ey);
            if len <= tol {
                continue;
            }
            let (ax, ay) = (-ey / len, ex / len);
            let (alo, ahi) = range(a, ax, ay);
            let (blo, bhi) = range(b, ax, ay);
            let shared = ahi.min(bhi) - alo.max(blo);
            if shared + 2.0 * slack <= tol
                && ahi - alo > tol
                && bhi - blo > tol
                && shared.max(0.0) * reach < 0.5 * smaller
            {
                return true;
            }
        }
    }
    false
}

/// Area of the overlap of two 2D point sets' axis-aligned bounding boxes.
///
/// A conservative (over-)estimate of the polygons' intersection area: the
/// intersection lies inside both boxes, so its area never exceeds this. Used to
/// skip the exact polygon clip when no meaningful overlap is possible.
fn bbox2d_overlap_area(a: &[brepkit_math::vec::Point2], b: &[brepkit_math::vec::Point2]) -> f64 {
    let bounds = |poly: &[brepkit_math::vec::Point2]| {
        let (mut lo_x, mut lo_y) = (f64::MAX, f64::MAX);
        let (mut hi_x, mut hi_y) = (f64::MIN, f64::MIN);
        for p in poly {
            lo_x = lo_x.min(p.x());
            lo_y = lo_y.min(p.y());
            hi_x = hi_x.max(p.x());
            hi_y = hi_y.max(p.y());
        }
        (lo_x, lo_y, hi_x, hi_y)
    };
    let (alx, aly, ahx, ahy) = bounds(a);
    let (blx, bly, bhx, bhy) = bounds(b);
    let ox = (ahx.min(bhx) - alx.max(blx)).max(0.0);
    let oy = (ahy.min(bhy) - aly.max(bly)).max(0.0);
    ox * oy
}

/// Approximate projected outer-wire area of a planar sub-face, in its own
/// plane.
///
/// Returns `None` for non-planar faces or faces whose outer wire samples to
/// fewer than three points. The area is an approximation: each edge is sampled
/// at [`sd_edge_samples`] points (so arc boundaries contribute their swept
/// area, matching [`planar_faces_overlap`]), then the projected polygon's
/// signed area is taken — a finer arc is under-counted by the chord polygon.
///
/// Used only to order the two faces of a geometric-overlap SD pair (see
/// [`SameDomainPair::representative`]). The two faces always share a plane, so
/// the same under-counting applies to both and their relative order is stable;
/// the absolute area is never compared against a tolerance.
fn planar_face_area(topo: &Topology, face_id: FaceId) -> Option<f64> {
    let face = topo.face(face_id).ok()?;
    let FaceSurface::Plane { normal, .. } = *face.surface() else {
        return None;
    };
    let wire = topo.wire(face.outer_wire()).ok()?;
    let mut pts: Vec<brepkit_math::vec::Point3> =
        Vec::with_capacity(wire.edges().len() * SD_EDGE_SAMPLES);
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let sv = topo.vertex(edge.start()).ok()?;
        let ev = topo.vertex(edge.end()).ok()?;
        let (sp, ep) = (sv.point(), ev.point());
        // Sample each edge so arc boundaries contribute their true swept area,
        // mirroring `planar_faces_overlap`'s native-arc sampling.
        super::pcurve_compute::sample_edge_uniform_native(
            edge.curve(),
            sp,
            ep,
            sd_edge_samples(edge.curve(), sp, ep),
            oe.is_forward(),
            &mut pts,
        );
    }
    if pts.len() < 3 {
        return None;
    }
    let frame = super::plane_frame::PlaneFrame::from_plane_face(normal, &pts);
    let poly: Vec<_> = pts.iter().map(|&p| frame.project(p)).collect();
    Some(super::classify_2d::signed_area_2d(&poly).abs())
}

/// Sample a cylinder/cone sub-face's outer wire into 3D points, [`SD_EDGE_SAMPLES`]
/// per edge.
///
/// Returns `None` for non-(cylinder/cone) faces or wires that sample to fewer
/// than three points. Mirrors [`planar_faces_overlap`]'s native-arc edge
/// sampling so arc boundaries contribute their true swept extent. The raw 3D
/// points (not parameters) are returned so [`analytic_faces_overlap`] can
/// project BOTH faces through a single shared reference surface — projecting
/// each face through its own surface would reference the axial coordinate to a
/// different origin and falsely align disjoint z-bands.
fn wire_points_3d(topo: &Topology, face_id: FaceId) -> Option<Vec<brepkit_math::vec::Point3>> {
    let face = topo.face(face_id).ok()?;
    if !matches!(
        face.surface(),
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_)
    ) {
        return None;
    }
    let wire = topo.wire(face.outer_wire()).ok()?;
    let mut pts = Vec::with_capacity(wire.edges().len() * SD_EDGE_SAMPLES);
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let sv = topo.vertex(edge.start()).ok()?;
        let ev = topo.vertex(edge.end()).ok()?;
        let (sp, ep) = (sv.point(), ev.point());
        super::pcurve_compute::sample_edge_uniform_native(
            edge.curve(),
            sp,
            ep,
            SD_EDGE_SAMPLES,
            oe.is_forward(),
            &mut pts,
        );
    }
    if pts.len() < 3 {
        return None;
    }
    Some(pts)
}

/// Project 3D points into the `(θ, axial)` parameter space of `surface`
/// (cylinder or cone), returning the `(θ, axial)` samples and the arc-length
/// scale radius.
///
/// `θ` is the raw angular parameter (radians, not yet seam-unwrapped); `axial`
/// is `v` along the surface's own axis from its origin/apex. Because both faces
/// of a candidate pair are projected through the SAME `surface`, the axial
/// reference is shared and the parameter spaces are directly comparable. The
/// returned `radius` scales `θ` into arc length so the 2D tests operate in mm;
/// for a cone it is the radius at the samples' mid-axial coordinate.
fn project_points_through_surface(
    surface: &FaceSurface,
    pts: &[brepkit_math::vec::Point3],
) -> Option<(Vec<(f64, f64)>, f64)> {
    let samples: Vec<(f64, f64)> = match surface {
        FaceSurface::Cylinder(c) => pts.iter().map(|&p| c.project_point(p)).collect(),
        FaceSurface::Cone(c) => pts.iter().map(|&p| c.project_point(p)).collect(),
        _ => return None,
    };
    if samples.len() < 3 {
        return None;
    }
    let radius = match surface {
        FaceSurface::Cylinder(c) => c.radius(),
        FaceSurface::Cone(c) => {
            let v_min = samples
                .iter()
                .map(|&(_, v)| v)
                .fold(f64::INFINITY, f64::min);
            let v_max = samples
                .iter()
                .map(|&(_, v)| v)
                .fold(f64::NEG_INFINITY, f64::max);
            // `radius_at` is signed: it returns a negative value when the
            // cone's axis points apex→base and the patch sits on the negative
            // side. Only the magnitude scales θ into arc length (the
            // tessellation path takes `.abs()` for the same reason).
            c.radius_at(0.5 * (v_min + v_max)).abs()
        }
        _ => return None,
    };
    // A degenerate (apex-touching) cone band has ~zero radius; the arc-length
    // scaling would collapse θ and make the 2D test meaningless.
    if radius <= 0.0 {
        return None;
    }
    Some((samples, radius))
}

/// Whether two coaxial cylinder or cone faces of one surface share no area,
/// read in the first face's parameters: angle as arc length at its radius
/// against the axial coordinate, every other loop moved by the whole turn
/// that best aligns it with the first face's outline. `false` for any other
/// surface, a patch spanning about a whole turn, or an outline that cannot
/// be read, which keeps the member a duplicate.
fn analytic_regions_apart(topo: &Topology, a: FaceId, b: FaceId, tol: Tolerance) -> bool {
    use brepkit_math::vec::Point2;
    use std::f64::consts::TAU;

    let Ok(surface) = topo.face(a).map(|f| f.surface().clone()) else {
        return false;
    };
    let (Some(sa), Some(sb)) = (face_loop_samples(topo, a), face_loop_samples(topo, b)) else {
        return false;
    };
    let Some((first, radius)) = project_points_through_surface(&surface, &sa.0) else {
        return false;
    };
    let reference = unwrap_angles(&first);
    let span = |pts: &[(f64, f64)]| {
        pts.iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(u, _)| {
                (lo.min(u), hi.max(u))
            })
    };
    let (r_lo, r_hi) = span(&reference);
    if r_hi - r_lo >= TAU - tol.angular {
        return false;
    }
    let develop = |pts: &[brepkit_math::vec::Point3]| -> Option<Vec<Point2>> {
        let (raw, _) = project_points_through_surface(&surface, pts)?;
        let loop_uv = unwrap_angles(&raw);
        let (lo, hi) = span(&loop_uv);
        if hi - lo >= TAU - tol.angular {
            return None;
        }
        let shift = [-TAU, 0.0, TAU]
            .into_iter()
            .max_by(|x, y| {
                let overlap = |d: f64| (hi + d).min(r_hi) - (lo + d).max(r_lo);
                overlap(*x).total_cmp(&overlap(*y))
            })
            .unwrap_or(0.0);
        Some(
            loop_uv
                .iter()
                .map(|&(u, axial)| Point2::new((u + shift) * radius, axial))
                .collect(),
        )
    };
    let region = |(outer, holes, chord_error): &(
        Vec<brepkit_math::vec::Point3>,
        Vec<Vec<brepkit_math::vec::Point3>>,
        f64,
    )|
     -> Option<PlanarRegion> {
        Some(PlanarRegion {
            outer: develop(outer)?,
            holes: holes
                .iter()
                .filter(|h| h.len() >= 3)
                .map(|h| develop(h))
                .collect::<Option<Vec<_>>>()?,
            chord_error: *chord_error,
        })
    };
    match (region(&sa), region(&sb)) {
        (Some(ra), Some(rb)) => regions_apart(&ra, &rb),
        _ => false,
    }
}

/// Unwrap a sequence of raw angular samples (each in `[0, 2π)`) into a
/// continuous run by adding the multiple of `2π` to each successive sample that
/// minimizes the step from its predecessor.
///
/// A trimmed cylinder/cone patch spans less than a full turn, so its boundary
/// θ values form a continuous arc once seam-wrapping is removed.
fn unwrap_angles(samples: &[(f64, f64)]) -> Vec<(f64, f64)> {
    use std::f64::consts::TAU;
    debug_assert!(
        !samples.is_empty(),
        "unwrap_angles requires at least one sample (callers guard len >= 3)"
    );
    let mut out = Vec::with_capacity(samples.len());
    let mut prev = samples[0].0;
    out.push(samples[0]);
    for &(u, axial) in &samples[1..] {
        // Add the integer multiple of 2π that brings `u` closest to `prev`
        // (i.e. the step into [-π, π]).
        let uu = u - ((u - prev) / TAU).round() * TAU;
        out.push((uu, axial));
        prev = uu;
    }
    out
}

/// Test whether two cylinder/cone sub-faces on the **same** coaxial surface
/// have overlapping trimmed patches in `(arc-length, axial)` parameter space.
///
/// The caller must have already confirmed the two faces share an infinite
/// surface (via [`surfaces_same_domain`]) — that guarantees a `(θ, axial)`
/// pair maps to the *same* 3D point on both, so a genuine parameter-space
/// overlap is a genuine 3D overlap, with one exception this function guards:
/// the angular seam. Each face's boundary is unwrapped into a continuous θ-arc,
/// then face `j`'s arc is shifted by the multiple of `2π` that maximizes its
/// 1D overlap with face `i`'s arc. Because `P(θ, ·) = P(θ + 2π, ·)` on the
/// surface, that shift is an identity in 3D; it only selects which periodic
/// representative to compare, so two patches on *opposite* sides (no genuine
/// overlap) yield no positive overlap under any shift and are not paired.
///
/// θ is scaled by the surface radius (the patch's mid-axial radius for a cone)
/// so both axes are in mm; the 2D containment / overlap-area tests then mirror
/// [`planar_faces_overlap`] exactly, including its area-fraction guard against
/// pairing faces that merely share a boundary segment.
fn analytic_faces_overlap(
    topo: &Topology,
    sub_faces: &[SubFace],
    i: usize,
    j: usize,
    tol: Tolerance,
) -> bool {
    use std::f64::consts::TAU;

    // Project BOTH faces through face i's surface so the axial coordinate and
    // angular origin share one reference frame. The two faces are coaxial with
    // equal radius (the caller's `surfaces_same_domain` guard), so each face's
    // 3D wire points lie on face i's surface too; projecting them through it is
    // exact. Projecting each face through its OWN surface would reference the
    // axial v to a different origin (e.g. a body cylinder at z=0 vs a lip
    // cylinder at z=13.3) and falsely overlap disjoint z-bands.
    let Ok(ref_surface) = topo.face(sub_faces[i].face_id).map(|f| f.surface().clone()) else {
        return false;
    };
    let Some(pts_i) = wire_points_3d(topo, sub_faces[i].face_id) else {
        return false;
    };
    let Some(pts_j) = wire_points_3d(topo, sub_faces[j].face_id) else {
        return false;
    };
    let Some((samples_i, radius_i)) = project_points_through_surface(&ref_surface, &pts_i) else {
        return false;
    };
    let Some((samples_j, _radius_j)) = project_points_through_surface(&ref_surface, &pts_j) else {
        return false;
    };

    let unwrapped_i = unwrap_angles(&samples_i);
    let unwrapped_j = unwrap_angles(&samples_j);

    let theta_span = |pts: &[(f64, f64)]| -> (f64, f64) {
        let lo = pts.iter().map(|&(u, _)| u).fold(f64::INFINITY, f64::min);
        let hi = pts
            .iter()
            .map(|&(u, _)| u)
            .fold(f64::NEG_INFINITY, f64::max);
        (lo, hi)
    };
    let (i_lo, i_hi) = theta_span(&unwrapped_i);
    let (j_lo, j_hi) = theta_span(&unwrapped_j);

    // A patch spanning (near) a full turn is a closed/seam surface, not the
    // partial corner patches this pass targets; comparing it parametrically is
    // ambiguous. Two whole bands between level rims overlap where their
    // axial intervals do, whatever angle their seams lie at (a tube extruded
    // from a circle against a cup's wall); any other pair is left to
    // edge-set matching.
    let i_whole = (i_hi - i_lo) >= TAU - tol.angular;
    let j_whole = (j_hi - j_lo) >= TAU - tol.angular;
    if i_whole || j_whole {
        if i_whole
            && j_whole
            && let (Some((a0, a1)), Some((b0, b1))) = (
                level_band(topo, sub_faces[i].face_id, &ref_surface, tol),
                level_band(topo, sub_faces[j].face_id, &ref_surface, tol),
            )
        {
            let overlap = a1.min(b1) - a0.max(b0);
            return overlap > tol.linear && overlap > 0.5 * (a1 - a0).min(b1 - b0);
        }
        return false;
    }

    // Shift j's θ-branch by the k·2π that maximizes 1D interval overlap with i.
    // Real trimmed patches span < 2π, so the physically-correct alignment is the
    // one with the largest overlap; when no genuine overlap exists every shift
    // gives a non-positive overlap and the 2D test below sees disjoint polygons.
    let mut best_shift = 0.0_f64;
    let mut best_overlap = f64::NEG_INFINITY;
    for k in -1..=1 {
        let shift = f64::from(k) * TAU;
        let lo = (j_lo + shift).max(i_lo);
        let hi = (j_hi + shift).min(i_hi);
        let overlap = hi - lo;
        if overlap > best_overlap {
            best_overlap = overlap;
            best_shift = shift;
        }
    }

    // Scale θ to arc length (mm) using the (shared) reference radius so the two
    // polygons are metrically consistent.
    let scale = radius_i;
    let to_2d = |&(u, axial): &(f64, f64), shift: f64| {
        brepkit_math::vec::Point2::new((u + shift) * scale, axial)
    };
    let poly_i: Vec<_> = unwrapped_i.iter().map(|s| to_2d(s, 0.0)).collect();
    let poly_j: Vec<_> = unwrapped_j.iter().map(|s| to_2d(s, best_shift)).collect();
    if poly_i.len() < 3 || poly_j.len() < 3 {
        return false;
    }

    let p_i = super::classify_2d::sample_interior_point(&poly_i);
    let p_j = super::classify_2d::sample_interior_point(&poly_j);

    let all_inside_strict =
        |verts: &[brepkit_math::vec::Point2], poly: &[brepkit_math::vec::Point2]| -> bool {
            verts
                .iter()
                .all(|&v| super::classify_2d::point_in_polygon_2d(v, poly))
        };
    let all_inside_tol =
        |verts: &[brepkit_math::vec::Point2], poly: &[brepkit_math::vec::Point2]| -> bool {
            let boundary_eps = super::classify_2d::boundary_eps(poly);
            verts.iter().all(|&v| {
                super::classify_2d::point_in_polygon_2d(v, poly)
                    || super::classify_2d::distance_to_polygon_boundary(v, poly) <= boundary_eps
            })
        };

    let ip_i_in_j = super::classify_2d::point_in_polygon_2d(p_i, &poly_j);
    let ip_j_in_i = super::classify_2d::point_in_polygon_2d(p_j, &poly_i);
    let outlines_coincide = ip_i_in_j && ip_j_in_i;
    let all_inside =
        |verts: &[brepkit_math::vec::Point2], poly: &[brepkit_math::vec::Point2]| -> bool {
            all_inside_strict(verts, poly) || (outlines_coincide && all_inside_tol(verts, poly))
        };

    // i contained in j, or j contained in i — the eighth-in-quarter case.
    if ip_i_in_j && all_inside(&poly_i, &poly_j) {
        return true;
    }
    if ip_j_in_i && all_inside(&poly_j, &poly_i) {
        return true;
    }

    // Partial overlap by intersection area (mirrors the planar path). Faces
    // that merely tile side-by-side share only a boundary segment (zero
    // intersection area) and are not paired; a genuine shared band covers a
    // meaningful fraction of the smaller patch.
    let inter = brepkit_math::polygon_boolean::polygon_boolean(
        &poly_i,
        &poly_j,
        brepkit_math::polygon_boolean::BooleanOp::Intersection,
        tol.linear,
    );
    let overlap_area = inter.area().abs();
    let area_i = super::classify_2d::signed_area_2d(&poly_i).abs();
    let area_j = super::classify_2d::signed_area_2d(&poly_j).abs();
    let smaller = area_i.min(area_j);
    if std::env::var("BK_SD_AREA").is_ok() {
        let span = |poly: &[brepkit_math::vec::Point2]| {
            let (mut ulo, mut uhi, mut vlo, mut vhi) = (
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
            );
            for p in poly {
                ulo = ulo.min(p.x());
                uhi = uhi.max(p.x());
                vlo = vlo.min(p.y());
                vhi = vhi.max(p.y());
            }
            (ulo, uhi, vlo, vhi)
        };
        log::debug!(
            "SD area (analytic) {:?}x{:?}: span_i={:?} span_j={:?} shift={best_shift:.3} ip_i_in_j={ip_i_in_j} ip_j_in_i={ip_j_in_i} inter={overlap_area:.4} area_i={area_i:.3} area_j={area_j:.3}",
            sub_faces[i].face_id,
            sub_faces[j].face_id,
            span(&poly_i),
            span(&poly_j)
        );
    }
    smaller > tol.linear_sq() && overlap_area > smaller * 0.5
}

/// The axial interval of a cylinder or cone face that is a whole band between
/// two level rims, read through `surface`: no holes, every edge either a
/// ruling or a circle level at one of the two ends. `None` for any other
/// face.
fn level_band(
    topo: &Topology,
    face_id: FaceId,
    surface: &FaceSurface,
    tol: Tolerance,
) -> Option<(f64, f64)> {
    use brepkit_topology::edge::EdgeCurve;
    let face = topo.face(face_id).ok()?;
    if !face.inner_wires().is_empty() {
        return None;
    }
    let wire = topo.wire(face.outer_wire()).ok()?;
    let mut levels: Vec<f64> = Vec::new();
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let (sp, ep) = (
            topo.vertex(edge.start()).ok()?.point(),
            topo.vertex(edge.end()).ok()?.point(),
        );
        let mut pts = Vec::new();
        super::pcurve_compute::sample_edge_uniform_native(
            edge.curve(),
            sp,
            ep,
            SD_EDGE_SAMPLES,
            true,
            &mut pts,
        );
        pts.push(ep);
        let (uv, _) = project_points_through_surface(surface, &pts)?;
        let (lo, hi) = uv
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(_, v)| {
                (lo.min(v), hi.max(v))
            });
        // Only a circle can be read level from samples: a NURBS rim could
        // dip between them, and an ellipse on the wall is never level.
        match edge.curve() {
            EdgeCurve::Circle(_) if hi - lo <= tol.linear => levels.push(lo),
            EdgeCurve::Line => {}
            EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => {
                return None;
            }
        }
    }
    let lo = levels.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = levels.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (hi - lo > tol.linear
        && levels
            .iter()
            .all(|&v| (v - lo).abs() <= tol.linear || (v - hi).abs() <= tol.linear))
    .then_some((lo, hi))
}

/// Approximate `(arc-length, axial)` parameter-space area of a cylinder/cone
/// sub-face's outer wire.
///
/// Returns `None` for non-(cylinder/cone) faces or wires that sample to fewer
/// than three points. Used only to order the two faces of a coaxial
/// geometric-overlap SD pair (see [`SameDomainPair::representative`]); both
/// faces share the surface so the same arc-length scaling applies to each and
/// their relative order is stable. The absolute area is never compared against
/// a tolerance.
fn analytic_face_param_area(topo: &Topology, face_id: FaceId) -> Option<f64> {
    let face = topo.face(face_id).ok()?;
    let surface = face.surface().clone();
    let pts = wire_points_3d(topo, face_id)?;
    let (samples, radius) = project_points_through_surface(&surface, &pts)?;
    let unwrapped = unwrap_angles(&samples);
    let poly: Vec<_> = unwrapped
        .iter()
        .map(|&(u, axial)| brepkit_math::vec::Point2::new(u * radius, axial))
        .collect();
    if poly.len() < 3 {
        return None;
    }
    Some(super::classify_2d::signed_area_2d(&poly).abs())
}

/// Outer-wire area used to pick the larger face of a geometric-overlap SD pair,
/// dispatched by surface type: planar area in the face plane, or
/// (arc-length, axial) parameter-space area for cylinder/cone faces.
///
/// Areas are only ever compared between the two faces of one pair, which share
/// a surface, so the (possibly different) projection per surface type is never
/// compared across surfaces.
fn repr_face_area(topo: &Topology, face_id: FaceId) -> Option<f64> {
    let face = topo.face(face_id).ok()?;
    match face.surface() {
        FaceSurface::Plane { .. } => planar_face_area(topo, face_id),
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_) => analytic_face_param_area(topo, face_id),
        _ => None,
    }
}

/// Outer-wire AABB of a sub-face, sampled at [`SD_EDGE_SAMPLES`] points per
/// edge to match the polygons the overlap tests build. Returns `None` when the
/// wire has no usable points.
///
/// Used purely as a broad-phase reject for the geometric-overlap passes: both
/// [`planar_faces_overlap`] and [`analytic_faces_overlap`] can only return
/// `true` when the two faces share real 3D area, which requires their AABBs
/// (expanded by tolerance for boundary-coincident cases) to intersect.
fn face_outer_aabb(topo: &Topology, face_id: FaceId) -> Option<brepkit_math::aabb::Aabb3> {
    brepkit_math::aabb::Aabb3::try_from_points(face_outer_wire_points(topo, face_id))
}

/// Sample a face's outer wire at [`sd_edge_samples`] points per edge, matching
/// the polygons the overlap tests build. Samples `0..n` (not `..=`) so each
/// shared vertex is covered once, by the next edge's `frac=0`.
fn face_outer_wire_points(topo: &Topology, face_id: FaceId) -> Vec<brepkit_math::vec::Point3> {
    let Ok(face) = topo.face(face_id) else {
        return Vec::new();
    };
    let Ok(wire) = topo.wire(face.outer_wire()) else {
        return Vec::new();
    };
    let mut pts: Vec<brepkit_math::vec::Point3> =
        Vec::with_capacity(wire.edges().len() * SD_EDGE_SAMPLES);
    for oe in wire.edges() {
        let Ok(edge) = topo.edge(oe.edge()) else {
            continue;
        };
        let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
            continue;
        };
        super::pcurve_compute::sample_edge_uniform_native(
            edge.curve(),
            sv.point(),
            ev.point(),
            sd_edge_samples(edge.curve(), sv.point(), ev.point()),
            oe.is_forward(),
            &mut pts,
        );
    }
    pts
}

/// Generate the spatially-overlapping candidate pairs among `indices` using a
/// uniform grid over the faces' (tolerance-expanded) AABBs.
///
/// Each face is inserted into every grid cell its expanded AABB touches; any
/// two faces that ever land in the same cell become a candidate pair (emitted
/// once, with `i < j` in original-index order, deduplicated). Faces whose AABBs
/// never share a cell cannot overlap, so they are never tested — turning the
/// former all-pairs O(n²) scan into O(n + candidate pairs). The pair set is a
/// superset of the truly-overlapping pairs; the caller still runs the exact
/// `*_faces_overlap` test on each.
fn overlap_candidate_pairs(
    aabbs: &[(usize, brepkit_math::aabb::Aabb3)],
    margin: f64,
) -> Vec<(usize, usize)> {
    if aabbs.len() < 2 {
        return Vec::new();
    }
    // Cell size: the cube root of the per-face AABB volume budget across the
    // populated region, never below the average face extent, so a face spans a
    // bounded number of cells.
    let mut union = aabbs[0].1;
    let mut ext_sum = 0.0_f64;
    for &(_, bb) in aabbs {
        union = union.union(bb);
        let e = bb.max - bb.min;
        ext_sum += e.x().abs().max(e.y().abs()).max(e.z().abs());
    }
    #[allow(clippy::cast_precision_loss)]
    let avg_ext = ext_sum / aabbs.len() as f64;
    let span = {
        let e = union.max - union.min;
        e.x().abs().max(e.y().abs()).max(e.z().abs())
    };
    #[allow(clippy::cast_precision_loss)]
    let n = aabbs.len() as f64;
    let cell = avg_ext
        .max(span / n.cbrt().max(1.0))
        .max(margin)
        .max(f64::MIN_POSITIVE);
    let inv = 1.0 / cell;
    let cell_of = |c: f64| (c * inv).floor() as i64;

    let mut buckets: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    let mut pairs: HashSet<(usize, usize)> = HashSet::new();
    // A face whose expanded AABB spans more cells than this would cost O(cells)
    // to grid (a broad wall patch among many tiny facets); above it, AABB-test
    // the face against all faces directly instead — mirrors PointGrid's guard.
    let cell_budget = i64::try_from(aabbs.len())
        .unwrap_or(i64::MAX)
        .saturating_mul(4)
        .max(64);
    for &(idx, bb) in aabbs {
        let e = bb.expanded(margin);
        let (lo, hi) = (e.min, e.max);
        let (cx0, cx1) = (cell_of(lo.x()), cell_of(hi.x()));
        let (cy0, cy1) = (cell_of(lo.y()), cell_of(hi.y()));
        let (cz0, cz1) = (cell_of(lo.z()), cell_of(hi.z()));
        let cells = cx1
            .saturating_sub(cx0)
            .saturating_add(1)
            .saturating_mul(cy1.saturating_sub(cy0).saturating_add(1))
            .saturating_mul(cz1.saturating_sub(cz0).saturating_add(1));
        if cells > cell_budget {
            // Candidate set stays a superset of true overlaps (the narrow phase
            // filters and pairs are sorted before union-find), so the same-domain
            // result is unchanged — only the cost path differs.
            for &(jdx, jbb) in aabbs {
                if jdx != idx && e.intersects(jbb.expanded(margin)) {
                    let (a, b) = if jdx < idx { (jdx, idx) } else { (idx, jdx) };
                    pairs.insert((a, b));
                }
            }
            continue;
        }
        for cx in cx0..=cx1 {
            for cy in cy0..=cy1 {
                for cz in cz0..=cz1 {
                    let bucket = buckets.entry((cx, cy, cz)).or_default();
                    for &other in bucket.iter() {
                        let (a, b) = if other < idx {
                            (other, idx)
                        } else {
                            (idx, other)
                        };
                        if a != b {
                            pairs.insert((a, b));
                        }
                    }
                    bucket.push(idx);
                }
            }
        }
    }
    let mut out: Vec<(usize, usize)> = pairs.into_iter().collect();
    // Deterministic order so union-find sequencing (and thus representative
    // selection) is reproducible regardless of HashSet iteration order.
    out.sort_unstable();
    out
}

/// Quantize a 3D point to integer grid coordinates.
///
/// Returns the collision-free `(i64, i64, i64)` triple directly.
fn quantize_point(p: brepkit_math::vec::Point3, scale: f64) -> QVert {
    (
        (p.x() * scale).round() as i64,
        (p.y() * scale).round() as i64,
        (p.z() * scale).round() as i64,
    )
}

/// Simple union-find (disjoint set) with path compression and union by rank.
struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, x: usize) -> usize {
        if self.parent[x] != x {
            self.parent[x] = self.find(self.parent[x]);
        }
        self.parent[x]
    }

    fn union(&mut self, x: usize, y: usize) {
        let rx = self.find(x);
        let ry = self.find(y);
        if rx == ry {
            return;
        }
        match self.rank[rx].cmp(&self.rank[ry]) {
            std::cmp::Ordering::Less => self.parent[rx] = ry,
            std::cmp::Ordering::Greater => self.parent[ry] = rx,
            std::cmp::Ordering::Equal => {
                self.parent[ry] = rx;
                self.rank[rx] += 1;
            }
        }
    }
}

/// Whether a surface is planar (the planar SD passes have their own geometric
/// containment tests, so the curved-region guard only applies to non-planes).
fn planar(surf: &FaceSurface) -> bool {
    matches!(surf, FaceSurface::Plane { .. })
}

/// Whether two faces of one closed surface (a sphere or torus) whose outer
/// wires share their edges lie on opposite sides of that boundary: a closed
/// curve there bounds two regions, and faces oriented alike traverse their
/// common boundary the same way when they cover one region and oppositely
/// when they cover the two (a sphere's hemispheres on the equator, one of
/// them untouched and so without an interior sample).
fn complementary_regions_of_closed_surface(
    topo: &Topology,
    arena: &GfaArena,
    face_i: FaceId,
    face_j: FaceId,
    scale: f64,
    same_orientation: bool,
) -> bool {
    let (Ok(fi), Ok(fj)) = (topo.face(face_i), topo.face(face_j)) else {
        return false;
    };
    if !matches!(fi.surface(), FaceSurface::Sphere(_) | FaceSurface::Torus(_)) {
        return false;
    }
    // Each edge as the wire runs it: its ends, and the points a quarter and
    // three quarters of the way along. An edge that closes on one vertex (a
    // whole circle) has one end, so only those points tell its way round.
    let traversal = |face: &brepkit_topology::face::Face| -> Option<Vec<[QVert; 4]>> {
        let wire = topo.wire(face.outer_wire()).ok()?;
        wire.edges()
            .iter()
            .map(|oe| {
                let edge = topo.edge(oe.edge()).ok()?;
                let start = topo
                    .vertex(arena.resolve_vertex(edge.start()))
                    .ok()?
                    .point();
                let end = topo.vertex(arena.resolve_vertex(edge.end())).ok()?.point();
                let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
                let along = |f: f64| {
                    let f = if oe.is_forward() { f } else { 1.0 - f };
                    let p = edge
                        .curve()
                        .evaluate_with_endpoints((t1 - t0).madd(f, t0), start, end);
                    quantize_point(p, scale / 100.0)
                };
                let (from, to) = if oe.is_forward() {
                    (start, end)
                } else {
                    (end, start)
                };
                Some([
                    quantize_point(from, scale),
                    along(0.25),
                    along(0.75),
                    quantize_point(to, scale),
                ])
            })
            .collect()
    };
    let (Some(ti), Some(tj)) = (traversal(fi), traversal(fj)) else {
        return false;
    };
    let Some(&[from, ahead, behind, to]) = ti
        .iter()
        .find(|[from, .., to]| from != to)
        .or_else(|| ti.first())
    else {
        return false;
    };
    let same_way = tj
        .iter()
        .any(|&[f, a, _, t]| (f, t) == (from, to) && (from != to || a == ahead));
    let opposite_way = tj
        .iter()
        .any(|&[f, a, _, t]| (f, t) == (to, from) && (from != to || a == behind));
    if same_way == opposite_way {
        return false;
    }
    same_way != same_orientation
}

/// Whether two curved sub-faces of the same underlying surface, paired by a
/// shared outer-wire edge set, actually cover DIFFERENT regions of that
/// surface (so they are glued neighbours, not coincident duplicates).
///
/// The discriminator is their precomputed interior sample: a genuine
/// same-domain duplicate is coincident (identical region → coincident
/// interior), whereas the two hemisphere bands of a bored sphere share the
/// equator boundary yet have interiors on opposite halves. Returns `false`
/// (defer to the edge-set union) when either interior is unavailable, keeping
/// the conservative pre-existing behaviour.
fn distinct_curved_regions(sub_faces: &[SubFace], i: usize, j: usize, tol: Tolerance) -> bool {
    match (sub_faces[i].interior_point, sub_faces[j].interior_point) {
        (Some(pi), Some(pj)) => (pi - pj).length() > tol.linear * 100.0,
        _ => false,
    }
}

/// Whether two sub-faces are COMPLEMENTARY partition regions of a single split
/// of one input face — same `source_face` AND distinct interior points (they
/// tile the parent, e.g. the in-tube and out-tube parts of a box wall cut by a
/// torus). Such a pair is never a same-domain DUPLICATE of itself, so it is
/// excluded from SD grouping. Crucially this does NOT exclude two same-source
/// sub-faces that are genuine COINCIDENT duplicates (sequential-boolean /
/// split-cascade residue at the SAME region): those share an interior point
/// (distance ≤ 100·tol) and stay subject to the normal SD overlap checks, so
/// real duplicates are still caught (Greptile #1010-2). Requires both interior
/// points to be set — if either is absent the pair is NOT excluded (the SD
/// checks run as usual).
fn same_source_complementary_split(
    sub_faces: &[SubFace],
    i: usize,
    j: usize,
    tol: Tolerance,
) -> bool {
    if sub_faces[i].source_face != sub_faces[j].source_face {
        return false;
    }
    match (sub_faces[i].interior_point, sub_faces[j].interior_point) {
        (Some(pi), Some(pj)) => (pi - pj).length() > tol.linear * 100.0,
        _ => false,
    }
}

/// Whether `nb` lies on `na` wherever the two faces' boxes meet: a grid
/// of `nb`'s points in that overlap, each within 1e-6 of `na`. Two such
/// patches (an extruded outline's wall and a tool cut from the same
/// sketch) have no section curve; marching them returns scraps along
/// wherever the solver happens to land. Two pieces of one surface that meet
/// only along their edges (a closed wall's two halves) have none either,
/// where [`apart_but_along_seams`] holds.
#[allow(clippy::redundant_pub_crate)]
pub(crate) fn nurbs_patch_lies_on(
    na: &brepkit_math::nurbs::surface::NurbsSurface,
    nb: &brepkit_math::nurbs::surface::NurbsSurface,
    bbox_a: &Aabb3,
    bbox_b: &Aabb3,
) -> bool {
    nurbs_patch_on(na, nb, bbox_a, bbox_b).is_some()
}

/// As [`nurbs_patch_lies_on`]: whether the two patches' normals agree where
/// they meet (read where they both turn cleanly, the votes of every held
/// point summed), and whether they meet only along their edges (see
/// [`apart_but_along_seams`]) rather than over a cell of `nb`'s grid.
fn nurbs_patch_on(
    na: &brepkit_math::nurbs::surface::NurbsSurface,
    nb: &brepkit_math::nurbs::surface::NurbsSurface,
    bbox_a: &Aabb3,
    bbox_b: &Aabb3,
) -> Option<(bool, bool)> {
    const N: usize = 9;
    const GAP: f64 = 1e-6;
    let lo = Point3::new(
        bbox_a.min.x().max(bbox_b.min.x()) - GAP,
        bbox_a.min.y().max(bbox_b.min.y()) - GAP,
        bbox_a.min.z().max(bbox_b.min.z()) - GAP,
    );
    let hi = Point3::new(
        bbox_a.max.x().min(bbox_b.max.x()) + GAP,
        bbox_a.max.y().min(bbox_b.max.y()) + GAP,
        bbox_a.max.z().min(bbox_b.max.z()) + GAP,
    );
    if lo.x() > hi.x() || lo.y() > hi.y() || lo.z() > hi.z() {
        return None;
    }
    let inside = |p: Point3| {
        p.x() >= lo.x()
            && p.x() <= hi.x()
            && p.y() >= lo.y()
            && p.y() <= hi.y()
            && p.z() >= lo.z()
            && p.z() <= hi.z()
    };
    let (u0, u1) = nb.domain_u();
    let (v0, v1) = nb.domain_v();
    #[allow(clippy::cast_precision_loss)]
    let at = |i: f64, j: f64| {
        let (fu, fv) = (i / (N - 1) as f64, j / (N - 1) as f64);
        (u0 + (u1 - u0) * fu, v0 + (v1 - v0) * fv)
    };
    let lies_on = |p: Point3| {
        brepkit_math::nurbs::projection::project_point_to_surface(na, p, GAP * 1e-2)
            .ok()
            .filter(|proj| proj.distance <= GAP)
    };
    let mut held: Vec<HeldSample> = Vec::new();
    let mut held_at = [[false; N]; N];
    let mut agree = 0.0;
    // Whether every sample held lies on the patch's own edges, the two
    // surfaces tangent there.
    let mut along_edges = true;
    for (i, row) in held_at.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let (u, v) = at(i as f64, j as f64);
            let p = nb.evaluate(u, v);
            if !inside(p) {
                continue;
            }
            let proj = lies_on(p)?;
            held.push(HeldSample {
                on_u_edge: i == 0 || i == N - 1,
                on_v_edge: j == 0 || j == N - 1,
                at: (u, v),
                foot: (proj.u, proj.v),
                point: p,
            });
            *cell = true;
            let edge = i == 0 || i == N - 1 || j == 0 || j == N - 1;
            if let (Ok(a), Ok(b)) = (na.normal(proj.u, proj.v), nb.normal(u, v)) {
                agree += a.dot(b);
                along_edges &= edge && a.dot(b).abs() >= 1.0 - 1e-6;
            } else {
                along_edges = false;
            }
        }
    }
    if held.len() < N * 2 {
        return None;
    }
    // Samples outside the overlap are passed over, so two patches crossing
    // along grid lines (a flat patch and a wave meeting it at a quarter and
    // three quarters of its span) hold every sample left. Patches that lie
    // on each other hold whole cells of the grid, their middles included.
    let mut cells = 0usize;
    for i in 0..N - 1 {
        for j in 0..N - 1 {
            if !(held_at[i][j] && held_at[i + 1][j] && held_at[i][j + 1] && held_at[i + 1][j + 1]) {
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let (u, v) = at(i as f64 + 0.5, j as f64 + 0.5);
            let p = nb.evaluate(u, v);
            if !inside(p) {
                return None;
            }
            lies_on(p)?;
            cells += 1;
        }
    }
    if cells > 0 {
        return Some((agree >= 0.0, false));
    }
    // Two pieces of one surface (a closed extrusion's wall in two faces)
    // hold only each other's edge rows, the surfaces tangent there.
    (along_edges && apart_but_along_seams(na, nb, &held)).then_some((agree >= 0.0, true))
}

/// A sample of `nb` held on `na`, for [`apart_but_along_seams`].
struct HeldSample {
    /// Whether it lies on one of `nb`'s two edges of constant `u`.
    on_u_edge: bool,
    /// Whether it lies on one of `nb`'s two edges of constant `v`.
    on_v_edge: bool,
    /// Its parameters on `nb`.
    at: (f64, f64),
    /// Its foot's parameters on `na`.
    foot: (f64, f64),
    point: Point3,
}

/// Whether `nb`, whose only samples on `na` are `held` along its own edges
/// (the surfaces tangent at each), meets `na` along their edges alone and
/// runs on into it as one surface across them.
///
/// The held points lie in one plane, and each patch's control net lies on
/// its own side of it, every row (or every column) but its first and last
/// clear of it. With positive weights each patch then touches the plane only
/// along its edges, so the two meet nowhere else. Across each held point
/// the two must also curve alike, their normal curvatures across the edge
/// equal: two walls tangent along their seams but over different sections
/// (a circle's half and an ellipse's) meet as these do and are two surfaces.
fn apart_but_along_seams(
    na: &brepkit_math::nurbs::surface::NurbsSurface,
    nb: &brepkit_math::nurbs::surface::NurbsSurface,
    held: &[HeldSample],
) -> bool {
    const GAP: f64 = 1e-6;
    // Relative to the patch's size: curvatures this close read as equal.
    const BEND: f64 = 1e-6;
    // The edges held run one way: across `u` (rows of constant `u`) or `v`.
    let seams_along_v = held.iter().all(|h| h.on_u_edge);
    if seams_along_v == held.iter().all(|h| h.on_v_edge) {
        return false;
    }
    let Some(first) = held.first().map(|h| h.point) else {
        return false;
    };
    let Some(far) = held
        .iter()
        .map(|h| h.point)
        .max_by(|a, b| (*a - first).length().total_cmp(&(*b - first).length()))
    else {
        return false;
    };
    let span = far - first;
    let Some(wide) = held
        .iter()
        .map(|h| span.cross(h.point - first))
        .max_by(|a, b| a.length().total_cmp(&b.length()))
    else {
        return false;
    };
    if wide.length() <= GAP * span.length() {
        return false;
    }
    let Ok(normal) = wide.normalize() else {
        return false;
    };
    let off = |p: Point3| normal.dot(p - first);
    if held.iter().any(|h| off(h.point).abs() > GAP) {
        return false;
    }
    // Whether `s` keeps to the plane's positive side, its rows or its columns
    // but the first and last clear of the plane.
    let side = |s: &brepkit_math::nurbs::surface::NurbsSurface| -> Option<bool> {
        if s.weights()
            .iter()
            .flatten()
            .any(|&w| w.is_nan() || w <= 0.0)
        {
            return None;
        }
        let d: Vec<Vec<f64>> = s
            .control_points()
            .iter()
            .map(|row| row.iter().map(|&c| off(c)).collect())
            .collect();
        let far = d
            .iter()
            .flatten()
            .copied()
            .max_by(|a, b| a.abs().total_cmp(&b.abs()))?;
        let sign = far.signum();
        if far.abs() <= GAP || d.iter().flatten().any(|&x| sign * x < -GAP) {
            return None;
        }
        let (rows, cols) = (d.len(), d.first().map_or(0, Vec::len));
        let clear = |x: &f64| sign * x > GAP;
        let rows_clear = rows > 2 && d[1..rows - 1].iter().flatten().all(clear);
        let cols_clear = cols > 2 && d.iter().all(|row| row[1..cols - 1].iter().all(clear));
        (rows_clear || cols_clear).then_some(sign > 0.0)
    };
    match (side(na), side(nb)) {
        (Some(a), Some(b)) if a != b => {}
        _ => return false,
    }
    // The surface's normal curvature along unit `t` in its tangent plane at
    // `(u, v)`, with its unit normal there.
    let bend = |s: &brepkit_math::nurbs::surface::NurbsSurface,
                (u, v): (f64, f64),
                t: brepkit_math::vec::Vec3| {
        let d = s.derivatives(u, v, 2);
        let (su, sv) = (d[1][0], d[0][1]);
        let n = su.cross(sv).normalize().ok()?;
        let (e, f, g) = (su.dot(su), su.dot(sv), sv.dot(sv));
        let det = e * g - f * f;
        if det <= 0.0 {
            return None;
        }
        let t = (t - n * t.dot(n)).normalize().ok()?;
        let (tu, tv) = (t.dot(su), t.dot(sv));
        let (a, b) = ((g * tu - f * tv) / det, (e * tv - f * tu) / det);
        let second = a * a * d[2][0].dot(n) + 2.0 * a * b * d[1][1].dot(n) + b * b * d[0][2].dot(n);
        Some((second, n))
    };
    let size = (nb.aabb().max - nb.aabb().min).length();
    held.iter().all(|h| {
        let d = nb.derivatives(h.at.0, h.at.1, 1);
        let seam = if seams_along_v { d[0][1] } else { d[1][0] };
        let Ok(n) = d[1][0].cross(d[0][1]).normalize() else {
            return false;
        };
        let Ok(across) = n.cross(seam).normalize() else {
            return false;
        };
        match (bend(nb, h.at, across), bend(na, h.foot, across)) {
            (Some((kb, nb_n)), Some((ka, na_n))) => {
                let ka = if na_n.dot(nb_n) < 0.0 { -ka } else { ka };
                (ka - kb).abs() * size <= BEND
            }
            _ => false,
        }
    })
}

/// Check if two surfaces represent the same geometric domain.
///
/// Returns `Some(true)` for same-direction normals (CoplanarSame),
/// `Some(false)` for opposite normals (CoplanarOpposite), or
/// `None` if not the same domain.
///
/// Visible to `crate::diagnostic` (the boolean preflight API). The
/// `redundant_pub_crate` allow is required because the enclosing
/// `builder` module is private — clippy folds `pub(crate)` to `pub`
/// in that scope, but we keep `pub(crate)` to make the intent
/// explicit in the source.
#[allow(clippy::redundant_pub_crate)]
pub(crate) fn surfaces_same_domain(
    a: &FaceSurface,
    b: &FaceSurface,
    tol: Tolerance,
) -> Option<bool> {
    match (a, b) {
        (FaceSurface::Plane { normal: na, d: da }, FaceSurface::Plane { normal: nb, d: db }) => {
            let dot = na.dot(*nb);
            if dot > 1.0 - tol.angular {
                // Same direction — check distance
                if (da - db).abs() < tol.linear {
                    return Some(true);
                }
            } else if dot < -1.0 + tol.angular {
                // Opposite direction — check distance
                if (da + db).abs() < tol.linear {
                    return Some(false);
                }
            }
            None
        }
        (FaceSurface::Cylinder(ca), FaceSurface::Cylinder(cb)) => {
            // Same cylinder: same origin, same axis, same radius
            if (ca.radius() - cb.radius()).abs() > tol.linear {
                return None;
            }
            let axis_dot = ca.axis().dot(cb.axis());
            if axis_dot.abs() < 1.0 - tol.angular {
                return None;
            }
            // Check if origins lie on the same axis line
            let diff = cb.origin() - ca.origin();
            let along_axis = diff.dot(ca.axis());
            let perp_dist = (diff - ca.axis() * along_axis).length();
            if perp_dist > tol.linear {
                return None;
            }
            // The cylinder normal is the outward radial direction whichever
            // way the axis runs (an upward extrusion against a downward loft
            // of the same outline), so coaxial patches always share their
            // normals; the faces' reversal flags carry the rest.
            Some(true)
        }
        (FaceSurface::Sphere(sa), FaceSurface::Sphere(sb)) => {
            if (sa.radius() - sb.radius()).abs() > tol.linear {
                return None;
            }
            let dist = (sa.center() - sb.center()).length();
            if dist > tol.linear {
                return None;
            }
            Some(true)
        }
        (FaceSurface::Cone(ca), FaceSurface::Cone(cb)) => {
            if (ca.half_angle() - cb.half_angle()).abs() > tol.angular {
                return None;
            }
            let axis_dot = ca.axis().dot(cb.axis());
            if axis_dot.abs() < 1.0 - tol.angular {
                return None;
            }
            let dist = (ca.apex() - cb.apex()).length();
            if dist > tol.linear {
                return None;
            }
            // Unlike a cylinder's, the cone normal has an axial component
            // that flips with the axis: the shared nappe of two opposite-axis
            // cones carries opposite normals.
            Some(axis_dot > 0.0)
        }
        (FaceSurface::Torus(ta), FaceSurface::Torus(tb)) => {
            if (ta.major_radius() - tb.major_radius()).abs() > tol.linear {
                return None;
            }
            if (ta.minor_radius() - tb.minor_radius()).abs() > tol.linear {
                return None;
            }
            let axis_dot = ta.z_axis().dot(tb.z_axis());
            if axis_dot.abs() < 1.0 - tol.angular {
                return None;
            }
            let dist = (ta.center() - tb.center()).length();
            if dist > tol.linear {
                return None;
            }
            // The torus normal points out of the tube whichever way the axis
            // runs, so coincident tori always share their normals.
            Some(true)
        }
        // Two B-spline patches of one surface built apart (a wall and the
        // filler cut from the same sketch): no parameters to compare, so
        // each patch's points are held to the other.
        (FaceSurface::Nurbs(na), FaceSurface::Nurbs(nb)) => {
            let (ba, bb) = (na.aabb(), nb.aabb());
            // Patches meeting only along their edges share no area.
            let (same, edges_only) = nurbs_patch_on(na, nb, &ba, &bb)?;
            let (_, back_edges_only) = nurbs_patch_on(nb, na, &bb, &ba)?;
            (!edges_only && !back_edges_only).then_some(same)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests;
