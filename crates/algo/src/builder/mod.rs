//! Builder — splits faces and classifies sub-faces for boolean assembly.
//!
//! Takes the PaveFiller's output ([`GfaArena`] with pave blocks, face info,
//! and intersection curves) and produces classified sub-faces ready for
//! boolean operation selection.
//!
//! # Flow
//!
//! 1. **`fill_images`** — map original edges to their split images
//! 2. **`fill_images_faces`** — build sub-faces from face info
//! 3. **`same_domain`** — detect coplanar face pairs
//! 4. **`classify_sub_faces`** — classify each sub-face as IN/OUT
//!
//! [`GfaArena`]: crate::ds::GfaArena

pub mod assemble;
pub mod builder_solid;
pub mod classify_2d;
pub mod face_class;
pub mod face_splitter;
pub mod fill_images;
pub mod fill_images_faces;
pub mod nurbs_pcurve;
pub mod pcurve_compute;
pub mod plane_frame;
pub mod same_domain;
pub mod split_types;
pub mod wire_builder;

use brepkit_math::madd::Madd;
pub use face_class::FaceClass;

use std::collections::HashMap;

use brepkit_math::tolerance::Tolerance;

use brepkit_math::vec::Point3;
use brepkit_topology::Topology;
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::SolidId;

use crate::bop::{self, BooleanOp};
use crate::classifier;
use crate::ds::{GfaArena, Rank};
use crate::error::AlgoError;

/// Provenance of result faces: for each face, the input source face it was
/// derived from, or `None` for a synthesised face. Face IDs are store-local.
pub type FaceProvenance = Vec<(FaceId, Option<FaceId>)>;

/// A sub-face produced by the Builder after splitting.
#[derive(Debug, Clone)]
pub struct SubFace {
    /// The face entity in topology (same as parent if no split occurred).
    pub face_id: FaceId,
    /// The original input face this sub-face was derived from. Provenance for
    /// shape evolution — every sub-face traces back to one input argument face.
    pub source_face: FaceId,
    /// Classification relative to the opposing solid.
    pub classification: FaceClass,
    /// Which boolean argument this face came from.
    pub rank: Rank,
    /// Pre-computed interior sample point for classification.
    /// When `Some`, the classifier uses this instead of sampling from face geometry.
    /// Set by the face splitter for split sub-faces.
    pub interior_point: Option<Point3>,
    /// The splitter searched the piece's own curves for an interior point and
    /// found none clear of them. It is then not classified at all: any point
    /// sampled in its place could lie off the piece, in a neighbour.
    pub interior_unclear: bool,
}

/// `BK_SUBFACE_BOX=x0,x1,y0,y1,z0,z1`: report every sub-face whose vertices
/// touch that box, with its surface kind, classification and selection.
///
/// The decisive probe for a missing result face: it separates "the splitter
/// never produced a sub-face here" from "it did, and selection dropped it".
/// Those need opposite fixes, so guessing between them wastes a whole dig.
/// `BK_SUBFACE_SRC=<n>`: total the sub-faces produced from ONE source face and
/// compare against the source's own area.
///
/// A boolean emits only trimmed patches of input surfaces, so a source face's
/// pieces must tile it. When they do not, a region of the result simply has no
/// face and the shell comes back open — which reads downstream as a selection
/// or classification bug and is neither.
fn log_source_face_partition(topo: &Topology, subs: &[SubFace], selected: &[bop::SelectedFace]) {
    let Ok(want) = std::env::var("BK_SUBFACE_SRC") else {
        return;
    };
    // `BK_SUBFACE_SRC=all` scans every source face instead of one, reporting
    // only those whose pieces fail to tile them — the cheap way to find a
    // missing result face without guessing which source it came from.
    if want.trim() == "all" {
        let chosen: std::collections::HashSet<FaceId> =
            selected.iter().map(|s| s.face_id).collect();
        let mut by_src: std::collections::HashMap<FaceId, (f64, usize, usize)> =
            std::collections::HashMap::new();
        for sf in subs {
            let e = by_src.entry(sf.source_face).or_insert((0.0, 0, 0));
            e.0 += face_area_estimate(topo, sf.face_id);
            e.1 += 1;
            if chosen.contains(&sf.face_id) {
                e.2 += 1;
            }
        }
        let by_src2 = by_src.clone();
        let mut rows: Vec<_> = by_src
            .into_iter()
            .map(|(src, (tot, n, sel))| (face_area_estimate(topo, src) - tot, src, tot, n, sel))
            .filter(|(gap, _, _, _, _)| gap.abs() > 1e-6)
            .collect();
        rows.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        // A source whose pieces TILE it but where NONE was selected leaves a
        // hole in the result boundary just as surely as an under-partition, and
        // an area-gap scan cannot see it — the pieces all exist.
        let mut dropped: Vec<_> = by_src2
            .iter()
            .filter(|(_, (_, _, sel))| *sel == 0)
            .map(|(src, (tot, n, _))| (*src, *tot, *n))
            .collect();
        dropped.sort_by(|a, b| b.1.total_cmp(&a.1));
        log::debug!(
            "SRCPART scan: {} source faces do not tile, {} fully dropped (no piece selected)",
            rows.len(),
            dropped.len()
        );
        for (src, tot, n) in dropped.iter().take(12) {
            log::debug!("SRCPART fully-dropped src={src:?} pieces={n} area={tot:.6}");
        }
        for (gap, src, tot, n, sel) in rows.iter().take(12) {
            log::debug!(
                "SRCPART gap={gap:.6} src={src:?} pieces={n} selected={sel} pieceTotal={tot:.6}"
            );
        }
        return;
    }
    let Ok(want) = want.trim().parse::<usize>() else {
        return;
    };
    let chosen: std::collections::HashSet<FaceId> = selected.iter().map(|s| s.face_id).collect();
    let mut total = 0.0;
    let mut n = 0;
    let mut src_id: Option<FaceId> = None;
    for sf in subs {
        if sf.source_face.index() != want {
            continue;
        }
        src_id = Some(sf.source_face);
        let a = face_area_estimate(topo, sf.face_id);
        total += a;
        n += 1;
        log::debug!(
            "SRCPART sub {:?} area={a:.6} class={:?} selected={}",
            sf.face_id,
            sf.classification,
            chosen.contains(&sf.face_id)
        );
    }
    let src_area = src_id.map_or(f64::NAN, |f| face_area_estimate(topo, f));
    log::debug!(
        "SRCPART source Id({want}) area={src_area:.6} pieces={n} pieceTotal={total:.6}          uncovered={:.6}",
        src_area - total
    );
}

/// Fan-triangulated area of a face's outer wire, minus its inner wires. Good
/// enough to compare a partition against its source; exact for planar faces.
fn face_area_estimate(topo: &Topology, fid: FaceId) -> f64 {
    let Ok(face) = topo.face(fid) else {
        return 0.0;
    };
    let ring = |wid| -> f64 {
        let Ok(w) = topo.wire(wid) else { return 0.0 };
        let mut pts: Vec<brepkit_math::vec::Point3> = Vec::new();
        for oe in w.edges() {
            let Ok(e) = topo.edge(oe.edge()) else {
                continue;
            };
            let vid = if oe.is_forward() { e.start() } else { e.end() };
            if let Ok(v) = topo.vertex(vid) {
                pts.push(v.point());
            }
        }
        if pts.len() < 3 {
            return 0.0;
        }
        let mut acc = brepkit_math::vec::Vec3::new(0.0, 0.0, 0.0);
        for i in 1..pts.len() - 1 {
            let u = pts[i] - pts[0];
            let v = pts[i + 1] - pts[0];
            acc += u.cross(v);
        }
        acc.length() * 0.5
    };
    let outer = ring(face.outer_wire());
    let inner: f64 = face.inner_wires().iter().map(|w| ring(*w)).sum();
    (outer - inner).max(0.0)
}

fn log_subfaces_in_box(topo: &Topology, subs: &[SubFace], selected: &[bop::SelectedFace]) {
    let Ok(spec) = std::env::var("BK_SUBFACE_BOX") else {
        return;
    };
    let v: Vec<f64> = spec
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect();
    if v.len() != 6 {
        log::debug!("BK_SUBFACE_BOX needs x0,x1,y0,y1,z0,z1");
        return;
    }
    let (lo, hi) = ([v[0], v[2], v[4]], [v[1], v[3], v[5]]);
    let chosen: std::collections::HashSet<FaceId> = selected.iter().map(|s| s.face_id).collect();
    let want_wires =
        std::env::var("BK_SUBFACE_WIRE").is_ok() && log::log_enabled!(log::Level::Debug);
    for sf in subs {
        let Ok(f) = topo.face(sf.face_id) else {
            continue;
        };
        let mut touches = false;
        let mut flo = [f64::MAX; 3];
        let mut fhi = [f64::MIN; 3];
        for wid in std::iter::once(f.outer_wire()).chain(f.inner_wires().iter().copied()) {
            let Ok(w) = topo.wire(wid) else { continue };
            for oe in w.edges() {
                let Ok(e) = topo.edge(oe.edge()) else {
                    continue;
                };
                for vid in [e.start(), e.end()] {
                    let Ok(vtx) = topo.vertex(vid) else { continue };
                    let p = vtx.point();
                    let c = [p.x(), p.y(), p.z()];
                    for k in 0..3 {
                        flo[k] = flo[k].min(c[k]);
                        fhi[k] = fhi[k].max(c[k]);
                    }
                    if c.into_iter()
                        .enumerate()
                        .all(|(k, v)| v >= lo[k] && v <= hi[k])
                    {
                        touches = true;
                    }
                }
            }
        }
        if touches && want_wires {
            // The box above reads face VERTICES only, which cannot tell a
            // short arc from the long one sharing its endpoints. The curve
            // midpoint can, and on a periodic wall that difference is the
            // whole diagnosis.
            for (wi, wid) in std::iter::once(f.outer_wire())
                .chain(f.inner_wires().iter().copied())
                .enumerate()
            {
                let Ok(w) = topo.wire(wid) else { continue };
                let mut parts = Vec::new();
                for oe in w.edges() {
                    let Ok(e) = topo.edge(oe.edge()) else {
                        continue;
                    };
                    let (Ok(sv), Ok(ev)) = (topo.vertex(e.start()), topo.vertex(e.end())) else {
                        continue;
                    };
                    let (sp, ep) = (sv.point(), ev.point());
                    let (t0, t1) = e.curve().domain_with_endpoints(sp, ep);
                    let mid = e
                        .curve()
                        .evaluate_with_endpoints(0.5_f64.madd(t1 - t0, t0), sp, ep);
                    parts.push(format!(
                        "e{}({:.2},{:.2},{:.2})->({:.2},{:.2},{:.2})mid({:.2},{:.2},{:.2})",
                        oe.edge().index(),
                        sp.x(),
                        sp.y(),
                        sp.z(),
                        ep.x(),
                        ep.y(),
                        ep.z(),
                        mid.x(),
                        mid.y(),
                        mid.z()
                    ));
                }
                log::debug!("SUBWIRE {:?} w{wi} {}", sf.face_id, parts.join(" "));
            }
        }
        if touches {
            log::debug!(
                "SUBFACE {:?} {} rev={} iw={} src={:?} class={:?} rank={:?} selected={} ip={} x[{:.3},{:.3}] y[{:.3},{:.3}] z[{:.3},{:.3}]",
                sf.face_id,
                f.surface().type_tag(),
                f.is_reversed(),
                f.inner_wires().len(),
                sf.source_face,
                sf.classification,
                sf.rank,
                chosen.contains(&sf.face_id),
                sf.interior_point.map_or_else(
                    || "none".to_string(),
                    |p| format!("({:.3},{:.3},{:.3})", p.x(), p.y(), p.z())
                ),
                flo[0],
                fhi[0],
                flo[1],
                fhi[1],
                flo[2],
                fhi[2]
            );
        }
    }
}

/// Builder — orchestrates face splitting and classification.
///
/// Owns both the `Topology` and `GfaArena`, mutating them as needed.
/// After `perform()`, call `build_result()` to extract the results.
pub struct Builder {
    /// The topology containing both solids (owned, mutable).
    topo: Topology,
    /// GFA transient state from the PaveFiller (owned).
    arena: GfaArena,
    /// First boolean argument.
    solid_a: SolidId,
    /// Second boolean argument.
    solid_b: SolidId,
    /// Geometric tolerance.
    tol: Tolerance,
    /// Sub-faces produced by splitting.
    sub_faces: Vec<SubFace>,
    /// Map from face ID to its argument rank.
    face_ranks: HashMap<FaceId, Rank>,
    /// Same-domain face pairs detected by `same_domain`.
    sd_pairs: Vec<same_domain::SameDomainPair>,
    /// Within-rank SD duplicates (boolean residue accumulated across
    /// sequential operations — issue #696). Excluded before classification.
    sd_within_rank_dups: Vec<same_domain::WithinRankDuplicate>,
}

impl Builder {
    /// Create a Builder with custom tolerance.
    #[must_use]
    pub fn with_tolerance(
        topo: Topology,
        arena: GfaArena,
        solid_a: SolidId,
        solid_b: SolidId,
        tol: Tolerance,
    ) -> Self {
        Self {
            topo,
            arena,
            solid_a,
            solid_b,
            tol,
            sub_faces: Vec::new(),
            face_ranks: HashMap::new(),
            sd_pairs: Vec::new(),
            sd_within_rank_dups: Vec::new(),
        }
    }

    /// Run the Builder pipeline: fill images, split faces, classify.
    ///
    /// # Errors
    ///
    /// Returns [`AlgoError`] if topology lookups or classification fails.
    pub fn perform(&mut self) -> Result<(), AlgoError> {
        use crate::perf::gfa_time;
        gfa_time!("build_face_ranks", self.build_face_ranks())?;
        gfa_time!("fill_images", self.fill_images())?;
        gfa_time!("classify_sub_faces", self.classify_sub_faces())?;
        if let Ok(v) = std::env::var("BK_CLS3")
            && let Ok(want) = v.parse::<usize>()
        {
            for (i, sf) in self.sub_faces.iter().enumerate() {
                if sf.source_face.index() == want {
                    log::debug!(
                        "CLS3 idx={i} face={:?} src={:?} rank={:?} class={:?} pt={:?}",
                        sf.face_id,
                        sf.source_face,
                        sf.rank,
                        sf.classification,
                        sf.interior_point
                    );
                }
            }
        }
        Ok(())
    }

    /// Select faces for the given boolean operation and assemble them
    /// into a solid.
    ///
    /// Consumes the Builder, returning the (potentially modified) topology
    /// and the result solid ID.
    ///
    /// # Errors
    ///
    /// Returns [`AlgoError`] if face selection produces no faces for a fuse
    /// or cut (an intersect that selects none is the empty solid) or
    /// assembly fails.
    pub fn build_result(mut self, op: BooleanOp) -> Result<(Topology, SolidId), AlgoError> {
        use crate::perf::gfa_time;
        let selected = gfa_time!(
            "select_faces",
            bop::select_faces(
                &self.sub_faces,
                op,
                &self.sd_pairs,
                &self.sd_within_rank_dups,
            )
        );
        log_subfaces_in_box(&self.topo, &self.sub_faces, &selected);
        log_source_face_partition(&self.topo, &self.sub_faces, &selected);
        // No face of either solid lies inside the other and no coincident pair
        // bounds a shared region: their common volume is empty, whether they
        // touch or lie apart.
        if op == BooleanOp::Intersect && selected.is_empty() {
            let solid_id = self.topo.add_empty_solid();
            return Ok((self.topo, solid_id));
        }
        let cap_planes = self.partial_overlap_cap_planes(&selected);
        let solid_id = gfa_time!(
            "assemble_solid",
            assemble::assemble_solid(&mut self.topo, &selected, &cap_planes)
        )?;
        Ok((self.topo, solid_id))
    }

    /// Like [`Builder::build_result`], but also returns the provenance of each
    /// result face: `(result face, Some(input source face) | None)`. The source
    /// face IDs are in this builder's (store-local) topology — callers crossing
    /// the GFA shape-store boundary must translate them to caller IDs.
    pub fn build_result_with_origins(
        mut self,
        op: BooleanOp,
    ) -> Result<(Topology, SolidId, FaceProvenance), AlgoError> {
        let selected = bop::select_faces(
            &self.sub_faces,
            op,
            &self.sd_pairs,
            &self.sd_within_rank_dups,
        );
        log_subfaces_in_box(&self.topo, &self.sub_faces, &selected);
        log_source_face_partition(&self.topo, &self.sub_faces, &selected);
        if op == BooleanOp::Intersect && selected.is_empty() {
            let solid_id = self.topo.add_empty_solid();
            return Ok((self.topo, solid_id, Vec::new()));
        }
        let cap_planes = self.partial_overlap_cap_planes(&selected);
        let (solid_id, origins) =
            assemble::assemble_solid_with_origins(&mut self.topo, &selected, &cap_planes)?;
        Ok((self.topo, solid_id, origins))
    }

    /// Candidate cap planes for partial coplanar same-domain overlaps.
    ///
    /// For each planar `geometric_overlap` SD pair whose two faces were BOTH
    /// discarded by `select_faces` (the partial-overlap signature: their
    /// coincident contact is interior, but the larger face's overhang remainder
    /// is exterior and left as free edges), record the larger face's plane so
    /// the assembler can synthesise the missing remainder cap. Coextensive pairs
    /// (one face kept) and non-planar pairs are excluded.
    fn partial_overlap_cap_planes(
        &self,
        selected: &[bop::SelectedFace],
    ) -> Vec<assemble::CapPlane> {
        use brepkit_topology::face::FaceSurface;
        let kept: std::collections::HashSet<FaceId> = selected.iter().map(|s| s.face_id).collect();
        let mut planes = Vec::new();
        for pair in &self.sd_pairs {
            if !pair.geometric_overlap {
                continue;
            }
            let fa = self.sub_faces[pair.idx_a].face_id;
            let fb = self.sub_faces[pair.idx_b].face_id;
            // Only when both faces were discarded — a kept face already covers
            // the plane and capping would double it.
            if kept.contains(&fa) || kept.contains(&fb) {
                continue;
            }
            let larger = self.sub_faces[pair.representative].face_id;
            let Ok(face) = self.topo.face(larger) else {
                continue;
            };
            let FaceSurface::Plane { normal, d } = *face.surface() else {
                continue;
            };
            let Some(out_normal) = face.effective_plane_normal() else {
                continue;
            };
            planes.push(assemble::CapPlane {
                normal,
                d,
                out_normal,
            });
        }
        planes
    }

    /// Get the sub-faces, SD pairs, and topology for testing.
    #[cfg(test)]
    pub(crate) fn debug_info(&self) -> (&[SubFace], &[same_domain::SameDomainPair], &Topology) {
        (&self.sub_faces, &self.sd_pairs, &self.topo)
    }

    /// Build the face-to-rank mapping from both solids.
    fn build_face_ranks(&mut self) -> Result<(), AlgoError> {
        let faces_a = brepkit_topology::explorer::solid_faces(&self.topo, self.solid_a)?;
        for fid in faces_a {
            self.face_ranks.insert(fid, Rank::A);
        }

        let faces_b = brepkit_topology::explorer::solid_faces(&self.topo, self.solid_b)?;
        for fid in faces_b {
            self.face_ranks.insert(fid, Rank::B);
        }

        Ok(())
    }

    /// Phase 1: map edges to split images and build sub-faces.
    ///
    /// A face whose sections cut it but which splits into nothing would stand
    /// whole and take one class for both sides of its sections, so it fails
    /// the build instead.
    fn fill_images(&mut self) -> Result<(), AlgoError> {
        let edge_images = fill_images::fill_edge_images(&self.arena);
        log::debug!(
            "Builder: {} original edges mapped to split images",
            edge_images.len()
        );

        let (sub_faces, unsplit, whole) = fill_images_faces::fill_images_faces(
            &mut self.topo,
            &self.arena,
            &edge_images,
            &self.face_ranks,
            false,
            self.tol,
        );
        if let Some(face) = unsplit.first() {
            return Err(AlgoError::FaceSplitFailed(format!(
                "face {face:?} is cut by sections but split into nothing"
            )));
        }
        // A face kept whole takes one class: the two sides of a section that
        // runs across it must agree.
        if !whole.is_empty() {
            let probes = [
                classifier::BoundaryProbe::new(&self.topo, self.solid_a)?,
                classifier::BoundaryProbe::new(&self.topo, self.solid_b)?,
            ];
            for (face, p, q) in whole {
                let (opposing, probe) = if self.face_ranks.get(&face) == Some(&Rank::A) {
                    (self.solid_b, &probes[1])
                } else {
                    (self.solid_a, &probes[0])
                };
                if !sides_agree(&self.topo, opposing, probe, p, q, self.tol.linear) {
                    return Err(AlgoError::FaceSplitFailed(format!(
                        "face {face:?} is cut by sections but split into nothing"
                    )));
                }
            }
        }
        self.sub_faces = sub_faces;
        log::debug!("Builder: {} sub-faces created", self.sub_faces.len());

        // Step 3: same-domain detection (records pairs, does NOT set FaceClass)
        let face_shells = self.build_face_shell_map();
        let sd_result = same_domain::detect_same_domain_with_shells(
            &self.topo,
            &self.arena,
            &self.sub_faces,
            &self.face_ranks,
            self.tol,
            Some(&face_shells),
        );
        self.sd_pairs = sd_result.pairs;
        self.sd_within_rank_dups = sd_result.within_rank_dups;

        // Note: SD representative replacement (replacing B's face_id with
        // A's face_id) was attempted but produces degenerate 2-edge faces
        // because both sub-face entries then point to the same face entity,
        // and the BOP selector can't distinguish them. The correct approach
        // is to let BOP keep A's face and discard B's (which it already does),
        // then fix edge sharing at the BuilderSolid level via
        // merge_duplicate_edges.
        Ok(())
    }

    /// Map each input face to an ordinal unique per shell across both operand
    /// solids, so SD emission can tell a cross-shell structural coincidence
    /// (an internal void's face coplanar with an outer face) from within-shell
    /// boolean residue. A lookup failure just leaves faces unmapped, which
    /// keeps the historic dedup for them.
    fn build_face_shell_map(&self) -> HashMap<FaceId, usize> {
        let mut map = HashMap::new();
        let mut ordinal = 0usize;
        for sid in [self.solid_a, self.solid_b] {
            let Ok(solid) = self.topo.solid(sid) else {
                continue;
            };
            let shells =
                std::iter::once(solid.outer_shell()).chain(solid.inner_shells().iter().copied());
            for shell_id in shells {
                let Ok(shell) = self.topo.shell(shell_id) else {
                    continue;
                };
                for &fid in shell.faces() {
                    map.insert(fid, ordinal);
                }
                ordinal += 1;
            }
        }
        map
    }

    /// Phase 2: classify each sub-face as inside/outside the opposing solid.
    #[allow(clippy::too_many_lines)]
    fn classify_sub_faces(&mut self) -> Result<(), AlgoError> {
        // SD faces are excluded from non-SD BOP selection, so their
        // classification doesn't affect the result. But the ray-cast
        // classifier is non-deterministic at coplanar boundaries,
        // which can produce non-manifold results for near-tangent
        // geometries. Mark SD faces deterministically to skip ray-cast.
        //
        // Skip SD index construction entirely when no SD pairs exist
        // (common case for non-overlapping solids).
        // Only the cross-rank SD pair indices and the within-rank duplicates
        // (NOT their representatives) should bypass ray-cast classification.
        // The representative still needs normal IN/OUT classification because
        // `select_faces` routes it through the standard truth table — adding
        // it to `sd_indices` would force it to "On" with no matching pair
        // record, so `apply_sd_selection` would never pick it up and the
        // face would silently drop out.
        let sd_indices: std::collections::HashSet<usize> =
            if self.sd_pairs.is_empty() && self.sd_within_rank_dups.is_empty() {
                std::collections::HashSet::new()
            } else {
                let cross = self.sd_pairs.iter().flat_map(|p| [p.idx_a, p.idx_b]);
                let within = self.sd_within_rank_dups.iter().map(|d| d.duplicate);
                cross.chain(within).collect()
            };

        // Collect ray-cast geometry for each argument solid ONCE. Each sub-face
        // is classified against the opposing solid; rebuilding the opposing
        // solid's face geometry per sub-face was O(faces) × O(sub-faces). A
        // collection failure leaves `None`, which falls back to the per-call
        // path (identical behaviour, just not memoised).
        let geoms_a = classifier::RayCastGeoms::new(&self.topo, self.solid_a).ok();
        let geoms_b = classifier::RayCastGeoms::new(&self.topo, self.solid_b).ok();
        // The trimmed boundaries, sampled once per solid, for the on-boundary
        // test below (a per-sample walk of the opposing faces would restore
        // the O(faces x sub-faces) cost the cached geometry avoids).
        let probe_a = classifier::BoundaryProbe::new(&self.topo, self.solid_a)?;
        let probe_b = classifier::BoundaryProbe::new(&self.topo, self.solid_b)?;

        for (idx, sf) in self.sub_faces.iter_mut().enumerate() {
            if !sd_indices.is_empty() && sd_indices.contains(&idx) {
                // Same-domain faces are coincident by construction; the
                // ray-cast classifier is unstable at a coplanar boundary
                // (the interior sample sits on the opposing solid's face).
                // Force them "On" so `apply_sd_selection` keeps exactly one
                // representative per cross-rank pair. This includes disc
                // sub-faces (single closed-curve loops): when a disc is part
                // of an SD pair it is a flush, coincident cap on the result's
                // exterior — ray-casting it offsets the sample into the
                // opposing solid and wrongly drops the pair, leaving a hole in
                // the coincident face (e.g. a cylinder resting flush on a box
                // floor). Within-rank duplicates are dropped by `select_faces`
                // regardless of classification, so "On" is safe for them too.
                sf.classification = FaceClass::On;
                continue;
            }

            let opposing_solid = match sf.rank {
                Rank::A => self.solid_b,
                Rank::B => self.solid_a,
            };
            let opposing_geoms = match sf.rank {
                Rank::A => geoms_b.as_ref(),
                Rank::B => geoms_a.as_ref(),
            };
            let opposing_probe = match sf.rank {
                Rank::A => &probe_b,
                Rank::B => &probe_a,
            };

            let sample = if let Some(pt) = sf.interior_point {
                Ok(pt)
            } else if sf.interior_unclear {
                return Err(AlgoError::ClassificationFailed(format!(
                    "no point of {:?} stands clear of its curves; aborting analytic split",
                    sf.face_id
                )));
            } else if face_splitter::face_has_curved_lens_holes(&self.topo, sf.face_id) {
                // A curved-lens-hole wall (cylinder/cone with closed
                // Circle/Ellipse/NURBS holes): a generic interior sample can
                // land inside the removed lens, which would misclassify and
                // drop the wall. A wall that no section cut has had no search
                // yet, so it is searched here. With no contained point, the
                // analytic split aborts.
                face_splitter::whole_lens_wall_interior(&self.topo, sf.face_id, self.tol.linear)
                    .ok_or_else(|| {
                        AlgoError::ClassificationFailed(format!(
                            "no contained interior for curved-lens wall {:?}; aborting analytic split",
                            sf.face_id
                        ))
                    })
            } else {
                sample_face_interior(&self.topo, sf.face_id, self.tol)
            };

            match sample {
                Ok(point) => {
                    // Coincident-coplanar fast path: a planar sub-face lying in
                    // a plane coincident with an opposing-solid face cannot be
                    // classified by ray-cast — its interior point sits on the
                    // opposing plane and cardinal rays graze the coincident cap
                    // (voting wrongly Inside). Classify by 2D containment in the
                    // opposing face's region instead.
                    let coincident =
                        if let brepkit_topology::face::FaceSurface::Plane { normal, d } =
                            self.topo.face(sf.face_id)?.surface()
                        {
                            classifier::classify_coincident_coplanar(
                                &self.topo,
                                opposing_solid,
                                opposing_geoms,
                                sf.face_id,
                                *normal,
                                *d,
                                point,
                                self.tol,
                            )?
                        } else {
                            None
                        };
                    sf.classification = match coincident {
                        Some(class) => class,
                        None => classifier::classify_point_cached(
                            &self.topo,
                            opposing_solid,
                            opposing_geoms,
                            point,
                        )?,
                    };
                    // A sample ON the opposing solid's boundary says nothing
                    // about which side the sub-face lies on: a cylinder piece
                    // inside a post is sampled on the ruling where it is
                    // tangent to the post's top. Try other interior samples
                    // before settling for `On`; only a face that is `On` at
                    // every sample is coincident.
                    let on_boundary = sf.classification == FaceClass::On
                        || opposing_probe.point_on_boundary(point, self.tol.linear);
                    if on_boundary && coincident.is_none() {
                        let mut any_off_boundary = false;
                        let mut any_candidate = false;
                        for candidate in
                            face_interior_candidates(&self.topo, sf.face_id, point, self.tol)?
                        {
                            any_candidate = true;
                            // A candidate that is itself on the opposing
                            // boundary (the whole sub-face coincides with an
                            // opposing face the same-domain pass left
                            // unpaired) decides nothing either.
                            if opposing_probe.point_on_boundary(candidate, self.tol.linear) {
                                continue;
                            }
                            any_off_boundary = true;
                            let class = classifier::classify_point_cached(
                                &self.topo,
                                opposing_solid,
                                opposing_geoms,
                                candidate,
                            )?;
                            log::trace!(
                                "classify_sub_faces: face {:?} candidate {candidate:?} -> {class:?} (analytic={})",
                                sf.face_id,
                                classifier::classify_analytic(
                                    &self.topo,
                                    opposing_solid,
                                    candidate
                                )
                                .is_some()
                            );
                            if matches!(class, FaceClass::Inside | FaceClass::Outside) {
                                log::debug!(
                                    "classify_sub_faces: face {:?} sample {:?} on the opposing boundary; re-sampled at {:?} -> {class:?}",
                                    sf.face_id,
                                    point,
                                    candidate
                                );
                                sf.classification = class;
                                break;
                            }
                        }
                        // Every sample lies on the opposing boundary: the
                        // sub-face coincides with opposing faces the
                        // same-domain pass left unpaired because the two
                        // sides fragment differently (a coaxial pin's end-cap
                        // pieces under one knuckle end-face piece; a swung
                        // lid's knuckle end against the bin's). Which side the
                        // opposing material takes decides it, as for a pair.
                        if any_candidate
                            && !any_off_boundary
                            && opposing_probe.point_on_boundary(point, self.tol.linear)
                        {
                            if let Some(class) = coincident_side(
                                &self.topo,
                                sf.face_id,
                                point,
                                opposing_solid,
                                opposing_geoms,
                                self.tol,
                            )? {
                                sf.classification = class;
                            } else if sf.rank == Rank::B {
                                sf.classification = FaceClass::On;
                            }
                        }
                    }
                    log::trace!(
                        "classify_sub_faces: idx={idx} face={:?} rank={:?} pt={point:?} class={:?}",
                        sf.face_id,
                        sf.rank,
                        sf.classification
                    );
                    // A whole ring reaches the builder unsplit, or less only
                    // its holes, when no section crossed the rest of it:
                    // either the other solid misses that rest, or the
                    // intersection went unfound. Samples around the ring off
                    // its holes tell the two apart; a ring that crosses the
                    // other solid can take no single class, so abort the
                    // analytic split. A hole that winds around the tube or
                    // the ring bounds nothing on a torus, so it aborts too.
                    if let Some(torus) = whole_ring(&self.topo, sf.face_id)
                        && matches!(sf.classification, FaceClass::Inside | FaceClass::Outside)
                    {
                        let Some(holes) = ring_hole_polygons(&self.topo, sf.face_id, &torus)?
                        else {
                            return Err(AlgoError::ClassificationFailed(format!(
                                "whole ring {:?} has a hole winding around it",
                                sf.face_id
                            )));
                        };
                        for k in 0..64_u32 {
                            let (i, j) = (f64::from(k % 16), f64::from(k / 16));
                            let (u, v) = (
                                std::f64::consts::TAU * i / 16.0,
                                std::f64::consts::TAU * (j + 0.5) / 4.0,
                            );
                            if holes.iter().any(|hole| in_uv_hole(hole, u, v)) {
                                continue;
                            }
                            let at = torus.evaluate(u, v);
                            // A sample on the other solid's boundary (a ring
                            // resting on a cone's wall along a circle) is on
                            // neither side.
                            if opposing_probe.point_on_boundary(at, self.tol.linear) {
                                continue;
                            }
                            let class = classifier::classify_point_cached(
                                &self.topo,
                                opposing_solid,
                                opposing_geoms,
                                at,
                            )?;
                            if matches!(class, FaceClass::Inside | FaceClass::Outside)
                                && class != sf.classification
                            {
                                return Err(AlgoError::ClassificationFailed(format!(
                                    "whole ring {:?} lies on both sides of the other solid",
                                    sf.face_id
                                )));
                            }
                        }
                    }
                    if std::env::var("BK_CLS2").is_ok()
                        && let Ok(face) = self.topo.face(sf.face_id)
                    {
                        let mut wires = vec![face.outer_wire()];
                        wires.extend(face.inner_wires().iter().copied());
                        let mut touches = false;
                        'w: for wid in wires {
                            let Ok(w) = self.topo.wire(wid) else { continue };
                            for oe in w.edges() {
                                let Ok(e) = self.topo.edge(oe.edge()) else {
                                    continue;
                                };
                                for vid in [e.start(), e.end()] {
                                    if let Ok(v) = self.topo.vertex(vid) {
                                        let q = v.point();
                                        if (37.9..38.11).contains(&q.x())
                                            && (-41.8..-40.0).contains(&q.y())
                                            && (31.4..34.9).contains(&q.z())
                                        {
                                            touches = true;
                                            break 'w;
                                        }
                                    }
                                }
                            }
                        }
                        if touches {
                            log::debug!(
                                "CLS2 face={:?} {} rank={:?} src={:?} pt=({:.3},{:.3},{:.3}) class={:?}",
                                sf.face_id,
                                self.topo.face(sf.face_id)?.surface().type_tag(),
                                sf.rank,
                                sf.source_face,
                                point.x(),
                                point.y(),
                                point.z(),
                                sf.classification
                            );
                        }
                    }
                    if let Ok(filter) = std::env::var("BK_CLS")
                        && (filter == "1"
                            || format!("{:?}", sf.source_face) == format!("Id({filter})"))
                    {
                        let tag = self.topo.face(sf.face_id)?.surface().type_tag();
                        log::debug!(
                            "CLS face={:?} {tag} rank={:?} src={:?} pt=({:.3},{:.3},{:.3}) class={:?} coincident={}",
                            sf.face_id,
                            sf.rank,
                            sf.source_face,
                            point.x(),
                            point.y(),
                            point.z(),
                            sf.classification,
                            coincident.is_some()
                        );
                    }
                }
                Err(e) => {
                    return Err(AlgoError::ClassificationFailed(format!(
                        "could not sample interior of face {:?}: {e}",
                        sf.face_id
                    )));
                }
            }
        }

        let unknown_count = self
            .sub_faces
            .iter()
            .filter(|sf| sf.classification == FaceClass::Unknown)
            .count();
        let total = self.sub_faces.len();
        log::debug!(
            "Builder: {}/{total} sub-faces classified",
            total - unknown_count
        );

        if unknown_count > 0 {
            return Err(AlgoError::ClassificationFailed(format!(
                "{unknown_count} sub-faces could not be classified"
            )));
        }

        Ok(())
    }
}

/// Whether the two sides of a section running across a face kept whole take
/// the same definite class against `opposing`. A side on that solid's
/// boundary (a face coplanar with one of its faces, where same-domain pairing
/// decides) says nothing, so the face stands as it would have; an
/// indeterminate class does not let it stand.
fn sides_agree(
    topo: &Topology,
    opposing: SolidId,
    probe: &classifier::BoundaryProbe,
    p: Point3,
    q: Point3,
    tol: f64,
) -> bool {
    if probe.point_on_boundary(p, tol) || probe.point_on_boundary(q, tol) {
        return true;
    }
    matches!(
        (
            classifier::classify_point(topo, opposing, p),
            classifier::classify_point(topo, opposing, q),
        ),
        (Ok(a), Ok(b)) if a == b && matches!(a, FaceClass::Inside | FaceClass::Outside)
    )
}

/// Build an N-way FUSE result from the shared arena of an N-way pave filler.
///
/// Reuses the two-solid Builder machinery, generalized to N sources:
///
/// - **Splitting** — sections are stored face-relative (`pcurve_a == pcurve_b`),
///   so the face splitter is rank-invariant; every face is split with a
///   constant `Rank::A`. A sub-face's *global* source is tracked separately via
///   `face_source` (original input face → source index).
/// - **Classification** — each sub-face is kept iff its interior sample is
///   OUTSIDE every OTHER source (the union boundary). One `RayCastGeoms` is
///   built per source and reused across all sub-faces of that source's rivals.
/// - **Assembly** — the kept faces feed the standard solid assembler.
///
/// This slice handles the interpenetrating case (no coincident faces). If a
/// sub-face classifies `On` against another source — the signature of a
/// coincident/flush contact that needs cross-source same-domain resolution —
/// the fuse bails with an error so the caller can fall back to the sequential
/// path. Coincident-face support is the next increment.
///
/// # Errors
///
/// Returns [`AlgoError`] if a coincident contact is detected, a sub-face cannot
/// be sampled or classified, or assembly fails.
pub fn build_fuse_n<S: std::hash::BuildHasher>(
    mut topo: Topology,
    arena: GfaArena,
    sources: &[SolidId],
    face_source: &HashMap<FaceId, usize, S>,
    tol: Tolerance,
) -> Result<(Topology, SolidId), AlgoError> {
    // Split every source face. Sections are face-relative, so a constant rank
    // is correct for all of them (see the doc comment).
    let edge_images = fill_images::fill_edge_images(&arena);
    let all_a_ranks: HashMap<FaceId, Rank> = face_source.keys().map(|&f| (f, Rank::A)).collect();
    let (sub_faces, unsplit, whole) = fill_images_faces::fill_images_faces(
        &mut topo,
        &arena,
        &edge_images,
        &all_a_ranks,
        false,
        tol,
    );
    if let Some(face) = unsplit.first() {
        return Err(AlgoError::FaceSplitFailed(format!(
            "face {face:?} is cut by sections but split into nothing"
        )));
    }
    // A face kept whole takes one class against every other source: the two
    // sides of a section that runs across it must agree for each.
    if !whole.is_empty() {
        let probes = sources
            .iter()
            .map(|&s| classifier::BoundaryProbe::new(&topo, s))
            .collect::<Result<Vec<_>, _>>()?;
        for (face, p, q) in whole {
            let own = face_source.get(&face).copied();
            for (j, &other) in sources.iter().enumerate() {
                if Some(j) != own && !sides_agree(&topo, other, &probes[j], p, q, tol.linear) {
                    return Err(AlgoError::FaceSplitFailed(format!(
                        "face {face:?} is cut by sections but split into nothing"
                    )));
                }
            }
        }
    }

    // The global source of each sub-face is its parent input face's source.
    let sub_source: Vec<usize> = sub_faces
        .iter()
        .map(|sf| {
            face_source.get(&sf.source_face).copied().ok_or_else(|| {
                AlgoError::AssemblyFailed(format!(
                    "sub-face parent {:?} has no source index",
                    sf.source_face
                ))
            })
        })
        .collect::<Result<_, _>>()?;

    // Resolve coincident faces across sources first: opposite-oriented groups
    // are interior interfaces (all dropped); same-oriented groups keep one
    // representative (still verified against sources outside the group). The
    // remaining sub-faces are classified by inside/outside as usual.
    let sd = same_domain::detect_same_domain_fuse_n(&topo, &arena, &sub_faces, &sub_source, tol)?;
    let keep_reprs: HashMap<usize, std::collections::HashSet<usize>> =
        sd.keep_reprs.into_iter().collect();

    // One ray-cast geometry per source, reused across every rival sub-face.
    let geoms: Vec<Option<classifier::RayCastGeoms>> = sources
        .iter()
        .map(|&s| classifier::RayCastGeoms::new(&topo, s).ok())
        .collect();

    // Keep a sub-face iff its interior sample is outside every source in
    // `others`. A coincident `On` against a non-coincident source means the
    // same-domain pass missed a coincidence — bail to the sequential fallback.
    let keep_if_outside = |topo: &Topology,
                           sample: Point3,
                           own: usize,
                           others: &dyn Fn(usize) -> bool|
     -> Result<bool, AlgoError> {
        for (j, &other) in sources.iter().enumerate() {
            if j == own || !others(j) {
                continue;
            }
            match classifier::classify_point_cached(topo, other, geoms[j].as_ref(), sample)? {
                FaceClass::Inside => return Ok(false),
                FaceClass::On | FaceClass::CoplanarSame | FaceClass::CoplanarOpposite => {
                    return Err(AlgoError::AssemblyFailed(
                        "N-way fuse: unresolved coincident face; sequential fallback".into(),
                    ));
                }
                FaceClass::Outside | FaceClass::Unknown => {}
            }
        }
        Ok(true)
    };

    let mut selected = Vec::new();
    for (idx, sf) in sub_faces.iter().enumerate() {
        let own = sub_source[idx];
        let sample = match sf.interior_point {
            Some(pt) => pt,
            None if sf.interior_unclear => {
                return Err(AlgoError::ClassificationFailed(format!(
                    "no point of {:?} stands clear of its curves; aborting analytic split",
                    sf.face_id
                )));
            }
            None => sample_face_interior(&topo, sf.face_id, tol)?,
        };

        let keep = if sd.grouped.contains(&idx) {
            // A coincident face: kept only if it is this group's same-oriented
            // representative AND outside every source not in the group.
            match keep_reprs.get(&idx) {
                Some(group_sources) => {
                    keep_if_outside(&topo, sample, own, &|j| !group_sources.contains(&j))?
                }
                None => false,
            }
        } else {
            // A normal sub-face: kept iff outside every other source.
            keep_if_outside(&topo, sample, own, &|_| true)?
        };

        if keep {
            selected.push(bop::SelectedFace {
                face_id: sf.face_id,
                source_face: sf.source_face,
                reversed: false,
            });
        }
    }

    let solid_id = assemble::assemble_solid(&mut topo, &selected, &[])?;
    Ok((topo, solid_id))
}

/// Split `body`'s faces along the arena's sections and keep every piece.
///
/// # Errors
///
/// Returns [`AlgoError`] if a face cannot be split or assembly fails.
pub fn build_imprint(
    mut topo: Topology,
    arena: &GfaArena,
    body: SolidId,
    tol: Tolerance,
) -> Result<(Topology, SolidId), AlgoError> {
    if arena_is_untouched(arena) {
        return Ok((topo, body));
    }
    let edge_images = fill_images::fill_edge_images(arena);
    let ranks: HashMap<FaceId, Rank> = brepkit_topology::explorer::solid_faces(&topo, body)?
        .into_iter()
        .map(|face| (face, Rank::A))
        .collect();
    let (sub_faces, unsplit, whole) =
        fill_images_faces::fill_images_faces(&mut topo, arena, &edge_images, &ranks, true, tol);
    refuse_unsplit(&unsplit, &whole)?;
    let solid = assemble::assemble_solid(&mut topo, &select_all(&sub_faces), &[])?;
    Ok((topo, solid))
}

/// Split `sources[0]` by the tool faces in `sources[1..]` into the regions they
/// wall off, or into one imprinted solid when no region is walled off.
///
/// # Errors
///
/// Returns [`AlgoError`] if a face cannot be split, a tool piece cannot be
/// classified, or assembly fails.
pub fn build_split_by_faces(
    mut topo: Topology,
    arena: &GfaArena,
    sources: &[SolidId],
    tol: Tolerance,
) -> Result<(Topology, Vec<SolidId>), AlgoError> {
    let Some((&body, tools)) = sources.split_first() else {
        return Err(AlgoError::AssemblyFailed(
            "a split by faces needs a solid".into(),
        ));
    };
    let edge_images = fill_images::fill_edge_images(arena);
    let mut ranks: HashMap<FaceId, Rank> = HashMap::new();
    for face in brepkit_topology::explorer::solid_faces(&topo, body)? {
        ranks.insert(face, Rank::A);
    }
    for &tool in tools {
        for face in brepkit_topology::explorer::solid_faces(&topo, tool)? {
            ranks.insert(face, Rank::B);
        }
    }
    let (sub_faces, unsplit, whole) =
        fill_images_faces::fill_images_faces(&mut topo, arena, &edge_images, &ranks, true, tol);
    refuse_unsplit(&unsplit, &whole)?;

    let (boundary, tool_pieces): (Vec<SubFace>, Vec<SubFace>) = sub_faces
        .into_iter()
        .partition(|sub_face| sub_face.rank == Rank::A);
    let geoms = classifier::RayCastGeoms::new(&topo, body).ok();
    let probe = classifier::BoundaryProbe::new(&topo, body)?;
    let mut inside = Vec::new();
    for piece in &tool_pieces {
        if piece_lies_inside(&topo, body, geoms.as_ref(), &probe, piece, tol)? {
            inside.push(piece.clone());
        }
    }

    if inside.is_empty() && arena_is_untouched(arena) {
        return Ok((topo, vec![body]));
    }
    let boundary = select_all(&boundary);
    if !inside.is_empty() {
        let regions = builder_solid::build_regions(&mut topo, &boundary, &select_all(&inside))?;
        if regions.len() > 1 {
            return Ok((topo, regions));
        }
    }
    let solid = assemble::assemble_solid(&mut topo, &boundary, &[])?;
    Ok((topo, vec![solid]))
}

/// No phase found anything between the solid and its tools.
fn arena_is_untouched(arena: &GfaArena) -> bool {
    let found = &arena.interference;
    arena.curves.is_empty()
        && found.vv.is_empty()
        && found.ve.is_empty()
        && found.ee.is_empty()
        && found.vf.is_empty()
        && found.ef.is_empty()
        && found.ff.is_empty()
}

/// An imprint keeps every piece of a face without classifying it, so a face its
/// sections could not split, or that stands whole across one, would come back
/// looking finished with the imprint missing.
fn refuse_unsplit(unsplit: &[FaceId], whole: &[(FaceId, Point3, Point3)]) -> Result<(), AlgoError> {
    let face = unsplit
        .first()
        .copied()
        .or_else(|| whole.first().map(|&(face, _, _)| face));
    match face {
        Some(face) => Err(AlgoError::FaceSplitFailed(format!(
            "face {face:?} is cut by sections but split into nothing"
        ))),
        None => Ok(()),
    }
}

fn select_all(sub_faces: &[SubFace]) -> Vec<bop::SelectedFace> {
    sub_faces
        .iter()
        .map(|sub_face| bop::SelectedFace {
            face_id: sub_face.face_id,
            source_face: sub_face.source_face,
            reversed: false,
        })
        .collect()
}

/// Whether a piece of a tool face lies strictly inside the solid, off its
/// boundary: a piece lying on one of the solid's faces is no wall.
fn piece_lies_inside(
    topo: &Topology,
    body: SolidId,
    geoms: Option<&classifier::RayCastGeoms>,
    probe: &classifier::BoundaryProbe,
    piece: &SubFace,
    tol: Tolerance,
) -> Result<bool, AlgoError> {
    let sample = if let Some(point) = piece.interior_point {
        point
    } else if piece.interior_unclear {
        return Err(AlgoError::ClassificationFailed(format!(
            "no point of {:?} stands clear of its curves",
            piece.face_id
        )));
    } else {
        sample_face_interior(topo, piece.face_id, tol)?
    };
    let reads = |point: Point3| -> Result<Option<bool>, AlgoError> {
        if probe.point_on_boundary(point, tol.linear) {
            return Ok(None);
        }
        Ok(
            match classifier::classify_point_cached(topo, body, geoms, point)? {
                FaceClass::Inside => Some(true),
                FaceClass::Outside => Some(false),
                _ => None,
            },
        )
    };
    if let Some(inside) = reads(sample)? {
        return Ok(inside);
    }
    for point in face_interior_candidates(topo, piece.face_id, sample, tol)? {
        if let Some(inside) = reads(point)? {
            return Ok(inside);
        }
    }
    Ok(false)
}

/// The class of a sub-face lying on the opposing solid's boundary, from the
/// side that solid's material takes: behind the face ([`FaceClass::CoplanarSame`],
/// both bound material on the same side) or in front of it
/// ([`FaceClass::CoplanarOpposite`], the solids abut there). `None` when the
/// two steps off the face do not read one of each.
fn coincident_side(
    topo: &Topology,
    face_id: FaceId,
    sample: Point3,
    opposing: SolidId,
    geoms: Option<&classifier::RayCastGeoms>,
    tol: Tolerance,
) -> Result<Option<FaceClass>, AlgoError> {
    use brepkit_topology::face::FaceSurface;

    let face = topo.face(face_id)?;
    let raw = match face.surface() {
        FaceSurface::Plane { normal, .. } => *normal,
        surface => {
            let Some((u, v)) = surface.project_point(sample) else {
                return Ok(None);
            };
            surface.normal(u, v)
        }
    };
    let len = raw.length();
    if len < 1e-12 {
        return Ok(None);
    }
    let sign = if face.is_reversed() { -1.0 } else { 1.0 };
    // The coplanar classifier's off-plane probe distance, clear of the
    // boundary's `On` band at any tolerance.
    let reach = (100.0 * tol.linear).max(1e-3);
    let step = raw * (sign * reach / len);
    let front = classifier::classify_point_cached(topo, opposing, geoms, sample + step)?;
    let back = classifier::classify_point_cached(topo, opposing, geoms, sample - step)?;
    Ok(match (front, back) {
        (FaceClass::Outside, FaceClass::Inside) => Some(FaceClass::CoplanarSame),
        (FaceClass::Inside, FaceClass::Outside) => Some(FaceClass::CoplanarOpposite),
        _ => None,
    })
}

/// Alternative interior samples of a face whose first sample landed on the
/// opposing solid's boundary.
///
/// Points halfway from the sample toward the outer loop's vertices that stay
/// inside the outer loop and outside every hole, in the face's own parameter
/// space ([`classifier::FaceLoops2d`]).
fn face_interior_candidates(
    topo: &Topology,
    face_id: FaceId,
    sample: Point3,
    tol: Tolerance,
) -> Result<Vec<Point3>, AlgoError> {
    use brepkit_math::vec::Point2;

    let loops = classifier::FaceLoops2d::new(topo, face_id)?;
    if loops.outer.len() < 3 {
        return Ok(Vec::new());
    }
    let Some(p0) = loops.to_uv(sample) else {
        return Ok(Vec::new());
    };
    let step = (loops.outer.len() / 12).max(1);
    // An outline through a pole of the ball folds in `(u, v)`, and its
    // polygon can hold points on the far side of the ball: the face's own
    // wires tell.
    let trim = classifier::SphereFaceTrim::new(topo, face_id)?;
    let near = 10.0 * tol.linear;
    let mut candidates = Vec::new();
    // A thin face can lie within the tolerance of the opposing boundary
    // over most of its width and clear of it only near one of its edges: a
    // ball's sliver between a rod's rim and the ball's equator, 3e-7 inside
    // the rod's wall at most, is within 1e-7 of it up to its middle. Points
    // most of the way to the loop follow the halfway points.
    for deep in [false, true] {
        let mut found = 0;
        for corner in loops.outer.iter().step_by(step) {
            let q = if deep {
                Point2::new(
                    0.875.madd(corner.x() - p0.x(), p0.x()),
                    0.875.madd(corner.y() - p0.y(), p0.y()),
                )
            } else {
                Point2::new(0.5 * (p0.x() + corner.x()), 0.5 * (p0.y() + corner.y()))
            };
            if !loops.contains(q) {
                continue;
            }
            if let Some(p) = loops.to_3d(q)
                && (p - sample).length() > tol.linear
                && trim.as_ref().is_none_or(|t| t.holds_clear(p, near))
            {
                candidates.push(p);
                found += 1;
            }
            if found >= 8 {
                break;
            }
        }
    }
    if let Some(trim) = trim
        && let brepkit_topology::face::FaceSurface::Sphere(ball) = topo.face(face_id)?.surface()
    {
        candidates.extend(
            face_splitter::ball_spread(64)
                .map(|d| ball.center() + d * ball.radius())
                .filter(|&p| trim.holds_clear(p, near))
                .take(8),
        );
    }
    Ok(candidates)
}

/// A whole ring's holes as polygons in its `(u, v)`, each unwrapped along
/// its walk; `None` when a hole's walk does not close (it winds around the
/// tube or the ring).
fn ring_hole_polygons(
    topo: &Topology,
    face_id: FaceId,
    torus: &brepkit_math::surfaces::ToroidalSurface,
) -> Result<Option<Vec<Vec<brepkit_math::vec::Point2>>>, AlgoError> {
    use brepkit_math::vec::Point2;
    use std::f64::consts::{PI, TAU};
    let wrap = |d: f64| (d + PI).rem_euclid(TAU) - PI;
    let face = topo.face(face_id)?;
    let mut holes = Vec::with_capacity(face.inner_wires().len());
    for &wid in face.inner_wires() {
        let mut poly: Vec<Point2> = Vec::new();
        let mut push = |p: Point3| {
            let (u, v) = torus.project_point(p);
            let next = poly.last().map_or_else(
                || Point2::new(u, v),
                |last| Point2::new(last.x() + wrap(u - last.x()), last.y() + wrap(v - last.y())),
            );
            poly.push(next);
        };
        for oe in topo.wire(wid)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let (sp, ep) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            // A NURBS edge's knot span can run from its end vertex back.
            let at_t0 = edge.curve().evaluate_with_endpoints(t0, sp, ep);
            let (t0, t1) = if (at_t0 - sp).length() <= (at_t0 - ep).length() {
                (t0, t1)
            } else {
                (t1, t0)
            };
            let (a, b) = if oe.is_forward() { (t0, t1) } else { (t1, t0) };

            for k in 0..32_u32 {
                let t = (b - a).madd(f64::from(k) / 32.0, a);
                push(edge.curve().evaluate_with_endpoints(t, sp, ep));
            }
        }
        let (Some(&first), Some(&last)) = (poly.first(), poly.last()) else {
            continue;
        };

        let step_u = last.x() + wrap(first.x() - last.x());
        let step_v = last.y() + wrap(first.y() - last.y());
        if (step_u - first.x()).abs() > PI || (step_v - first.y()).abs() > PI {
            return Ok(None);
        }
        holes.push(poly);
    }
    Ok(Some(holes))
}

/// Whether `(u, v)`, shifted by whole turns to the hole's middle, lies inside
/// a hole polygon from [`ring_hole_polygons`].
fn in_uv_hole(hole: &[brepkit_math::vec::Point2], u: f64, v: f64) -> bool {
    use std::f64::consts::{PI, TAU};
    let Some(first) = hole.first() else {
        return false;
    };
    let (mut lo, mut hi) = (*first, *first);
    for p in hole {
        lo = brepkit_math::vec::Point2::new(lo.x().min(p.x()), lo.y().min(p.y()));
        hi = brepkit_math::vec::Point2::new(hi.x().max(p.x()), hi.y().max(p.y()));
    }
    let near = |x: f64, mid: f64| x + TAU * ((mid - x + PI) / TAU).floor();
    let at = brepkit_math::vec::Point2::new(
        near(u, f64::midpoint(lo.x(), hi.x())),
        near(v, f64::midpoint(lo.y(), hi.y())),
    );
    classify_2d::point_in_polygon_2d(at, hole)
}

/// The torus of a face bounded only by its collapsed seam placeholders
/// (zero-length lines on one vertex): the whole ring.
pub fn whole_ring(
    topo: &Topology,
    face_id: FaceId,
) -> Option<brepkit_math::surfaces::ToroidalSurface> {
    let face = topo.face(face_id).ok()?;
    let brepkit_topology::face::FaceSurface::Torus(torus) = face.surface() else {
        return None;
    };
    let wire = topo.wire(face.outer_wire()).ok()?;
    let collapsed = !wire.edges().is_empty()
        && wire.edges().iter().all(|oe| {
            topo.edge(oe.edge()).is_ok_and(|edge| {
                matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line)
                    && topo
                        .vertex(edge.start())
                        .ok()
                        .zip(topo.vertex(edge.end()).ok())
                        .is_some_and(|(a, b)| (a.point() - b.point()).length() < 1e-9)
            })
        });
    collapsed.then(|| torus.clone())
}

/// The middle of a torus face that is a partial revolution's whole tube
/// ([`classifier::partial_revolution_band`]): halfway round its ring-angle
/// band, opposite its seam on the tube. `None` for any other face.
fn partial_revolution_middle(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
) -> Result<Option<Point3>, AlgoError> {
    use brepkit_topology::edge::EdgeCurve;
    let brepkit_topology::face::FaceSurface::Torus(torus) = face.surface() else {
        return Ok(None);
    };
    if !face.inner_wires().is_empty() {
        return Ok(None);
    }
    let Some((u_start, span)) = classifier::partial_revolution_band(topo, face, torus)? else {
        return Ok(None);
    };
    for oe in topo.wire(face.outer_wire())?.edges() {
        let e = topo.edge(oe.edge())?;
        if e.start() == e.end() || matches!(e.curve(), EdgeCurve::Line) {
            continue;
        }
        let (_, seam_v) = torus.project_point(topo.vertex(e.start())?.point());
        return Ok(Some(torus.evaluate(
            0.5_f64.madd(span, u_start),
            seam_v + std::f64::consts::PI,
        )));
    }
    Ok(None)
}

/// The middle of a B-spline tube between two closed rims, each along one `u`
/// (a revolution part of a turn, stretched out of round): halfway along the
/// seam that joins the rims, and half a turn round the tube from it. `None`
/// for any other face.
fn spline_tube_middle(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
) -> Result<Option<Point3>, AlgoError> {
    use brepkit_topology::edge::EdgeCurve;
    /// How far a rim's `u` can stray and still be one `u`, in parts of the
    /// surface's range: far above a projection's error, far below a band.
    const ONE_U: f64 = 1e-3;

    let brepkit_topology::face::FaceSurface::Nurbs(surface) = face.surface() else {
        return Ok(None);
    };
    if !face.inner_wires().is_empty() || !surface.is_periodic_v() {
        return Ok(None);
    }
    let (u0, u1) = surface.domain_u();
    let turn = u1 - u0;
    let edges = topo.wire(face.outer_wire())?.edges();
    let mut rims = 0_usize;
    let mut on_seam = None;
    for oe in edges {
        let e = topo.edge(oe.edge())?;
        let (sp, ep) = (
            topo.vertex(e.start())?.point(),
            topo.vertex(e.end())?.point(),
        );
        let (t0, t1) = e.curve().domain_with_endpoints(sp, ep);
        let uv_at = |f: f64| {
            let p = e
                .curve()
                .evaluate_with_endpoints(f.madd(t1 - t0, t0), sp, ep);
            face.surface().project_point(p)
        };
        if e.start() == e.end() && !matches!(e.curve(), EdgeCurve::Line) {
            let Some(us) = [0.125, 0.375, 0.625, 0.875]
                .into_iter()
                .map(|f| uv_at(f).map(|(u, _)| u))
                .collect::<Option<Vec<_>>>()
            else {
                return Ok(None);
            };
            let apart = |u: f64| ((u - us[0]) / turn - ((u - us[0]) / turn).round()).abs();
            if us.iter().any(|&u| apart(u) > ONE_U) {
                return Ok(None);
            }
            rims += 1;
        } else if edges.iter().filter(|o| o.edge() == oe.edge()).count() == 2 {
            on_seam = on_seam.or_else(|| uv_at(0.5));
        } else {
            return Ok(None);
        }
    }
    let (2, Some((u, v))) = (rims, on_seam) else {
        return Ok(None);
    };
    let (v0, v1) = surface.domain_v();
    let across = v0 + (v - v0 + 0.5 * (v1 - v0)).rem_euclid(v1 - v0);
    Ok(Some(surface.evaluate(u, across)))
}

/// The side of an outer wire's edge that its face lies on, in the surface's
/// `(u, v)`.
struct FaceSide {
    /// The middle of the edge.
    middle: (f64, f64),
    /// A unit direction from the middle into the face.
    into: (f64, f64),
    /// How far along that direction the loop comes back, where it does.
    across: Option<f64>,
    /// `v` is an angle, as `u` is: the surface is a torus.
    v_turns: bool,
}

/// The side of edge `at` of an outer wire's `edges` that the face lies on.
///
/// The wire is read into the `(u, v)` of a cylinder, a cone, a sphere or a torus, each
/// point on the turn nearest the point before it. A loop that closes there
/// has the face on its left where it runs counterclockwise, and on its right
/// where it runs clockwise.
///
/// Each edge is read at `samples` places, an even number.
///
/// `None` for a plane or a NURBS surface, and for a loop that does not close
/// in `(u, v)`: one that winds round the surface, or passes a pole or an
/// apex.
fn face_side_in_uv(
    topo: &Topology,
    surface: &brepkit_topology::face::FaceSurface,
    edges: &[brepkit_topology::wire::OrientedEdge],
    at: usize,
    samples: usize,
) -> Result<Option<FaceSide>, AlgoError> {
    use brepkit_topology::face::FaceSurface;
    use std::f64::consts::{FRAC_PI_2, TAU};

    let v_turns = match surface {
        FaceSurface::Plane { .. } | FaceSurface::Nurbs(_) => return Ok(None),
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_) | FaceSurface::Sphere(_) => false,
        FaceSurface::Torus(_) => true,
    };
    let near = |x: f64, to: f64| x - TAU * ((x - to) / TAU).round();
    let mut loop_uv: Vec<(f64, f64)> = Vec::with_capacity(edges.len() * samples);
    let mut middle = None;
    for (index, oe) in edges.iter().enumerate() {
        let edge = topo.edge(oe.edge())?;
        let sp = topo.vertex(edge.start())?.point();
        let ep = topo.vertex(edge.end())?.point();
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        for k in 0..samples {
            #[allow(clippy::cast_precision_loss)]
            let along = k as f64 / samples as f64;
            let along = if oe.is_forward() { along } else { 1.0 - along };
            let p = edge
                .curve()
                .evaluate_with_endpoints((t1 - t0).madd(along, t0), sp, ep);
            let Some((mut u, mut v)) = surface.project_point(p) else {
                return Ok(None);
            };
            if let Some(&(last_u, last_v)) = loop_uv.last() {
                u = near(u, last_u);
                if v_turns {
                    v = near(v, last_v);
                }
                // A quarter turn in one step is a pole, an apex, or a loop
                // too coarse to read.
                if (u - last_u).abs() >= FRAC_PI_2 || (v_turns && (v - last_v).abs() >= FRAC_PI_2) {
                    return Ok(None);
                }
            }
            if index == at && k == samples / 2 {
                middle = Some(loop_uv.len());
            }
            loop_uv.push((u, v));
        }
    }
    let (Some(middle), Some(&first), Some(&last)) = (middle, loop_uv.first(), loop_uv.last())
    else {
        return Ok(None);
    };
    let closes =
        |x: f64, from: f64| (near(x, from) - x).abs() < 1e-6 && (x - from).abs() < FRAC_PI_2;
    if !closes(first.0, last.0) || (v_turns && !closes(first.1, last.1)) {
        return Ok(None);
    }
    let count = loop_uv.len();
    let area: f64 = (0..count)
        .map(|i| {
            let (a, b) = (loop_uv[i], loop_uv[(i + 1) % count]);
            a.0 * b.1 - b.0 * a.1
        })
        .sum();
    let (lo, hi) = loop_uv.iter().fold(
        ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN)),
        |(lo, hi), p| {
            (
                (lo.0.min(p.0), lo.1.min(p.1)),
                (hi.0.max(p.0), hi.1.max(p.1)),
            )
        },
    );
    if area.abs() <= 1e-6 * (hi.0 - lo.0) * (hi.1 - lo.1) {
        return Ok(None);
    }
    let (before, after) = (
        loop_uv[(middle + count - 1) % count],
        loop_uv[(middle + 1) % count],
    );
    let along = (after.0 - before.0, after.1 - before.1);
    let length = along.0.hypot(along.1);
    if length <= 0.0 {
        return Ok(None);
    }
    let side = area.signum() / length;
    let (from, left) = (loop_uv[middle], (-along.1 * side, along.0 * side));
    // The nearest place where a ray from the middle into the face meets a
    // chord of the loop, the two chords at the middle left out.
    let across = (0..count)
        .filter(|&i| i != middle && (i + 1) % count != middle)
        .filter_map(|i| {
            let (a, b) = (loop_uv[i], loop_uv[(i + 1) % count]);
            let chord = (b.0 - a.0, b.1 - a.1);
            let to_a = (a.0 - from.0, a.1 - from.1);
            let det = chord.0 * left.1 - chord.1 * left.0;
            if det.abs() <= 1e-14 {
                return None;
            }
            let reach = (chord.0 * to_a.1 - chord.1 * to_a.0) / det;
            let on_chord = (left.0 * to_a.1 - left.1 * to_a.0) / det;
            (reach > 0.0 && (0.0..=1.0).contains(&on_chord)).then_some(reach)
        })
        .min_by(f64::total_cmp);
    Ok(Some(FaceSide {
        middle: from,
        into: left,
        across,
        v_turns,
    }))
}

/// Sample a point in the interior of a face.
///
/// Uses the midpoint of the longest boundary edge, then offsets slightly
/// inward along (edge_tangent x face_normal) to get a point that is
/// reliably inside the face — unlike a vertex centroid, which can fall
/// outside non-convex faces.
///
/// The offset distance is scaled relative to the face's bounding box
/// diagonal to handle both very small and very large faces correctly.
fn sample_face_interior(
    topo: &Topology,
    face_id: FaceId,
    tol: Tolerance,
) -> Result<Point3, AlgoError> {
    use brepkit_math::vec::Vec3;

    let face = topo.face(face_id)?;
    let wire = topo.wire(face.outer_wire())?;
    let edges = wire.edges();

    if edges.is_empty() {
        return Err(AlgoError::FaceSplitFailed(format!(
            "face {face_id:?} has empty outer wire"
        )));
    }

    // Periodic faces bounded by closed curves (e.g. an unsplit cylinder
    // lateral wall between two full boundary circles): the closed-edge
    // midpoint lies on a v-extreme of the face, and the tangent-cross-normal
    // offset direction is unreliable there. Sample at the closed edge's u
    // and the midpoint of the face's v-range instead — interior in v by
    // construction, interior in u because the boundary curve spans the
    // full period.
    if !face.surface().is_planar() {
        let mut closed_mid: Option<Point3> = None;
        let mut v_min = f64::MAX;
        let mut v_max = f64::MIN;
        for oe in edges {
            let e = topo.edge(oe.edge())?;
            let sp = topo.vertex(e.start())?.point();
            let ep = topo.vertex(e.end())?.point();
            let (t0, t1) = e.curve().domain_with_endpoints(sp, ep);
            let mid = e
                .curve()
                .evaluate_with_endpoints(0.5_f64.madd(t1 - t0, t0), sp, ep);
            if e.start() == e.end()
                && !matches!(e.curve(), brepkit_topology::edge::EdgeCurve::Line)
                && closed_mid.is_none()
            {
                closed_mid = Some(mid);
            }
            for p in [sp, ep, mid] {
                if let Some((_, v)) = face.surface().project_point(p) {
                    v_min = v_min.min(v);
                    v_max = v_max.max(v);
                }
            }
        }
        // A torus band of a partial revolution is bounded by tube circles
        // that hold `u`, where the cylinder rule below would put the sample
        // on an end circle itself.
        if closed_mid.is_some() {
            if let Some(pt) = partial_revolution_middle(topo, face)? {
                return Ok(pt);
            }
            if let Some(pt) = spline_tube_middle(topo, face)? {
                return Ok(pt);
            }
        }
        // Only on a surface that wraps round in u: on an open B-spline a
        // closed edge is a hole bridged into the outline (its wire runs out
        // to it and back), and its u at the middle of the v range can land
        // on the hole's own rim.
        let wraps = match face.surface() {
            brepkit_topology::face::FaceSurface::Nurbs(s) => s.is_periodic_u(),
            _ => true,
        };
        if wraps
            && let Some(mid) = closed_mid
            && v_max - v_min > tol.linear
            && let Some((u, _)) = face.surface().project_point(mid)
            && let Some(pt) = face.surface().evaluate(u, 0.5 * (v_min + v_max))
        {
            return Ok(pt);
        }
    }

    let mut min_pt = Point3::new(f64::MAX, f64::MAX, f64::MAX);
    let mut max_pt = Point3::new(f64::MIN, f64::MIN, f64::MIN);
    let mut point_count = 0_usize;
    for oe in edges {
        let e = topo.edge(oe.edge())?;
        let sp = topo.vertex(e.start())?.point();
        let ep = topo.vertex(e.end())?.point();
        // A curved edge's middle too: a loop of one closed circle has a
        // single vertex, whose box is a point, and offsets scaled by it
        // never leave the rim.
        let (t0, t1) = e.curve().domain_with_endpoints(sp, ep);
        let mid = e
            .curve()
            .evaluate_with_endpoints(0.5_f64.madd(t1 - t0, t0), sp, ep);
        for p in [sp, ep, mid] {
            min_pt = Point3::new(
                min_pt.x().min(p.x()),
                min_pt.y().min(p.y()),
                min_pt.z().min(p.z()),
            );
            max_pt = Point3::new(
                max_pt.x().max(p.x()),
                max_pt.y().max(p.y()),
                max_pt.z().max(p.z()),
            );
            point_count += 1;
        }
    }
    if point_count == 0 {
        return Err(AlgoError::FaceSplitFailed(format!(
            "face {face_id:?}: could not compute bounding box (no valid edge vertices)"
        )));
    }
    let diag = (max_pt - min_pt).length();
    let offset_scale = (diag * 1e-4).max(tol.linear);

    // Take the longest boundary edge and evaluate at its midpoint. The
    // longest edge gives the most room for the inward offset, and its
    // midpoint is least likely to sit on a shared junction plane where
    // the axis-aligned classification rays graze adjacent faces.
    let mut first_oe = &edges[0];
    let mut first_index = 0;
    let mut best_len = 0.0_f64;
    for (index, oe) in edges.iter().enumerate() {
        let e = topo.edge(oe.edge())?;
        let sp = topo.vertex(e.start())?.point();
        let ep = topo.vertex(e.end())?.point();
        let len = (ep - sp).length();
        if len > best_len {
            best_len = len;
            first_oe = oe;
            first_index = index;
        }
    }
    let edge = topo.edge(first_oe.edge())?;
    let start_pos = topo.vertex(edge.start())?.point();
    let end_pos = topo.vertex(edge.end())?.point();
    let (t0, t1) = edge.curve().domain_with_endpoints(start_pos, end_pos);
    let t_mid = 0.5_f64.madd(t1 - t0, t0);
    let mid_pt = edge
        .curve()
        .evaluate_with_endpoints(t_mid, start_pos, end_pos);

    let tangent = edge
        .curve()
        .tangent_with_endpoints(t_mid, start_pos, end_pos);
    let surface = face.surface();

    let face_normal = if let Some((u, v)) = surface.project_point(mid_pt) {
        surface.normal(u, v)
    } else {
        // Plane: normal is constant
        match surface {
            brepkit_topology::face::FaceSurface::Plane { normal, .. } => *normal,
            _ => Vec3::new(0.0, 0.0, 1.0),
        }
    };

    // Inward direction: tangent x face_normal points into the face interior
    // (assuming CCW winding when viewed from the face normal direction)
    let inward = tangent.cross(face_normal);
    let inward_len = inward.length();

    let base_offset = if inward_len > 1e-12 {
        inward * (offset_scale / inward_len)
    } else {
        // Degenerate — use a tiny offset along the face normal instead
        face_normal * offset_scale
    };

    // For a planar face, verify the sample lands strictly inside the
    // (possibly concave) boundary polygon. The tangent×normal sign is
    // unreliable on inner/notch edges and reversed winding, and a
    // boundary-vertex centroid can fall in a concavity — e.g. the notch of an
    // L-shaped face left by a corner cut — so a centroid-based flip points the
    // sample OUTSIDE the face and into the opposing solid, misclassifying a
    // thin sliver. Project the boundary, then pick the offset sign (shrinking
    // the magnitude for strips thinner than the offset) that lands inside.
    if let brepkit_topology::face::FaceSurface::Plane { normal, .. } = surface {
        let mut poly = Vec::with_capacity(edges.len());
        for oe in edges {
            let e = topo.edge(oe.edge())?;
            poly.push(topo.vertex(oe.oriented_start(e))?.point());
        }
        // Arc-true boundary: a corner-only polygon chords every arc, and
        // for a face whose boundary is mostly arcs (a barrel's end ring
        // after a bracket fuse: two 135 degree rim arcs, two bridges, two
        // 135 degree bore arcs) it is a thin hexagon that excludes the
        // whole neighbourhood of every arc midpoint, so no offset
        // candidate passes and the last-resort interior point of that
        // hexagon lands in the bore, where the cut tool then reads the
        // untouched ring as Inside and drops it.
        let mut boundary: Vec<Point3> = Vec::with_capacity(edges.len() * 8);
        for oe in edges {
            let e = topo.edge(oe.edge())?;
            let sp = topo.vertex(oe.oriented_start(e))?.point();
            let ep = topo.vertex(oe.oriented_end(e))?.point();
            boundary.push(sp);
            if matches!(e.curve(), brepkit_topology::edge::EdgeCurve::Line) {
                continue;
            }
            let (ns, ne) = if oe.is_forward() { (sp, ep) } else { (ep, sp) };
            let (d0, d1) = e.curve().domain_with_endpoints(ns, ne);
            let mut samples: Vec<Point3> = (1..8)
                .map(|k| {
                    let t = (d1 - d0).madd(f64::from(k) / 8.0, d0);
                    e.curve().evaluate_with_endpoints(t, ns, ne)
                })
                .collect();
            if !oe.is_forward() {
                samples.reverse();
            }
            boundary.extend(samples);
        }
        // Every curved edge adds seven samples, so only a loop of one or two
        // straight edges, which bounds no area, has fewer than three points
        // and falls through to the centroid heuristic below.
        if inward_len > 1e-12 && boundary.len() >= 3 {
            let frame = plane_frame::PlaneFrame::from_plane_face(*normal, &poly);
            let poly2d: Vec<_> = boundary.iter().map(|p| frame.project(*p)).collect();
            let eps = classify_2d::boundary_eps(&poly2d);
            // The face's loops as the curves they are, holes included. A
            // sample in a hole is off the face (a ring's centre), and a
            // sampled polygon of a hole misses the sliver between each chord
            // and its arc, 1.9 deep on a radius-25 bore. A NURBS edge is
            // read through its Bezier control points, halved near a sample
            // until they settle its side, so a smaller margin reads the
            // curve closer. A weight of zero or less leaves them no hull of
            // the curve, and with no sample that can be vouched for, a
            // guess off the face would misclassify it.
            let Some(region) = brepkit_topology::planar::face_region_2d(
                topo,
                face_id,
                frame.origin(),
                frame.u_axis(),
                frame.v_axis(),
                tol.linear,
            )?
            else {
                return Err(AlgoError::FaceSplitFailed(format!(
                    "face {face_id:?}: a NURBS edge has a weight of zero or less or no \
                     parameter span, so no sample can be bounded"
                )));
            };
            // Try LARGE offsets first, then shrink. The base offset is
            // diag·1e-4 — a sample that close to the boundary edge can hug a
            // coincident interface plane of the opposing solid (a frustum
            // wall's longest edge lies ON the coincident bottom cap), where
            // the ray-cast classifier turns unstable and mirror-image walls
            // classify differently. A deeper sample is strictly better
            // whenever the containment check admits it; thin slivers reject
            // the large candidates and fall through to the fine scales. 28
            // halvings from 64 reach scale ~2.4e-7 (min offset
            // ~diag·2.4e-11), below any physically meaningful strip width.
            let mut candidates = Vec::with_capacity(56);
            let mut scale = 64.0_f64;
            for _ in 0..28 {
                for sign in [1.0_f64, -1.0] {
                    candidates.push(mid_pt + base_offset * (sign * scale));
                }
                scale *= 0.5;
            }
            if let Some(&cand) = candidates
                .iter()
                .find(|&&c| region.contains_clear(frame.project(c), eps))
            {
                return Ok(cand);
            }
            // A band narrower than twice eps (a ring a hundred-thousandth
            // wide) leaves no candidate that clears it by eps: halve the
            // margin until one does, down to about a millionth of eps, so
            // the sample sits near the middle of the band.
            let floor = eps * 0.5_f64.powi(20);
            let near: Vec<Point3> = candidates
                .into_iter()
                .filter(|&c| region.contains_clear(frame.project(c), floor))
                .collect();
            let mut margin = eps;
            for _ in 0..20 {
                margin *= 0.5;
                if let Some(&cand) = near
                    .iter()
                    .find(|&&c| region.contains_clear(frame.project(c), margin))
                {
                    return Ok(cand);
                }
            }
            // Near-zero-area face: try a robust interior point of the
            // projected outer boundary. It knows nothing of the holes, and
            // its last-resort path returns the vertex centroid, which can
            // fall outside a concave boundary, so check it as the offsets
            // are. If it fails, fall back to the edge midpoint (on the
            // boundary, never in a hole or exterior) rather than a
            // known-bad sample.
            let ip = classify_2d::sample_interior_point(&poly2d);
            if region.contains_clear(ip, floor) {
                return Ok(frame.evaluate(ip.x(), ip.y()));
            }
            return Ok(mid_pt);
        }
    }

    // Non-planar surfaces: the tangent×normal direction assumes CCW winding;
    // reversed or CW-wound faces flip it, sending the sample outside the
    // face. Use the boundary vertex centroid to pick the side that points
    // into the face.
    // Where the outer wire closes in the surface's `(u, v)`, its turning
    // direction there tells the side of the edge that the face lies on. That
    // holds for a reversed face and for a left-handed surface frame, where
    // the rules below do not.
    // The loop is read on chords, and a chord can stand off a curved edge
    // by more than a thin face is wide: the chords of such a face can cross
    // each other, and then they tell neither the side nor the way across.
    // So a face with no hole is read at four times the places on each edge
    // until two readings give the same side, and the same way across to a
    // tenth. Halfway across from the edge, the sample is clear of the edge,
    // which can lie on the other solid's boundary. A hole could hold that
    // place, so a face with holes takes the side only, from one fine
    // reading.
    let mut side = None;
    if inward_len > 1e-12 {
        if face.inner_wires().is_empty() {
            side = face_side_in_uv(topo, surface, edges, first_index, 8)?;
            for samples in [32, 128, 512] {
                let fine = face_side_in_uv(topo, surface, edges, first_index, samples)?;
                if let (Some(coarse), Some(fine)) = (&side, &fine)
                    && let (Some(far), Some(near)) = (coarse.across, fine.across)
                    && coarse.into.0 * fine.into.0 + coarse.into.1 * fine.into.1 > 0.0
                    && (far - near).abs() <= 0.1 * near
                    && let Some(on_surface) = surface.evaluate(
                        (0.5 * near).madd(fine.into.0, fine.middle.0),
                        (0.5 * near).madd(fine.into.1, fine.middle.1),
                    )
                {
                    return Ok(on_surface);
                }
                side = fine;
            }
        } else {
            side = face_side_in_uv(topo, surface, edges, first_index, 128)?;
        }
    }
    if let Some(FaceSide {
        middle: mid_uv,
        into: left,
        v_turns,
        ..
    }) = side
    {
        let turn = |d: f64| d - std::f64::consts::TAU * (d / std::f64::consts::TAU).round();
        // On a cylinder, a cone and a sphere, `v` is no angle that comes
        // round: only a torus's `v` is read on the nearest turn.
        let leans = |sign: f64| {
            surface
                .project_point(mid_pt + base_offset * sign)
                .map(|(u, v)| {
                    let dv = v - mid_uv.1;
                    turn(u - mid_uv.0) * left.0 + if v_turns { turn(dv) } else { dv } * left.1
                })
        };
        if let (Some(ahead), Some(behind)) = (leans(1.0), leans(-1.0))
            && ahead * behind < 0.0
        {
            let sign = if ahead > 0.0 { 1.0 } else { -1.0 };
            if let Some((u, v)) = surface.project_point(mid_pt + base_offset * sign)
                && let Some(on_surface) = surface.evaluate(u, v)
            {
                return Ok(on_surface);
            }
        }
    }

    let mut offset = base_offset;
    let centroid = {
        let mut sum = Vec3::new(0.0, 0.0, 0.0);
        let mut n = 0_usize;
        for oe in edges {
            let e = topo.edge(oe.edge())?;
            for vid in [e.start(), e.end()] {
                let p = topo.vertex(vid)?.point();
                sum += Vec3::new(p.x(), p.y(), p.z());
                n += 1;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        Point3::new(sum.x() / n as f64, sum.y() / n as f64, sum.z() / n as f64)
    };
    let toward = centroid - mid_pt;
    let (unit_offset, unit_toward) = (offset.at_unit_size(), toward.at_unit_size());
    let lean = unit_offset.dot(unit_toward);
    if lean.abs() > 0.1 * unit_offset.length() * unit_toward.length() {
        if lean < 0.0 {
            offset = offset * -1.0;
        }
    } else if inward_len > 1e-12 {
        // The centroid sits level with the edge (a hemisphere on its
        // equator: every boundary vertex on the rim, the centroid at the
        // ball's centre), so it cannot pick a side. The outer wire runs
        // counterclockwise about the surface normal, so the face lies to
        // the left of the edge as the wire traverses it.
        let along = if first_oe.is_forward() {
            tangent
        } else {
            tangent * -1.0
        };
        let left = face_normal.cross(along);
        offset = left * (offset_scale / left.length().max(1e-300));
    }

    let interior_pt = mid_pt + offset;

    // Project back onto the surface to ensure the point is on-surface
    if let Some((u, v)) = surface.project_point(interior_pt)
        && let Some(on_surface) = surface.evaluate(u, v)
    {
        return Ok(on_surface);
    }

    // Planes have no UV projection, but the inward offset is already in-plane,
    // so the offset point itself is the on-surface sample. This reaches a
    // planar face only when its sampled boundary has fewer than three points
    // (a loop of one or two straight edges).
    if matches!(surface, brepkit_topology::face::FaceSurface::Plane { .. }) && inward_len > 1e-12 {
        return Ok(interior_pt);
    }

    // Fallback: use the midpoint itself (it's on the boundary, not ideal
    // but better than a centroid that may be outside the face)
    Ok(mid_pt)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    /// A sub-face whose splitter found no point clear of its curves is not
    /// classified: the analytic split aborts rather than sample a point that
    /// could lie off the piece. The same face, merely unsampled, classifies.
    #[test]
    fn a_sub_face_with_no_clear_point_aborts_classification() {
        use brepkit_topology::test_utils::make_unit_cube_manifold_at;
        for unclear in [true, false] {
            let mut topo = Topology::new();
            let a = make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
            let b = make_unit_cube_manifold_at(&mut topo, 0.5, 0.5, 0.5);
            let shell = topo.solid(a).unwrap().outer_shell();
            let face = topo.shell(shell).unwrap().faces()[0];
            let mut builder =
                Builder::with_tolerance(topo, GfaArena::new(), a, b, Tolerance::default());
            builder.sub_faces = vec![SubFace {
                face_id: face,
                source_face: face,
                classification: FaceClass::Unknown,
                rank: Rank::A,
                interior_point: None,
                interior_unclear: unclear,
            }];
            let result = builder.classify_sub_faces();
            assert_eq!(
                matches!(result, Err(AlgoError::ClassificationFailed(_))),
                unclear,
                "unclear {unclear}: {result:?}"
            );
        }
    }
    use brepkit_math::vec::Vec3;
    use brepkit_topology::builder::{make_face_from_wire, make_polygon_wire};

    #[test]
    fn sample_face_interior_thin_l_frame_lands_in_strip() {
        // L-frame: a side-1.0001 square with a side-1.0 corner notch removed at
        // the origin, leaving a 0.0001-thin strip. The boundary-vertex centroid
        // (~0.667, ~0.667) falls inside the removed notch, so the old
        // centroid-based flip placed the sample outside the face. The sample
        // must instead land in the strip (one coordinate >= 1.0).
        let mut topo = Topology::new();
        let s = 1.0001;
        let n = 1.0;
        let pts = vec![
            Point3::new(n, 0.0, 0.0),
            Point3::new(s, 0.0, 0.0),
            Point3::new(s, s, 0.0),
            Point3::new(0.0, s, 0.0),
            Point3::new(0.0, n, 0.0),
            Point3::new(n, n, 0.0),
        ];
        let wire = make_polygon_wire(&mut topo, &pts, 1e-7).unwrap();
        let face = make_face_from_wire(&mut topo, wire).unwrap();

        let pt = sample_face_interior(&topo, face, Tolerance::default()).unwrap();
        // Strip check (not in the notch)...
        assert!(
            pt.x() >= n - 1e-9 || pt.y() >= n - 1e-9,
            "sample {pt:?} fell in the notch instead of the L-frame strip"
        );
        // ...and a direct interior-membership proof against the L-polygon.
        let frame = plane_frame::PlaneFrame::from_plane_face(Vec3::new(0.0, 0.0, 1.0), &pts);
        let poly2d: Vec<_> = pts.iter().map(|p| frame.project(*p)).collect();
        assert!(
            classify_2d::point_in_polygon_2d(frame.project(pt), &poly2d),
            "sample {pt:?} is not inside the L-frame polygon"
        );
    }

    /// A unit sphere's band between rims at x = 0.6 and 0.8 is no torus
    /// band, though its rim at 0.6 has one ring angle a quarter and three
    /// quarters of the way round: it has no partial revolution's middle.
    #[test]
    fn a_sphere_band_has_no_tube_middle() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::SphericalSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let mut topo = Topology::new();
        let x = Vec3::new(1.0, 0.0, 0.0);
        let mut rim = |at: f64| {
            let r = (1.0 - at * at).sqrt();
            let v = topo.add_vertex(Vertex::new(Point3::new(at, r, 0.0), 1e-7));
            // Its angle starts at +y, so a quarter and three quarters round
            // lie at +z and -z, both at ring angle 0.
            let circle =
                Circle3D::new_with_ref(Point3::new(at, 0.0, 0.0), x, r, Vec3::new(0.0, 1.0, 0.0))
                    .unwrap();
            (v, topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle))))
        };
        let ((va, ra), (vb, rb)) = (rim(0.6), rim(0.8));
        let level =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
        let arc = topo.add_edge(Edge::new(va, vb, EdgeCurve::Circle(level)));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(ra, true),
                    OrientedEdge::new(arc, true),
                    OrientedEdge::new(rb, false),
                    OrientedEdge::new(arc, false),
                ],
                true,
            )
            .unwrap(),
        );
        let face_id = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Sphere(SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 1.0).unwrap()),
        ));
        let face = topo.face(face_id).unwrap();
        assert!(partial_revolution_middle(&topo, face).unwrap().is_none());
    }

    /// A band of a torus: the outer quarter of the tube above the ring's
    /// plane, half way round the ring. Its longest edge is the half circle
    /// in that plane, and the vertex centroid lies level with that edge's
    /// middle. The sample is on the band for each direction of the wire and
    /// for a reversed face, clear of the half circle, which the other half
    /// of a ring shares.
    #[test]
    fn sample_face_interior_lands_on_a_torus_band_for_each_orientation() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let tol = Tolerance::default();
        let (x, y, z) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let origin = Point3::new(0.0, 0.0, 0.0);
        for reverse_wire in [false, true] {
            for reversed in [false, true] {
                let mut topo = Topology::new();
                let mut vertex = |p: Vec3| topo.add_vertex(Vertex::new(origin + p, tol.linear));
                let (low_near, low_far) = (vertex(x * 25.0), vertex(x * -25.0));
                let (top_near, top_far) = (vertex(x * 20.0 + z * 5.0), vertex(x * -20.0 + z * 5.0));
                let circle = |centre: Vec3, normal: Vec3, radius: f64, from: Vec3| {
                    EdgeCurve::Circle(
                        Circle3D::new_with_ref(origin + centre, normal, radius, from).unwrap(),
                    )
                };
                let low = topo.add_edge(Edge::new(
                    low_near,
                    low_far,
                    circle(Vec3::new(0.0, 0.0, 0.0), z, 25.0, x),
                ));
                let top = topo.add_edge(Edge::new(top_near, top_far, circle(z * 5.0, z, 20.0, x)));
                let far = topo.add_edge(Edge::new(
                    low_far,
                    top_far,
                    circle(x * -20.0, y, 5.0, x * -1.0),
                ));
                let near = topo.add_edge(Edge::new(
                    low_near,
                    top_near,
                    circle(x * 20.0, y * -1.0, 5.0, x),
                ));
                let mut edges = vec![
                    OrientedEdge::new(low, true),
                    OrientedEdge::new(far, true),
                    OrientedEdge::new(top, false),
                    OrientedEdge::new(near, false),
                ];
                if reverse_wire {
                    edges.reverse();
                    edges = edges
                        .iter()
                        .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
                        .collect();
                }
                let wire = topo.add_wire(Wire::new(edges, true).unwrap());
                let surface = FaceSurface::Torus(ToroidalSurface::new(origin, 20.0, 5.0).unwrap());
                let face = topo.add_face(if reversed {
                    Face::new_reversed(wire, vec![], surface)
                } else {
                    Face::new(wire, vec![], surface)
                });
                let p = sample_face_interior(&topo, face, tol).unwrap();
                let label =
                    format!("wire reversed {reverse_wire}, face reversed {reversed}: {p:?}");
                let from_axis = p.x().hypot(p.y());
                assert!(p.y() > 10.0, "{label}");
                assert!(p.z() > 1.0 && p.z() < 4.5, "{label}");
                assert!(from_axis > 20.5 && from_axis < 24.9, "{label}");
                let on_tube = (from_axis - 20.0).hypot(p.z());
                assert!((on_tube - 5.0).abs() < 1e-9, "{label}");
            }
        }
    }

    /// A tube cut from a ring held as a B-spline, between two of its tube
    /// circles and seamed along the ring: the sample is halfway round the
    /// ring between the rims and across the tube from the seam, for a short
    /// tube, for one more than half the ring, and for one over the
    /// B-spline's own closing side.
    #[test]
    fn sample_face_interior_lands_between_the_rims_of_a_b_spline_tube() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let tol = Tolerance::default();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let ring = ToroidalSurface::new(origin, 20.0, 5.0).unwrap();
        for (from, to) in [(0.6, 2.0), (0.4, 5.1), (5.5, 7.5)] {
            let mut topo = Topology::new();
            let mut rim = |u: f64| {
                let at = ring.evaluate(u, 0.8);
                let centre = Point3::new(20.0 * u.cos(), 20.0 * u.sin(), 0.0);
                let along = Vec3::new(-u.sin(), u.cos(), 0.0);
                let circle = Circle3D::new_with_ref(centre, along, 5.0, at - centre).unwrap();
                let v = topo.add_vertex(Vertex::new(at, tol.linear));
                (v, topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle))))
            };
            let ((near, near_rim), (far, far_rim)) = (rim(from), rim(to));
            let seam_circle = Circle3D::new_with_ref(
                Point3::new(0.0, 0.0, 5.0 * 0.8_f64.sin()),
                Vec3::new(0.0, 0.0, 1.0),
                5.0_f64.mul_add(0.8_f64.cos(), 20.0),
                Vec3::new(from.cos(), from.sin(), 0.0),
            )
            .unwrap();
            let seam = topo.add_edge(Edge::new(near, far, EdgeCurve::Circle(seam_circle)));
            let wire = topo.add_wire(
                Wire::new(
                    vec![
                        OrientedEdge::new(near_rim, false),
                        OrientedEdge::new(seam, true),
                        OrientedEdge::new(far_rim, true),
                        OrientedEdge::new(seam, false),
                    ],
                    true,
                )
                .unwrap(),
            );
            let surface = FaceSurface::Nurbs(ring.to_rational_nurbs().unwrap());
            let face = topo.add_face(Face::new(wire, vec![], surface));

            let p = sample_face_interior(&topo, face, tol).unwrap();
            let (u, v) = ring.project_point(p);
            let label = format!("{from} to {to}: {p:?} at ({u}, {v})");
            assert!((ring.evaluate(u, v) - p).length() < 1e-9, "{label}");
            let off = |angle: f64, about: f64| {
                let turns = (angle - about) / std::f64::consts::TAU;
                (turns - turns.round()).abs() * std::f64::consts::TAU
            };
            assert!(off(u, f64::midpoint(from, to)) < 0.1, "{label}");
            assert!(off(v, 0.8 + std::f64::consts::PI) < 0.1, "{label}");
        }
    }

    /// A band 0.001 wide on a cylinder, between two half ellipses that
    /// swing a unit along the axis. The upper half ellipse is two edges, so
    /// its sample chords stand 0.008 off it above the middle of the lower
    /// one: halfway to those chords is off the band. The sample is on the
    /// band.
    #[test]
    fn sample_face_interior_lands_on_a_thin_band_between_curved_edges() {
        use brepkit_math::curves::Ellipse3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        use std::f64::consts::PI;

        let tol = Tolerance::default();
        let width = 0.001;
        // The band is `-sin u < z < -sin u + width` for `u` from 0 to pi.
        let on = |u: f64, lift: f64| Point3::new(u.cos(), u.sin(), lift - u.sin());
        let mut topo = Topology::new();
        let mut vertex = |u: f64, lift: f64| topo.add_vertex(Vertex::new(on(u, lift), tol.linear));
        let (low_from, low_to) = (vertex(0.0, 0.0), vertex(PI, 0.0));
        let (up_from, up_split, up_to) = (
            vertex(0.0, width),
            vertex(0.3 * PI, width),
            vertex(PI, width),
        );
        let ellipse = |lift: f64| {
            EdgeCurve::Ellipse(
                Ellipse3D::new_with_ref(
                    Point3::new(0.0, 0.0, lift),
                    Vec3::new(0.0, 1.0, 1.0),
                    2f64.sqrt(),
                    1.0,
                    Vec3::new(0.0, 1.0, -1.0),
                )
                .unwrap(),
            )
        };
        let low = topo.add_edge(Edge::new(low_from, low_to, ellipse(0.0)));
        let up_near = topo.add_edge(Edge::new(up_from, up_split, ellipse(width)));
        let up_far = topo.add_edge(Edge::new(up_split, up_to, ellipse(width)));
        let side_far = topo.add_edge(Edge::new(low_to, up_to, EdgeCurve::Line));
        let side_near = topo.add_edge(Edge::new(low_from, up_from, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(low, true),
                    OrientedEdge::new(side_far, true),
                    OrientedEdge::new(up_far, false),
                    OrientedEdge::new(up_near, false),
                    OrientedEdge::new(side_near, false),
                ],
                true,
            )
            .unwrap(),
        );
        let cylinder =
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap();
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(cylinder)));
        // The lower half ellipse runs through the band's lowest place.
        let middle = topo.edge(low).unwrap().curve().clone();
        let (t0, t1) = middle.domain_with_endpoints(on(0.0, 0.0), on(PI, 0.0));
        let at_middle =
            middle.evaluate_with_endpoints(f64::midpoint(t0, t1), on(0.0, 0.0), on(PI, 0.0));
        assert!(
            (at_middle - on(PI / 2.0, 0.0)).length() < 1e-12,
            "{at_middle:?}"
        );

        let p = sample_face_interior(&topo, face, tol).unwrap();
        let above_low = p.z() + p.y();
        assert!((p.x().hypot(p.y()) - 1.0).abs() < 1e-9, "{p:?}");
        assert!(p.y() > 0.0, "{p:?}");
        assert!(above_low > 0.0 && above_low < width, "{p:?}: {above_low}");
    }

    #[test]
    fn sample_face_interior_planar_disc_lands_inside() {
        // A planar disc bounded by a single closed circle edge has a single
        // vertex, so a polygon of its vertices alone is degenerate. The sample
        // must still land inside the disc, not on the bounding circle (the
        // degenerate-polygon failure mode).
        use brepkit_topology::builder::make_circle_edge;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let mut topo = Topology::new();
        let edge = make_circle_edge(
            &mut topo,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.0,
            1e-7,
        )
        .unwrap();
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap());
        let face = make_face_from_wire(&mut topo, wire).unwrap();

        let pt = sample_face_interior(&topo, face, Tolerance::default()).unwrap();
        let r = pt.x().hypot(pt.y());
        // Strictly inside the unit disc. The degenerate-polygon failure mode
        // (point_in_polygon on a single projected vertex → boundary vertex)
        // would return a point on the circle (r == 1.0).
        assert!(
            r < 1.0 - 1e-9,
            "disc sample (r={r}) should be interior, not on the bounding circle"
        );
    }

    /// A ring in `z = 0` about the origin between radii `outer` and `hole`,
    /// the hole's circle starting `hole_turn` radians round from the outer's.
    fn ring_face(topo: &mut Topology, outer: f64, hole: f64, hole_turn: f64) -> FaceId {
        use brepkit_topology::builder::make_circle_edge_with_ref;
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let circle = |topo: &mut Topology, r: f64, turn: f64, forward: bool| {
            let edge = make_circle_edge_with_ref(
                topo,
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                r,
                Vec3::new(turn.cos(), turn.sin(), 0.0),
                1e-7,
            )
            .unwrap();
            topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, forward)], true).unwrap())
        };
        let outer = circle(topo, outer, 0.0, true);
        let hole = circle(topo, hole, hole_turn, false);
        topo.add_face(Face::new(
            outer,
            vec![hole],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ))
    }

    /// The radius about the origin of a face's sample, which must lie in
    /// `z = 0`.
    fn sample_radius(topo: &Topology, face: FaceId) -> f64 {
        let pt = sample_face_interior(topo, face, Tolerance::default()).unwrap();
        assert!(pt.z().abs() < 1e-9, "sample {pt:?} off its plane");
        pt.x().hypot(pt.y())
    }

    /// The radius of a ring's sample, which must lie in the ring's plane.
    fn ring_sample_radius(outer: f64, hole: f64, hole_turn: f64) -> f64 {
        let mut topo = Topology::new();
        let face = ring_face(&mut topo, outer, hole, hole_turn);
        sample_radius(&topo, face)
    }

    /// `quarters` quarter turns of the circle of radius `r` about the origin
    /// in `z = 0`, from `from` radians, as a rational quadratic NURBS.
    fn nurbs_arc(r: f64, from: f64, quarters: u32) -> brepkit_math::nurbs::curve::NurbsCurve {
        use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, SQRT_2};
        let mut knots = vec![0.0; 3];
        for k in 1..quarters {
            let t = f64::from(k) / f64::from(quarters);
            knots.extend([t, t]);
        }
        knots.extend([1.0; 3]);
        let (points, weights) = (0..=2 * quarters)
            .map(|k| {
                let angle = FRAC_PI_4.madd(f64::from(k), from);
                let (radius, weight) = if k % 2 == 0 {
                    (r, 1.0)
                } else {
                    (r * SQRT_2, FRAC_1_SQRT_2)
                };
                (
                    Point3::new(radius * angle.cos(), radius * angle.sin(), 0.0),
                    weight,
                )
            })
            .unzip();
        brepkit_math::nurbs::curve::NurbsCurve::new(2, knots, points, weights).unwrap()
    }

    /// A planar face in `z = 0` bounded by `outer` with the one hole `hole`.
    fn plane_face(
        topo: &mut Topology,
        outer: brepkit_topology::wire::WireId,
        hole: brepkit_topology::wire::WireId,
    ) -> FaceId {
        topo.add_face(brepkit_topology::face::Face::new(
            outer,
            vec![hole],
            brepkit_topology::face::FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ))
    }

    /// A ring whose outer loop is a NURBS upper half and a circular lower
    /// half, its circular hole of radius 24.6 starting a sixteenth of a turn
    /// round. The NURBS edge leaves the hole's circle exact, so the first
    /// offset (r 24.547), in the hole between two of its eighth-turn
    /// samples, is refused.
    #[test]
    fn sample_face_interior_nurbs_outer_edge_keeps_the_hole_exact() {
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::builder::make_circle_edge_with_ref;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let mut topo = Topology::new();
        let (origin, z) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        let va = topo.add_vertex(Vertex::new(Point3::new(25.0, 0.0, 0.0), 1e-7));
        let vb = topo.add_vertex(Vertex::new(Point3::new(-25.0, 0.0, 0.0), 1e-7));
        let upper = EdgeCurve::NurbsCurve(nurbs_arc(25.0, 0.0, 2));
        let upper = topo.add_edge(Edge::new(va, vb, upper));
        let circle = Circle3D::new_with_ref(origin, z, 25.0, Vec3::new(1.0, 0.0, 0.0)).unwrap();
        let lower = topo.add_edge(Edge::new(vb, va, EdgeCurve::Circle(circle)));
        let outer = Wire::new(
            vec![
                OrientedEdge::new(upper, true),
                OrientedEdge::new(lower, true),
            ],
            true,
        )
        .unwrap();
        let outer = topo.add_wire(outer);
        let turn = std::f64::consts::PI / 8.0;
        let hole = make_circle_edge_with_ref(
            &mut topo,
            origin,
            z,
            24.6,
            Vec3::new(turn.cos(), turn.sin(), 0.0),
            1e-7,
        )
        .unwrap();
        let hole = topo.add_wire(Wire::new(vec![OrientedEdge::new(hole, false)], true).unwrap());
        let face = plane_face(&mut topo, outer, hole);

        let r = sample_radius(&topo, face);
        assert!(r > 24.6 && r < 25.0, "ring sample at r={r}");
    }

    /// A ring in `z = 0` between a circle of radius `outer` about the origin
    /// and the closed NURBS curve `hole`.
    fn nurbs_ring_face(
        topo: &mut Topology,
        outer: f64,
        hole: brepkit_math::nurbs::curve::NurbsCurve,
    ) -> FaceId {
        use brepkit_topology::builder::make_circle_edge_with_ref;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let (origin, z) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        let outer =
            make_circle_edge_with_ref(topo, origin, z, outer, Vec3::new(1.0, 0.0, 0.0), 1e-7)
                .unwrap();
        let outer = topo.add_wire(Wire::new(vec![OrientedEdge::new(outer, true)], true).unwrap());
        let seam = topo.add_vertex(Vertex::new(hole.evaluate(0.0), 1e-7));
        let hole = topo.add_edge(Edge::new(seam, seam, EdgeCurve::NurbsCurve(hole)));
        let hole = topo.add_wire(Wire::new(vec![OrientedEdge::new(hole, false)], true).unwrap());
        plane_face(topo, outer, hole)
    }

    /// The sample radius of a ring between a circle of radius `outer` and a
    /// closed NURBS circle of radius `hole` starting `turn` radians round.
    fn nurbs_ring_sample_radius(outer: f64, hole: f64, turn: f64) -> f64 {
        let mut topo = Topology::new();
        let face = nurbs_ring_face(&mut topo, outer, nurbs_arc(hole, turn, 4));
        sample_radius(&topo, face)
    }

    /// A flat B-spline face over the square `|x|, |y| <= 10` in `z = 0`,
    /// open in both directions, with a round hole of radius 3 about the
    /// origin bridged into its one loop: the loop runs in from (10, 0) to the
    /// hole's vertex (3, 0), round the hole, and back out. The closed edge
    /// is a hole, not a rim of a band, so the sample must not take its u at
    /// the middle of the face's v range: that is (-3, 0), on the hole's rim.
    #[test]
    fn sample_face_interior_steps_off_a_bridged_hole_on_an_open_b_spline() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::face::{Face, FaceSurface};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let mut topo = Topology::new();
        let p = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let surface = NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                vec![p(-10.0, -10.0), p(-10.0, 10.0)],
                vec![p(10.0, -10.0), p(10.0, 10.0)],
            ],
            vec![vec![1.0, 1.0], vec![1.0, 1.0]],
        )
        .unwrap();
        let corners = [
            p(-10.0, -10.0),
            p(10.0, -10.0),
            p(10.0, 0.0),
            p(10.0, 10.0),
            p(-10.0, 10.0),
        ];
        let v: Vec<_> = corners
            .iter()
            .map(|&c| topo.add_vertex(Vertex::new(c, 1e-7)))
            .collect();
        let hole_v = topo.add_vertex(Vertex::new(p(3.0, 0.0), 1e-7));
        let line = |topo: &mut Topology, a, b| topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
        let sides: Vec<_> = (0..5)
            .map(|i| line(&mut topo, v[i], v[(i + 1) % 5]))
            .collect();
        let bridge = line(&mut topo, v[2], hole_v);
        let circle = Circle3D::new_with_ref(
            p(0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            3.0,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap();
        let hole = topo.add_edge(Edge::new(hole_v, hole_v, EdgeCurve::Circle(circle)));
        let wire = Wire::new(
            vec![
                OrientedEdge::new(sides[0], true),
                OrientedEdge::new(sides[1], true),
                OrientedEdge::new(bridge, true),
                OrientedEdge::new(hole, false),
                OrientedEdge::new(bridge, false),
                OrientedEdge::new(sides[2], true),
                OrientedEdge::new(sides[3], true),
                OrientedEdge::new(sides[4], true),
            ],
            true,
        )
        .unwrap();
        let wire = topo.add_wire(wire);
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface)));

        let pt = sample_face_interior(&topo, face, Tolerance::default()).unwrap();
        let r = pt.x().hypot(pt.y());
        assert!(pt.z().abs() < 1e-9, "sample {pt:?} off the face's plane");
        assert!(
            r > 3.1 && pt.x().abs() < 10.0 && pt.y().abs() < 10.0,
            "sample {pt:?} not clear of the hole"
        );
    }

    /// A NURBS hole with a zero weight has no control-point hull to bound
    /// it, so the face has no sample that can be vouched for: an error, not
    /// a guess.
    #[test]
    fn sample_face_interior_refuses_a_nurbs_hole_it_cannot_bound() {
        let arc = nurbs_arc(24.0, 0.0, 4);
        let mut weights = arc.weights().to_vec();
        weights[1] = 0.0;
        let hole = brepkit_math::nurbs::curve::NurbsCurve::new(
            2,
            arc.knots().to_vec(),
            arc.control_points().to_vec(),
            weights,
        )
        .unwrap();
        let mut topo = Topology::new();
        let face = nurbs_ring_face(&mut topo, 25.0, hole);
        assert!(sample_face_interior(&topo, face, Tolerance::default()).is_err());
    }

    /// A ring whose hole is a closed NURBS circle of radius 24.75, near the
    /// outer circle, starting a sixteenth of a turn round: the sample must
    /// clear the curve itself, where a polygon of its eighth-turn samples
    /// lets the first offset (r 24.68) through.
    #[test]
    fn sample_face_interior_nurbs_hole_is_read_along_its_curve() {
        let r = nurbs_ring_sample_radius(25.0, 24.75, std::f64::consts::PI / 8.0);
        assert!(r > 24.75 && r < 25.0, "ring sample at r={r}");
    }

    /// A ring a hundred-thousandth wide whose hole is a NURBS circle: the
    /// curve must be read ever closer as the margin shrinks, or no offset
    /// clears both loops and the sample falls back to the outer rim.
    #[test]
    fn sample_face_interior_thin_nurbs_ring_lands_on_the_band() {
        let r = nurbs_ring_sample_radius(25.0, 24.999_99, 0.0);
        assert!(r > 24.999_99 && r < 25.0, "ring sample at r={r}");
    }

    /// A ring, a planar face bounded by two concentric circles: its sample
    /// lies on the ring, not at the centre in its hole, where the solid it
    /// is classified against may have material (a disc fused into the ring:
    /// the ring read Inside there and was dropped).
    #[test]
    fn sample_face_interior_planar_ring_lands_on_the_ring() {
        let r = ring_sample_radius(25.0, 14.0, 0.0);
        assert!(r > 14.0 && r < 25.0, "ring sample at r={r}");
    }

    /// A thin ring whose hole's circle starts half a sampling step round
    /// from the outer's: the sample ray runs between two of the hole's
    /// sampled points, where its chord sits 1.9 inside the curve, so only
    /// the curve itself keeps the sample out of the hole.
    #[test]
    fn sample_face_interior_thin_ring_stays_off_the_hole_between_its_samples() {
        let r = ring_sample_radius(25.0, 24.9, std::f64::consts::PI / 8.0);
        assert!(r > 24.9 && r < 25.0, "ring sample at r={r}");
    }

    /// A ring a hundred-thousandth wide, thinner than the boundary margin
    /// every offset must clear: the sample still lands on the band, not at
    /// the centre of the outer boundary, which is in the hole.
    #[test]
    fn sample_face_interior_ring_thinner_than_the_margin_lands_on_the_band() {
        let r = ring_sample_radius(25.0, 24.999_99, 0.0);
        assert!(r > 24.999_99 && r < 25.0, "ring sample at r={r}");
    }

    /// The corners of a square from `corner` with sides `side`, counter-
    /// clockwise, each side cut into `cuts` equal pieces.
    fn cut_square(corner: (f64, f64), side: f64, cuts: u32) -> Vec<Point3> {
        let (x0, y0) = corner;
        let along = |k: u32| side * f64::from(k) / f64::from(cuts);
        let mut points = Vec::new();
        for k in 0..cuts {
            points.push(Point3::new(x0 + along(k), y0, 0.0));
        }
        for k in 0..cuts {
            points.push(Point3::new(x0 + side, y0 + along(k), 0.0));
        }
        for k in 0..cuts {
            points.push(Point3::new(x0 + side - along(k), y0 + side, 0.0));
        }
        for k in 0..cuts {
            points.push(Point3::new(x0, y0 + side - along(k), 0.0));
        }
        points
    }

    /// The sample of a 1000 square face with a unit square hole whose
    /// centre is the first offset candidate, 9.05 in from the middle of the
    /// first edge. Each of the hole's sides is cut into 1024 pieces, shorter
    /// than the face's boundary margin of 1.4e-3: line edges, or the knot
    /// spans of one degree-1 NURBS when `nurbs`.
    fn sample_beside_a_finely_cut_hole(nurbs: bool) -> Point3 {
        use brepkit_topology::builder::make_polygon_wire;
        use brepkit_topology::edge::{Edge, EdgeCurve};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let mut topo = Topology::new();
        let outer = make_polygon_wire(&mut topo, &cut_square((0.0, 0.0), 1000.0, 1), 1e-7).unwrap();
        let mut ring = cut_square((499.5, 8.55), 1.0, 1024);
        ring.reverse();
        let hole = if nurbs {
            let n = ring.len();
            ring.push(ring[0]);
            let mut knots = vec![0.0, 0.0];
            knots.extend((1..n).map(|k| k as f64 / n as f64));
            knots.extend([1.0, 1.0]);
            let weights = vec![1.0; ring.len()];
            let seam = topo.add_vertex(Vertex::new(ring[0], 1e-7));
            let curve =
                brepkit_math::nurbs::curve::NurbsCurve::new(1, knots, ring, weights).unwrap();
            let edge = topo.add_edge(Edge::new(seam, seam, EdgeCurve::NurbsCurve(curve)));
            topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap())
        } else {
            make_polygon_wire(&mut topo, &ring, 1e-7).unwrap()
        };
        let face = plane_face(&mut topo, outer, hole);
        sample_face_interior(&topo, face, Tolerance::default()).unwrap()
    }

    /// Whether a sample lies in the finely cut hole, or off the face.
    fn in_the_hole_or_off_the_face(pt: Point3) -> bool {
        let in_hole = (499.5..=500.5).contains(&pt.x()) && (8.55..=9.55).contains(&pt.y());
        let on_face = (0.0..1000.0).contains(&pt.x()) && (0.0..1000.0).contains(&pt.y());
        in_hole || !on_face || pt.z().abs() > 1e-9
    }

    /// A hole of line edges each shorter than the margin is still a hole.
    #[test]
    fn sample_face_interior_skips_a_hole_of_short_line_edges() {
        let pt = sample_beside_a_finely_cut_hole(false);
        assert!(!in_the_hole_or_off_the_face(pt), "sample {pt:?}");
    }

    /// A NURBS hole of knot spans each shorter than the margin is still a
    /// hole.
    #[test]
    fn sample_face_interior_skips_a_nurbs_hole_of_short_knot_spans() {
        let pt = sample_beside_a_finely_cut_hole(true);
        assert!(!in_the_hole_or_off_the_face(pt), "sample {pt:?}");
    }
}
