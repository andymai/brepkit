//! Phase FF: Face-face intersection detection.
//!
//! For each (face_a, face_b) pair across solids, computes intersection
//! curves. Results are stored as `IntersectionCurveDS` entries in the
//! GFA arena, with FF interferences referencing them by index.
//!
//! Each raw curve also gets a pave block spanning its full parameter
//! range, with topology vertices and an edge created at the endpoints.

use brepkit_math::aabb::Aabb3;
use brepkit_math::analytic_intersection;
use brepkit_math::madd::Madd;
use brepkit_math::nurbs::intersection as nurbs_isect;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::traits::ParametricCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;

use crate::builder::face_splitter::edge_curve_is_straight;
use crate::builder::same_domain::nurbs_patch_lies_on;
use crate::ds::{GfaArena, Interference, IntersectionCurveDS, Pave, PaveBlock};
use crate::error::AlgoError;

mod between_corners;
mod extrusion_rulings;

/// Default number of samples for NURBS intersection.
const NURBS_SAMPLES: usize = 32;

/// Default march step for NURBS-NURBS intersection.
const NURBS_MARCH_STEP: f64 = 0.01;

/// `BK_FF_TRACE=<x>`: report every face pair whose AABBs straddle that x, and
/// whether the pair was AABB-rejected. Diagnostic only, and resolved ONCE per
/// process — the pair loop runs hundreds of times per boolean and must not pay
/// an env lookup and allocation each iteration.
fn ff_trace_x() -> Option<f64> {
    static FF_TRACE: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *FF_TRACE.get_or_init(|| {
        std::env::var("BK_FF_TRACE")
            .ok()
            .and_then(|v| v.parse().ok())
    })
}

/// Detect face-face intersections between the two solids.
///
/// For each face pair (one from each solid), computes intersection
/// curves using surface-type-specific algorithms. Plane-plane line
/// curves are trimmed to the mutual overlap of the two faces; other
/// raw curves are stored untrimmed (boundary trimming is a later phase).
///
/// Creates topology vertices and edges for each intersection curve
/// endpoint, and a pave block spanning the full parameter range.
///
/// # Errors
///
/// Returns [`AlgoError`] if any topology lookup or intersection computation fails.
#[allow(clippy::too_many_lines)]
/// Cross-pair triple-junction registry: endpoints of trimmed plane-plane
/// sections that land near a face-boundary corner are pulled to ONE shared
/// junction point per corner, first refiner wins. Pairwise refinement alone
/// gives each pair its own solution (~1e-5 apart at a lattice corner where
/// four faces meet), and the disagreeing copies mint micro-sliver free edges.
#[derive(Default)]
struct JunctionRegistry {
    cells: std::collections::HashMap<(i64, i64, i64), Point3>,
    /// Per face pair, the EF vertices where a boundary edge of one face
    /// crosses the other: the exact ends of that pair's sections.
    crossings: std::collections::HashMap<(usize, usize), Vec<Point3>>,
}

impl JunctionRegistry {
    const CELL: f64 = 1e-4;
    const ADOPT_MAX: f64 = 1e-3;

    fn key(p: Point3) -> (i64, i64, i64) {
        #[allow(clippy::cast_possible_truncation)]
        let q = |v: f64| (v / Self::CELL).round() as i64;
        (q(p.x()), q(p.y()), q(p.z()))
    }

    fn lookup(&self, p: Point3, band: f64) -> Option<Point3> {
        let (kx, ky, kz) = Self::key(p);
        let mut best: Option<(f64, Point3)> = None;
        for dx in -1..=1_i64 {
            for dy in -1..=1_i64 {
                for dz in -1..=1_i64 {
                    if let Some(&j) = self.cells.get(&(kx + dx, ky + dy, kz + dz)) {
                        let d = (j - p).length();
                        if d <= band && best.is_none_or(|(bd, _)| d < bd) {
                            best = Some((d, j));
                        }
                    }
                }
            }
        }
        best.map(|(_, j)| j)
    }

    fn resolve(
        &mut self,
        topo: &Topology,
        fa: FaceId,
        fb: FaceId,
        p: Point3,
        tol: Tolerance,
    ) -> Point3 {
        let band = tol.linear * 1000.0;
        if let Some(j) = self.lookup(p, band) {
            return j;
        }
        // A cross-pair copy of an already-registered junction can sit up to
        // ~8e-4 away when the two pairs refined against boundary features
        // that themselves disagree at facet scale, which is outside the weld
        // band above. Adopt the existing junction only when it is
        // UNAMBIGUOUS: within the adoption ceiling and at least 10x closer
        // than the next-nearest junction (measured genuine junction spacing
        // is >= 1.1e-2, copies <= 7.9e-4 — a bimodal gap this guard encodes
        // rather than assumes).
        if let Some((d1, j1, d2)) = self.nearest_two(p)
            && d1 <= Self::ADOPT_MAX
            && d2 >= d1 * 10.0
        {
            return j1;
        }
        match snap_to_boundary_junction_band(topo, fa, fb, p, tol, band) {
            Some(j) => {
                self.cells.insert(Self::key(j), j);
                j
            }
            None => p,
        }
    }

    fn seed(&mut self, p: Point3) {
        if self.lookup(p, 1e-4).is_none() {
            self.cells.insert(Self::key(p), p);
        }
    }

    fn pair_key(fa: FaceId, fb: FaceId) -> (usize, usize) {
        (fa.index().min(fb.index()), fa.index().max(fb.index()))
    }

    fn add_crossing(&mut self, fa: FaceId, fb: FaceId, p: Point3) {
        self.crossings
            .entry(Self::pair_key(fa, fb))
            .or_default()
            .push(p);
    }

    fn crossings_of(&self, fa: FaceId, fb: FaceId) -> &[Point3] {
        self.crossings
            .get(&Self::pair_key(fa, fb))
            .map_or(&[], Vec::as_slice)
    }

    /// The pair's boundary crossing lying on `raw` within `band`, at a
    /// parameter within `step` of `t`, nearest `t`: where a window bisected
    /// against a sampled boundary polygon truly ends.
    fn crossing_on_curve(
        &self,
        fa: FaceId,
        fb: FaceId,
        raw: &RawCurve,
        t: f64,
        step: f64,
        band: f64,
    ) -> Option<(f64, Point3)> {
        let pts = self.crossings.get(&Self::pair_key(fa, fb))?;
        let periodic = matches!(raw.curve, EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_));
        let (dom_lo, dom_hi) = if periodic {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            (
                raw.t_range.0.min(raw.t_range.1),
                raw.t_range.0.max(raw.t_range.1),
            )
        };
        let gap = |s: f64, p: Point3| {
            (raw.curve.evaluate_with_endpoints(s, raw.p_start, raw.p_end) - p).length()
        };
        let mut best: Option<(f64, Point3)> = None;
        for &p in pts {
            let (mut lo, mut hi) = ((t - step).max(dom_lo), (t + step).min(dom_hi));
            if hi <= lo {
                continue;
            }
            for _ in 0..60 {
                let m1 = lo + (hi - lo) / 3.0;
                let m2 = hi - (hi - lo) / 3.0;
                if gap(m1, p) < gap(m2, p) {
                    hi = m2;
                } else {
                    lo = m1;
                }
            }
            let s = f64::midpoint(lo, hi);
            if gap(s, p) <= band && best.is_none_or(|(bs, _)| (s - t).abs() < (bs - t).abs()) {
                best = Some((s, p));
            }
        }
        best
    }

    fn nearest_two(&self, p: Point3) -> Option<(f64, Point3, f64)> {
        let mut best: Option<(f64, Point3)> = None;
        let mut second = f64::INFINITY;
        for &j in self.cells.values() {
            let d = (j - p).length();
            match best {
                Some((bd, _)) if d < bd => {
                    second = bd;
                    best = Some((d, j));
                }
                Some(_) => second = second.min(d),
                None => best = Some((d, j)),
            }
        }
        best.map(|(d, j)| (d, j, second))
    }
}

pub fn perform(
    topo: &mut Topology,
    solid_a: SolidId,
    solid_b: SolidId,
    tol: Tolerance,
    arena: &mut GfaArena,
) -> Result<(), AlgoError> {
    let faces_a = brepkit_topology::explorer::solid_faces(topo, solid_a)?;
    let faces_b = brepkit_topology::explorer::solid_faces(topo, solid_b)?;
    let operand_faces: std::collections::HashSet<FaceId> =
        faces_a.iter().chain(&faces_b).copied().collect();

    let mut junction_registry = JunctionRegistry::default();
    // Marched section ends, welded across pairs (see `section_end_vertex`).
    let mut ends: Vec<(Point3, brepkit_topology::vertex::VertexId)> = Vec::new();
    // Seed the registry with every vertex the earlier phases already minted
    // (operand vertices from block init plus VE/EE/VF/EF interference
    // vertices). A section endpoint refined here lands up to ~1e-3 from the
    // EF crossing another solver placed at the same physical corner (the
    // operands themselves disagree at that scale); without the seed the FF
    // side registers its own copy first-wins and the two anchors never
    // weld. Guarded adoption (band + 10x ambiguity ratio) does the rest.
    for pbs in arena.edge_pave_blocks.values() {
        for &pb_id in pbs {
            if let Some(pb) = arena.pave_blocks.get(pb_id) {
                for vid in [pb.start.vertex, pb.end.vertex] {
                    let resolved = arena.resolve_vertex(vid);
                    if let Ok(v) = topo.vertex(resolved) {
                        junction_registry.seed(v.point());
                    }
                }
                for pave in &pb.extra_paves {
                    let resolved = arena.resolve_vertex(pave.vertex);
                    if let Ok(v) = topo.vertex(resolved) {
                        junction_registry.seed(v.point());
                    }
                }
            }
        }
    }
    let mut edge_faces: std::collections::HashMap<brepkit_topology::edge::EdgeId, Vec<FaceId>> =
        std::collections::HashMap::new();
    for &fid in faces_a.iter().chain(&faces_b) {
        let face = topo.face(fid)?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wid)?.edges() {
                edge_faces.entry(oe.edge()).or_default().push(fid);
            }
        }
    }
    for interf in &arena.interference.ef {
        if let Interference::EF {
            edge,
            face,
            new_vertex: Some(vid),
            ..
        } = interf
            && let Ok(v) = topo.vertex(arena.resolve_vertex(*vid))
        {
            let owners = edge_faces.get(edge).map_or(&[][..], Vec::as_slice);
            for &owner in owners {
                // A seam runs inside its face, which lies on both sides of
                // it: no section of that face ends where it crosses one.
                if owners.iter().filter(|&&f| f == owner).count() == 1 {
                    junction_registry.add_crossing(owner, *face, v.point());
                }
            }
        }
    }

    // Pre-compute face AABBs for rejection
    let bboxes_a = compute_face_bboxes(topo, &faces_a, tol)?;
    let bboxes_b = compute_face_bboxes(topo, &faces_b, tol)?;

    // Collect all surface data upfront so we don't borrow topo immutably
    // while mutating it later.
    let surfs_a: Vec<FaceSurface> = faces_a
        .iter()
        .map(|&fa| topo.face(fa).map(|f| f.surface().clone()))
        .collect::<Result<_, _>>()?;
    let surfs_b: Vec<FaceSurface> = faces_b
        .iter()
        .map(|&fb| topo.face(fb).map(|f| f.surface().clone()))
        .collect::<Result<_, _>>()?;

    // Pre-compute v-parameter ranges for analytic surfaces (used by AA intersection)
    let v_ranges_a: Vec<Option<(f64, f64)>> = faces_a
        .iter()
        .zip(surfs_a.iter())
        .map(|(&fid, surf)| face_v_range(topo, fid, surf))
        .collect();
    let v_ranges_b: Vec<Option<(f64, f64)>> = faces_b
        .iter()
        .zip(surfs_b.iter())
        .map(|(&fid, surf)| face_v_range(topo, fid, surf))
        .collect();
    // Each face's trimmed extent, built on first use and shared by every
    // pair: a NURBS face's boundary polygon projects each of its samples
    // onto the surface.
    let extents_a: Vec<std::cell::OnceCell<Option<FaceExtent>>> =
        faces_a.iter().map(|_| std::cell::OnceCell::new()).collect();
    let extents_b: Vec<std::cell::OnceCell<Option<FaceExtent>>> =
        faces_b.iter().map(|_| std::cell::OnceCell::new()).collect();

    // Registry of endpoint vertices created for the EXACT faceted-ramp arcs
    // (see `trim_ellipse_to_boundary_crossings`). Adjacent treads share a
    // boundary line, so their arcs end at a bit-identical crossing point;
    // snapping the second arc's endpoint to the first's vertex chains the arcs
    // into one continuous split curve. Keyed by a fine quantization so only
    // genuinely-coincident crossings (well under the linear tolerance) merge.
    let mut exact_arc_vertices: std::collections::HashMap<
        (i64, i64, i64),
        brepkit_topology::vertex::VertexId,
    > = std::collections::HashMap::new();

    let ff_trace = ff_trace_x();

    for (idx_a, &fa) in faces_a.iter().enumerate() {
        let bbox_a = &bboxes_a[idx_a];
        let surf_a = &surfs_a[idx_a];

        for (idx_b, &fb) in faces_b.iter().enumerate() {
            let bbox_b = &bboxes_b[idx_b];

            let traced = ff_trace.is_some_and(|x| {
                bbox_a.min.x() - tol.linear <= x
                    && x <= bbox_a.max.x() + tol.linear
                    && bbox_b.min.x() - tol.linear <= x
                    && x <= bbox_b.max.x() + tol.linear
            });

            // AABB rejection
            if !bbox_a
                .expanded(tol.linear)
                .intersects(bbox_b.expanded(tol.linear))
            {
                if std::env::var("BK_RAWC").is_ok() {
                    log::debug!(
                        "RAWC-REJ a[{idx_a}]={} b[{idx_b}]={} A[{:.3},{:.3},{:.3}..{:.3},{:.3},{:.3}] B[{:.3},{:.3},{:.3}..{:.3},{:.3},{:.3}]",
                        surfs_a[idx_a].type_tag(),
                        surfs_b[idx_b].type_tag(),
                        bbox_a.min.x(),
                        bbox_a.min.y(),
                        bbox_a.min.z(),
                        bbox_a.max.x(),
                        bbox_a.max.y(),
                        bbox_a.max.z(),
                        bbox_b.min.x(),
                        bbox_b.min.y(),
                        bbox_b.min.z(),
                        bbox_b.max.x(),
                        bbox_b.max.y(),
                        bbox_b.max.z()
                    );
                }
                if traced {
                    log::debug!(
                        "FF_TRACE reject-aabb a={} b={} A[{:.2},{:.2},{:.2}..{:.2},{:.2},{:.2}] B[{:.2},{:.2},{:.2}..{:.2},{:.2},{:.2}]",
                        surfs_a[idx_a].type_tag(),
                        surfs_b[idx_b].type_tag(),
                        bbox_a.min.x(),
                        bbox_a.min.y(),
                        bbox_a.min.z(),
                        bbox_a.max.x(),
                        bbox_a.max.y(),
                        bbox_a.max.z(),
                        bbox_b.min.x(),
                        bbox_b.min.y(),
                        bbox_b.min.z(),
                        bbox_b.max.x(),
                        bbox_b.max.y(),
                        bbox_b.max.z()
                    );
                }
                continue;
            }

            let surf_b = &surfs_b[idx_b];

            let v_range_a = v_ranges_a[idx_a];
            let v_range_b = v_ranges_b[idx_b];
            let raw_curves = match (surf_a, surf_b) {
                (FaceSurface::Nurbs(na), FaceSurface::Nurbs(nb))
                    if nurbs_patch_lies_on(na, nb, bbox_a, bbox_b)
                        || nurbs_patch_lies_on(nb, na, bbox_b, bbox_a) =>
                {
                    coincident_boundary_curves(topo, (fa, na), (fb, nb))
                }
                (FaceSurface::Cylinder(cyl), FaceSurface::Nurbs(nurbs))
                    if let Some(lines) = extrusion_rulings::cylinder_extrusion_rulings(
                        cyl,
                        nurbs,
                        (bbox_a, bbox_b),
                        tol.linear,
                        v_range_a,
                    ) =>
                {
                    lines
                }
                (FaceSurface::Nurbs(nurbs), FaceSurface::Cylinder(cyl))
                    if let Some(lines) = extrusion_rulings::cylinder_extrusion_rulings(
                        cyl,
                        nurbs,
                        (bbox_a, bbox_b),
                        tol.linear,
                        v_range_b,
                    ) =>
                {
                    lines
                }
                (FaceSurface::Cylinder(cylinder), FaceSurface::Torus(torus))
                | (FaceSurface::Torus(torus), FaceSurface::Cylinder(cylinder))
                    if let Some(arcs) = level_tube_arcs(cylinder, torus)?
                        && meet_on_an_edge(
                            topo,
                            (fa, bbox_a),
                            (fb, bbox_b),
                            torus,
                            &arcs,
                            tol,
                        )? =>
                {
                    arcs
                }
                _ => compute_raw_curves(surf_a, surf_b, bbox_a, bbox_b, v_range_a, v_range_b)?,
            };
            if std::env::var("BK_RAWC").is_ok() {
                log::debug!(
                    "RAWC a[{idx_a}]={} b[{idx_b}]={} n={}",
                    surf_a.type_tag(),
                    surf_b.type_tag(),
                    raw_curves.len()
                );
            }
            // For plane-plane Line curves with all-straight-edge faces, trim
            // each curve to the mutual overlap of the two faces' clipped
            // ranges. Without this the section curve spans the union of both
            // face extents, producing over-long chords that cross face
            // boundaries mid-edge and corrupt the downstream face partition.
            // When a face's polygon is built but the line lies outside it the
            // overlap is empty and the curve is dropped; when a polygon can't
            // be built (or is non-convex) the raw curve is kept conservatively.
            let raw_curves: Vec<RawCurve> = if matches!(
                surf_a,
                FaceSurface::Plane { .. } | FaceSurface::Cylinder(_) | FaceSurface::Cone(_)
            ) && matches!(
                surf_b,
                FaceSurface::Plane { .. } | FaceSurface::Cylinder(_) | FaceSurface::Cone(_)
            ) {
                raw_curves
                    .into_iter()
                    .flat_map(|raw| {
                        split_plane_line_at_curved_boundaries(
                            topo, fa, fb, surf_a, surf_b, raw, tol,
                        )
                    })
                    .filter_map(|raw| {
                        if !matches!(raw.curve, EdgeCurve::Line) {
                            return Some(raw);
                        }
                        // A banded partner (cylinder/cone) admits an EXACT
                        // v-window clip: the section line lies ON the surface,
                        // and `project_point`'s v is affine along a straight
                        // line there, so the band limits map to exact line
                        // fractions. Without this, a plane×band Line section
                        // keeps its full span (the polygon clip below is
                        // Indeterminate for the band side), crosses the band
                        // overlong, and the plane-side splitter receives a
                        // dangling silhouette chain (the snap-slot wall).
                        let band = |surf: &FaceSurface,
                                    v_range: Option<(f64, f64)>|
                         -> Option<(f64, f64)> {
                            let (mut v0, mut v1) = v_range?;
                            if v1 < v0 {
                                std::mem::swap(&mut v0, &mut v1);
                            }
                            let (vs, ve) = match surf {
                                FaceSurface::Cylinder(c) => {
                                    (c.project_point(raw.p_start).1, c.project_point(raw.p_end).1)
                                }
                                FaceSurface::Cone(c) => {
                                    (c.project_point(raw.p_start).1, c.project_point(raw.p_end).1)
                                }
                                _ => return None,
                            };
                            let dv = ve - vs;
                            if dv.abs() < 1e-12 {
                                return None;
                            }
                            let f0 = (v0 - vs) / dv;
                            let f1 = (v1 - vs) / dv;
                            Some(if f0 <= f1 { (f0, f1) } else { (f1, f0) })
                        };
                        let mut lo = 0.0_f64;
                        let mut hi = 1.0_f64;
                        if let Some((b0, b1)) = band(surf_a, v_range_a) {
                            lo = lo.max(b0);
                            hi = hi.min(b1);
                        }
                        if let Some((b0, b1)) = band(surf_b, v_range_b) {
                            lo = lo.max(b0);
                            hi = hi.min(b1);
                        }
                        if hi - lo <= 0.0 {
                            return None;
                        }
                        let both_planes = matches!(surf_a, FaceSurface::Plane { .. })
                            && matches!(surf_b, FaceSurface::Plane { .. });
                        if !both_planes {
                            // Mixed pair: the exact band trim is the only clip
                            // applied — the plane-polygon clip below is
                            // calibrated for plane×plane sections, and running
                            // it on a banded pair's line disturbed the
                            // seam-anchored cylinder band splitting.
                            if lo > 0.0 || hi < 1.0 {
                                return trim_raw_line(&raw, lo, hi, tol);
                            }
                            return Some(raw);
                        }
                        if lo > 0.0 || hi < 1.0 {
                            let trimmed = trim_raw_line(&raw, lo, hi, tol)?;
                            return clip_trimmed_line_to_planes(topo, fa, fb, trimmed, tol);
                        }
                        let clip_a = clip_line_to_face(topo, fa, &raw);
                        let clip_b = clip_line_to_face(topo, fb, &raw);
                        match (clip_a, clip_b) {
                            // A face's polygon was built but the line lies
                            // entirely outside it: the mutual overlap is
                            // empty, so the section curve does not belong on
                            // this pair — drop it.
                            (FaceClip::Empty, _) | (_, FaceClip::Empty) => None,
                            // Both clips produced an interval: trim to the
                            // mutual overlap.
                            (FaceClip::Range(a), FaceClip::Range(b)) => {
                                let f0 = a.0.max(b.0);
                                let f1 = a.1.min(b.1);
                                trim_raw_line(&raw, f0, f1, tol).and_then(|mut piece| {
                                    // Unify junction endpoints ACROSS pairs:
                                    // at a lattice corner more than one pair
                                    // meets, and each pair's independent
                                    // refinement lands ~1e-5 apart, minting
                                    // micro-sliver free edges between the
                                    // copies. First refiner registers the
                                    // junction; every later endpoint within
                                    // the band adopts it EXACTLY.
                                    piece.p_start =
                                        junction_registry.resolve(topo, fa, fb, piece.p_start, tol);
                                    piece.p_end =
                                        junction_registry.resolve(topo, fa, fb, piece.p_end, tol);
                                    ((piece.p_start - piece.p_end).length() > tol.linear * 10.0)
                                        .then_some(piece)
                                })
                            }
                            // One face produced an interval, the other could
                            // not build a usable polygon (degenerate wire,
                            // non-line edges such as rounded-rect corner
                            // arcs, or a non-convex outline). The single
                            // interval is still a superset of the mutual
                            // overlap, so trim to it — keeping the raw curve
                            // here produced over-long chords that crossed
                            // the partner's arc sections mid-edge.
                            (FaceClip::Range(r), FaceClip::Indeterminate) => {
                                trim_line_short_of_hole(topo, fb, fa, &raw, r, tol)
                            }
                            (FaceClip::Indeterminate, FaceClip::Range(r)) => {
                                trim_line_short_of_hole(topo, fa, fb, &raw, r, tol)
                            }
                            // Neither face could build a usable polygon.
                            // Conservatively keep the raw curve and leave
                            // trimming to a later phase, unless the faces'
                            // own lines and arcs show they never meet on it.
                            (FaceClip::Indeterminate, FaceClip::Indeterminate) => {
                                (!exact_runs_disjoint(topo, fa, fb, &raw, tol.linear))
                                    .then_some(raw)
                            }
                        }
                    })
                    .collect()
            } else {
                raw_curves
            };

            // Exact faceted-ramp × cylinder/cone arc assembly. A thin planar
            // tread meeting a corner cylinder yields a closed ellipse whose
            // in-both arc is a sub-millimetre sliver: the 16-sample AABB
            // pre-filter below and the uniform-t restriction both drop it (no
            // sample lands in the band), so the cylinder never splits. When the
            // pair is {planar tread} × {cylinder/cone}, instead trim the
            // ellipse to the EXACT crossings of the tread's boundary lines with
            // the surface — shared between adjacent treads, so the arcs chain.
            // These exact arcs bypass the generic filters below.
            let (exact_arcs, raw_curves): (Vec<RawCurve>, Vec<RawCurve>) = {
                let ext_a = extents_a[idx_a]
                    .get_or_init(|| FaceExtent::new(topo, fa, surf_a, v_range_a, tol))
                    .as_ref();
                let ext_b = extents_b[idx_b]
                    .get_or_init(|| FaceExtent::new(topo, fb, surf_b, v_range_b, tol))
                    .as_ref();
                let mut exact = Vec::new();
                let mut rest = Vec::new();
                for raw in raw_curves {
                    if let (Some(ea), Some(eb)) = (ext_a, ext_b)
                        && let Some(arcs) = trim_ellipse_to_boundary_crossings(
                            topo, fa, fb, surf_a, surf_b, &raw, ea, eb, tol,
                        )
                    {
                        exact.extend(arcs);
                    } else {
                        rest.push(raw);
                    }
                }
                (exact, rest)
            };

            // Raw curves come from UNTRIMMED surface-surface intersection, so
            // a curve can lie entirely beyond both faces' trimmed extents
            // (e.g. tangency curvelets where a cone grazes a narrower
            // cylinder, or a full cap circle paired with a smaller distant
            // cap). Such curves fragment faces with spurious holes and bogus
            // sub-faces downstream. Keep a curve only if at least one sample
            // lies inside both faces' inflated AABBs. A fixed sample count
            // misses an in-both span much shorter than the curve (a marched
            // plane×cone conic spans the unbounded cone, so a small face's
            // true crossing can be a ~2mm sliver of a ~30mm curve); before
            // declaring a miss, refine with a density scaled to the smaller
            // face AABB dimension — the same escalation the in-both
            // restriction below applies to grazes.
            let bb_a = bbox_a.expanded(tol.linear * 10.0);
            let bb_b = bbox_b.expanded(tol.linear * 10.0);
            if traced {
                let [ln, ci, el, nu] = kind_counts(&raw_curves);
                log::debug!(
                    "FF_TRACE afterF1 a={} b={} n={} line={ln} circle={ci} ellipse={el} nurbs={nu}",
                    surf_a.type_tag(),
                    surf_b.type_tag(),
                    raw_curves.len()
                );
            }
            let raw_curves: Vec<RawCurve> = raw_curves
                .into_iter()
                .filter(|raw| {
                    const N: usize = 16;
                    let sample = |i: usize, n: usize| -> Point3 {
                        #[allow(clippy::cast_precision_loss)]
                        let f = i as f64 / n as f64;
                        // Line t_range is absolute arc length, not a
                        // normalized [0,1] span — sample by endpoint lerp.
                        if matches!(raw.curve, EdgeCurve::Line) {
                            raw.p_start + (raw.p_end - raw.p_start) * f
                        } else {
                            let t = raw.t_range.0 + (raw.t_range.1 - raw.t_range.0) * f;
                            raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end)
                        }
                    };
                    let in_both =
                        |p: Point3| -> bool { bb_a.contains_point(p) && bb_b.contains_point(p) };
                    // A straight section against a BANDED quadric partner
                    // admits an EXACT answer, so never sample one: the
                    // predicate is membership in bb_a ∩ bb_b, itself an AABB,
                    // so slab-clip the segment against it. Sampling is not
                    // merely wasteful here, it is unsound — the in-both window
                    // can be far shorter than the sample pitch. A kumiko
                    // lattice band cuts a bin's corner cylinder in a
                    // full-height generator (~20mm) whose true in-both span is
                    // one ~0.8mm opening, well under this filter's ~1.3mm
                    // pitch, so whether the section survived was aliasing luck:
                    // 12 of 16 band×cylinder pairs kept their generator and 4
                    // silently lost both, leaving 30 free edges that sent the
                    // whole kumiko export family to the mesh fallback.
                    //
                    // Deliberately NOT applied to plane×plane. The two tests
                    // can only disagree when the in-both window is shorter than
                    // the sample pitch, and on that difference set the inflated
                    // AABB is a gross over-approximation of a planar face, so
                    // the exact test also admits lines that cross bb_a ∩ bb_b
                    // while missing both faces. Widening it there admits two
                    // such lines into the dovetail A1-corner nub fuse and takes
                    // it from watertight to bnd=158. Plane×plane keeps the
                    // sampled test and stays theoretically susceptible to the
                    // same aliasing; no repro exhibits it, and closing it needs
                    // a test against true face extents rather than AABBs.
                    let banded_partner =
                        matches!(surf_a, FaceSurface::Cylinder(_) | FaceSurface::Cone(_))
                            || matches!(surf_b, FaceSurface::Cylinder(_) | FaceSurface::Cone(_));
                    if banded_partner && matches!(raw.curve, EdgeCurve::Line) {
                        if !segment_meets_both_boxes(raw.p_start, raw.p_end, bb_a, bb_b) {
                            return false;
                        }
                        // A planar partner's box covers more than its face:
                        // an L-shaped wall's box spans its notch, and a
                        // generator crossing only the notch is no section of
                        // the pair. Read against the plane's true outline, a
                        // line it misses entirely is dropped; one it meets is
                        // kept whole, so the band splitting is unchanged.
                        let misses =
                            |f| line_misses_plane_face(topo, f, raw.p_start, raw.p_end, tol.linear);
                        // A B-spline wall's surface runs on past its trim (an
                        // extruded outline notched by a slot), and a ruling
                        // across the notch lies on no face.
                        let off = |f, surf| line_off_nurbs_face(topo, f, surf, raw.p_start, raw.p_end);
                        return !(misses(fa) || misses(fb) || off(fa, surf_a) || off(fb, surf_b));
                    }
                    // A disc or ellipse face (one closed conic bounding it) has
                    // an exact extent: a line missing that region misses the
                    // face, however far into its box's corner it runs (a rod's
                    // cap against an oblique cut's plane).
                    if matches!(raw.curve, EdgeCurve::Line)
                        && matches!(surf_a, FaceSurface::Plane { .. })
                        && matches!(surf_b, FaceSurface::Plane { .. })
                        && (line_misses_conic_face(topo, fa, raw.p_start, raw.p_end)
                            || line_misses_conic_face(topo, fb, raw.p_start, raw.p_end))
                    {
                        return false;
                    }
                    if (0..=N).map(|i| sample(i, N)).any(in_both) {
                        return true;
                    }
                    // A marched section can meet both boxes along a run far
                    // shorter than any sample pitch tied to the faces' size (a
                    // scoop crossing a pocket wall 0.06 along a 25-long
                    // profile, where the wall's corner meets the scoop), so its
                    // chords are slab-tested like a line.
                    // A run only as long as the boxes' tolerance pad is two
                    // faces touching along an edge, not a section.
                    if matches!(raw.curve, EdgeCurve::NurbsCurve(_)) {
                        const M: usize = 256;
                        let pts: Vec<Point3> = (0..=M).map(|i| sample(i, M)).collect();
                        let run: f64 = pts
                            .windows(2)
                            .map(|w| segment_run_in_both_boxes(w[0], w[1], bb_a, bb_b))
                            .sum();
                        if run > 1e3 * tol.linear {
                            return true;
                        }
                    }
                    // Plane×plane lines that the sampled test missed get the
                    // exact answer against the faces' TRUE OUTLINES (the fix
                    // the AABB slab-clip could not safely provide here: an
                    // inflated AABB grossly over-approximates a planar face
                    // and admitted spurious lines into the A1-corner nub
                    // fuse). The in-both window of a lattice facet can be far
                    // under the sample pitch — a mitsukude band's 0.05 mm
                    // side facets lost 80+ real sections to this aliasing and
                    // sent every wall-pattern fuse to the mesh fallback.
                    // Polygon clips are hull ranges on non-convex outlines,
                    // so this can only over-admit (downstream trims);
                    // indeterminate polygons keep the historical drop.
                    if matches!(raw.curve, EdgeCurve::Line) {
                        let ca = clip_line_to_face(topo, fa, raw);
                        let cb = clip_line_to_face(topo, fb, raw);
                        return match (ca, cb) {
                            (FaceClip::Range(a), FaceClip::Range(b)) => {
                                a.0.max(b.0) < a.1.min(b.1) - 1e-9
                            }
                            // An outline with arcs (a rod's cap disc, a
                            // rounded-corner floor) reads exactly on its own
                            // curves.
                            (FaceClip::Empty, _) | (_, FaceClip::Empty) => false,
                            _ => {
                                let tol_lin = tol.linear;
                                match (
                                    line_face_intervals(topo, fa, raw.p_start, raw.p_end, tol_lin),
                                    line_face_intervals(topo, fb, raw.p_start, raw.p_end, tol_lin),
                                ) {
                                    (Some(ia), Some(ib)) => ia.iter().any(|a| {
                                        ib.iter().any(|b| a.0.max(b.0) < a.1.min(b.1) - 1e-9)
                                    }),
                                    _ => false,
                                }
                            }
                        };
                    }
                    if traced && std::env::var("BK_F2_TRACE").is_ok() {
                        let dist = |bb: &Aabb3, p: Point3| -> f64 {
                            let dx = (bb.min.x() - p.x()).max(0.0).max(p.x() - bb.max.x());
                            let dy = (bb.min.y() - p.y()).max(0.0).max(p.y() - bb.max.y());
                            let dz = (bb.min.z() - p.z()).max(0.0).max(p.z() - bb.max.z());
                            dx.max(dy).max(dz)
                        };
                        let da: Vec<f64> = (0..=N).map(|i| dist(&bb_a, sample(i, N))).collect();
                        let db: Vec<f64> = (0..=N).map(|i| dist(&bb_b, sample(i, N))).collect();
                        let fmin = |v: &[f64]| v.iter().copied().fold(f64::MAX, f64::min);
                        log::debug!(
                            "F2_TRACE drop-candidate {} min_dist_a={:.2e} min_dist_b={:.2e} span=({:.3},{:.3},{:.3})->({:.3},{:.3},{:.3})",
                            raw.curve.type_tag(),
                            fmin(&da),
                            fmin(&db),
                            raw.p_start.x(), raw.p_start.y(), raw.p_start.z(),
                            raw.p_end.x(), raw.p_end.y(), raw.p_end.z()
                        );
                    }
                    let approx_len: f64 = (0..N)
                        .map(|i| (sample(i + 1, N) - sample(i, N)).length())
                        .sum();
                    // Smallest POSITIVE extent: a planar face's bbox is flat
                    // along its normal, and that zero span says nothing about
                    // how finely the in-both region must be sampled.
                    let min_dim = |bb: &Aabb3| -> f64 {
                        let e = bb.max - bb.min;
                        [e.x(), e.y(), e.z()]
                            .into_iter()
                            .filter(|&s| s > tol.linear * 1e2)
                            .fold(f64::INFINITY, f64::min)
                    };
                    let dim_of = |a: &Aabb3, b: &Aabb3| -> f64 {
                        let d = min_dim(a).min(min_dim(b));
                        if d.is_finite() { d } else { tol.linear * 1e2 }
                    };
                    let dim = dim_of(&bb_a, &bb_b);
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let n_fine = ((8.0 * approx_len / dim).ceil() as usize).clamp(N, 1024);
                    n_fine > N && (0..=n_fine).map(|i| sample(i, n_fine)).any(in_both)
                })
                .collect();
            if traced {
                let [ln, ci, el, nu] = kind_counts(&raw_curves);
                log::debug!(
                    "FF_TRACE afterF2 a={} b={} n={} line={ln} circle={ci} ellipse={el} nurbs={nu}",
                    surf_a.type_tag(),
                    surf_b.type_tag(),
                    raw_curves.len()
                );
            }

            // Restrict surface-surface intersection curves to the region that
            // lies inside BOTH faces. `compute_raw_curves` works on the
            // unbounded surfaces; the analytic-analytic marcher already bounds
            // its curves, but the plane-analytic and algebraic paths return
            // the full surface-surface curve. A cylinder/cone or
            // cylinder/tilted-plane ellipse that meets the other face only
            // along a shared cap then reaches far past it and slits the
            // partner face's wire. Keep only the in-both span (curves only).
            let before_restrict = raw_curves.len();
            let raw_curves = restrict_curves_to_faces(
                topo,
                fa,
                fb,
                surf_a,
                surf_b,
                extents_a[idx_a]
                    .get_or_init(|| FaceExtent::new(topo, fa, surf_a, v_range_a, tol))
                    .as_ref(),
                extents_b[idx_b]
                    .get_or_init(|| FaceExtent::new(topo, fb, surf_b, v_range_b, tol))
                    .as_ref(),
                raw_curves,
                tol,
                &mut junction_registry,
                Some(&operand_faces),
            );
            if traced {
                log::debug!(
                    "FF_TRACE restrict a={} b={} {} -> {}",
                    surf_a.type_tag(),
                    surf_b.type_tag(),
                    before_restrict,
                    raw_curves.len()
                );
            }
            let raw_curves: Vec<RawCurve> = raw_curves
                .into_iter()
                .map(|raw| {
                    pull_ends_onto_corners(topo, arena, (fa, surf_a), (fb, surf_b), raw, tol)
                })
                .map(|raw| {
                    extend_ends_to_gap_corners(topo, arena, (fa, surf_a), (fb, surf_b), raw, tol)
                })
                .flat_map(|raw| {
                    if !matches!(raw.curve, EdgeCurve::NurbsCurve(_)) {
                        return vec![raw];
                    }
                    match onto_flush_spline_edges(topo, (fa, surf_a), (fb, surf_b), &raw, tol) {
                        Some(edges) => edges,
                        None => {
                            onto_lying_boundary_edge(topo, (fa, surf_a), (fb, surf_b), raw, tol)
                                .into_iter()
                                .collect()
                        }
                    }
                })
                .flat_map(|raw| split_lens_off_boundary_edge(topo, arena, fa, fb, raw, tol))
                .collect();
            let raw_curves = between_corners::section_between_corners(
                topo,
                arena,
                (fa, surf_a, extents_a[idx_a].get().and_then(Option::as_ref)),
                (fb, surf_b, extents_b[idx_b].get().and_then(Option::as_ref)),
                raw_curves,
                tol,
            );
            let raw_curves = drop_retraced_sections(raw_curves, tol);
            // Emit the EXACT faceted-ramp arcs with registry-aware endpoint
            // resolution: each arc's endpoints are bit-identical to the shared
            // boundary-line crossing of the adjacent tread's arc, so consult
            // the registry (and pre-existing paves/boundary vertices) and snap.
            for raw in &exact_arcs {
                emit_exact_arc(topo, arena, fa, fb, raw, tol, &mut exact_arc_vertices);
            }

            let piece_ends: Vec<Point3> = raw_curves
                .iter()
                .flat_map(|raw| [raw.p_start, raw.p_end])
                .collect();
            for raw in raw_curves {
                let mut raw = raw;
                let mut skip_face = None;
                // Closed Circle3D sections — produced by plane-sphere
                // intersections — get split at face-boundary crossings so
                // downstream face splitters see open arcs they can match
                // up. Without this, the closed curve is dropped by
                // `split_noseam_face_direct` and the spherical sub-face is
                // lost entirely.
                //
                // Note: the split here is structurally correct (the FF
                // arcs now have proper endpoints on the analytic face's
                // boundary), but `split_noseam_face_direct` still can't
                // form a single closed cap loop when 2+ arcs cross on a
                // sphere hemisphere (e.g. the great circles from x=0 and
                // y=0 planes meeting at the pole). The hemisphere falls
                // back to "unsplit" → the spherical sub-face is missing
                // from the GFA output → the boolean pipeline retries with
                // mesh boolean. Closing that gap requires generalising
                // the face splitter for multi-arc sphere hemispheres —
                // see `crates/algo/src/builder/face_splitter/mod.rs:138`
                // dispatch and `special_cases.rs::split_noseam_face_direct`.
                if let EdgeCurve::Circle(circle) = &raw.curve {
                    let is_closed = (raw.p_start - raw.p_end).length() < tol.linear;
                    if is_closed {
                        let crossings = closed_circle_boundary_crossings(topo, fa, fb, circle, tol);
                        if crossings.len() >= 2 {
                            emit_split_circle_arcs(
                                topo, arena, fa, fb, &raw, circle, &crossings, tol,
                            );
                            continue;
                        }
                        // Crossing no boundary twice, the circle lies wholly on
                        // a wall or off it but for a touch (a slab level with
                        // an oblique rim's peak), and one off it sections
                        // nothing.
                        let off_a_wall = [fa, fb].into_iter().any(|f| {
                            crate::classifier::LateralTrim::new(topo, f)
                                .ok()
                                .flatten()
                                .is_some_and(|trim| {
                                    (0..8)
                                        .filter(|&k| {
                                            let t = std::f64::consts::FRAC_PI_4 * f64::from(k);
                                            !trim.holds(circle.evaluate(t), 10.0 * tol.linear)
                                        })
                                        .count()
                                        > 4
                                })
                        });
                        if off_a_wall {
                            continue;
                        }
                        // A circle running along one face's inscribed boundary
                        // sections only the plane it lies in, and only once:
                        // both hemispheres of a faceted sphere yield it.
                        if let Some(traced) =
                            inscribed_boundary_traced_by(topo, fa, fb, circle, tol)
                        {
                            let plane = if traced == fa { fb } else { fa };
                            if closed_circle_sections(arena, plane, circle, tol) {
                                continue;
                            }
                            skip_face = Some(traced);
                        }
                    }
                }

                // Create topology vertices at the curve endpoints.
                // For closed curves (Circle/Ellipse), start and end are the same
                // 3D point — reuse one vertex for correct seam topology.
                //
                // Snap to existing vertices (from input face boundaries or
                // earlier intersection curves) when within tolerance. This is
                // the PutPavesOnCurve equivalent: it ensures intersection curve
                // endpoints share vertices with face boundaries, so the face
                // splitter produces sub-faces with consistent vertex identity.
                let is_closed = (raw.p_start - raw.p_end).length() < tol.linear;

                // For closed curves the start/end point is at an arbitrary
                // curve parameter. If an existing boundary vertex of either
                // face already lies on the curve (e.g. the seam vertex of a
                // coincident cap circle), adopt it as the seam and shift the
                // parameter range to start there — so the section edge and
                // the existing boundary edge share endpoint identity and can
                // be linked into a CommonBlock by `link_existing`.
                //
                // Only safe when the circle stays inside (or on) both faces:
                // a circle that properly crosses a face boundary must keep
                // the legacy fresh-seam path so the downstream splitter can
                // trim it to the in-face arcs.
                let adopted_seam = match &raw.curve {
                    EdgeCurve::Circle(c)
                        if is_closed
                            && !closed_circle_crosses_face_boundaries(topo, fa, fb, c, tol) =>
                    {
                        find_boundary_vertex_on_curve(topo, fa, fb, &raw.curve, tol)
                    }
                    _ => None,
                };
                if let Some((_, t_seam, p_seam)) = adopted_seam {
                    let span = raw.t_range.1 - raw.t_range.0;
                    raw.t_range = (t_seam, t_seam + span);
                    raw.p_start = p_seam;
                    raw.p_end = p_seam;
                } else if is_closed
                    && let Some((t_seam, p_seam)) =
                        ellipse_seam_crossing(topo, fa, fb, surf_a, surf_b, &raw.curve)
                {
                    // An oblique plane's ellipse around a whole wall starts
                    // at its frame's origin; the wall's seam line crosses it
                    // elsewhere, and the band splitter needs the loop to
                    // start where it meets the seam.
                    let span = raw.t_range.1 - raw.t_range.0;
                    raw.t_range = (t_seam, t_seam + span);
                    raw.p_start = p_seam;
                    raw.p_end = p_seam;
                } else if is_closed
                    && let Some((t_seam, p_seam)) = torus_meridian_start(surf_a, surf_b, &raw.curve)
                {
                    // A torus's section circles start on its reference lines
                    // (the meridian and equator through the torus's vertex),
                    // so the band splitter can seam them along one of them.
                    let span = raw.t_range.1 - raw.t_range.0;
                    raw.t_range = (t_seam, t_seam + span);
                    raw.p_start = p_seam;
                    raw.p_end = p_seam;
                }

                if !is_closed {
                    run_on_to_grazed_junctions(topo, arena, (fa, fb), &mut raw, &piece_ends, tol);
                }
                let marched = matches!(raw.curve, EdgeCurve::NurbsCurve(_));
                let start_vid = match adopted_seam {
                    Some((vid, _, _)) => vid,
                    None => section_end_vertex(
                        topo,
                        arena,
                        (fa, fb),
                        raw.p_start,
                        marched.then_some(&mut ends),
                        tol,
                    ),
                };
                let end_vid = if is_closed {
                    start_vid
                } else {
                    section_end_vertex(
                        topo,
                        arena,
                        (fa, fb),
                        raw.p_end,
                        marched.then_some(&mut ends),
                        tol,
                    )
                };

                if !is_closed && start_vid == end_vid && within_its_vertex(topo, start_vid, &raw)? {
                    continue;
                }

                let edge = Edge::new(start_vid, end_vid, raw.curve.clone());
                let edge_id = topo.add_edge(edge);

                let start_pave = Pave::new(start_vid, raw.t_range.0);
                let end_pave = Pave::new(end_vid, raw.t_range.1);
                let pb = PaveBlock::new(edge_id, start_pave, end_pave);
                let pb_id = arena.pave_blocks.alloc(pb);

                let curve_index = arena.curves.len();
                if traced {
                    log::debug!(
                        "FF_TRACE emit a={} b={} curve#{curve_index} {} z[{:.3},{:.3}] y[{:.3},{:.3}]",
                        surf_a.type_tag(),
                        surf_b.type_tag(),
                        raw.curve.type_tag(),
                        raw.bbox.min.z(),
                        raw.bbox.max.z(),
                        raw.bbox.min.y(),
                        raw.bbox.max.y()
                    );
                }
                arena.curves.push(IntersectionCurveDS {
                    curve: raw.curve,
                    face_a: fa,
                    face_b: fb,
                    bbox: raw.bbox,
                    pave_blocks: vec![pb_id],
                    t_range: raw.t_range,
                });

                arena.interference.ff.push(Interference::FF {
                    f1: fa,
                    f2: fb,
                    curve_index,
                });
                if let Some(face) = skip_face {
                    arena.curve_skip_faces.insert(curve_index, vec![face]);
                }

                log::debug!(
                    "FF: faces {fa:?} and {fb:?} intersect (curve_index={curve_index}, \
                     edge={edge_id:?}, pb={pb_id:?})",
                );
            }
        }
    }

    // `BK_FF_DUMP=1`: print every stored FF section (face pair + curve
    // bounding box), sorted, for run-to-run determinism diffs.
    if std::env::var("BK_FF_DUMP").is_ok() {
        let mut rows: Vec<String> = arena
            .curves
            .iter()
            .map(|c| {
                format!(
                    "FFDUMP a={:?} b={:?} bb=({:.6},{:.6},{:.6})..({:.6},{:.6},{:.6})",
                    c.face_a,
                    c.face_b,
                    c.bbox.min.x(),
                    c.bbox.min.y(),
                    c.bbox.min.z(),
                    c.bbox.max.x(),
                    c.bbox.max.y(),
                    c.bbox.max.z()
                )
            })
            .collect();
        rows.sort();
        for r in rows {
            log::debug!("{r}");
        }
    }

    Ok(())
}

/// Whether an open section piece whose two ends took one vertex lies no
/// farther from it than its ends do: a crumb left where a section runs off a
/// face's edge, not a loop. A fitted section's end lies a fitting error off
/// the edge it stops at, and the section goes on past the edge that far
/// (1.2e-4 beyond a rim, both ends taking the rim's vertex). The piece bounds
/// nothing, and kept it stays in the result as an edge run out and back.
fn within_its_vertex(
    topo: &Topology,
    vertex: brepkit_topology::vertex::VertexId,
    raw: &RawCurve,
) -> Result<bool, AlgoError> {
    const SAMPLES: u32 = 16;
    let at = topo.vertex(vertex)?.point();
    let ends = (raw.p_start - at).length().max((raw.p_end - at).length());
    let (t0, t1) = raw.t_range;
    Ok((1..SAMPLES).all(|k| {
        let t = t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES);
        let p = raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end);
        (p - at).length() <= ends * (1.0 + 1e-9)
    }))
}

/// The vertex a section ends at: an operand vertex or a boundary vertex of
/// either face, else, for a marched section (`ends` given), another marched
/// section's end within ten times the tolerance (two sections marched to one
/// triple junction from different pairs land a few 1e-7 apart), else a new
/// one.
fn section_end_vertex(
    topo: &mut Topology,
    arena: &GfaArena,
    (fa, fb): (FaceId, FaceId),
    p: Point3,
    ends: Option<&mut Vec<(Point3, brepkit_topology::vertex::VertexId)>>,
    tol: Tolerance,
) -> brepkit_topology::vertex::VertexId {
    if let Some(vid) = super::helpers::find_nearby_pave_vertex(topo, arena, p, tol)
        .or_else(|| find_nearby_face_vertex(topo, fa, p, tol))
        .or_else(|| find_nearby_face_vertex(topo, fb, p, tol))
    {
        return vid;
    }
    if let Some(vid) = super::helpers::ef_crossing_vertex(topo, arena, (fa, fb), p)
        .or_else(|| super::helpers::pave_vertex_within_tolerance(topo, arena, p, tol.linear, tol))
    {
        return vid;
    }
    let Some(ends) = ends else {
        return topo.add_vertex(Vertex::new(p, tol.linear));
    };
    let weld = 10.0 * tol.linear;
    if let Some(&(_, vid)) = ends
        .iter()
        .filter(|(q, _)| (*q - p).length() <= weld)
        .min_by(|a, b| (a.0 - p).length().total_cmp(&(b.0 - p).length()))
    {
        return vid;
    }
    let vid = topo.add_vertex(Vertex::new(p, tol.linear));
    ends.push((p, vid));
    vid
}

/// A boundary edge as 64 chords, with the largest gap between a chord's
/// midpoint and the edge at that chord's middle parameter.
fn edge_chords(topo: &Topology, edge: &brepkit_topology::edge::Edge) -> Option<(Vec<Point3>, f64)> {
    const CHORDS: u32 = 64;
    let a = topo.vertex(edge.start()).ok()?.point();
    let b = topo.vertex(edge.end()).ok()?.point();
    let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
    let at = |f: f64| {
        edge.curve()
            .evaluate_with_endpoints((t1 - t0).madd(f, t0), a, b)
    };
    let along: Vec<Point3> = (0..=CHORDS)
        .map(|k| at(f64::from(k) / f64::from(CHORDS)))
        .collect();
    let sag = (0..CHORDS)
        .map(|k| {
            let (p, q) = (along[k as usize], along[k as usize + 1]);
            let mid = p + (q - p) * 0.5;
            (at((f64::from(k) + 0.5) / f64::from(CHORDS)) - mid).length()
        })
        .fold(0.0, f64::max);
    Some((along, sag))
}

/// A box holding a boundary edge: its ends for a line, its whole circle or
/// ellipse, a NURBS curve's control points.
fn edge_hull_box(topo: &Topology, edge: &brepkit_topology::edge::Edge) -> Option<Aabb3> {
    let reach = |center: Point3, r: f64| {
        Aabb3::from_points([center - Vec3::new(r, r, r), center + Vec3::new(r, r, r)])
    };
    match edge.curve() {
        EdgeCurve::Line => Aabb3::try_from_points([
            topo.vertex(edge.start()).ok()?.point(),
            topo.vertex(edge.end()).ok()?.point(),
        ]),
        EdgeCurve::Circle(c) => Some(reach(c.center(), c.radius())),
        EdgeCurve::Ellipse(e) => Some(reach(e.center(), e.semi_major().max(e.semi_minor()))),
        EdgeCurve::NurbsCurve(n) => Aabb3::try_from_points(n.control_points().iter().copied()),
    }
}

/// Distance from `q` to a polyline.
fn polyline_gap(along: &[Point3], q: Point3) -> f64 {
    along
        .windows(2)
        .map(|w| {
            let seg = w[1] - w[0];
            let len2 = seg.dot(seg);
            let s = if len2 > 0.0 {
                ((q - w[0]).dot(seg) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (q - (w[0] + seg * s)).length()
        })
        .fold(f64::INFINITY, f64::min)
}

/// The edges of a face's outer and inner wires.
fn face_boundary_edges(
    topo: &Topology,
    face: FaceId,
) -> impl Iterator<Item = &brepkit_topology::edge::Edge> {
    topo.face(face)
        .ok()
        .into_iter()
        .flat_map(|f| std::iter::once(f.outer_wire()).chain(f.inner_wires().iter().copied()))
        .filter_map(|wid| topo.wire(wid).ok())
        .flat_map(|wire| wire.edges().iter())
        .filter_map(|oe| topo.edge(oe.edge()).ok())
}

/// A section along an edge's curve, its range running forward: an edge
/// stored against its curve reads its domain backwards, and the section's
/// trims split the curve at its start and then its end.
fn forward_raw(
    curve: EdgeCurve,
    bbox: Aabb3,
    (t0, t1): (f64, f64),
    (a, b): (Point3, Point3),
) -> RawCurve {
    let (t_range, p_start, p_end) = if t0 <= t1 {
        ((t0, t1), a, b)
    } else {
        ((t1, t0), b, a)
    };
    RawCurve {
        curve,
        bbox,
        t_range,
        p_start,
        p_end,
    }
}

/// A marched section running along B-spline boundary edges of one face that
/// lie on the other face's surface end to end (a tool's outline flush on a
/// part's B-spline wall), re-emitted as those edges whole. The march along
/// them stops wherever its solve gives out, or runs on past the corner
/// where its trim to the faces' outlines reads the spline by chords; left
/// so, it ends off every vertex, and the edges themselves, which the
/// coincident faces' own pair imprints, are taken as its duplicates.
fn onto_flush_spline_edges(
    topo: &Topology,
    (fa, surf_a): (FaceId, &FaceSurface),
    (fb, surf_b): (FaceId, &FaceSurface),
    raw: &RawCurve,
    tol: Tolerance,
) -> Option<Vec<RawCurve>> {
    const PROBES: u32 = 32;
    let band = JunctionRegistry::ADOPT_MAX;
    let probes: Vec<Point3> = (0..=PROBES)
        .map(|k| {
            let t = (raw.t_range.1 - raw.t_range.0)
                .madd(f64::from(k) / f64::from(PROBES), raw.t_range.0);
            raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end)
        })
        .collect();
    for (owner, other) in [(fa, surf_b), (fb, surf_a)] {
        // The owner's B-spline edges lying on the other surface.
        let flush: Vec<(
            &brepkit_topology::edge::Edge,
            Point3,
            Point3,
            Vec<Point3>,
            f64,
        )> = face_boundary_edges(topo, owner)
            .filter(|e| matches!(e.curve(), EdgeCurve::NurbsCurve(_)))
            .filter_map(|e| {
                let a = topo.vertex(e.start()).ok()?.point();
                let b = topo.vertex(e.end()).ok()?.point();
                let (along, sag) = edge_chords(topo, e)?;
                ((a - b).length() > band
                    && along
                        .iter()
                        .all(|&p| surface_gap(other, p).is_some_and(|g| g <= 10.0 * tol.linear)))
                .then_some((e, a, b, along, sag))
            })
            .collect();
        if flush.is_empty() {
            continue;
        }
        let length: f64 = probes.windows(2).map(|w| (w[1] - w[0]).length()).sum();
        let reach = 2e-2 * length;
        let mut used = vec![false; flush.len()];
        let mut covered = true;
        for (k, &q) in probes.iter().enumerate() {
            let interior = k >= 2 && k + 2 <= probes.len();
            let allow = |sag: f64| if interior { band + sag } else { reach + sag };
            let Some(i) = flush
                .iter()
                .position(|(_, _, _, along, sag)| polyline_gap(along, q) <= allow(*sag))
            else {
                covered = false;
                break;
            };
            used[i] |= interior;
        }
        if !covered || !used.iter().any(|&u| u) {
            continue;
        }
        return Some(
            flush
                .iter()
                .zip(&used)
                .filter(|(_, u)| **u)
                .map(|((e, a, b, along, _), _)| {
                    let (t0, t1) = e.curve().domain_with_endpoints(*a, *b);
                    forward_raw(
                        e.curve().clone(),
                        Aabb3::from_points(along.iter().copied()),
                        (t0, t1),
                        (*a, *b),
                    )
                })
                .collect(),
        );
    }
    None
}

/// A marched section lying along an analytic boundary edge of one face that
/// lies on the other face's surface, re-emitted as that edge or the stretch
/// of it the section covers, or dropped when that stretch is shorter than
/// the junction band.
///
/// The two faces meet along the edge itself; where one of them leaves the
/// other tangentially there (a taper envelope flush on a wall), the march
/// re-traces the edge up to 1e-4 off, end to end or only part of the way
/// with stubs left at a corner, and the face holding the edge in its
/// interior is split along both into sliver lenses and zero-length edges.
/// Carrying the edge's own curve lets `link_existing` fold the section into
/// the edge's block.
fn onto_lying_boundary_edge(
    topo: &Topology,
    (fa, surf_a): (FaceId, &FaceSurface),
    (fb, surf_b): (FaceId, &FaceSurface),
    raw: RawCurve,
    tol: Tolerance,
) -> Option<RawCurve> {
    const PROBES: u32 = 16;
    let band = JunctionRegistry::ADOPT_MAX;
    let probes: Vec<Point3> = (0..=PROBES)
        .map(|k| {
            let t = (raw.t_range.1 - raw.t_range.0)
                .madd(f64::from(k) / f64::from(PROBES), raw.t_range.0);
            raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end)
        })
        .collect();
    for (owner, other) in [(fa, surf_b), (fb, surf_a)] {
        for edge in face_boundary_edges(topo, owner) {
            if !matches!(
                edge.curve(),
                EdgeCurve::Line | EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_)
            ) {
                continue;
            }
            let (Ok(va), Ok(vb)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                continue;
            };
            let (a, b) = (va.point(), vb.point());
            if (a - b).length() <= band
                || !edge_hull_box(topo, edge).is_some_and(|hull| {
                    let reach = Vec3::new(band, band, band);
                    let hull = Aabb3 {
                        min: hull.min - reach,
                        max: hull.max + reach,
                    };
                    hull.contains_point(raw.p_start) && hull.contains_point(raw.p_end)
                })
            {
                continue;
            }
            let Some((along, sag)) = edge_chords(topo, edge) else {
                continue;
            };
            if !probes
                .iter()
                .all(|&q| polyline_gap(&along, q) <= band + sag)
                || !along
                    .iter()
                    .step_by(8)
                    .all(|&p| surface_gap(other, p).is_some_and(|g| g <= 10.0 * tol.linear))
            {
                continue;
            }
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            let at = |f: f64| {
                edge.curve()
                    .evaluate_with_endpoints((t1 - t0).madd(f, t0), a, b)
            };
            let (f_lo, f_hi) = {
                let (fs, fe) = (
                    polyline_fraction(&along, raw.p_start),
                    polyline_fraction(&along, raw.p_end),
                );
                (fs.min(fe), fs.max(fe))
            };
            let (lo_at_a, hi_at_b) = (
                (at(f_lo) - a).length() <= band,
                (at(f_hi) - b).length() <= band,
            );
            let (f_lo, p_lo) = if lo_at_a { (0.0, a) } else { (f_lo, at(f_lo)) };
            let (f_hi, p_hi) = if hi_at_b { (1.0, b) } else { (f_hi, at(f_hi)) };
            if (p_hi - p_lo).length() <= band {
                return None;
            }
            let t_range = if matches!(edge.curve(), EdgeCurve::Line) {
                (0.0, 1.0)
            } else {
                ((t1 - t0).madd(f_lo, t0), (t1 - t0).madd(f_hi, t0))
            };
            return Some(RawCurve {
                curve: edge.curve().clone(),
                bbox: raw.bbox,
                t_range,
                p_start: p_lo,
                p_end: p_hi,
            });
        }
    }
    Some(raw)
}

/// Where `q` projects along a polyline of evenly spaced curve samples, as a
/// fraction of the curve's domain.
fn polyline_fraction(along: &[Point3], q: Point3) -> f64 {
    let n = along.len().saturating_sub(1).max(1);
    let (k, s, _) = along
        .windows(2)
        .enumerate()
        .fold((0, 0.0, f64::INFINITY), |best, (k, w)| {
            let seg = w[1] - w[0];
            let len2 = seg.dot(seg);
            let s = if len2 > 0.0 {
                ((q - w[0]).dot(seg) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let gap = (q - (w[0] + seg * s)).length();
            if gap < best.2 { (k, s, gap) } else { best }
        });
    #[allow(clippy::cast_precision_loss)]
    let f = (k as f64 + s) / n as f64;
    f
}

/// A marched section whose two ends lie on one boundary edge of either face
/// while its middle stands off it, emitted as two halves.
///
/// Its ends split that edge, and the piece between them shares both
/// endpoints with the section: a lens (a scoop bulging into a corner wall
/// between two crossings of the wall's seam line), which
/// `merge_duplicate_edges` folds into one edge, putting the seam line on the
/// scoop face. The halves meet where another boundary edge of the pair
/// crosses the section (a rod's seam at the bottom of its U on a bore, a
/// pin's seam on its section round a bore's mouth), and at its middle when
/// none does: a middle split beside a crossing would leave a sliver of the
/// section between the two.
fn split_lens_off_boundary_edge(
    topo: &Topology,
    arena: &GfaArena,
    fa: FaceId,
    fb: FaceId,
    raw: RawCurve,
    tol: Tolerance,
) -> Vec<RawCurve> {
    if !matches!(raw.curve, EdgeCurve::NurbsCurve(_))
        || (raw.p_start - raw.p_end).length() <= 10.0 * tol.linear
    {
        return vec![raw];
    }
    let t_mid = 0.5 * (raw.t_range.0 + raw.t_range.1);
    let p_mid = raw
        .curve
        .evaluate_with_endpoints(t_mid, raw.p_start, raw.p_end);
    let near = 10.0 * tol.linear;
    let lens = [fa, fb].into_iter().any(|f| {
        face_boundary_edges(topo, f).any(|edge| {
            edge_hull_box(topo, edge).is_some_and(|hull| {
                let hull = hull.expanded(near);
                hull.contains_point(raw.p_start) && hull.contains_point(raw.p_end)
            }) && edge_chords(topo, edge).is_some_and(|(along, sag)| {
                polyline_gap(&along, raw.p_start) <= 10.0 * tol.linear + sag
                    && polyline_gap(&along, raw.p_end) <= 10.0 * tol.linear + sag
                    && polyline_gap(&along, p_mid) > 100.0 * tol.linear + sag
            })
        })
    });
    if !lens {
        return vec![raw];
    }
    let (t_mid, p_mid) =
        crossing_inside_section(topo, arena, fa, fb, &raw).unwrap_or((t_mid, p_mid));
    vec![
        RawCurve {
            curve: raw.curve.clone(),
            bbox: raw.bbox,
            t_range: (raw.t_range.0, t_mid),
            p_start: raw.p_start,
            p_end: p_mid,
        },
        RawCurve {
            curve: raw.curve,
            bbox: raw.bbox,
            t_range: (t_mid, raw.t_range.1),
            p_start: p_mid,
            p_end: raw.p_end,
        },
    ]
}

/// Runs a marched section's ends on to the corners of the face pair it
/// grazes into.
///
/// Where one face's boundary edge meets the other face's boundary edge (an
/// edge-edge crossing of the pair), and the section runs into that corner
/// tangent to the first edge, the section lies within a hair of the edge
/// for a stretch before the corner: two surfaces tangent along the second
/// edge (a round's torus on the wall it rolls along) cut the first face in
/// curves tangent there. The trims against the faces' extents take the
/// first point of that stretch within their margin as the crossing, and
/// the section stops short of the corner, its end dangling on neither
/// face's boundary vertex, so the face it crosses cannot split. Such an
/// end is moved to the corner, along the section's own curve, when the
/// corner lies on the curve's run past the end, no further than a quarter
/// of the section's length, and the section's tangent there runs along the
/// grazed edge. An end that another of the pair's sections ends at too, by
/// `piece_ends` (every section's ends, this one's among them), is where one
/// section was cut in two, and stays: the next piece runs on from it.
fn run_on_to_grazed_junctions(
    topo: &Topology,
    arena: &GfaArena,
    (fa, fb): (FaceId, FaceId),
    raw: &mut RawCurve,
    piece_ends: &[Point3],
    tol: Tolerance,
) {
    use brepkit_math::nurbs::projection::project_point_to_curve;
    // The sine of the angle within which the section runs along the edge.
    const ALONG: f64 = 0.05;
    let EdgeCurve::NurbsCurve(curve) = &raw.curve else {
        return;
    };
    let boundary = |f: FaceId| -> Vec<brepkit_topology::edge::EdgeId> {
        topo.face(f).ok().map_or_else(Vec::new, |face| {
            std::iter::once(face.outer_wire())
                .chain(face.inner_wires().iter().copied())
                .filter_map(|w| topo.wire(w).ok())
                .flat_map(|w| {
                    w.edges()
                        .iter()
                        .map(brepkit_topology::wire::OrientedEdge::edge)
                        .collect::<Vec<_>>()
                })
                .collect()
        })
    };
    let (edges_a, edges_b) = (boundary(fa), boundary(fb));
    let (t0, t1) = raw.t_range;
    if t1 <= t0 {
        return;
    }
    let knots = curve.knots();
    let (dom0, dom1) = (
        knots[curve.degree()],
        knots[knots.len() - 1 - curve.degree()],
    );
    let length = |a: f64, b: f64| -> f64 {
        (0..16)
            .map(|k| {
                let at = |k: u32| curve.evaluate(a + (b - a) * f64::from(k) / 16.0);
                (at(k + 1) - at(k)).length()
            })
            .sum()
    };
    let span = length(t0, t1);
    let direction = |t: f64| -> Option<Vec3> {
        let h = 1e-6 * (dom1 - dom0);
        (curve.evaluate((t + h).min(dom1)) - curve.evaluate((t - h).max(dom0)))
            .normalize()
            .ok()
    };
    // An edge as 1024 chords, fine enough to read a graze's gap of 1e-3.
    let edge_points = |e: brepkit_topology::edge::EdgeId| -> Option<Vec<Point3>> {
        let edge = topo.edge(e).ok()?;
        let a = topo.vertex(edge.start()).ok()?.point();
        let b = topo.vertex(edge.end()).ok()?.point();
        let (s0, s1) = edge.curve().domain_with_endpoints(a, b);
        Some(
            (0..=1024)
                .map(|k| {
                    let f = f64::from(k) / 1024.0;
                    edge.curve()
                        .evaluate_with_endpoints((s1 - s0).madd(f, s0), a, b)
                })
                .collect(),
        )
    };
    let edge_direction = |along: &[Point3], p: Point3| -> Option<Vec3> {
        let k = (0..along.len())
            .min_by(|&i, &j| (along[i] - p).length().total_cmp(&(along[j] - p).length()))?;
        let (i, j) = (k.saturating_sub(1), (k + 1).min(along.len() - 1));
        (along[j] - along[i]).normalize().ok()
    };
    let mut new_start: Option<(f64, Point3)> = None;
    let mut new_end: Option<(f64, Point3)> = None;
    for i in &arena.interference.ee {
        let Interference::EE {
            e1,
            e2,
            new_vertex: Some(v),
            ..
        } = i
        else {
            continue;
        };
        let grazed = if edges_a.contains(e1) && edges_b.contains(e2)
            || edges_b.contains(e1) && edges_a.contains(e2)
        {
            [*e1, *e2]
        } else {
            continue;
        };
        let Ok(vertex) = topo.vertex(arena.resolve_vertex(*v)) else {
            continue;
        };
        let q = vertex.point();
        let Ok(hit) = project_point_to_curve(curve, q, 1e-12) else {
            continue;
        };
        let t = hit.parameter;
        if hit.distance > JunctionRegistry::ADOPT_MAX.min(1e-2 * span) || (t0 <= t && t <= t1) {
            continue;
        }
        let past = if t > t1 { length(t1, t) } else { length(t, t0) };
        if past > 0.25 * span {
            continue;
        }
        let Some(along) = direction(t) else {
            continue;
        };
        // The end grazes the edge: the section runs along it, and the end
        // lies within a hair of it, the nearer the corner the closer (its
        // gap grows as the square of the run).
        let end = if t > t1 { raw.p_end } else { raw.p_start };
        let ending_here = piece_ends
            .iter()
            .filter(|&&p| (p - end).length() <= tol.linear)
            .count();
        if ending_here > 1 {
            continue;
        }
        let grazes = grazed.into_iter().any(|e| {
            edge_points(e).is_some_and(|pts| {
                edge_direction(&pts, q).is_some_and(|d| d.cross(along).length() <= ALONG)
                    && polyline_gap(&pts, end) <= 0.05 * past
            })
        });
        if !grazes {
            continue;
        }
        if t > t1 {
            if new_end.is_none_or(|(s, _)| t < s) {
                new_end = Some((t, q));
            }
        } else if new_start.is_none_or(|(s, _)| t > s) {
            new_start = Some((t, q));
        }
    }
    if let Some((t, q)) = new_start {
        log::debug!("FF: section of {fa:?}/{fb:?} runs on to the grazed corner {q:?}");
        raw.t_range.0 = t;
        raw.p_start = q;
        raw.bbox = raw.bbox.union(Aabb3::from_points([q]));
    }
    if let Some((t, q)) = new_end {
        log::debug!("FF: section of {fa:?}/{fb:?} runs on to the grazed corner {q:?}");
        raw.t_range.1 = t;
        raw.p_end = q;
        raw.bbox = raw.bbox.union(Aabb3::from_points([q]));
    }
}

/// Where a boundary edge of one face of the pair crosses the other face
/// on a marched section, clear of its ends: the crossing's vertex position
/// and its parameter on the section, the crossing nearest the middle when
/// several lie there.
fn crossing_inside_section(
    topo: &Topology,
    arena: &GfaArena,
    fa: FaceId,
    fb: FaceId,
    raw: &RawCurve,
) -> Option<(f64, Point3)> {
    use brepkit_math::nurbs::projection::project_point_to_curve;
    let EdgeCurve::NurbsCurve(curve) = &raw.curve else {
        return None;
    };
    let boundary = |f: FaceId| -> Vec<brepkit_topology::edge::EdgeId> {
        topo.face(f).ok().map_or_else(Vec::new, |face| {
            std::iter::once(face.outer_wire())
                .chain(face.inner_wires().iter().copied())
                .filter_map(|w| topo.wire(w).ok())
                .flat_map(|w| {
                    w.edges()
                        .iter()
                        .map(brepkit_topology::wire::OrientedEdge::edge)
                        .collect::<Vec<_>>()
                })
                .collect()
        })
    };
    let (edges_a, edges_b) = (boundary(fa), boundary(fb));
    let (t0, t1) = raw.t_range;
    let t_mid = 0.5 * (t0 + t1);
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    let clear_of_ends = |p: Point3| {
        (p - raw.p_start).length() > JunctionRegistry::ADOPT_MAX
            && (p - raw.p_end).length() > JunctionRegistry::ADOPT_MAX
    };
    let mut best: Option<(f64, Point3)> = None;
    for i in &arena.interference.ef {
        let crate::ds::Interference::EF {
            edge,
            face,
            new_vertex: Some(v),
            ..
        } = i
        else {
            continue;
        };
        if !((*face == fb && edges_a.contains(edge)) || (*face == fa && edges_b.contains(edge))) {
            continue;
        }
        let Ok(vertex) = topo.vertex(arena.resolve_vertex(*v)) else {
            continue;
        };
        let p = vertex.point();
        let Ok(hit) = project_point_to_curve(curve, p, 1e-12) else {
            continue;
        };
        if hit.distance > JunctionRegistry::ADOPT_MAX
            || hit.parameter <= lo
            || hit.parameter >= hi
            || !clear_of_ends(p)
        {
            continue;
        }
        if best.is_none_or(|(t, _)| (hit.parameter - t_mid).abs() < (t - t_mid).abs()) {
            best = Some((hit.parameter, p));
        }
    }
    best
}

/// Distance from `p` to a face's unbounded surface; `None` when no foot is
/// found.
fn surface_gap(surface: &FaceSurface, p: Point3) -> Option<f64> {
    match surface {
        FaceSurface::Plane { normal, d } => {
            Some((normal.dot(Vec3::new(p.x(), p.y(), p.z())) - d).abs())
        }
        other => other
            .project_point(p)
            .and_then(|(u, v)| other.evaluate(u, v))
            .map(|q| (q - p).length()),
    }
}

/// The sections of one pair of faces less each B-spline section lying
/// along another, longer one of them (a loop marched in two pieces, the
/// second re-tracing part of the first): it adds no edge the longer one
/// lacks, and a copy fitted apart from it splits nothing.
fn drop_retraced_sections(raw_curves: Vec<RawCurve>, tol: Tolerance) -> Vec<RawCurve> {
    const SAMPLES: u32 = 8;
    fn span(raw: &RawCurve) -> Option<(&brepkit_math::nurbs::curve::NurbsCurve, f64)> {
        let EdgeCurve::NurbsCurve(c) = &raw.curve else {
            return None;
        };
        let (t0, t1) = raw.t_range;
        let length = (0..16)
            .map(|k| {
                let at = |k: u32| c.evaluate(t0 + (t1 - t0) * f64::from(k) / 16.0);
                (at(k + 1) - at(k)).length()
            })
            .sum();
        Some((c, length))
    }
    if raw_curves.len() < 2 {
        return raw_curves;
    }
    let reach = 1e-5_f64.max(10.0 * tol.linear);
    let lies_along = |inner: &RawCurve, outer: &RawCurve| -> bool {
        let (Some((ci, li)), Some((co, lo))) = (span(inner), span(outer)) else {
            return false;
        };
        if li >= lo || li <= reach {
            return false;
        }
        let (t0, t1) = inner.t_range;
        let (o0, o1) = (
            outer.t_range.0.min(outer.t_range.1),
            outer.t_range.0.max(outer.t_range.1),
        );
        (0..=SAMPLES).all(|k| {
            let p = ci.evaluate(t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES));
            brepkit_math::nurbs::projection::project_point_to_curve(co, p, tol.linear).is_ok_and(
                |pr| pr.distance <= reach && pr.parameter >= o0 - 1e-9 && pr.parameter <= o1 + 1e-9,
            )
        })
    };
    let keep: Vec<bool> = (0..raw_curves.len())
        .map(|i| {
            !(0..raw_curves.len()).any(|j| j != i && lies_along(&raw_curves[i], &raw_curves[j]))
        })
        .collect();
    if keep.iter().all(|&k| k) {
        return raw_curves;
    }
    log::debug!(
        "FF: dropping {} re-traced section(s)",
        keep.iter().filter(|&&k| !k).count()
    );
    raw_curves
        .into_iter()
        .zip(keep)
        .filter_map(|(raw, k)| k.then_some(raw))
        .collect()
}

/// Carry an open marched section's end on to the corner where both faces'
/// boundaries cross, when the march stopped short of it on a B-spline
/// boundary edge read from a file that stands off its faces by more than the
/// tolerance (its recorded gap) and runs tangent to the other face there (a
/// boss's rim drawn coarsely, along a ring round the boss). The march meets
/// such an edge up to the square root of its gap times the faces' radius
/// away from the corner, too far for [`pull_ends_onto_corners`]'s chord.
/// The stretch to the corner is traced on both surfaces and the section is
/// refitted through it, kept only when it lies no farther off them than the
/// march did.
fn extend_ends_to_gap_corners(
    topo: &Topology,
    arena: &GfaArena,
    (fa, surf_a): (FaceId, &FaceSurface),
    (fb, surf_b): (FaceId, &FaceSurface),
    raw: RawCurve,
    tol: Tolerance,
) -> RawCurve {
    const FAR: f64 = 0.25;
    const STEPS: u32 = 16;
    let EdgeCurve::NurbsCurve(curve) = &raw.curve else {
        return raw;
    };
    if (raw.p_start - raw.p_end).length() < tol.linear {
        return raw;
    }
    let hug = tol.linear * 10.0;
    // Each face's B-spline boundary edges standing off their faces by a
    // gap, with their pave vertices.
    let gap_edges = |fid: FaceId| -> Vec<(f64, EdgeCurve, Point3, Point3, Vec<Point3>)> {
        let mut out = Vec::new();
        let Ok(face) = topo.face(fid) else {
            return out;
        };
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let Ok(wire) = topo.wire(wid) else { continue };
            for oe in wire.edges() {
                let Ok(edge) = topo.edge(oe.edge()) else {
                    continue;
                };
                let Some(g) = edge.tolerance() else { continue };
                if !matches!(edge.curve(), EdgeCurve::NurbsCurve(_)) || g <= tol.linear || g > 1e-2
                {
                    continue;
                }
                let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                    continue;
                };
                let mut paves = Vec::new();
                for &pb_id in arena.edge_pave_blocks.get(&oe.edge()).into_iter().flatten() {
                    let Some(pb) = arena.pave_blocks.get(pb_id) else {
                        continue;
                    };
                    for pave in [pb.start, pb.end].iter().chain(pb.extra_paves.iter()) {
                        if let Ok(v) = topo.vertex(arena.resolve_vertex(pave.vertex)) {
                            paves.push(v.point());
                        }
                    }
                }
                out.push((g, edge.curve().clone(), sv.point(), ev.point(), paves));
            }
        }
        out
    };
    let mut edges = gap_edges(fa);
    edges.extend(gap_edges(fb));
    if edges.is_empty() {
        return raw;
    }
    let gap = |q: Point3| {
        surface_gap(surf_a, q)
            .unwrap_or(f64::INFINITY)
            .max(surface_gap(surf_b, q).unwrap_or(f64::INFINITY))
    };
    let near_edge = |q: Point3, g: f64, c: &EdgeCurve, sp: Point3, ep: Point3| {
        const N: u32 = 256;
        let (t0, t1) = c.domain_with_endpoints(sp, ep);
        let param = |k: u32| t0 + (t1 - t0) * f64::from(k) / f64::from(N);
        let d = |t: f64| (c.evaluate_with_endpoints(t, sp, ep) - q).length();
        let Some(best) = (0..=N).min_by(|&a, &b| d(param(a)).total_cmp(&d(param(b)))) else {
            return false;
        };
        let (mut lo, mut hi) = (param(best.saturating_sub(1)), param((best + 1).min(N)));
        let golden = 0.5 * (5f64.sqrt() - 1.0);
        for _ in 0..80 {
            let (m1, m2) = (hi - golden * (hi - lo), lo + golden * (hi - lo));
            if d(m1) < d(m2) {
                hi = m2;
            } else {
                lo = m1;
            }
        }
        d(0.5 * (lo + hi)) <= 2.0 * g
    };
    let (k0, k1) = curve.domain();
    let fit = (0..=64)
        .map(|k| gap(curve.evaluate(k0 + (k1 - k0) * f64::from(k) / 64.0)))
        .fold(hug, f64::max);
    let mut ends = [raw.p_start, raw.p_end];
    let mut traced: [Vec<Point3>; 2] = [Vec::new(), Vec::new()];
    for (end, t) in [(0usize, raw.t_range.0), (1, raw.t_range.1)] {
        let p = ends[end];
        let outward = {
            let d = curve.derivatives(t, 1)[1];
            if end == 0 { -d } else { d }
        };
        log::trace!(
            "FF gapcorner: end {p:?} near edges {:?}",
            edges
                .iter()
                .map(|(g, c, sp, ep, paves)| (
                    near_edge(p, *g, c, *sp, *ep),
                    paves
                        .iter()
                        .map(|&v| ((v - p).length(), gap(v), (v - p).dot(outward) > 0.0))
                        .filter(|x| x.0 < 0.3)
                        .collect::<Vec<_>>()
                ))
                .collect::<Vec<_>>()
        );
        let corners: Vec<Point3> = edges
            .iter()
            .filter(|(g, c, sp, ep, _)| near_edge(p, *g, c, *sp, *ep))
            .flat_map(|(_, _, _, _, paves)| paves.iter().copied())
            .filter(|&v| gap(v) <= hug)
            .collect();
        // An end on a corner already runs on to no other: the next one may
        // lie across a hole.
        if corners.iter().any(|&v| (v - p).length() <= hug) {
            continue;
        }
        let Some(v) = corners
            .into_iter()
            .filter(|&v| {
                let d = (v - p).length();
                d > 1e-2 && d <= FAR && (v - p).dot(outward) > 0.0
            })
            .min_by(|a, b| (*a - p).length().total_cmp(&(*b - p).length()))
        else {
            continue;
        };
        // Trace the stretch from `p` to `v` on both surfaces by alternating
        // projections from points along the chord.
        let onto = |surface: &FaceSurface, q: Point3| {
            surface
                .project_point(q)
                .and_then(|(u, w)| surface.evaluate(u, w))
        };
        let mut pts = Vec::new();
        for k in 1..STEPS {
            let mut q = p + (v - p) * (f64::from(k) / f64::from(STEPS));
            for _ in 0..60 {
                let Some(a) = onto(surf_a, q) else {
                    break;
                };
                let Some(b) = onto(surf_b, a) else { break };
                q = b;
                if gap(q) <= hug * 0.1 {
                    break;
                }
            }
            if gap(q) > hug {
                pts.clear();
                break;
            }
            pts.push(q);
        }
        if pts.is_empty() {
            continue;
        }
        pts.push(v);
        log::debug!(
            "FF: faces {fa:?} {fb:?} section end {p:?} carried on {:.3e} to gap corner {v:?}",
            (v - p).length()
        );
        ends[end] = v;
        traced[end] = pts;
    }
    if traced.iter().all(Vec::is_empty) {
        return raw;
    }
    let (t_lo, t_hi) = raw.t_range;
    let mut pts: Vec<Point3> = traced[0].iter().rev().copied().collect();
    pts.extend((0..=48).map(|k| curve.evaluate(t_lo + (t_hi - t_lo) * f64::from(k) / 48.0)));
    pts.extend(traced[1].iter().copied());
    // The first traced point lies a step beyond the section's end; a march
    // sample closer to it than a hundredth of the step would kink the fit.
    pts.dedup_by(|a, b| (*a - *b).length() <= tol.linear);
    let Ok(refit) = brepkit_math::nurbs::fitting::interpolate(&pts, 3) else {
        return raw;
    };
    let (r0, r1) = refit.domain();
    let worst = (0..=256)
        .map(|k| gap(refit.evaluate(r0 + (r1 - r0) * f64::from(k) / 256.0)))
        .fold(0.0_f64, f64::max);
    if worst > 4.0 * fit {
        log::debug!("FF: gap-corner refit stands {worst:.2e} off (fit {fit:.2e}); kept as marched");
        return raw;
    }
    let bbox =
        Aabb3::from_points((0..=64).map(|k| refit.evaluate(r0 + (r1 - r0) * f64::from(k) / 64.0)))
            .expanded(fit);
    RawCurve {
        curve: EdgeCurve::NurbsCurve(refit),
        bbox,
        t_range: (r0, r1),
        p_start: ends[0],
        p_end: ends[1],
    }
}

/// The points where a boundary vertex or pave of each face is one: where the
/// two faces' boundaries cross or touch.
fn common_corners(
    topo: &Topology,
    arena: &GfaArena,
    fa: FaceId,
    fb: FaceId,
    tol: Tolerance,
) -> Vec<Point3> {
    let boundary_vertices = |fid: FaceId| -> Vec<(brepkit_topology::vertex::VertexId, Point3)> {
        let mut out = Vec::new();
        let Ok(face) = topo.face(fid) else {
            return out;
        };
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let Ok(wire) = topo.wire(wid) else { continue };
            for oe in wire.edges() {
                let Some(pbs) = arena.edge_pave_blocks.get(&oe.edge()) else {
                    continue;
                };
                for &pb_id in pbs {
                    let Some(pb) = arena.pave_blocks.get(pb_id) else {
                        continue;
                    };
                    for pave in [pb.start, pb.end].iter().chain(pb.extra_paves.iter()) {
                        let vid = arena.resolve_vertex(pave.vertex);
                        if let Ok(v) = topo.vertex(vid) {
                            out.push((vid, v.point()));
                        }
                    }
                }
            }
        }
        out
    };
    let on_a = boundary_vertices(fa);
    let on_b = boundary_vertices(fb);
    on_a.iter()
        .filter(|(va, pa)| {
            on_b.iter()
                .any(|(vb, pb)| va == vb || (*pa - *pb).length() <= tol.linear)
        })
        .map(|&(_, p)| p)
        .collect()
}

/// Pull an open marched section's end onto the corner where both faces'
/// boundaries cross, when the march stopped short of it along a direction
/// both surfaces contain.
///
/// Where one face's boundary only grazes the partner surface (a scoop's
/// end profile touching a corner cylinder along the cylinder's ruling), the
/// boundary point solving both surfaces is a double root: the marcher's
/// refined end sits a few thousandths of a millimetre along the tangent
/// from the corner yet within 1e-6 of both surfaces, on no vertex, and the
/// section dangles. The corner is already a vertex (the two boundary
/// edges' EE crossing). It is adopted only when it lies on a boundary of
/// each face and on both surfaces, the chord to it stays on both surfaces,
/// the end being moved is the curve's clamped end, and the reshaped end
/// span sits no farther off the surfaces than the fitted curve already
/// did.
fn pull_ends_onto_corners(
    topo: &Topology,
    arena: &GfaArena,
    (fa, surf_a): (FaceId, &FaceSurface),
    (fb, surf_b): (FaceId, &FaceSurface),
    mut raw: RawCurve,
    tol: Tolerance,
) -> RawCurve {
    const BAND: f64 = 1e-2;
    // As far as a section's end is taken for a boundary vertex.
    const VERTEX_BAND: f64 = 1e-4;
    let EdgeCurve::NurbsCurve(curve) = &raw.curve else {
        return raw;
    };
    if (raw.p_start - raw.p_end).length() < tol.linear {
        return raw;
    }
    let hug = tol.linear * 10.0;
    let corners = common_corners(topo, arena, fa, fb, tol);
    let on_both = |p: Point3| {
        surface_gap(surf_a, p).is_some_and(|d| d <= hug)
            && surface_gap(surf_b, p).is_some_and(|d| d <= hug)
    };
    // An end taken for a boundary edge's vertex near it, where the vertex
    // stands off one of the surfaces and a corner on both lies on the
    // section itself, ends at the corner: two corners closer than the
    // vertex was taken from (a round's cylinder tangent to a plane beside
    // another tool's cut of that plane, 4e-5 apart).
    let mut moved: [Option<(f64, Point3)>; 2] = [None, None];
    for (end, p, t) in [
        (0, raw.p_start, raw.t_range.0),
        (1, raw.p_end, raw.t_range.1),
    ] {
        if on_both(p) {
            continue;
        }
        moved[end] = corners
            .iter()
            .filter(|&&c| (c - p).length() <= VERTEX_BAND && on_both(c))
            .filter_map(|&c| {
                let mut t = t;
                for _ in 0..8 {
                    let d = curve.derivatives(t, 1)[1];
                    t += (c - curve.evaluate(t)).dot(d) / d.dot(d);
                }
                let (lo, hi) = curve.domain();
                (t >= lo && t <= hi && (curve.evaluate(t) - c).length() <= hug).then_some((t, c))
            })
            .min_by(|a, b| (a.1 - p).length().total_cmp(&(b.1 - p).length()));
    }
    let curve = curve.clone();
    if let Some((t, c)) = moved[0] {
        (raw.t_range.0, raw.p_start) = (t, c);
    }
    if let Some((t, c)) = moved[1] {
        (raw.t_range.1, raw.p_end) = (t, c);
    }
    let knots = curve.knots();
    let deg = curve.degree();
    let n = curve.control_points().len();
    if n < 2 || knots.len() != n + deg + 1 {
        return raw;
    }
    let (k0, k1) = (knots[0], knots[knots.len() - 1]);
    let clamped_start = knots[..=deg].iter().all(|&k| (k - k0).abs() <= 1e-12);
    let clamped_end = knots[knots.len() - deg - 1..]
        .iter()
        .all(|&k| (k - k1).abs() <= 1e-12);
    let mut shifts: [Option<Vec3>; 2] = [None, None];
    for (end, p, t, clamped) in [
        (0, raw.p_start, raw.t_range.0, clamped_start),
        (1, raw.p_end, raw.t_range.1, clamped_end),
    ] {
        let at_knot_end = if end == 0 {
            (t - k0).abs() <= 1e-12
        } else {
            (t - k1).abs() <= 1e-12
        };
        if !clamped || !at_knot_end || corners.iter().any(|&c| (c - p).length() <= hug) {
            continue;
        }
        let Some(&v) = corners
            .iter()
            .filter(|&&c| (c - p).length() <= BAND)
            .min_by(|&&a, &&b| (a - p).length().total_cmp(&(b - p).length()))
        else {
            continue;
        };
        if on_both(v) && [0.25, 0.5, 0.75].iter().all(|&s| on_both(p + (v - p) * s)) {
            shifts[end] = Some(v - p);
        }
    }
    if shifts.iter().all(Option::is_none) {
        return raw;
    }
    let gap = |q: Point3| {
        surface_gap(surf_a, q)
            .unwrap_or(f64::INFINITY)
            .max(surface_gap(surf_b, q).unwrap_or(f64::INFINITY))
    };
    let at = |k: u32, m: u32, lo: f64, hi: f64| lo + (hi - lo) * f64::from(k) / f64::from(m);
    let fit = (0..=32)
        .map(|k| gap(curve.evaluate(at(k, 32, k0, k1))))
        .fold(hug, f64::max);
    let length: f64 = (0..32)
        .map(|k| {
            (curve.evaluate(at(k + 1, 32, k0, k1)) - curve.evaluate(at(k, 32, k0, k1))).length()
        })
        .sum();
    // The moved end point drags only the span it bounds, so that span is
    // first cut down to a few shift lengths of curve.
    let mut reshaped = curve.clone();
    let mut spans = Vec::new();
    for (end, shift) in shifts.iter().enumerate() {
        let Some(d) = shift else { continue };
        let reach = ((k1 - k0) * 20.0 * d.length() / length.max(tol.linear)).min(0.25 * (k1 - k0));
        let t_ins = if end == 0 { k0 + reach } else { k1 - reach };
        let ks = reshaped.knots();
        let inner = if end == 0 {
            ks[deg + 1]
        } else {
            ks[ks.len() - deg - 2]
        };
        if (end == 0 && t_ins < inner) || (end == 1 && t_ins > inner) {
            match brepkit_math::nurbs::knot_ops::curve_knot_insert(&reshaped, t_ins, 1) {
                Ok(c) => reshaped = c,
                Err(_) => return raw,
            }
        }
        let ks = reshaped.knots();
        let span = if end == 0 {
            (k0, ks[deg + 1])
        } else {
            (ks[ks.len() - deg - 2], k1)
        };
        let mut cps = reshaped.control_points().to_vec();
        let i = if end == 0 { 0 } else { cps.len() - 1 };
        cps[i] = cps[i] + *d;
        match brepkit_math::nurbs::curve::NurbsCurve::new(
            deg,
            ks.to_vec(),
            cps,
            reshaped.weights().to_vec(),
        ) {
            Ok(c) => reshaped = c,
            Err(_) => return raw,
        }
        spans.push(span);
    }
    // No worse off both surfaces than the fit already was.
    if spans
        .iter()
        .any(|&(lo, hi)| (0..=8).any(|k| gap(reshaped.evaluate(at(k, 8, lo, hi))) > fit + hug))
    {
        return raw;
    }
    raw.p_start = reshaped.evaluate(raw.t_range.0);
    raw.p_end = reshaped.evaluate(raw.t_range.1);
    let mut pts: Vec<Point3> = (0..=16)
        .map(|k| reshaped.evaluate(at(k, 16, k0, k1)))
        .collect();
    pts.extend([raw.bbox.min, raw.bbox.max]);
    raw.bbox = Aabb3::from_points(pts);
    raw.curve = EdgeCurve::NurbsCurve(reshaped);
    raw
}

/// Quantize a point to a fine grid for the exact-arc vertex registry. The
/// step (1e-9) is far below the linear tolerance, so only crossings that are
/// numerically the same point (the same boundary-line × surface root computed
/// from the same edge) collapse to one key.
fn exact_arc_key(p: Point3) -> (i64, i64, i64) {
    let s = 1.0e9;
    #[allow(clippy::cast_possible_truncation)]
    (
        (p.x() * s).round() as i64,
        (p.y() * s).round() as i64,
        (p.z() * s).round() as i64,
    )
}

/// Emit one EXACT faceted-ramp arc as an `IntersectionCurveDS` + edge + pave
/// block. Endpoints resolve through the shared-crossing registry first so the
/// adjacent tread's arc, which ends at the same boundary-line crossing, reuses
/// the same vertex and the arcs chain into a continuous split curve.
fn emit_exact_arc(
    topo: &mut Topology,
    arena: &mut GfaArena,
    fa: FaceId,
    fb: FaceId,
    raw: &RawCurve,
    tol: Tolerance,
    registry: &mut std::collections::HashMap<(i64, i64, i64), brepkit_topology::vertex::VertexId>,
) {
    let resolve = |topo: &mut Topology,
                   arena: &GfaArena,
                   registry: &mut std::collections::HashMap<
        (i64, i64, i64),
        brepkit_topology::vertex::VertexId,
    >,
                   p: Point3|
     -> brepkit_topology::vertex::VertexId {
        let key = exact_arc_key(p);
        if let Some(&vid) = registry.get(&key) {
            return vid;
        }
        let vid = super::helpers::find_nearby_pave_vertex(topo, arena, p, tol)
            .or_else(|| find_nearby_face_vertex(topo, fa, p, tol))
            .or_else(|| find_nearby_face_vertex(topo, fb, p, tol))
            .or_else(|| super::helpers::ef_crossing_vertex(topo, arena, (fa, fb), p))
            .or_else(|| {
                super::helpers::pave_vertex_within_tolerance(topo, arena, p, tol.linear, tol)
            })
            .unwrap_or_else(|| topo.add_vertex(Vertex::new(p, tol.linear)));
        registry.insert(key, vid);
        vid
    };

    let start_vid = resolve(topo, arena, registry, raw.p_start);
    let end_vid = resolve(topo, arena, registry, raw.p_end);

    let edge = Edge::new(start_vid, end_vid, raw.curve.clone());
    let edge_id = topo.add_edge(edge);

    let start_pave = Pave::new(start_vid, raw.t_range.0);
    let end_pave = Pave::new(end_vid, raw.t_range.1);
    let pb = PaveBlock::new(edge_id, start_pave, end_pave);
    let pb_id = arena.pave_blocks.alloc(pb);

    let curve_index = arena.curves.len();
    arena.curves.push(IntersectionCurveDS {
        curve: raw.curve.clone(),
        face_a: fa,
        face_b: fb,
        bbox: raw.bbox,
        pave_blocks: vec![pb_id],
        t_range: raw.t_range,
    });

    arena.interference.ff.push(Interference::FF {
        f1: fa,
        f2: fb,
        curve_index,
    });
}

/// A face's trimmed extent, used to test whether a 3D point lies inside the
/// face (so surface-surface intersection curves can be restricted to the
/// region inside both faces — the reference's "true boundary" restriction).
enum FaceExtent {
    /// Planar face: 2D outer boundary polygon in a plane frame (arc edges
    /// sampled), plus any inner-wire (hole) polygons subtracted from it.
    Plane {
        frame: crate::builder::plane_frame::PlaneFrame,
        poly: Vec<brepkit_math::vec::Point2>,
        holes: Vec<Vec<brepkit_math::vec::Point2>>,
        margin: f64,
        /// Every boundary edge is a line, so the polygons are the face.
        exact: bool,
        /// The face's own region in the frame, its arcs read as arcs. A
        /// sampled arc's polygon cuts across the face by its sag, a band a
        /// thin section near the arc can run along (a lens between a rod's
        /// rim and a wall that touches it).
        region: Option<brepkit_topology::planar::PlanarRegion>,
    },
    /// Analytic lateral face (cylinder/cone/sphere/torus): bound by the
    /// axial `v` parameter range of the face and, for a partial-arc patch
    /// (e.g. a rounded-rect corner quarter-cylinder), the excluded angular
    /// `u` gap so a point on the off-patch side of the full revolution is
    /// rejected.
    Analytic {
        surface: FaceSurface,
        v0: f64,
        v1: f64,
        margin: f64,
        u_gap: Option<(f64, f64)>,
        /// `v0` and `v1` are the face's true extremes: a cylinder or cone
        /// bounded by one wire of rulings and coaxial circles, whose sampled
        /// ends are exact. An ellipse or NURBS rim peaks between its samples.
        exact_window: bool,
        /// `v` is an angle read modulo a turn from `v0` (a torus patch whose
        /// tube arc runs across the angle's origin).
        periodic_v: bool,
        /// A NURBS face's boundary in `(u, v)` and the band round it. A
        /// trimmed patch ends across both parameters (a scoop clipped by a
        /// tapered envelope's corner curves), which a `v` window alone misses.
        uv_poly: Option<(Vec<brepkit_math::vec::Point2>, f64)>,
        /// Holes of the face in `(u, v)`: a partial band's, read from
        /// `uv_base` like its `uv_poly`, or a whole cylinder or cone band's,
        /// each read round a turn from its own middle.
        uv_holes: Vec<UvHole>,
        /// The angle `uv_poly`'s `u` is read round a turn from: the middle of
        /// the angle a partial band leaves out.
        uv_base: Option<f64>,
        /// A torus patch on its own side of the axis, whose points project
        /// onto themselves. A spindle torus's other sheet (the tube's far
        /// side swung across the axis) projects to a foot on this sheet's
        /// azimuth and tube angle, off the point by up to twice the major
        /// radius; a march against the exact rational torus traces it.
        own_sheet: bool,
        /// A NURBS face's own trim, read on the patch: its points placed by
        /// a search of the patch's knot spans and held by its wires, holes
        /// included, however they wind round a closed patch. It replaces the
        /// window, gap and polygon, which a patch with hundreds of spans
        /// defeats (its points project far off from a coarse grid's seed).
        nurbs: Option<Box<crate::classifier::SpanTrim>>,
        /// The last point `nurbs` placed, the start for the next.
        hint: std::cell::Cell<Option<(f64, f64)>>,
        /// A sphere face's own trim, read against its wires as well as the
        /// window. The window is the band of latitudes its boundary spans,
        /// which holds the rest of that band round the ball (a quarter of
        /// the ball between two great circles off its axis takes in most of
        /// the ball).
        ball: Option<Box<crate::classifier::SphereFaceTrim>>,
    },
}

/// A hole of a curved face in its surface's `(u, v)`, `u` read round a
/// turn from `base` when one is given, with the band its sampled edges can
/// sag across.
struct UvHole {
    poly: Vec<brepkit_math::vec::Point2>,
    base: Option<f64>,
    band: f64,
}

impl FaceExtent {
    fn new(
        topo: &Topology,
        face_id: FaceId,
        surface: &FaceSurface,
        v_range: Option<(f64, f64)>,
        tol: Tolerance,
    ) -> Option<Self> {
        if let FaceSurface::Plane { normal, .. } = surface {
            let face = topo.face(face_id).ok()?;
            let outer = topo.wire(face.outer_wire()).ok()?;
            let first = outer.edges().first()?;
            let origin = topo
                .vertex(topo.edge(first.edge()).ok()?.start())
                .ok()?
                .point();
            let frame =
                crate::builder::plane_frame::PlaneFrame::from_normal_and_point(*normal, origin);
            // Project a wire's boundary into the plane frame, sampling each arc
            // edge (endpoints included) so curved corners aren't chord-cut.
            let wire_poly = |wid| -> Option<Vec<brepkit_math::vec::Point2>> {
                let wire = topo.wire(wid).ok()?;
                let mut poly = Vec::new();
                for oe in wire.edges() {
                    let edge = topo.edge(oe.edge()).ok()?;
                    let s3 = topo.vertex(edge.start()).ok()?.point();
                    let e3 = topo.vertex(edge.end()).ok()?.point();
                    match edge.curve() {
                        EdgeCurve::Line => {
                            poly.push(frame.project(if oe.is_forward() { s3 } else { e3 }));
                        }
                        curve => {
                            let (mut t0, mut t1) = curve.domain_with_endpoints(s3, e3);
                            // A NURBS edge can store its curve from the end
                            // vertex back while its domain still ascends.
                            let first = curve.evaluate_with_endpoints(t0, s3, e3);
                            if (first - e3).length() < (first - s3).length() {
                                std::mem::swap(&mut t0, &mut t1);
                            }
                            for i in 0..=16 {
                                #[allow(clippy::cast_precision_loss)]
                                let f = i as f64 / 16.0;
                                let t = if oe.is_forward() {
                                    t0 + (t1 - t0) * f
                                } else {
                                    t1 + (t0 - t1) * f
                                };
                                poly.push(frame.project(curve.evaluate_with_endpoints(t, s3, e3)));
                            }
                        }
                    }
                }
                Some(poly)
            };
            let poly = wire_poly(face.outer_wire())?;
            if poly.len() < 3 {
                return None;
            }
            let holes: Vec<_> = face
                .inner_wires()
                .iter()
                .filter_map(|&iw| wire_poly(iw))
                .filter(|h| h.len() >= 3)
                .collect();
            // Margin keeps boundary-coincident points (the shared cap) inside;
            // scaled to the SMALLER in-plane extent so a thin band (a scoop
            // staircase tread is full-width but ~0.1 mm tall) keeps a tight
            // margin instead of one scaled to the wide diagonal — a diagonal
            // margin lets a section overshoot the thin band onto the cylinder
            // seam, so the per-tread arcs never stop at the tread boundary.
            let bb = brepkit_math::aabb::Aabb3::try_from_points(
                poly.iter()
                    .map(|p| brepkit_math::vec::Point3::new(p.x(), p.y(), 0.0)),
            )?;
            let extent = bb.max - bb.min;
            let smaller = extent.x().abs().min(extent.y().abs());
            let exact = std::iter::once(face.outer_wire())
                .chain(face.inner_wires().iter().copied())
                .filter_map(|w| topo.wire(w).ok())
                .flat_map(|w| w.edges().to_vec())
                .all(|oe| {
                    topo.edge(oe.edge())
                        .is_ok_and(|e| matches!(e.curve(), EdgeCurve::Line))
                });
            let region = if exact {
                None
            } else {
                brepkit_topology::planar::face_region_2d(
                    topo,
                    face_id,
                    frame.origin(),
                    frame.u_axis(),
                    frame.v_axis(),
                    tol.linear,
                )
                .ok()
                .flatten()
            };
            Some(Self::Plane {
                frame,
                poly,
                holes,
                margin: (smaller * 0.01).max(tol.linear),
                exact,
                region,
            })
        } else {
            // A whole, untrimmed torus has no `v_range` (its boundary is the
            // degenerate fundamental-polygon seam), yet it IS a real extent: the
            // full tube v ∈ [0, 2π], full revolution u (no gap). Treating it as
            // full extent lets `restrict_curves_to_faces` run the in-both clip,
            // so a plane×torus oval is trimmed to the partner box face's region
            // instead of bailing unclipped. Mirrors the whole-torus AABB gate
            // (`face_boundary_all_degenerate` → `t.aabb()`).
            let (v0, v1) = match v_range {
                Some(r) => r,
                None => {
                    if matches!(surface, FaceSurface::Torus(_))
                        && face_boundary_all_degenerate(topo, face_id, tol).unwrap_or(false)
                    {
                        (0.0, std::f64::consts::TAU)
                    } else {
                        return None;
                    }
                }
            };
            // A torus patch's tube angle wraps: a quarter tube from the bottom
            // to the outer equator reads both ends of the turn, and its
            // smallest and largest samples span the whole tube. The window is
            // the arc its boundary's samples leave out of the turn. A face
            // with a whole meridian circle in its boundary (a half ring) holds
            // the whole tube: a point on its outer equator reads a tube angle
            // of 0 or of a whole turn by rounding. The samples leave no arc out
            // of a band that leaves out less than their largest step either,
            // and such a face keeps its sampled range.
            let torus_window = match surface {
                FaceSurface::Torus(torus) => {
                    face_tube_window(topo, face_id, surface).or_else(|| {
                        TorusOutline::of(topo, face_id, torus)
                            .is_some_and(|outline| outline.whole_meridians().count() > 0)
                            .then_some((0.0, std::f64::consts::TAU))
                    })
                }
                _ => None,
            };
            let periodic_v = torus_window.is_some();
            let (v0, v1) = torus_window.unwrap_or((v0, v1));
            let ball = crate::classifier::SphereFaceTrim::new(topo, face_id)
                .ok()
                .flatten()
                .map(Box::new);
            // A sphere face's boundary bounds its latitudes only where the
            // face stops short of the poles. A ball less a cap off its axis is
            // bounded by one circle that does not wind the axis, whose
            // latitudes are a narrow band, and the face holds both poles: the
            // window runs to each pole the face's own trim holds.
            let (v0, v1) = match (surface, &ball) {
                (FaceSurface::Sphere(sphere), Some(trim)) => {
                    use std::f64::consts::FRAC_PI_2;
                    let holds = |v: f64| trim.holds(sphere.evaluate(0.0, v), 10.0 * tol.linear);
                    (
                        if holds(-FRAC_PI_2) { -FRAC_PI_2 } else { v0 },
                        if holds(FRAC_PI_2) { FRAC_PI_2 } else { v1 },
                    )
                }
                _ => (v0, v1),
            };
            // A sphere range reaching a pole spans from the face's boundary
            // latitude, where the margin keeps sections on the boundary; a
            // hundredth of a hemisphere's span would admit latitudes past it.
            let margin = match surface {
                FaceSurface::Sphere(s)
                    if (v1 - std::f64::consts::FRAC_PI_2).abs() < 1e-12
                        || (v0 + std::f64::consts::FRAC_PI_2).abs() < 1e-12 =>
                {
                    10.0 * tol.linear / s.radius().max(tol.linear)
                }
                // A hundredth of a long face's span reaches far past its
                // ends: a 118 mm wall fillet admitted a perpendicular corner
                // cylinder's curve 1.05 mm beyond its last section.
                _ => ((v1 - v0).abs() * 0.01).min(JunctionRegistry::ADOPT_MAX) + tol.linear,
            };
            // For a partial-arc lateral face (rounded-rect corner = a 90°
            // quarter-cylinder), record the angular gap the face does NOT
            // cover so `contains` rejects a point that projects onto the
            // off-patch side of the full revolution. Without this, a
            // near-tangent section curve "inside" the v-band but on the far
            // half of the cylinder is wrongly kept, wrapping the trimmed arc
            // onto the wrong side of the wedge.
            //
            // A torus patch's points report the azimuth of their own tube
            // circle only while the patch stays on that circle's side of the
            // axis: a spindle torus's tube runs across it, and a point there
            // projects half a turn round. Such a patch keeps no gap.
            let own_side = match surface {
                FaceSurface::Torus(t) => (0..=64).all(|k| {
                    let v = (v1 - v0).madd(f64::from(k) / 64.0, v0);
                    t.minor_radius().madd(v.cos(), t.major_radius()) > 0.0
                }),
                _ => true,
            };
            let u_gap = own_side
                .then(|| face_circumferential_u_gap(topo, face_id, surface))
                .flatten();
            let own_sheet = own_side && matches!(surface, FaceSurface::Torus(_));
            // Only the outer wire sets the window and meets a circle's
            // crossings, so a face with inner wires does not qualify.
            let exact_window = matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_))
                && topo.face(face_id).is_ok_and(|face| {
                    face.inner_wires().is_empty()
                        && topo.wire(face.outer_wire()).is_ok_and(|wire| {
                            wire.edges().iter().all(|oe| {
                                topo.edge(oe.edge()).is_ok_and(|e| {
                                    matches!(e.curve(), EdgeCurve::Line | EdgeCurve::Circle(_))
                                })
                            })
                        })
                });
            let uv_base = match (surface, u_gap) {
                (FaceSurface::Cylinder(_) | FaceSurface::Cone(_), Some((lo, hi))) => {
                    Some(0.5f64.madd((hi - lo).rem_euclid(std::f64::consts::TAU), lo))
                }
                _ => None,
            };
            let (uv_poly, uv_holes) = match uv_base {
                Some(base) => lateral_face_uv_polygon(topo, face_id, surface, base).map_or(
                    (None, Vec::new()),
                    |(poly, sag, holes)| {
                        let band = 2.0f64.madd(sag, 1e-7);
                        let holes = holes
                            .into_iter()
                            .map(|poly| UvHole {
                                poly,
                                base: Some(base),
                                band,
                            })
                            .collect();
                        (Some((poly, sag)), holes)
                    },
                ),
                None => (
                    nurbs_face_uv_polygon(topo, face_id, surface),
                    whole_band_uv_holes(topo, face_id, surface),
                ),
            };
            let uv_poly = uv_poly.map(|(poly, sag)| (poly, 2.0f64.madd(sag, 1e-7)));
            let nurbs = crate::classifier::SpanTrim::of_face(topo, face_id)
                .ok()
                .flatten()
                .map(Box::new);
            Some(Self::Analytic {
                surface: surface.clone(),
                v0,
                v1,
                margin,
                u_gap,
                exact_window,
                periodic_v,
                uv_poly,
                uv_holes,
                uv_base,
                own_sheet,
                nurbs,
                hint: std::cell::Cell::new(None),
                ball,
            })
        }
    }

    /// Smallest in-face dimension, used to scale the graze-refinement sample
    /// density in `restrict_curves_to_faces`. Plane: the boundary polygon
    /// bbox's smaller side. Analytic: the `v` span (axial length for
    /// cylinders/cones — a coarse but sufficient proxy; the result only
    /// scales a clamped sample count).
    fn min_dimension(&self) -> f64 {
        match self {
            Self::Plane { poly, .. } => {
                let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
                let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
                for p in poly {
                    min_x = min_x.min(p.x());
                    max_x = max_x.max(p.x());
                    min_y = min_y.min(p.y());
                    max_y = max_y.max(p.y());
                }
                (max_x - min_x).min(max_y - min_y).abs()
            }
            Self::Analytic { v0, v1, .. } => (v1 - v0).abs(),
        }
    }

    /// Whether the strict test reads the face itself rather than a sampled
    /// stand-in for a curved boundary: a plane bounded by lines or read by
    /// its region, a cylinder or cone band between rulings and coaxial
    /// circles, or a face whose
    /// sampled `(u, v)` boundary sags off its edges by no more than 1e-6.
    fn is_exact(&self) -> bool {
        match self {
            Self::Plane { exact, region, .. } => *exact || region.is_some(),
            Self::Analytic {
                exact_window,
                uv_poly,
                nurbs,
                ..
            } => {
                nurbs.is_none()
                    && match uv_poly {
                        Some((_, band)) => *band <= 1e-6,
                        None => *exact_window,
                    }
            }
        }
    }

    /// Whether `p` lies past a face's `v` window by more than `depth`: in
    /// its boundary margin at most, never on the face. Only a window known to
    /// be exact answers (a plane's is a sampled polygon an arc bulges past).
    fn clear_of(&self, p: Point3, depth: f64) -> bool {
        let Self::Analytic {
            surface,
            v0,
            v1,
            exact_window: true,
            ..
        } = self
        else {
            return false;
        };
        surface
            .project_point(p)
            .is_some_and(|(_, v)| v < *v0 - depth || v > *v1 + depth)
    }

    /// Like `contains`, but requires the point to sit INSIDE the true face
    /// window by at least `depth` (no boundary margin credit). Distinguishes a
    /// section that genuinely crosses the window interior from one that only
    /// rides the margin band along a boundary (a tangency graze).
    fn contains_strict(&self, p: Point3, depth: f64) -> bool {
        match self {
            Self::Plane {
                frame,
                region: Some(region),
                ..
            } => region.contains_clear(frame.project(p), depth),
            Self::Plane {
                frame, poly, holes, ..
            } => {
                let uv = frame.project(p);
                crate::builder::classify_2d::point_in_polygon_2d(uv, poly)
                    && point_to_polygon_dist(uv, poly) > depth
                    && !holes.iter().any(|h| {
                        crate::builder::classify_2d::point_in_polygon_2d(uv, h)
                            || point_to_polygon_dist(uv, h) <= depth
                    })
            }
            Self::Analytic {
                nurbs: Some(trim),
                hint,
                ..
            } => trim.contains_strict(p, hint, depth),
            Self::Analytic {
                surface,
                v0,
                v1,
                u_gap,
                periodic_v,
                uv_poly,
                uv_holes,
                uv_base,
                own_sheet,
                ball,
                ..
            } => surface.project_point(p).is_some_and(|(u, v)| {
                use crate::builder::classify_2d::{
                    distance_to_polygon_boundary, point_in_polygon_2d,
                };
                // Unlike `contains` (conservative keep on projection failure),
                // the STRICT gate fails closed: an unprojectable point cannot
                // certify a genuine interior crossing.
                if *own_sheet && !on_own_sheet(surface, p, u, v) {
                    return false;
                }
                if let (Some(trim), FaceSurface::Sphere(_)) = (ball, surface)
                    && !trim.holds_clear(p, depth)
                {
                    return false;
                }
                // `depth` is a distance; a sphere's or a torus's `v` is an
                // angle about the radius it turns on.
                let v_depth = match surface {
                    FaceSurface::Sphere(sphere) => depth / sphere.radius(),
                    FaceSurface::Torus(torus) => depth / torus.minor_radius(),
                    _ => depth,
                };
                let in_v = in_window(v, (*v0, *v1), -v_depth, *periodic_v);
                let in_u = u_gap.is_none_or(|gap| !crate::classifier::u_in_gap(u, gap));
                let in_poly = uv_poly.as_ref().is_none_or(|(poly, _)| {
                    let uv = brepkit_math::vec::Point2::new(rebase_u(u, *uv_base), v);
                    point_in_polygon_2d(uv, poly) && distance_to_polygon_boundary(uv, poly) > depth
                });
                let in_hole = uv_holes.iter().any(|h| {
                    let uv = brepkit_math::vec::Point2::new(rebase_u(u, h.base), v);
                    point_in_polygon_2d(uv, &h.poly)
                        || distance_to_polygon_boundary(uv, &h.poly) <= depth
                });
                in_v && in_u && in_poly && !in_hole
            }),
        }
    }

    fn contains(&self, p: Point3) -> bool {
        match self {
            Self::Plane {
                frame,
                poly,
                holes,
                margin,
                ..
            } => {
                let uv = frame.project(p);
                let in_outer = crate::builder::classify_2d::point_in_polygon_2d(uv, poly)
                    || point_to_polygon_dist(uv, poly) <= *margin;
                if !in_outer {
                    return false;
                }
                // A point strictly inside a hole (beyond the boundary margin)
                // is not on the trimmed face.
                !holes.iter().any(|h| {
                    crate::builder::classify_2d::point_in_polygon_2d(uv, h)
                        && point_to_polygon_dist(uv, h) > *margin
                })
            }
            Self::Analytic {
                nurbs: Some(trim),
                hint,
                ..
            } => trim.contains(p, hint, 10.0 * Tolerance::new().linear),
            Self::Analytic {
                surface,
                v0,
                v1,
                margin,
                u_gap,
                periodic_v,
                uv_poly,
                uv_holes,
                uv_base,
                own_sheet,
                ball,
                ..
            } => surface.project_point(p).is_none_or(|(u, v)| {
                use crate::builder::classify_2d::{
                    distance_to_polygon_boundary, point_in_polygon_2d,
                };
                if *own_sheet && !on_own_sheet(surface, p, u, v) {
                    return false;
                }
                if let (Some(trim), FaceSurface::Sphere(sphere)) = (ball, surface)
                    && !trim.holds(p, margin * sphere.radius())
                {
                    return false;
                }
                let in_v = in_window(v, (*v0, *v1), *margin, *periodic_v);
                let in_u = u_gap.is_none_or(|gap| !crate::classifier::u_in_gap(u, gap));
                let in_poly = uv_poly.as_ref().is_none_or(|(poly, band)| {
                    let uv = brepkit_math::vec::Point2::new(rebase_u(u, *uv_base), v);
                    point_in_polygon_2d(uv, poly) || distance_to_polygon_boundary(uv, poly) <= *band
                });
                let in_hole = uv_holes.iter().any(|h| {
                    let uv = brepkit_math::vec::Point2::new(rebase_u(u, h.base), v);
                    point_in_polygon_2d(uv, &h.poly)
                        && distance_to_polygon_boundary(uv, &h.poly) > h.band
                });
                in_v && in_u && in_poly && !in_hole
            }),
        }
    }
}

/// Whether a point lies on the surface at its projected `(u, v)`, within the
/// junction registry's adoption band.
fn on_own_sheet(surface: &FaceSurface, p: Point3, u: f64, v: f64) -> bool {
    surface
        .evaluate(u, v)
        .is_none_or(|q| (q - p).length() <= JunctionRegistry::ADOPT_MAX)
}

/// Compute the excluded angular `u` gap of a cylinder/cone lateral face from
/// its outer-wire boundary samples. Returns `None` for a full revolution (no
/// gap) or non-cylindrical/conical surfaces.
///
/// `project_point` returns `(u, v)` where `u` is the circumferential angle,
/// so the largest gap between sorted boundary `u`-samples is the arc the face
/// does not cover (e.g. the 270° the rounded-rect corner quarter omits).
fn face_circumferential_u_gap(
    topo: &Topology,
    face_id: FaceId,
    surface: &FaceSurface,
) -> Option<(f64, f64)> {
    // Sample densely so a FULL-revolution rim circle (one closed edge spanning
    // the whole period) leaves only a tiny per-step gap, well under the
    // `largest_u_gap` threshold — otherwise a 16-step pass (~0.39 rad/step)
    // spuriously reports a gap on a full cylinder wall, wrongly excluding genuine
    // on-surface points near that u. A real partial-arc face (a rounded-rect
    // corner) still shows its large angular gap.
    const N_GAP: usize = 64;
    if !matches!(
        surface,
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_) | FaceSurface::Torus(_)
    ) {
        return None;
    }
    let face = topo.face(face_id).ok()?;
    let wire = topo.wire(face.outer_wire()).ok()?;
    let mut u_samples = Vec::new();
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let sp = topo.vertex(edge.start()).ok()?.point();
        let ep = topo.vertex(edge.end()).ok()?.point();
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        for i in 0..=N_GAP {
            #[allow(clippy::cast_precision_loss)]
            let f = i as f64 / N_GAP as f64;
            let t = t0 + (t1 - t0) * f;
            let pt = edge.curve().evaluate_with_endpoints(t, sp, ep);
            if let Some((u, _)) = surface.project_point(pt) {
                u_samples.push(u);
            }
        }
    }
    crate::classifier::largest_u_gap(&u_samples)
}

/// Whether `v` lies in `(v0, v1)` widened by `margin` at each end (narrowed
/// for a negative one), read modulo a turn from `v0` when `periodic`.
fn in_window(v: f64, (v0, v1): (f64, f64), margin: f64, periodic: bool) -> bool {
    if periodic {
        (v - (v0 - margin)).rem_euclid(std::f64::consts::TAU) <= 2.0f64.madd(margin, v1 - v0)
    } else {
        v >= v0 - margin && v <= v1 + margin
    }
}

/// A torus face's tube-angle arc from its outer-wire samples, from `v0` to
/// `v1 > v0` (past a turn when it crosses the angle's origin). `None` when
/// the samples leave no arc out (a tube running all the way round).
pub fn face_tube_window(
    topo: &Topology,
    face_id: FaceId,
    surface: &FaceSurface,
) -> Option<(f64, f64)> {
    const N_GAP: usize = 64;
    let face = topo.face(face_id).ok()?;
    let wire = topo.wire(face.outer_wire()).ok()?;
    let mut v_samples = Vec::new();
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let sp = topo.vertex(edge.start()).ok()?.point();
        let ep = topo.vertex(edge.end()).ok()?.point();
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        for i in 0..=N_GAP {
            #[allow(clippy::cast_precision_loss)]
            let f = i as f64 / N_GAP as f64;
            let pt = edge
                .curve()
                .evaluate_with_endpoints(t0 + (t1 - t0) * f, sp, ep);
            if let Some((_, v)) = surface.project_point(pt) {
                v_samples.push(v);
            }
        }
    }
    let (gap_start, gap_end) = crate::classifier::largest_u_gap(&v_samples)?;
    let end = if gap_start < gap_end {
        gap_start + std::f64::consts::TAU
    } else {
        gap_start
    };
    Some((gap_end, end))
}

/// Minimum distance from a 2D point to a closed polygon's edges.
fn point_to_polygon_dist(p: brepkit_math::vec::Point2, poly: &[brepkit_math::vec::Point2]) -> f64 {
    let n = poly.len();
    let mut best = f64::MAX;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let (abx, aby) = (b.x() - a.x(), b.y() - a.y());
        let (apx, apy) = (p.x() - a.x(), p.y() - a.y());
        let len2 = abx * abx + aby * aby;
        let t = if len2 > 1e-20 {
            ((apx * abx + apy * aby) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (cx, cy) = (a.x() + abx * t, a.y() + aby * t);
        best = best.min(((p.x() - cx).powi(2) + (p.y() - cy).powi(2)).sqrt());
    }
    best
}

/// Per-kind counts of raw section curves, for the `BK_FF_TRACE` diagnostics.
///
/// Returns `[line, circle, ellipse, nurbs]`. A fixed histogram keeps the trace
/// line short and allocation-free even when a pair yields many curves, and it
/// is what the reader actually wants — which KINDS survived a filter, not the
/// order they happened to be in.
fn kind_counts(curves: &[RawCurve]) -> [usize; 4] {
    let mut n = [0usize; 4];
    for c in curves {
        let i = match c.curve {
            EdgeCurve::Line => 0,
            EdgeCurve::Circle(_) => 1,
            EdgeCurve::Ellipse(_) => 2,
            EdgeCurve::NurbsCurve(_) => 3,
        };
        n[i] += 1;
    }
    n
}

/// Exact test: does the segment `p0`→`p1` meet the intersection of two AABBs?
///
/// The in-both predicate for a straight section is membership in `a ∩ b`,
/// itself an AABB, so this is the standard slab clip. It replaces sampling for
/// lines, which aliases: the overlap window can be orders of magnitude shorter
/// than the segment, and a missed window silently discards a real section.
/// The length of the segment `p0`-`p1` inside both boxes.
fn segment_run_in_both_boxes(p0: Point3, p1: Point3, a: Aabb3, b: Aabb3) -> f64 {
    let lo = [
        a.min.x().max(b.min.x()),
        a.min.y().max(b.min.y()),
        a.min.z().max(b.min.z()),
    ];
    let hi = [
        a.max.x().min(b.max.x()),
        a.max.y().min(b.max.y()),
        a.max.z().min(b.max.z()),
    ];
    let start = [p0.x(), p0.y(), p0.z()];
    let dir = [p1.x() - p0.x(), p1.y() - p0.y(), p1.z() - p0.z()];
    let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
    for i in 0..3 {
        if lo[i] > hi[i] {
            return 0.0;
        }
        // Exact zero is the only component that makes the slab ratio NaN; a
        // tiny one divides to a large bound the min/max below handle.
        if dir[i] == 0.0 {
            if start[i] < lo[i] || start[i] > hi[i] {
                return 0.0;
            }
            continue;
        }
        let (ta, tb) = ((lo[i] - start[i]) / dir[i], (hi[i] - start[i]) / dir[i]);
        t0 = t0.max(ta.min(tb));
        t1 = t1.min(ta.max(tb));
        if t0 >= t1 {
            return 0.0;
        }
    }
    (t1 - t0) * (p1 - p0).length()
}

fn segment_meets_both_boxes(p0: Point3, p1: Point3, a: Aabb3, b: Aabb3) -> bool {
    let lo = [
        a.min.x().max(b.min.x()),
        a.min.y().max(b.min.y()),
        a.min.z().max(b.min.z()),
    ];
    let hi = [
        a.max.x().min(b.max.x()),
        a.max.y().min(b.max.y()),
        a.max.z().min(b.max.z()),
    ];
    let start = [p0.x(), p0.y(), p0.z()];
    let dir = [p1.x() - p0.x(), p1.y() - p0.y(), p1.z() - p0.z()];
    let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
    for i in 0..3 {
        if lo[i] > hi[i] {
            return false;
        }
        // Exact zero is the only case that would make the slab ratio NaN; a
        // merely tiny component divides to a large finite (or infinite) bound,
        // which the min/max below handle correctly.
        if dir[i] == 0.0 {
            if start[i] < lo[i] || start[i] > hi[i] {
                return false;
            }
            continue;
        }
        let mut ta = (lo[i] - start[i]) / dir[i];
        let mut tb = (hi[i] - start[i]) / dir[i];
        if ta > tb {
            std::mem::swap(&mut ta, &mut tb);
        }
        t0 = t0.max(ta);
        t1 = t1.min(tb);
        if t0 > t1 {
            return false;
        }
    }
    true
}

/// Whether `p` lies within `near` of one of a face's edges, each read as
/// 256 chords widened by their own sagitta (a closed rim's chords run up to
/// `7.5e-5 R` inside it).
pub(super) fn point_on_face_edges(topo: &Topology, face: FaceId, p: Point3, near: f64) -> bool {
    face_edges_near(topo, face, p, near).next().is_some()
}

/// The edges of a face that `p` lies within `near` of, as
/// [`point_on_face_edges`] reads them.
fn face_edges_near(
    topo: &Topology,
    face: FaceId,
    p: Point3,
    near: f64,
) -> impl Iterator<Item = brepkit_topology::edge::EdgeId> + '_ {
    let wires: Vec<_> = topo.face(face).map_or_else(
        |_| Vec::new(),
        |f| {
            std::iter::once(f.outer_wire())
                .chain(f.inner_wires().iter().copied())
                .collect()
        },
    );
    wires
        .into_iter()
        .filter_map(|wid| topo.wire(wid).ok())
        .flat_map(|w| w.edges().to_vec())
        .map(|oe| oe.edge())
        .filter(move |&edge_id| {
            let Ok(edge) = topo.edge(edge_id) else {
                return false;
            };
            let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                return false;
            };
            let (a, b) = (sv.point(), ev.point());
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            let at = |k: f64| {
                let t = (t1 - t0).madd(k / 256.0, t0);
                edge.curve().evaluate_with_endpoints(t, a, b)
            };
            (0..256).any(|k| {
                let k = f64::from(k);
                let (q0, q1) = (at(k), at(k + 1.0));
                let sag = (at(k + 0.5) - (q0 + (q1 - q0) * 0.5)).length();
                let d = q1 - q0;
                let l2 = d.dot(d);
                let f = if l2 > 0.0 {
                    ((p - q0).dot(d) / l2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (p - (q0 + d * f)).length() <= near + sag
            })
        })
}

/// Whether an edge of `face` through `p` also bounds a face lying on
/// `other`'s surface, among `operands` when given: the arena still holds
/// faces of earlier results that can share the edge. Two coaxial wedges' floors meet the cylinder they
/// share along their own rims: each rim is already the edge of a wall
/// coincident with the other wedge's, whose same-domain faces split there.
fn edge_beside_same_domain(
    topo: &Topology,
    face: FaceId,
    other: FaceId,
    p: Point3,
    near: f64,
    tol: Tolerance,
    operands: Option<&std::collections::HashSet<FaceId>>,
) -> bool {
    let Ok(other_surface) = topo.face(other).map(|f| f.surface().clone()) else {
        return false;
    };
    face_edges_near(topo, face, p, near).any(|edge| {
        topo.faces_of_edge(edge).into_iter().any(|beside| {
            beside != face
                && operands.is_none_or(|faces| faces.contains(&beside))
                && topo.face(beside).is_ok_and(|f| {
                    crate::builder::same_domain::surfaces_same_domain(
                        f.surface(),
                        &other_surface,
                        tol,
                    )
                    .is_some()
                })
        })
    })
}

/// Restrict surface-surface intersection curves to the region inside BOTH
/// faces. `compute_raw_curves` works on the unbounded surfaces, so a
/// plane-analytic or algebraic curve (e.g. a cylinder/tilted-plane ellipse)
/// can reach far past the faces' shared region and slit the partner face's
/// wire. A non-Line curve whose longest contiguous in-both run spans fewer than
/// two sample segments (at most two consecutive in-both samples out of `N+1`)
/// only grazes the mutual extent at a tangency/point — it never splits either
/// face, so it is dropped. Curves with a real in-both span are kept whole (the
/// downstream splitter trims them to the boundary). Lines are left to the
/// downstream `clip_line_to_face`. Conservative: if either face's extent cannot
/// be built, the curves are returned unchanged.
#[allow(clippy::too_many_arguments, clippy::items_after_statements)]
fn restrict_curves_to_faces(
    topo: &Topology,
    fa: FaceId,
    fb: FaceId,
    surf_a: &FaceSurface,
    surf_b: &FaceSurface,
    ext_a: Option<&FaceExtent>,
    ext_b: Option<&FaceExtent>,
    raw_curves: Vec<RawCurve>,
    tol: Tolerance,
    junctions: &mut JunctionRegistry,
    operands: Option<&std::collections::HashSet<FaceId>>,
) -> Vec<RawCurve> {
    // `BK_RESTRICT=1`: the in-both window each section is trimmed to. Reports
    // whether a curve reached this clip at all, which is what separates "the
    // window was computed wrong" from "a special-case path emitted the section
    // and skipped the clip entirely".
    let trace_restrict = std::env::var_os("BK_RESTRICT").is_some();

    let (Some(ext_a), Some(ext_b)) = (ext_a, ext_b) else {
        // Conservative: if either face's extent can't be built, don't restrict.
        if trace_restrict {
            log::debug!(
                "RESTRICT-SKIP fa={fa:?} fb={fb:?} no extent ({} curves pass unclipped)",
                raw_curves.len()
            );
        }
        return raw_curves;
    };

    const N: usize = 24;
    // Open-curve windowing is skipped for pathologically fragmented curve
    // populations: a near-coaxial quadric pair can arrive as dozens of
    // marched chains (the 1u spacer fuse: 64 per pair), and windowing each
    // one multiplies the section flood the splitter then grinds on (a 12s
    // doomed-anyway analytic attempt became 128s before the same mesh
    // fallback, #1570). Genuine windowing cases carry a handful of curves
    // (the circleinsert corner: 2 per pair).
    let window_open_curves = raw_curves.len() <= 12;
    let mut out = Vec::with_capacity(raw_curves.len());
    for raw in raw_curves {
        // Lines are clipped downstream by `clip_line_to_face`; only the
        // unbounded analytic curves (ellipse/circle/marched NURBS) need the
        // mutual-extent test here.
        if matches!(raw.curve, EdgeCurve::Line) {
            out.push(raw);
            continue;
        }
        // Torus × box-plane: a plane×torus oval is clipped to its EXACT in-box
        // arc at the box-edge∩torus crossings (shared with the adjacent box
        // wall, so the notch is watertight). Gated to a closed NURBS oval whose
        // partner is a planar face with straight (Line) boundary edges; defers
        // (None) otherwise, so all other sections keep the sample-clip below.
        if let Some(arcs) =
            trim_torus_oval_to_box_face(topo, fa, fb, surf_a, surf_b, &raw, ext_a, ext_b, tol)
        {
            out.extend(arcs);
            continue;
        }

        // OPEN marched-NURBS conic (plane×cone hyperbola/parabola from the
        // `Points` fit): clip it to EXACT crossings with the plane face's
        // straight boundary edges. The generic sample-clip below keeps open
        // curves whole "for the downstream splitter to trim" — but the
        // splitter never clips an open curved section to a plane face's
        // boundary, so a conic spanning the whole cone extent leaves the face
        // unsplit (the dovetail tongue-relief family: tip/flank faces never
        // partition, the whole face classifies by one interior point, and the
        // cut collapses to an open hole shell). Exact endpoints matter: they
        // land ON boundary edges within tolerance so
        // `split_boundary_edges_at_3d_points` anchors them, and the same
        // crossing points chain with the adjacent faces' sections (a point on
        // the shared edge and on the cone lies on BOTH faces' conics).
        if let Some(pieces) = trim_open_curve_to_plane_face_lines(
            topo, fa, surf_a, fb, surf_b, &raw, ext_a, ext_b, tol, junctions,
        ) {
            out.extend(pieces);
            continue;
        }
        if let Some(pieces) = trim_open_curve_to_plane_face_lines(
            topo, fb, surf_b, fa, surf_a, &raw, ext_b, ext_a, tol, junctions,
        ) {
            out.extend(pieces);
            continue;
        }

        let raw = start_outside_windows(&raw, ext_a, ext_b, N).unwrap_or(raw);
        let pt = |i: usize| -> Point3 {
            #[allow(clippy::cast_precision_loss)]
            let f = i as f64 / N as f64;
            let t = raw.t_range.0 + (raw.t_range.1 - raw.t_range.0) * f;
            raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end)
        };
        let inb: Vec<bool> = (0..=N)
            .map(|i| {
                let p = pt(i);
                ext_a.contains(p) && ext_b.contains(p)
            })
            .collect();
        // Longest contiguous in-both run. A closed curve (sample N coincides
        // with sample 0) may have its in-both arc wrap across the seam, so the
        // search extends past N for closed curves (`b1` may exceed N, mapped
        // back via the curve's periodic parameterization).
        let closed = (raw.p_start - raw.p_end).length() < 1e-7;
        let (b0, b1) = longest_inboth_run(&inb, closed);
        if trace_restrict {
            log::debug!(
                "RESTRICT fa={fa:?} fb={fb:?} kind={} closed={closed} b0={b0} b1={b1} N={N} inb={}",
                raw.curve.type_tag(),
                inb.iter().filter(|v| **v).count()
            );
        }
        // A marched loop leaves a face only where the face's outline crosses
        // the partner's surface. Samples can miss a short run past the outline
        // (a rod's footprint on a ball just past the equator that bounds the
        // face), so the loop is cut at those crossings where they lie on it.
        if closed
            && matches!(raw.curve, EdgeCurve::NurbsCurve(_))
            && let Some(pieces) = split_closed_section_at_crossings(
                &raw,
                ext_a,
                ext_b,
                junctions.crossings_of(fa, fb),
                tol,
            )
        {
            out.extend(pieces);
            continue;
        }
        // An in-both run spanning fewer than two segments (b1-b0 < 2, i.e. at
        // most two consecutive in-both samples) is a tangency/grazing point —
        // such a curve never splits either face, so drop it.
        //
        // The coarse test cannot distinguish a graze from a REAL crossing much
        // shorter than the curve: a socket-mouth corner circle crossing a 2 mm
        // dovetail tongue face subtends ~8° of the circle — under one 24-sample
        // segment — yet properly splits the tongue face (dropping it gaps the
        // section chain at the corner, the whole top face classifies by a
        // single interior point, and the cut collapses to an open hole shell).
        // Before declaring a graze, refine with a sample density scaled to the
        // SMALLER face extent. A true point tangency stays sub-segment at any
        // resolution and is still dropped.
        if b1 - b0 < 2 {
            // A circle's in-both arcs can be far shorter than any sample
            // spacing (a floor's circle inside a column only near its
            // corners, a few degrees each). Its exact crossings with the
            // faces' boundaries cut it into arcs, and one whose midpoint lies
            // on both faces sends it on whole to the circle split. A circle
            // of an unbounded surface past its face (a cone's circle in a
            // box's end plane) crosses one boundary but lies on one face.
            if closed && let EdgeCurve::Circle(circle) = &raw.curve {
                let mut ts: Vec<f64> = closed_circle_boundary_crossings(topo, fa, fb, circle, tol)
                    .into_iter()
                    .map(|(t, _)| t)
                    .collect();
                ts.sort_by(f64::total_cmp);
                // An arc along both faces' edges splits nothing, nor does one
                // along a face's edge that a face on the partner's surface
                // also bounds (a strut's floor meeting a coaxial strut's
                // cylinder, already one of its boundary arcs). An arc along
                // one face's edge alone splits the other (a rod's cap rim
                // across a ball's face, the rod ending at the ball's centre).
                let near = 1e-5 * (1.0 + circle.radius());
                let on_both = ts.len() >= 2
                    && (0..ts.len()).any(|i| {
                        let next = ts
                            .get(i + 1)
                            .copied()
                            .unwrap_or(ts[0] + std::f64::consts::TAU);
                        let p = circle.evaluate(0.5 * (ts[i] + next));
                        let edge_a = point_on_face_edges(topo, fa, p, near);
                        let edge_b = point_on_face_edges(topo, fb, p, near);
                        ext_a.contains(p)
                            && ext_b.contains(p)
                            && !(edge_a && edge_b)
                            && !(edge_a
                                && edge_beside_same_domain(topo, fa, fb, p, near, tol, operands))
                            && !(edge_b
                                && edge_beside_same_domain(topo, fb, fa, p, near, tol, operands))
                    });
                if on_both {
                    out.push(raw);
                    continue;
                }
            }
            let approx_len: f64 = (0..N).map(|i| (pt(i + 1) - pt(i)).length()).sum();
            let min_dim = ext_a
                .min_dimension()
                .min(ext_b.min_dimension())
                .max(tol.linear * 1e3);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let n_fine = ((8.0 * approx_len / min_dim).ceil() as usize).clamp(N, 1024);
            if n_fine <= N {
                for run in all_inboth_runs(&inb, false) {
                    out.extend(rescue_corner_crossing(
                        topo, fa, fb, &raw, ext_a, ext_b, &inb, run, tol, junctions,
                    ));
                }
                continue;
            }
            let inboth_samples = |n: usize| -> Vec<bool> {
                (0..=n)
                    .map(|i| {
                        #[allow(clippy::cast_precision_loss)]
                        let f = i as f64 / n as f64;
                        let t = raw.t_range.0 + (raw.t_range.1 - raw.t_range.0) * f;
                        let p = raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end);
                        ext_a.contains(p) && ext_b.contains(p)
                    })
                    .collect()
            };
            let mut n_fine = n_fine;
            let mut inb_fine = inboth_samples(n_fine);
            let (mut f0, mut f1) = longest_inboth_run(&inb_fine, closed);
            // A face's box is no measure of how narrow it is: a strut's facet
            // crossing a corner cylinder takes a 0.48 window of a 19.7
            // ellipse, two samples at the box-scaled density. A run that
            // short is a graze if it stays that short sixteen times finer,
            // rides the faces' boundary margins (a torus corner's oval
            // beside a tapered wall), or runs along either face's edges.
            if f1 - f0 < 2 && inb_fine.contains(&true) && !matches!(raw.curve, EdgeCurve::Circle(_))
            {
                let n_finer = (n_fine * 16).min(4096);
                let inb_finer = inboth_samples(n_finer);
                let (g0, g1) = longest_inboth_run(&inb_finer, closed);
                // A run on a closed curve can wrap past its last sample; its
                // indices are read round the curve, as a clamped NURBS
                // evaluated past its domain is garbage.
                #[allow(clippy::cast_precision_loss)]
                let point_at = |i: f64| {
                    let n = n_finer as f64;
                    let i = if closed { i.rem_euclid(n) } else { i };
                    let t = raw.t_range.0 + (raw.t_range.1 - raw.t_range.0) * (i / n);
                    raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end)
                };
                #[allow(clippy::cast_precision_loss)]
                let mid = point_at(0.5 * (g0 + g1) as f64);
                #[allow(clippy::cast_precision_loss)]
                let strict = (g0..=g1)
                    .filter(|&i| {
                        let p = point_at(i as f64);
                        ext_a.contains_strict(p, 0.0) && ext_b.contains_strict(p, 0.0)
                    })
                    .count();
                let near = 1e-5 * (1.0 + approx_len / std::f64::consts::TAU);
                if g1 - g0 >= 4
                    && strict >= 2
                    && !point_on_face_edges(topo, fa, mid, near)
                    && !point_on_face_edges(topo, fb, mid, near)
                {
                    (n_fine, inb_fine, f0, f1) = (n_finer, inb_finer, g0, g1);
                }
            }
            if trace_restrict {
                log::debug!(
                    "RESTRICT-FINE fa={fa:?} fb={fb:?} n_fine={n_fine} f0={f0} f1={f1} inb={} min_dim={min_dim:.3e} len={approx_len:.3}",
                    inb_fine.iter().filter(|v| **v).count()
                );
            }
            if f1 - f0 < 2 {
                for run in all_inboth_runs(&inb_fine, false) {
                    out.extend(rescue_corner_crossing(
                        topo, fa, fb, &raw, ext_a, ext_b, &inb_fine, run, tol, junctions,
                    ));
                }
                continue;
            }
            if f1 - f0 < n_fine
                && !matches!(raw.curve, EdgeCurve::Circle(_))
                && (closed
                    || (window_open_curves
                        && !matches!(surf_a, FaceSurface::Plane { .. })
                        && !matches!(surf_b, FaceSurface::Plane { .. })))
            {
                emit_curve_windows(
                    topo, fa, fb, &raw, ext_a, ext_b, &inb_fine, n_fine, closed, tol, junctions,
                    &mut out,
                );
                continue;
            }
            out.push(raw);
            continue;
        }
        // A closed ellipse/NURBS loop whose in-both run covers the WHOLE curve
        // (`b1 - b0 == N`) is a genuinely fully-shared seam — e.g. the closed
        // ellipse where two equal perpendicular cylinders cross, every sample of
        // which lies on both lateral faces. Keep it WHOLE: the downstream
        // splitter routes a closed interior loop to
        // `split_face_with_internal_loops` (carving cap + band-with-hole). Only
        // a PARTIAL in-both run (`b1 - b0 < N`, a real out-of-face arc) is
        // trimmed to its in-both arc below: keeping a partial whole would leave a
        // spurious closed self-loop section edge (the splitter only trims OPEN
        // curves and only adopts closed CIRCLES via seam adoption), so a full
        // ellipse from an inner tapered wall meeting an outer corner (the
        // gridfinity lip knife-edge) would survive as a degenerate loop and
        // over-connect the rim. Circles are left whole (seam adoption handles
        // them); open curves between plane faces are left whole (the splitter
        // and `trim_open_curve_to_plane_face_lines` clip those), while open
        // curves between two non-plane faces are windowed below.
        if closed && b1 - b0 < N && !matches!(raw.curve, EdgeCurve::Circle(_)) {
            // EVERY maximal in-both run, not just the longest: a closed
            // ellipse crossing a notched face has one window per side of the
            // notch, and dropping the shorter window gaps the section chain
            // at the notch corner (the diagonal magnet pad's east slope).
            // Non-wrapping windows get bisected in/out transitions and
            // boundary-junction snapping — sample-index endpoints sit ~0.03
            // off the junction and never weld.
            emit_curve_windows(
                topo, fa, fb, &raw, ext_a, ext_b, &inb, N, closed, tol, junctions, &mut out,
            );
            continue;
        }
        // OPEN marched curve between two non-plane faces: no downstream path
        // clips it (`trim_open_curve_to_plane_face_lines` is plane-gated, and
        // the splitter trims open sections only against plane-face
        // boundaries), so an over-long chain reaches the splitter whole and
        // mints regions outside the face domain — the circleinsert corner: a
        // near-coaxial cone×cylinder loop arrives as open chains spanning the
        // full circumference of a quarter band whose in-both run is 5 of 24
        // segments. Emit the exact in-both windows instead.
        if !closed
            && window_open_curves
            && b1 - b0 < N
            && !matches!(surf_a, FaceSurface::Plane { .. })
            && !matches!(surf_b, FaceSurface::Plane { .. })
        {
            emit_curve_windows(
                topo, fa, fb, &raw, ext_a, ext_b, &inb, N, closed, tol, junctions, &mut out,
            );
            continue;
        }
        // OPEN section of a NURBS patch across a plane face whose boundary
        // holds curves (a disc's rim): `trim_open_curve_to_plane_face_lines`
        // trims against straight edges only, and the patch's own splitter
        // never trims it, so it would cross the patch whole, far past the
        // plane face, and the sections round the plane face never close on
        // the patch. Emit its in-both windows, whose ends land on the plane
        // face's rim.
        let rimmed_by_curves = |f: FaceId, surf: &FaceSurface| {
            matches!(surf, FaceSurface::Plane { .. })
                && topo.face(f).is_ok_and(|face| {
                    std::iter::once(face.outer_wire())
                        .chain(face.inner_wires().iter().copied())
                        .filter_map(|w| topo.wire(w).ok())
                        .flat_map(|w| {
                            w.edges()
                                .iter()
                                .map(brepkit_topology::wire::OrientedEdge::edge)
                        })
                        .filter_map(|e| topo.edge(e).ok())
                        .any(|e| !edge_curve_is_straight(e.curve()))
                })
        };
        if !closed
            && window_open_curves
            && b1 - b0 < N
            && matches!(raw.curve, EdgeCurve::NurbsCurve(_))
            && ((matches!(surf_a, FaceSurface::Nurbs(_)) && rimmed_by_curves(fb, surf_b))
                || (matches!(surf_b, FaceSurface::Nurbs(_)) && rimmed_by_curves(fa, surf_a)))
        {
            emit_curve_windows(
                topo, fa, fb, &raw, ext_a, ext_b, &inb, N, closed, tol, junctions, &mut out,
            );
            continue;
        }
        // A closed circle lying wholly in one face's boundary margin, past
        // its window and crossing neither face's boundary, misses that face
        // (a ball on a frustum's axis meets its extended wall just above the
        // top). Upright its box misses the wall's; turned, only this reads it.
        // A plane face's margin scales with its box, so a circle in the hole
        // of a thin ring (a torus lip's section just inside a funnel's rim)
        // reads in that margin all round; its exact region reads it off.
        if closed
            && let EdgeCurve::Circle(circle) = &raw.curve
            && ([&ext_a, &ext_b]
                .iter()
                .any(|ext| (0..N).all(|i| ext.clear_of(pt(i), 10.0 * tol.linear)))
                || [fa, fb]
                    .into_iter()
                    .any(|f| plane_face_clear_of(topo, f, circle, tol)))
            && closed_circle_boundary_crossings(topo, fa, fb, circle, tol).len() < 2
        {
            continue;
        }
        // So does a plane's closed section of a ring that leans off the
        // ring's axis: a marched loop, not a circle.
        if closed
            && matches!(raw.curve, EdgeCurve::NurbsCurve(_) | EdgeCurve::Ellipse(_))
            && [fa, fb]
                .into_iter()
                .any(|f| plane_face_clear_of_loop(topo, f, &raw, tol))
        {
            continue;
        }
        // So does a piece of an ellipse or a marched section that lies, but
        // for its ends, past one face's window: two rods that end at a ball's
        // centre a tenth of a degree from opposite meet in an ellipse, and
        // its half on the side of the ball's wedge runs up to 7e-4 past both
        // rims, in the margin of both walls. Only what lies inside both exact
        // windows, read finely, stays: between an end and the first sample,
        // the piece can run inside both (rods that start a little past the
        // centre).
        let inner = if closed { 0..N } else { 1..N };
        if !matches!(raw.curve, EdgeCurve::Circle(_))
            && [&ext_a, &ext_b].iter().any(|ext| {
                inner
                    .clone()
                    .all(|i| ext.clear_of(pt(i), 10.0 * tol.linear))
            })
        {
            const FINE: usize = 4096;
            let inb_exact: Vec<bool> = (0..=FINE)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let f = i as f64 / FINE as f64;
                    let t = (raw.t_range.1 - raw.t_range.0).madd(f, raw.t_range.0);
                    let p = raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end);
                    ext_a.contains_strict(p, 0.0) && ext_b.contains_strict(p, 0.0)
                })
                .collect();
            emit_curve_windows(
                topo, fa, fb, &raw, ext_a, ext_b, &inb_exact, FINE, closed, tol, junctions,
                &mut out,
            );
            continue;
        }
        out.push(raw);
    }
    out
}

/// Whether `face` is a plane face that the whole closed section `raw`, in
/// its plane, lies off, proved piece by piece. The face's boundary must be
/// lines and conic arcs, read exactly. Each piece of the loop lies in a disc
/// in the plane: a spline's knot span, its weights of one sign, in the hull
/// of its control points, within its points' reach of their mean; an
/// ellipse's arc within its middle point's reach at the ellipse's fastest
/// speed. A piece is clear when the disc's centre lies off the face, farther
/// from the boundary than the disc's radius and ten times the linear
/// tolerance, and the piece lies within that tolerance of the plane. Other
/// pieces are halved, at most `MAX_HALVINGS` times each. `false` for any
/// other face, a region that cannot be read, a point of the loop on the
/// face, near its boundary or off its plane, or a piece that does not clear.
fn plane_face_clear_of_loop(topo: &Topology, face: FaceId, raw: &RawCurve, tol: Tolerance) -> bool {
    const MAX_HALVINGS: u32 = 24;
    const MAX_PIECES: usize = 1 << 16;
    let depth = 10.0 * tol.linear;
    let Ok(data) = topo.face(face) else {
        return false;
    };
    let FaceSurface::Plane { normal, .. } = data.surface() else {
        return false;
    };
    let Ok(normal) = normal.normalize() else {
        return false;
    };
    let Some(origin) = topo
        .wire(data.outer_wire())
        .ok()
        .and_then(|w| w.edges().first().copied())
        .and_then(|oe| topo.edge(oe.edge()).ok())
        .and_then(|e| topo.vertex(e.start()).ok())
        .map(Vertex::point)
    else {
        return false;
    };
    let frame = crate::builder::plane_frame::PlaneFrame::from_normal_and_point(normal, origin);
    let Ok(Some(pieces)) = brepkit_topology::planar::face_boundary_2d(
        topo,
        face,
        frame.origin(),
        frame.u_axis(),
        frame.v_axis(),
    ) else {
        return false;
    };
    let off_plane = |p: Point3| (p - origin).dot(normal).abs();
    // Whether the disc of `radius` round `centre`, in the plane, lies off
    // the face and clear of its boundary.
    let disc_clear = |centre: Point3, radius: f64| {
        let flat = frame.project(centre);
        brepkit_math::region2d::distance_to_boundary(&pieces, flat) > radius + depth
            && brepkit_math::region2d::point_in_region(&pieces, flat, depth) == Some(false)
    };
    // A point of the loop itself that is not clear ends the proof: no
    // halving clears the pieces round it.
    let point_clear = |p: Point3| off_plane(p) <= depth && disc_clear(p, 0.0);
    // An ellipse's speed is at most its larger semi-axis, and the ellipse
    // strays from the face's plane by its tilt over that semi-axis.
    let reach = match &raw.curve {
        EdgeCurve::NurbsCurve(_) => 0.0,
        EdgeCurve::Ellipse(ellipse) => {
            let Ok(axis) = ellipse.normal().normalize() else {
                return false;
            };
            let reach = ellipse.semi_major().max(ellipse.semi_minor());
            if reach.madd(axis.cross(normal).length(), off_plane(ellipse.center())) > depth {
                return false;
            }
            reach
        }
        EdgeCurve::Line | EdgeCurve::Circle(_) => return false,
    };
    // The disc a piece of the loop from `a` to `b` lies in, its centre and
    // radius; `None` when the piece's bound does not hold.
    let disc = |a: f64, b: f64| -> Option<(Point3, f64)> {
        let EdgeCurve::NurbsCurve(curve) = &raw.curve else {
            return Some((
                raw.curve
                    .evaluate_with_endpoints(f64::midpoint(a, b), raw.p_start, raw.p_end),
                0.5 * reach * (b - a).abs(),
            ));
        };
        let hull = brepkit_math::nurbs::decompose::curve_bezier_between(curve, a, b).ok()?;
        let one_sign = hull.iter().all(|q| q[3] > 0.0) || hull.iter().all(|q| q[3] < 0.0);
        if !one_sign {
            return None;
        }
        let points: Vec<Point3> = hull
            .iter()
            .map(|q| Point3::new(q[0] / q[3], q[1] / q[3], q[2] / q[3]))
            .collect();
        if points.iter().any(|&p| off_plane(p) > depth) {
            return None;
        }
        #[allow(clippy::cast_precision_loss)]
        let share = 1.0 / points.len() as f64;
        let centre = points.iter().fold(Point3::new(0.0, 0.0, 0.0), |sum, &p| {
            sum + Vec3::new(p.x(), p.y(), p.z()) * share
        });
        let radius = points
            .iter()
            .map(|&p| (p - centre).length())
            .fold(0.0, f64::max);
        Some((centre, radius))
    };
    let (t0, t1) = raw.t_range;
    let mut cuts = vec![t0];
    if let EdgeCurve::NurbsCurve(curve) = &raw.curve {
        for &k in curve.knots() {
            if k > cuts[cuts.len() - 1] && k < t1 {
                cuts.push(k);
            }
        }
    }
    cuts.push(t1);
    let mut pending: Vec<(f64, f64, u32)> = cuts.windows(2).map(|w| (w[0], w[1], 0)).collect();
    let at = |t: f64| raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end);
    let mut read = 0;
    while let Some((a, b, halvings)) = pending.pop() {
        read += 1;
        if read > MAX_PIECES || !point_clear(at(a)) {
            return false;
        }
        if disc(a, b).is_some_and(|(centre, radius)| disc_clear(centre, radius)) {
            continue;
        }
        if halvings == MAX_HALVINGS {
            return false;
        }
        let middle = f64::midpoint(a, b);
        pending.push((a, middle, halvings + 1));
        pending.push((middle, b, halvings + 1));
    }
    true
}

/// Whether `face` is a plane face that the whole `circle`, in its plane,
/// lies off. Every boundary edge must be a line or a circle arc, each kept
/// farther than ten times the linear tolerance from the circle: then the
/// circle crosses no edge and lies wholly on one side, which one point of it
/// decides against the face's exact region. `false` for any other face, an
/// edge of another kind, an edge near the circle, or a region that cannot be
/// read.
fn plane_face_clear_of(
    topo: &Topology,
    face: FaceId,
    circle: &brepkit_math::curves::Circle3D,
    tol: Tolerance,
) -> bool {
    use std::f64::consts::TAU;
    let depth = 10.0 * tol.linear;
    let Ok(data) = topo.face(face) else {
        return false;
    };
    let FaceSurface::Plane { normal, .. } = data.surface() else {
        return false;
    };
    let (center, radius) = (circle.center(), circle.radius());
    // The least and the most distance from the circle's centre to a point of
    // the edge, all in the face's plane.
    let reach = |edge: &brepkit_topology::edge::Edge| -> Option<(f64, f64)> {
        let (a, b) = (
            topo.vertex(edge.start()).ok()?.point(),
            topo.vertex(edge.end()).ok()?.point(),
        );
        match edge.curve() {
            EdgeCurve::Line => {
                let d = b - a;
                let len2 = d.dot(d);
                let t = if len2 > 0.0 {
                    ((center - a).dot(d) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let near = (a + d * t - center).length();
                Some((near, (a - center).length().max((b - center).length())))
            }
            curve @ EdgeCurve::Circle(arc) => {
                let (t0, t1) = curve.domain_with_endpoints(a, b);
                let offset = center - arc.center();
                let along = offset.dot(arc.normal());
                let flat = offset - arc.normal() * along;
                let gap = flat.length();
                let to = |t: f64| (arc.evaluate(t) - center).length();
                let (mut near, mut far) = (to(t0).min(to(t1)), to(t0).max(to(t1)));
                if gap > 0.0 {
                    let toward = flat.dot(arc.v_axis()).atan2(flat.dot(arc.u_axis()));
                    let on_arc = |t: f64| (t - t0).rem_euclid(TAU) <= t1 - t0 || (t1 - t0) >= TAU;
                    if on_arc(toward) {
                        near = near.min(to(toward));
                    }
                    if on_arc(toward + std::f64::consts::PI) {
                        far = far.max(to(toward + std::f64::consts::PI));
                    }
                } else {
                    near = arc.radius().hypot(along);
                    far = near;
                }
                Some((near, far))
            }
            EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => None,
        }
    };
    for wid in std::iter::once(data.outer_wire()).chain(data.inner_wires().iter().copied()) {
        let Ok(wire) = topo.wire(wid) else {
            return false;
        };
        for oe in wire.edges() {
            let Some((near, far)) = topo.edge(oe.edge()).ok().and_then(&reach) else {
                return false;
            };
            if near <= radius + depth && far >= radius - depth {
                return false;
            }
        }
    }
    let Some(origin) = topo
        .wire(data.outer_wire())
        .ok()
        .and_then(|w| w.edges().first().copied())
        .and_then(|oe| topo.edge(oe.edge()).ok())
        .and_then(|e| topo.vertex(e.start()).ok())
        .map(brepkit_topology::vertex::Vertex::point)
    else {
        return false;
    };
    let frame = crate::builder::plane_frame::PlaneFrame::from_normal_and_point(*normal, origin);
    let Ok(Some(region)) = brepkit_topology::planar::face_region_2d(
        topo,
        face,
        frame.origin(),
        frame.u_axis(),
        frame.v_axis(),
        tol.linear,
    ) else {
        return false;
    };
    region.side(frame.project(circle.evaluate(0.0)), depth) == Some(false)
}

/// A closed NURBS section whose in-both run wraps its start, restarted at a
/// sample outside every run. A clamped NURBS has no periodic evaluation to
/// bisect across its start, so a wrapping run would be trimmed at sample
/// indices on both sides of it, off the faces' boundaries; restarted, every
/// run is an ordinary window whose ends are bisected onto them. `None` when
/// the curve is not such a section.
fn start_outside_windows(
    raw: &RawCurve,
    ext_a: &FaceExtent,
    ext_b: &FaceExtent,
    n: usize,
) -> Option<RawCurve> {
    let EdgeCurve::NurbsCurve(nurbs) = &raw.curve else {
        return None;
    };
    let (d0, d1) = nurbs.domain();
    let span = raw.t_range.1 - raw.t_range.0;
    if (raw.p_start - raw.p_end).length() >= 1e-7
        || (raw.t_range.0 - d0).abs() > 1e-9 * span
        || (raw.t_range.1 - d1).abs() > 1e-9 * span
    {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let t_at = |i: usize| (i as f64 / n as f64).madd(span, raw.t_range.0);
    let inside = |t: f64| {
        let p = nurbs.evaluate(t);
        ext_a.contains(p) && ext_b.contains(p)
    };
    if !inside(t_at(0)) {
        return None;
    }
    let gap = (1..n).find(|&i| !inside(t_at(i)))?;
    let rotated = crate::builder::fill_images_faces::start_closed_curve_at(nurbs, t_at(gap))?;
    let (r0, r1) = rotated.domain();
    let start = rotated.evaluate(r0);
    Some(RawCurve {
        curve: EdgeCurve::NurbsCurve(rotated),
        bbox: raw.bbox,
        t_range: (r0, r1),
        p_start: start,
        p_end: start,
    })
}

/// How far a sample of a fitted plane x torus section can lie from the true
/// section: its distances from the torus and the plane bound its error
/// along the two surfaces' normals, and across the section that error grows
/// as the angle between the normals closes (a plane near a tangent to the
/// tube), so their sum is divided by the sine of that angle, held to at
/// least 1e-3. The torus distance is to the nearer of the two tube circles
/// in the sample's plane through the axis: on a spindle torus, the tube
/// centred across the axis carries the sheet there. The plane's normal need
/// not be a unit vector.
fn section_sample_error(
    torus: &brepkit_math::surfaces::ToroidalSurface,
    (plane_n, plane_d): (Vec3, f64),
    q: Point3,
) -> f64 {
    let scale = plane_n.length();
    if scale <= 0.0 {
        return f64::INFINITY;
    }
    let normal = plane_n * (1.0 / scale);
    let off_plane = (normal.dot(Vec3::new(q.x(), q.y(), q.z())) - plane_d / scale).abs();
    let w = q - torus.center();
    let h = torus.z_axis().dot(w);
    let radial = w - torus.z_axis() * h;
    let rho = radial.length();
    let outward = if rho > 0.0 {
        radial * (1.0 / rho)
    } else {
        torus.x_axis()
    };
    let (to_q, off_torus) = [1.0, -1.0]
        .into_iter()
        .map(|side| {
            let to_q = q - (torus.center() + outward * (side * torus.major_radius()));
            let off = (to_q.length() - torus.minor_radius()).abs();
            (to_q, off)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((Vec3::new(0.0, 0.0, 0.0), f64::INFINITY));
    let off_tube = to_q.length();
    let sine = if off_tube > 0.0 {
        (to_q * (1.0 / off_tube)).cross(normal).length()
    } else {
        0.0
    };
    (off_torus + off_plane) / sine.max(1e-3)
}

/// Trim a plane×torus oval to its EXACT in-box arc at the box-edge∩torus
/// crossings (the analogue of box∩sphere's `emit_split_circle_arcs`, for a
/// marched torus oval instead of a `Circle`).
///
/// Gated: fires only when one face is a `Torus`, the partner is a `Plane` whose
/// outer wire is all straight `Line` edges (a box wall), and `raw` is a CLOSED
/// non-`Line` oval. Returns:
/// - `Some(arc)` — the single in-box arc, with its endpoints SNAPPED to the
///   exact box-edge∩torus crossings so the adjacent box wall (trimmed against
///   the same edge) shares those vertices and the notch is watertight.
/// - `Some(vec![raw])` — the oval lies wholly inside the box face (no boundary
///   crossing): keep it whole.
/// - `None` — not this case; the caller's sample-clip handles it.
///
/// The kept arc is the one whose midpoint is inside the box-face polygon (the
/// outer arc that wraps most of the tube), not the inner fragment a contiguous
/// sample run would wrongly keep on a mirror-asymmetric marcher parameterisation.
#[allow(clippy::too_many_arguments)]
fn trim_torus_oval_to_box_face(
    topo: &Topology,
    fa: FaceId,
    fb: FaceId,
    surf_a: &FaceSurface,
    surf_b: &FaceSurface,
    raw: &RawCurve,
    ext_a: &FaceExtent,
    ext_b: &FaceExtent,
    tol: Tolerance,
) -> Option<Vec<RawCurve>> {
    // Identify the torus face/surface and the box (plane) face; the oval must be
    // a closed non-Line curve.
    if matches!(raw.curve, EdgeCurve::Line) {
        return None;
    }
    if (raw.p_start - raw.p_end).length() > 1e-6 {
        return None; // open curve — not a closed oval
    }
    let (torus, torus_face, torus_ext, plane_face, plane_ext, (plane_n, plane_d)) =
        match (surf_a, surf_b) {
            (FaceSurface::Torus(t), FaceSurface::Plane { normal, d }) => {
                (t, fa, ext_a, fb, ext_b, (*normal, *d))
            }
            (FaceSurface::Plane { normal, d }, FaceSurface::Torus(t)) => {
                (t, fb, ext_b, fa, ext_a, (*normal, *d))
            }
            _ => return None,
        };
    // The circle a plane square to the axis touches the tube's top along
    // goes on whole to the exact circle split, which ends it at both faces'
    // boundaries. Refitted here, an arc of it, which runs beside the torus
    // face's own rim along that parallel (a pin's rounded end flush with a
    // wall), is no edge the rim can be proved one with, and the face's walk
    // read the two apart.
    if let EdgeCurve::Circle(circle) = &raw.curve
        && (circle.radius() - torus.major_radius()).abs() <= tol.linear
        && circle.normal().cross(torus.z_axis()).length() <= tol.angular.max(1e-12)
    {
        return None;
    }

    // The box face's straight boundary edges (its rectangle sides).
    let face = topo.face(plane_face).ok()?;
    let wire = topo.wire(face.outer_wire()).ok()?;
    let mut box_edges: Vec<(Point3, Point3)> = Vec::new();
    for oe in wire.edges() {
        let e = topo.edge(oe.edge()).ok()?;
        if !matches!(e.curve(), EdgeCurve::Line) {
            return None; // not a straight-edged wall — defer
        }
        let s = topo.vertex(e.start()).ok()?.point();
        let en = topo.vertex(e.end()).ok()?.point();
        box_edges.push((s, en));
    }
    if box_edges.len() < 3 {
        return None;
    }

    // Exact box-edge ∩ torus crossings that lie ON the edge segment AND ON the
    // oval. The crossing point is EXACT, and it lies on one loop of this
    // plane's section only: another loop can run closer than any fixed band
    // (a thin tube's two loops through its centre, a tube's diameter apart).
    // So a crossing belongs to this loop when it lies on it: on a conic to
    // rounding, and on a fitted loop within the loop's own error
    // (`section_sample_error` at its samples).
    let fit = match &raw.curve {
        EdgeCurve::NurbsCurve(_) => (0..=256)
            .map(|i| {
                let t = (raw.t_range.1 - raw.t_range.0).madd(f64::from(i) / 256.0, raw.t_range.0);
                section_sample_error(
                    torus,
                    (plane_n, plane_d),
                    raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end),
                )
            })
            .fold(0.0, f64::max),
        EdgeCurve::Line | EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => 0.0,
    };
    let reach = 4.0f64.madd(fit, 100.0 * tol.linear);
    let off_oval = |p: Point3| -> f64 {
        match &raw.curve {
            EdgeCurve::Circle(c) => (c.evaluate(c.project(p)) - p).length(),
            EdgeCurve::Ellipse(e) => (e.evaluate(e.project(p)) - p).length(),
            EdgeCurve::NurbsCurve(n) => {
                brepkit_math::nurbs::projection::project_point_to_curve(n, p, 1e-12)
                    .map_or(f64::INFINITY, |c| c.distance)
            }
            EdgeCurve::Line => f64::INFINITY,
        }
    };
    let on_oval = |p: Point3| off_oval(p) <= reach;
    let dedup_tol = tol.linear * 100.0;
    let mut crossings: Vec<Point3> = Vec::new();
    for &(s, en) in &box_edges {
        let dir = en - s;
        let len = dir.length();
        if len < tol.linear {
            continue;
        }
        for t in analytic_intersection::intersect_line_torus(torus, s, dir) {
            if !(-1e-6..=1.0 + 1e-6).contains(&t) {
                continue; // off the edge segment
            }
            let p = s + dir * t;
            if on_oval(p) && !crossings.iter().any(|c| (*c - p).length() < dedup_tol) {
                crossings.push(p);
            }
        }
    }

    // The torus face's own rims end it as the box face's edges end the box:
    // an arc kept on past a rim (a wall's oval running on over the top of a
    // groove's tube) lies off the face. A seam, run once each way, ends
    // nothing. A circle (a meridian or a parallel) is not cut at the rims
    // here: the arcs this trim keeps are refitted as splines, and the exact
    // circle splitter ends a circle at the rims itself.
    let fitted = matches!(raw.curve, EdgeCurve::NurbsCurve(_));
    let torus_wires: Vec<_> = topo.face(torus_face).map_or_else(
        |_| Vec::new(),
        |face| {
            std::iter::once(face.outer_wire())
                .chain(face.inner_wires().iter().copied())
                .collect()
        },
    );
    let torus_edges: Vec<brepkit_topology::edge::EdgeId> = torus_wires
        .iter()
        .filter_map(|&w| topo.wire(w).ok())
        .flat_map(|w| {
            w.edges()
                .iter()
                .map(brepkit_topology::wire::OrientedEdge::edge)
                .collect::<Vec<_>>()
        })
        .collect();
    for &edge_id in torus_edges.iter().filter(|_| fitted) {
        if torus_edges.iter().filter(|&&e| e == edge_id).count() > 1 {
            continue;
        }
        let Ok(edge) = topo.edge(edge_id) else {
            continue;
        };
        let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
            continue;
        };
        let (sp, ep) = (sv.point(), ev.point());
        let points = match edge.curve() {
            EdgeCurve::Line => line_segment_plane_crossing(sp, ep, plane_n, plane_d)
                .into_iter()
                .collect(),
            EdgeCurve::Circle(c) => circle_arc_plane_crossings(c, sp, ep, plane_n, plane_d),
            EdgeCurve::Ellipse(e) => conic_arc_plane_crossings(
                |t| e.evaluate(t),
                |q| e.project(q),
                (e.u_axis() * e.semi_major(), e.v_axis() * e.semi_minor()),
                sp,
                ep,
                plane_n,
                plane_d,
            ),
            curve @ EdgeCurve::NurbsCurve(_) => {
                let (t0, t1) = curve.domain_with_endpoints(sp, ep);
                // A rim lying in the plane (the end of a round that stops on
                // the wall) crosses it nowhere: its fit's own error weaves
                // through the plane, a pose's rounding setting how often. The
                // oval runs along it from one end to the other.
                let lies = (0..=64).all(|k| {
                    let t = (t1 - t0).madd(f64::from(k) / 64.0, t0);
                    let p = curve.evaluate_with_endpoints(t, sp, ep);
                    (plane_n.dot(Vec3::new(p.x(), p.y(), p.z())) - plane_d).abs()
                        <= 10.0 * tol.linear
                });
                if lies {
                    vec![sp, ep]
                } else {
                    super::phase_ef::find_edge_plane_crossings(
                        curve, sp, ep, t0, t1, plane_n, plane_d, tol,
                    )
                    .into_iter()
                    .map(|(_, p)| p)
                    .collect()
                }
            }
        };
        for p in points {
            if on_oval(p) && !crossings.iter().any(|c| (*c - p).length() < dedup_tol) {
                crossings.push(p);
            }
        }
    }

    // No boundary crossing: the oval is wholly inside (or outside) the box face.
    if crossings.is_empty() {
        // Whole on both faces → keep whole; otherwise the caller's
        // sample-clip reads it against both.
        let on_both = (0..32).all(|k| {
            let t = (raw.t_range.1 - raw.t_range.0).madd(f64::from(k) / 32.0, raw.t_range.0);
            let p = raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end);
            plane_ext.contains(p) && torus_ext.contains(p)
        });
        return on_both.then(|| vec![raw.clone()]);
    }
    // A single tangential crossing never splits the oval into a kept arc.
    if crossings.len() < 2 {
        return None;
    }

    // The box face's outline is its straight edges, so it says exactly
    // whether a point of its plane lies on the face. The extent's boundary
    // margin does not: an arc from the box's floor to a rim just below it
    // has its middle within that margin of the floor.
    let (ax0, ax1) = {
        let (nx, ny, nz) = (plane_n.x().abs(), plane_n.y().abs(), plane_n.z().abs());
        if nx >= ny && nx >= nz {
            (1, 2)
        } else if ny >= nz {
            (0, 2)
        } else {
            (0, 1)
        }
    };
    let on_box = |p: Point3| -> bool {
        let c = |q: Point3, a: usize| [q.x(), q.y(), q.z()][a];
        let (px, py) = (c(p, ax0), c(p, ax1));
        let mut inside = false;
        let mut nearest = f64::MAX;
        for &(s, e) in &box_edges {
            let (x0, y0, x1, y1) = (c(s, ax0), c(s, ax1), c(e, ax0), c(e, ax1));
            if (y0 > py) != (y1 > py) && px < (x1 - x0).madd((py - y0) / (y1 - y0), x0) {
                inside = !inside;
            }
            let (dx, dy) = (x1 - x0, y1 - y0);
            let len2 = dx.madd(dx, dy * dy);
            let t = if len2 > 0.0 {
                ((px - x0).madd(dx, (py - y0) * dy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            nearest = nearest.min(dx.madd(t, x0 - px).hypot(dy.madd(t, y0 - py)));
        }
        inside || nearest <= tol.linear
    };

    // Find each crossing's parameter on the closed oval (densest sample).
    let n_dense = 1024usize;
    let oval_at = |frac: f64| -> Point3 {
        let tt = raw.t_range.0 + (raw.t_range.1 - raw.t_range.0) * frac;
        raw.curve
            .evaluate_with_endpoints(tt, raw.p_start, raw.p_end)
    };
    // The nearest sample is refined to the crossing's own parameter: each kept
    // arc starts there and takes the exact crossing as its first point, so a
    // parameter a sample off would fold the arc back on itself past its end.
    let frac_of = |p: Point3| -> f64 {
        let mut best_f = 0.0;
        let mut best_d = f64::MAX;
        for i in 0..=n_dense {
            #[allow(clippy::cast_precision_loss)]
            let f = i as f64 / n_dense as f64;
            let d = (oval_at(f) - p).length();
            if d < best_d {
                best_d = d;
                best_f = f;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let step = 1.0 / n_dense as f64;
        let dist = |f: f64| (oval_at(f.rem_euclid(1.0)) - p).length();
        let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
        let (mut lo, mut hi) = (best_f - step, best_f + step);
        for _ in 0..60 {
            let (m1, m2) = (hi - phi * (hi - lo), lo + phi * (hi - lo));
            if dist(m1) < dist(m2) {
                hi = m2;
            } else {
                lo = m1;
            }
        }
        f64::midpoint(lo, hi).rem_euclid(1.0)
    };
    let mut marks: Vec<(f64, Point3)> = crossings.iter().map(|&p| (frac_of(p), p)).collect();
    marks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    if marks.len() < 2 {
        return None;
    }

    // For each arc between consecutive crossings (wrapping the closed oval), the
    // kept arc has its interior midpoint inside the box face. Re-sample that arc
    // (walking the closed oval the correct way) and fit a FRESH NURBS whose
    // endpoints are the EXACT box-edge crossings — so the adjacent box wall
    // shares those vertices. Re-sampling avoids out-of-domain clamped-NURBS
    // evaluation on a wrapping arc. The oval is itself a fit, so each sample
    // moves onto the true section, or the new fit would carry the oval's
    // error on. The arc is read at the oval's knots as well as at even steps:
    // the knots crowd where the oval's fit needed points.
    let knot_fracs: Vec<f64> = match &raw.curve {
        EdgeCurve::NurbsCurve(nurbs) => {
            let (t0, t1) = raw.t_range;
            nurbs
                .knots()
                .iter()
                .map(|&k| (k - t0) / (t1 - t0))
                .filter(|f| *f > 0.0 && *f < 1.0)
                .collect()
        }
        EdgeCurve::Line | EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => Vec::new(),
    };
    let sample_arc = |f0: f64, f1: f64| -> Vec<Point3> {
        // Walk f0 -> f1 forward on the closed oval (wrapping past 1.0).
        let span = if f1 >= f0 { f1 - f0 } else { f1 + 1.0 - f0 };
        let steps = 48usize;
        #[allow(clippy::cast_precision_loss)]
        let mut along: Vec<f64> = (0..=steps)
            .map(|i| span * (i as f64 / steps as f64))
            .collect();
        along.extend(
            knot_fracs
                .iter()
                .map(|&f| (f - f0).rem_euclid(1.0))
                .filter(|&a| a > 0.0 && a < span),
        );
        along.sort_by(f64::total_cmp);
        along.dedup_by(|a, b| *a - *b <= 1e-9 * span);
        along
            .into_iter()
            .map(|a| {
                let p = oval_at((f0 + a).rem_euclid(1.0));
                analytic_intersection::plane_torus_section_point(torus, plane_n, plane_d, p)
                    .unwrap_or(p)
            })
            .collect()
    };
    // Collect ALL in-box arcs (the oval may cross the box face's boundary into
    // MORE than one in-box interval — e.g. a plane cut that enters the box face
    // twice — and each is a valid section; keeping only the longest would drop
    // the others and leave incomplete walls). Each arc spans between two
    // consecutive boundary crossings whose mid-arc point is inside the box face.
    let mut arc_point_sets: Vec<Vec<Point3>> = Vec::new();
    for i in 0..marks.len() {
        let (f0, p0) = marks[i];
        let (f1, p1) = marks[(i + 1) % marks.len()];
        let mut pts = sample_arc(f0, f1);
        if pts.len() < 4 {
            continue;
        }
        let mid = pts[pts.len() / 2];
        if !plane_ext.contains(mid) || !torus_ext.contains(mid) || !on_box(mid) {
            continue;
        }
        let last = pts.len() - 1;
        pts[0] = p0;
        pts[last] = p1;
        arc_point_sets.push(pts);
    }
    if arc_point_sets.is_empty() {
        return None;
    }

    // Emit each kept in-box arc ALWAYS SPLIT at its midpoint into two sub-arcs
    // with a distinct middle vertex. Each kept arc shares BOTH its endpoints (the
    // box-edge∩torus crossings) with the partner box-wall edge that closes the
    // same notch-wall lens — a straight box Line for the inner (x=6) wall, the
    // partner arc for the y-walls. The endpoint-pair-keyed `merge_duplicate_edges`
    // (unchanged, gridfinity-load-bearing) would collapse any two co-endpoint
    // edges, degenerating the wall into a one-edge face. The midpoint vertex
    // breaks that: no two edges of the lens then share BOTH endpoints. The split
    // arc is emitted as ONE shared FF section, so BOTH consumers — the kept
    // toroidal band and the box-wall sub-face — see the same midpoint vertex and
    // stay watertight. Geometry is unchanged (the two halves retrace the arc).
    let fit = |seg: &[Point3]| -> Option<RawCurve> {
        let curve =
            analytic_intersection::fit_plane_torus_section(torus, plane_n, plane_d, seg).ok()?;
        let dom = curve.domain();
        let bbox = Aabb3::try_from_points(seg.iter().copied())?;
        Some(RawCurve {
            curve: EdgeCurve::NurbsCurve(curve),
            bbox,
            t_range: dom,
            p_start: seg[0],
            p_end: seg[seg.len() - 1],
        })
    };
    // An arc no fit can be checked on leaves the oval to the sample clip,
    // which keeps it whole: dropped, it would leave the wall's section open.
    let mut out_arcs = Vec::new();
    for pts in &arc_point_sets {
        if pts.len() >= 7 {
            let mid = pts.len() / 2;
            if let (Some(a0), Some(a1)) = (fit(&pts[..=mid]), fit(&pts[mid..])) {
                out_arcs.push(a0);
                out_arcs.push(a1);
                continue;
            }
        }
        out_arcs.push(fit(pts)?);
    }
    if out_arcs.is_empty() {
        return None;
    }
    Some(out_arcs)
}

/// Rescue a real-but-tiny corner crossing from the graze-drop.
///
/// The extent-scaled refinement above assumes the smallest real crossing spans
/// a fraction of the smaller face's extent — but an open section curve that
/// clips just a CORNER of the mutual face window (entering through one
/// boundary and exiting through an adjacent one, e.g. a parallel-axis
/// cone×cylinder branch leaving through the cone patch's angular window edge)
/// has an in-both run arbitrarily smaller than either face. Dropping it gaps
/// the section chain exactly where the neighbouring faces' sections terminate,
/// so the wire builder backtracks into a zero-area slit (the lite magnet-pad
/// fuse family).
///
/// Bisects the in/out transitions around the in-both run `(b0, b1)` to the exact
/// window crossings and emits the trimmed sub-span. Two gates keep true
/// tangency grazes dropped: the piece midpoint must sit strictly INSIDE both
/// faces' windows (no boundary-margin credit — a graze only ever rides the
/// margin band), and the piece must have real arc length.
#[allow(clippy::too_many_arguments)]
fn rescue_corner_crossing(
    topo: &Topology,
    fa: FaceId,
    fb: FaceId,
    raw: &RawCurve,
    ext_a: &FaceExtent,
    ext_b: &FaceExtent,
    inb: &[bool],
    (b0, b1): (usize, usize),
    tol: Tolerance,
    junctions: &mut JunctionRegistry,
) -> Option<RawCurve> {
    // Open curves only: a closed near-tangent loop keeps the historical drop
    // (the seam-adoption / internal-loop paths own closed sections).
    if (raw.p_start - raw.p_end).length() < 1e-7 {
        return None;
    }
    let n = inb.len() - 1;
    let span = raw.t_range.1 - raw.t_range.0;
    #[allow(clippy::cast_precision_loss)]
    let t_at = |i: usize| raw.t_range.0 + span * (i as f64) / (n as f64);
    let point_at = |t: f64| raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end);
    let inside = |t: f64| {
        let p = point_at(t);
        ext_a.contains(p) && ext_b.contains(p)
    };
    let mut t_lo = t_at(b0);
    if b0 > 0 {
        let (mut out_t, mut in_t) = (t_at(b0 - 1), t_lo);
        for _ in 0..48 {
            let mid = 0.5 * (out_t + in_t);
            if inside(mid) {
                in_t = mid;
            } else {
                out_t = mid;
            }
        }
        t_lo = in_t;
    }
    let mut t_hi = t_at(b1);
    if b1 < n {
        let (mut in_t, mut out_t) = (t_hi, t_at(b1 + 1));
        for _ in 0..48 {
            let mid = 0.5 * (in_t + out_t);
            if inside(mid) {
                in_t = mid;
            } else {
                out_t = mid;
            }
        }
        t_hi = in_t;
    }
    // An end bisected against the margin runs past the boundary, the farther
    // the flatter the section crosses it (2e-3 where a round's section grazes
    // an earlier round's edge). Where that edge crosses the partner face lies
    // on this curve, so the piece ends there exactly.
    #[allow(clippy::cast_precision_loss)]
    let step = span / n as f64;
    let band = JunctionRegistry::ADOPT_MAX;
    let start = (b0 > 0)
        .then(|| junctions.crossing_on_curve(fa, fb, raw, t_lo, step, band))
        .flatten();
    let end = (b1 < n)
        .then(|| junctions.crossing_on_curve(fa, fb, raw, t_hi, step, band))
        .flatten();
    // A stretch shorter than a step can have one crossing within reach of both
    // ends. The nearer end takes it, and the other keeps its bisected place.
    let (start, end) = match (start, end) {
        (Some((s, ps)), Some((e, pe))) if e <= s || (ps - pe).length() < tol.linear => {
            if (s - t_lo).abs() <= (e - t_hi).abs() {
                (start, None)
            } else {
                (None, end)
            }
        }
        both => both,
    };
    t_lo = start.map_or(t_lo, |(t, _)| t);
    t_hi = end.map_or(t_hi, |(t, _)| t);
    if t_hi <= t_lo {
        return None;
    }
    let depth = tol.linear * 100.0;
    let mid = point_at(0.5 * (t_lo + t_hi));
    if !(ext_a.contains_strict(mid, depth) && ext_b.contains_strict(mid, depth)) {
        return None;
    }
    let mut len = 0.0;
    let mut prev = point_at(t_lo);
    for k in 1..=16 {
        #[allow(clippy::cast_precision_loss)]
        let p = point_at(t_lo + (t_hi - t_lo) * f64::from(k) / 16.0);
        len += (p - prev).length();
        prev = p;
    }
    if len < depth {
        return None;
    }
    // Snap each endpoint onto the nearest face-boundary curve within the weld
    // band. The trimmed curve is fitted geometry (~1e-6 off the exact
    // surfaces), while the boundary splitters gate candidates at the exact
    // 1e-7 tolerance — the recurring fit-error-vs-exact-gate class. Adopting
    // the boundary FOOT gives both faces the identical on-boundary junction.
    let p_start = match start {
        Some((_, p)) => p,
        None => junctions.resolve(topo, fa, fb, point_at(t_lo), tol),
    };
    let p_end = match end {
        Some((_, p)) => p,
        None => junctions.resolve(topo, fa, fb, point_at(t_hi), tol),
    };
    Some(RawCurve {
        curve: raw.curve.clone(),
        bbox: raw.bbox,
        t_range: (t_lo, t_hi),
        p_start,
        p_end,
    })
}

/// Emit every maximal in-both window of a section curve, closed or open
/// (`closed` selects whether runs may wrap the sample seam). Non-wrapping
/// windows get their in/out transitions bisected to the exact mutual-extent
/// boundary and their endpoints snapped to the boundary triple junction —
/// sample-index endpoints land ~a sample-spacing off the junction the chain
/// must weld to. Seam-wrapping windows (closed curves only) keep the
/// historical sample-index trim (bisection across the seam is curve-type
/// dependent; `trim_closed_curve_to_inboth_arc` owns the wrap split).
#[allow(clippy::too_many_arguments)]
fn emit_curve_windows(
    topo: &Topology,
    fa: FaceId,
    fb: FaceId,
    raw: &RawCurve,
    ext_a: &FaceExtent,
    ext_b: &FaceExtent,
    inb: &[bool],
    n: usize,
    closed: bool,
    tol: Tolerance,
    junctions: &mut JunctionRegistry,
    out: &mut Vec<RawCurve>,
) {
    let span = raw.t_range.1 - raw.t_range.0;
    #[allow(clippy::cast_precision_loss)]
    let t_at = |i: usize| raw.t_range.0 + span * (i as f64) / (n as f64);
    let point_at = |t: f64| raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end);
    // Trim against the MARGIN-FREE window: the boundary margin exists so
    // boundary-coincident sections aren't rejected, but bisecting a window's
    // end against the inflated extent overshoots the true face boundary by
    // the margin (~1% of the extent) — two adjacent coplanar faces' copies of
    // the same section then OVERLAP by that much instead of chaining at the
    // shared boundary, and the overlap span triples the edge use (the lite
    // diagonal pad's east-slope windows).
    let strict_inside = |t: f64| {
        let p = point_at(t);
        ext_a.contains_strict(p, 0.0) && ext_b.contains_strict(p, 0.0)
    };
    let lenient_inside = |t: f64| {
        let p = point_at(t);
        ext_a.contains(p) && ext_b.contains(p)
    };
    for (r0, r1) in all_inboth_runs(inb, closed) {
        if r1 - r0 < 2 {
            // A stretch between two samples is a corner crossing as much
            // beside a longer window as alone.
            if !closed {
                out.extend(rescue_corner_crossing(
                    topo,
                    fa,
                    fb,
                    raw,
                    ext_a,
                    ext_b,
                    inb,
                    (r0, r1),
                    tol,
                    junctions,
                ));
            }
            continue;
        }
        // Anchor the bisection on a sample the STRICT predicate certifies.
        // A boundary-hugging run (margin-only samples, or an analytic
        // projection failure — `contains` accepts on failure, strict
        // rejects) has none: bisecting from a false anchor would collapse
        // the window arbitrarily, so such a run keeps the margin-inclusive
        // predicate (the pre-strict behavior; the boundary-coincident
        // re-trace class is handled downstream).
        let anchor = (r0..=r1.min(n)).find(|&i| strict_inside(t_at(i)));
        let inside: &dyn Fn(f64) -> bool = if anchor.is_some() {
            &strict_inside
        } else {
            &lenient_inside
        };
        if r1 > n {
            // Seam-wrapping window. An Ellipse evaluates out-of-domain
            // parameters periodically, so its transitions can be bisected in
            // the unwrapped parameter like any other window (fall through).
            // A clamped NURBS cannot (out-of-domain evaluation is garbage);
            // it keeps the historical sample-index trim, whose wrap split
            // `trim_closed_curve_to_inboth_arc` owns.
            if !matches!(raw.curve, EdgeCurve::Ellipse(_)) {
                out.extend(trim_closed_curve_to_inboth_arc(raw, r0, r1, n));
                continue;
            }
        }
        // The run's own end samples can pass on the margin alone, standing
        // outside the face by up to the margin: where every face whose strict
        // test rejects an end sample reads the face itself, bisect that end
        // from the outermost sample the strict test holds, or the end stays
        // there (a strut facet's section ran 0.018 past the facet's edge onto
        // the cylinder it crosses, and the chain it closes was pruned). A
        // sampled boundary sags inside a curved edge, so there the strict
        // bracket would stop short of it.
        let exact_rejects = |i: usize| {
            let p = point_at(t_at(i));
            (ext_a.is_exact() || ext_a.contains_strict(p, 0.0))
                && (ext_b.is_exact() || ext_b.contains_strict(p, 0.0))
        };
        let (first_in, last_in) = match anchor {
            Some(a) => (
                if exact_rejects(r0) { a } else { r0 },
                if r1 <= n && exact_rejects(r1) {
                    (a..=r1)
                        .rev()
                        .find(|&i| strict_inside(t_at(i)))
                        .unwrap_or(a)
                } else {
                    r1
                },
            ),
            None => (r0, r1),
        };
        let mut t_lo = if r0 > 0 {
            let (mut out_t, mut in_t) = (t_at(r0 - 1), t_at(first_in));
            for _ in 0..48 {
                let mid = 0.5 * (out_t + in_t);
                if inside(mid) {
                    in_t = mid;
                } else {
                    out_t = mid;
                }
            }
            in_t
        } else {
            t_at(r0)
        };
        // `r1 == n` ends exactly at the seam duplicate (no out-sample to
        // bisect against in-domain); `r1 > n` is the wrapped-Ellipse
        // fall-through, whose periodic evaluation makes the out-of-domain
        // bisection valid.
        let mut t_hi = if r1 == n {
            t_at(r1)
        } else {
            let in_end = if r1 > n { r1 } else { last_in };
            let (mut in_t, mut out_t) = (t_at(in_end), t_at(r1 + 1));
            for _ in 0..48 {
                let mid = 0.5 * (in_t + out_t);
                if inside(mid) {
                    in_t = mid;
                } else {
                    out_t = mid;
                }
            }
            in_t
        };
        // A bisected end sits on the sampled polygon of a curved boundary,
        // up to its chord sag off the boundary itself: where that boundary
        // edge crosses the partner face lies on this curve, so the window
        // ends there exactly.
        #[allow(clippy::cast_precision_loss)]
        let step = span / n as f64;
        let band = JunctionRegistry::ADOPT_MAX;
        let start = (r0 > 0)
            .then(|| junctions.crossing_on_curve(fa, fb, raw, t_lo, step, band))
            .flatten();
        let end = (r1 != n)
            .then(|| junctions.crossing_on_curve(fa, fb, raw, t_hi, step, band))
            .flatten();
        if let Some((t, _)) = start {
            t_lo = t;
        }
        if let Some((t, _)) = end {
            t_hi = t;
        }
        if t_hi <= t_lo {
            continue;
        }
        let p_start = match start {
            Some((_, p)) => p,
            None => junctions.resolve(topo, fa, fb, point_at(t_lo), tol),
        };
        let p_end = match end {
            Some((_, p)) => p,
            None => junctions.resolve(topo, fa, fb, point_at(t_hi), tol),
        };
        out.push(RawCurve {
            curve: raw.curve.clone(),
            bbox: raw.bbox,
            t_range: (t_lo, t_hi),
            p_start,
            p_end,
        });
    }
}

/// Snap a fitted section endpoint onto the nearest boundary curve of either
/// face (outer or inner wires) within the trigger band, then refine along
/// that boundary to its exact crossing with the PARTNER face's surface — the
/// triple junction every section ending here must share. The refine
/// step is exact regardless of the trigger, so a wider band only extends
/// WHICH endpoints get pulled to their true triple junction; the kumiko
/// lattice chain ends carry up to ~2e-5 of accumulated trim rounding and sit
/// outside the default weld band.
fn snap_to_boundary_junction_band(
    topo: &Topology,
    fa: FaceId,
    fb: FaceId,
    p: Point3,
    tol: Tolerance,
    weld: f64,
) -> Option<Point3> {
    const NS: usize = 64;
    let surf_of = |fid: FaceId| topo.face(fid).ok().map(|f| f.surface().clone());
    // (distance, foot, foot's curve param, owning face, edge)
    let mut best: Option<(f64, Point3, f64, FaceId, brepkit_topology::edge::EdgeId)> = None;
    for fid in [fa, fb] {
        let Ok(face) = topo.face(fid) else { continue };
        // Inner (hole) wires are legitimate exit boundaries too: a corner
        // crossing leaving through a bore rim must share its exact vertex.
        let wire_ids: Vec<_> = std::iter::once(face.outer_wire())
            .chain(face.inner_wires().iter().copied())
            .collect();
        for oe in wire_ids
            .iter()
            .filter_map(|&wid| topo.wire(wid).ok())
            .flat_map(|w| w.edges().to_vec())
        {
            let Ok(edge) = topo.edge(oe.edge()) else {
                continue;
            };
            let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                continue;
            };
            let (sp, ep) = (sv.point(), ev.point());
            let (d0, d1) = edge.curve().domain_with_endpoints(sp, ep);
            let mut best_k = 0;
            let mut best_d = f64::MAX;
            for k in 0..=NS {
                #[allow(clippy::cast_precision_loss)]
                let t = d0 + (d1 - d0) * (k as f64) / (NS as f64);
                let d = (edge.curve().evaluate_with_endpoints(t, sp, ep) - p).length();
                if d < best_d {
                    best_d = d;
                    best_k = k;
                }
            }
            #[allow(clippy::cast_precision_loss)]
            let mut lo = d0 + (d1 - d0) * (best_k.saturating_sub(1) as f64) / (NS as f64);
            #[allow(clippy::cast_precision_loss)]
            let mut hi = d0 + (d1 - d0) * ((best_k + 1).min(NS) as f64) / (NS as f64);
            for _ in 0..48 {
                let m1 = lo + (hi - lo) / 3.0;
                let m2 = hi - (hi - lo) / 3.0;
                let f1 = (edge.curve().evaluate_with_endpoints(m1, sp, ep) - p).length();
                let f2 = (edge.curve().evaluate_with_endpoints(m2, sp, ep) - p).length();
                if f1 < f2 {
                    hi = m2;
                } else {
                    lo = m1;
                }
            }
            let tm = 0.5 * (lo + hi);
            let foot = edge.curve().evaluate_with_endpoints(tm, sp, ep);
            let d = (foot - p).length();
            if d < weld && best.as_ref().is_none_or(|b| d < b.0) {
                best = Some((d, foot, tm, fid, oe.edge()));
            }
        }
    }
    let (_, foot, tm, owner_fid, eid) = best?;
    // A foot landing weld-close to the boundary edge's own endpoint means
    // the junction IS that existing vertex — adopt it exactly. The
    // partner-surface refinement below is degenerate when the boundary
    // curve lies IN the partner surface (coincident faces): the distance
    // objective is flat, the ternary search converges on noise, and every
    // pair mints a different copy of the same corner. The operand vertex is
    // the one position all pairs share.
    if let Ok(e) = topo.edge(eid)
        && let (Ok(sv), Ok(ev)) = (topo.vertex(e.start()), topo.vertex(e.end()))
    {
        let (sp, ep) = (sv.point(), ev.point());
        let (dmin, vp) = if (sp - foot).length() <= (ep - foot).length() {
            ((sp - foot).length(), sp)
        } else {
            ((ep - foot).length(), ep)
        };
        if dmin <= weld {
            return Some(vp);
        }
    }
    // The foot lies ON the boundary curve but is displaced along it by the
    // section's fit error. The true junction is where that boundary curve
    // meets the PARTNER face's surface — refine to it so every section
    // ending here (this one, and the partner-pair sections computed
    // independently) mints the SAME vertex.
    let other = if owner_fid == fa { fb } else { fa };
    let (Some(other_surf), Ok(edge)) = (surf_of(other), topo.edge(eid)) else {
        return Some(foot);
    };
    let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
        return Some(foot);
    };
    let (sp, ep) = (sv.point(), ev.point());
    let dist_to_surf = |q: Point3| -> f64 {
        other_surf
            .project_point(q)
            .and_then(|(u, v)| other_surf.evaluate(u, v))
            .map_or(f64::MAX, |s| (s - q).length())
    };
    let (d0, d1) = edge.curve().domain_with_endpoints(sp, ep);
    let half = (d1 - d0).abs().max(1e-9) * 0.01;
    // Clamp the refine window to the edge's own span so the search never
    // evaluates (and snaps to) a point past the boundary arc's ends.
    let (span_lo, span_hi) = (d0.min(d1), d0.max(d1));
    let (mut lo, mut hi) = ((tm - half).max(span_lo), (tm + half).min(span_hi));
    for _ in 0..64 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        let f1 = dist_to_surf(edge.curve().evaluate_with_endpoints(m1, sp, ep));
        let f2 = dist_to_surf(edge.curve().evaluate_with_endpoints(m2, sp, ep));
        if f1 < f2 {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    let tj = 0.5 * (lo + hi);
    let junction = edge.curve().evaluate_with_endpoints(tj, sp, ep);
    if dist_to_surf(junction) <= tol.linear * 10.0 && (junction - foot).length() <= weld {
        Some(junction)
    } else {
        Some(foot)
    }
}

/// Trim a CLOSED section curve (Ellipse or NURBS) to its in-both arc
/// `[b0, b1]` of `N` samples, where `b1` may exceed `N` for a run that WRAPS the
/// periodic seam (the closed curve's sample `N` coincides with sample `0`).
///
/// - **Periodic curve (Ellipse):** emit ONE open arc with the unwrapped
///   parameters `[t0, t1]` (where `t1` may be past the domain end). The curve's
///   `cos/sin` evaluation handles out-of-domain parameters, so a single arc
///   spans the wrapping run correctly.
/// - **NURBS curve:** a clamped NURBS evaluates an out-of-domain parameter to a
///   garbage point, so a wrapping run cannot be one arc. Emit TWO in-domain
///   arcs — `[t0, domain_end]` and `[domain_start, t1 − span]` — which meet at
///   the seam (where the closed curve's endpoints coincide), preserving BOTH
///   pieces of the wrapping run instead of dropping the head. A non-wrapping
///   NURBS run (`b1 ≤ N`) is a single in-domain arc.
fn trim_closed_curve_to_inboth_arc(
    raw: &RawCurve,
    b0: usize,
    b1: usize,
    n: usize,
) -> Vec<RawCurve> {
    #[allow(clippy::cast_precision_loss)]
    let frac = |i: usize| i as f64 / n as f64;
    let span = raw.t_range.1 - raw.t_range.0;
    let t0 = raw.t_range.0 + span * frac(b0);
    let t1 = raw.t_range.0 + span * frac(b1);
    let point_at = |t: f64| raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end);

    let one_arc = |ta: f64, tb: f64| RawCurve {
        curve: raw.curve.clone(),
        bbox: raw.bbox,
        t_range: (ta, tb),
        p_start: point_at(ta),
        p_end: point_at(tb),
    };

    let wraps = b1 > n; // the in-both run crosses the periodic seam.
    if matches!(raw.curve, EdgeCurve::NurbsCurve(_)) && wraps {
        // Split at the domain end / start so neither arc leaves the domain.
        let t1_wrapped = t1 - span; // = raw.t_range.0 + span * frac(b1 - n)
        vec![
            one_arc(t0, raw.t_range.1),
            one_arc(raw.t_range.0, t1_wrapped),
        ]
    } else {
        // Periodic curve (any run) or non-wrapping NURBS: a single arc. For a
        // periodic curve `t1` may exceed the domain — that is intentional and
        // evaluates correctly.
        vec![one_arc(t0, t1)]
    }
}

/// The parameter of the point of a closed curve nearest `p`, searched about
/// the nearest of the samples `ts` (which run from one end of the curve's
/// range to the other). The first and last samples are one point at the
/// seam, so a point next to it is searched for after the start and before
/// the end, and the nearer of the two is kept.
fn parameter_nearest(point_at: &dyn Fn(f64) -> Point3, ts: &[f64], p: Point3) -> Option<f64> {
    let last = ts.len().checked_sub(1).filter(|&n| n > 0)?;
    let off = |t: f64| (point_at(t) - p).length();
    let nearest = (0..=last).min_by(|&i, &j| off(ts[i]).total_cmp(&off(ts[j])))?;
    let search = |mut a: f64, mut b: f64| {
        for _ in 0..60 {
            let m1 = a + (b - a) / 3.0;
            let m2 = b - (b - a) / 3.0;
            if off(m1) < off(m2) {
                b = m2;
            } else {
                a = m1;
            }
        }
        f64::midpoint(a, b)
    };
    if nearest == 0 || nearest == last {
        let (after, before) = (search(ts[0], ts[1]), search(ts[last - 1], ts[last]));
        return Some(if off(before) < off(after) {
            before
        } else {
            after
        });
    }
    Some(search(ts[nearest - 1], ts[nearest + 1]))
}

/// A closed marched section cut at the pair's boundary crossings that lie
/// on it, with each piece kept whose middle lies on both faces. The section
/// leaves a face only across the face's outline, where the outline meets
/// the partner's surface, so each piece between two such points lies on
/// both faces or off one of them along its whole length. Pieces on both
/// faces next to each other join into one section, so a point where the loop
/// only touches an outline cuts nothing. `None` when fewer
/// than two crossings lie on the section, when a piece's middle lies so near
/// an outline that a face's strict test and its margin test disagree, when
/// points along a piece read on both sides, or when every piece lies on
/// both faces.
fn split_closed_section_at_crossings(
    raw: &RawCurve,
    ext_a: &FaceExtent,
    ext_b: &FaceExtent,
    crossings: &[Point3],
    tol: Tolerance,
) -> Option<Vec<RawCurve>> {
    const SAMPLES: usize = 512;
    let (lo, hi) = raw.t_range;
    let span = hi - lo;
    if span <= 0.0 || crossings.len() < 2 {
        return None;
    }
    let point_at = |t: f64| raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end);
    #[allow(clippy::cast_precision_loss)]
    let ts: Vec<f64> = (0..=SAMPLES)
        .map(|i| span.madd(i as f64 / SAMPLES as f64, lo))
        .collect();
    let mut cuts: Vec<(f64, Point3)> = Vec::new();
    for &p in crossings {
        let s = parameter_nearest(&point_at, &ts, p)?;
        if (point_at(s) - p).length() > 100.0 * tol.linear
            || cuts
                .iter()
                .any(|&(_, q)| (q - p).length() <= 100.0 * tol.linear)
        {
            continue;
        }
        cuts.push((s, p));
    }
    if cuts.len() < 2 {
        return None;
    }
    cuts.sort_by(|x, y| x.0.total_cmp(&y.0));
    let piece = |t_range: (f64, f64), p_start: Point3, p_end: Point3| RawCurve {
        curve: raw.curve.clone(),
        bbox: raw.bbox,
        t_range,
        p_start,
        p_end,
    };
    // Each piece between two cuts, unwrapped past the end of the domain, and
    // whether it lies on both faces.
    let n = cuts.len();
    let mut pieces: Vec<(f64, Point3, f64, Point3, bool)> = Vec::with_capacity(n);
    for (k, &(s0, p0)) in cuts.iter().enumerate() {
        let (s1, p1) = cuts
            .get(k + 1)
            .copied()
            .unwrap_or((cuts[0].0 + span, cuts[0].1));
        // Whether the point a fraction `f` along the piece lies on both
        // faces, strictly and within the margins.
        let reads = |f: f64| {
            let t = (s1 - s0).madd(f, s0);
            let m = point_at(if t > hi { t - span } else { t });
            (
                ext_a.contains_strict(m, 0.0) && ext_b.contains_strict(m, 0.0),
                ext_a.contains(m) && ext_b.contains(m),
            )
        };
        let (strict, lenient) = reads(0.5);
        // A piece read on both sides along it crosses an outline at a point
        // the crossings miss.
        if strict != lenient
            || (1..8).any(|k| {
                let (s, l) = reads(f64::from(k) / 8.0);
                s == l && s != strict
            })
        {
            return None;
        }
        pieces.push((s0, p0, s1, p1, strict));
    }
    // A loop that only touches an outline (a rod's wall tangent to a drum's
    // rims) stays whole.
    let first_off = pieces.iter().position(|piece| !piece.4)?;
    // Each run of pieces on both faces, from the piece after one off them,
    // is one section: a cut where the loop only touches an outline joins
    // the pieces either side.
    let mut runs: Vec<(f64, Point3, f64, Point3)> = Vec::new();
    let mut open: Option<(f64, Point3, f64, Point3)> = None;
    for step in 1..=n {
        let k = (first_off + step) % n;
        let shift = if first_off + step >= n { span } else { 0.0 };
        let (s0, p0, s1, p1, on) = pieces[k];
        let (s0, s1) = (s0 + shift, s1 + shift);
        if on {
            open = Some(open.map_or((s0, p0, s1, p1), |(a, pa, _, _)| (a, pa, s1, p1)));
        } else if let Some(run) = open.take() {
            runs.push(run);
        }
    }
    let mut out = Vec::with_capacity(runs.len());
    for (s0, p0, s1, p1) in runs {
        // Back into the domain, or past its end at most.
        let back = span * ((s0 - lo) / span).floor();
        let (s0, s1) = (s0 - back, s1 - back);
        if s1 <= hi {
            out.push(piece((s0, s1), p0, p1));
            continue;
        }
        // A clamped spline is read only inside its domain, and a cut where
        // the domain ends would put a vertex in the middle of the piece.
        let EdgeCurve::NurbsCurve(spline) = &raw.curve else {
            return None;
        };
        let from_s0 = crate::builder::fill_images_faces::start_closed_curve_at(spline, s0)?;
        out.push(RawCurve {
            curve: EdgeCurve::NurbsCurve(from_s0),
            ..piece((s0, s1), p0, p1)
        });
    }
    Some(out)
}

/// Trim a closed `Ellipse` section (the intersection of a thin planar tread
/// with a cylinder/cone lateral face) to its in-both arc(s) using the EXACT
/// points where the planar face's boundary edges cross the analytic surface
/// (solved for straight edges, refined by sign change for curved ones),
/// rather than uniform-t sampling.
///
/// Returns `Some(arcs)` when the pair is exactly {planar face} ×
/// {cylinder or cone}, the curve is a closed ellipse, and at least one
/// in-both arc with a real angular span is found, or every arc lies off a
/// plane face whose outline has arcs (then `arcs` is empty).
/// Returns `None` for any other configuration so the caller falls back to the
/// uniform-t restriction. The exact crossings are SHARED between treads that
/// share a boundary line, so consecutive arcs chain through one vertex (the
/// downstream `find_nearby_pave_vertex` snaps them at `tol.linear`).
#[allow(clippy::too_many_arguments)]
fn trim_ellipse_to_boundary_crossings(
    topo: &Topology,
    fa: FaceId,
    fb: FaceId,
    surf_a: &FaceSurface,
    surf_b: &FaceSurface,
    raw: &RawCurve,
    ext_a: &FaceExtent,
    ext_b: &FaceExtent,
    tol: Tolerance,
) -> Option<Vec<RawCurve>> {
    type Sources = Vec<brepkit_topology::edge::EdgeId>;
    use brepkit_math::curves::{Circle3D, Ellipse3D};

    // The raw plane×analytic section: a tilted plane yields an Ellipse, a
    // plane perpendicular to the axis yields an exact Circle. Both share the
    // same parameterization surface (project/evaluate by angle).
    enum SecCurve<'a> {
        Ell(&'a Ellipse3D),
        Circ(&'a Circle3D),
    }
    impl SecCurve<'_> {
        fn project(&self, p: Point3) -> f64 {
            match self {
                SecCurve::Ell(e) => e.project(p),
                SecCurve::Circ(c) => c.project(p),
            }
        }
        fn evaluate(&self, t: f64) -> Point3 {
            match self {
                SecCurve::Ell(e) => e.evaluate(t),
                SecCurve::Circ(c) => c.evaluate(t),
            }
        }
        fn edge_curve(&self) -> EdgeCurve {
            match self {
                SecCurve::Ell(e) => EdgeCurve::Ellipse((*e).clone()),
                SecCurve::Circ(c) => EdgeCurve::Circle((*c).clone()),
            }
        }
        /// Whether the arc from `t0` to `t1` is shorter than a millionth of
        /// the curve's smaller radius: its two ends are one crossing.
        fn is_sliver(&self, t0: f64, t1: f64) -> bool {
            match self {
                SecCurve::Ell(e) => ellipse_arc_is_sliver(e, t0, t1),
                SecCurve::Circ(_) => (t1 - t0) < 1e-6,
            }
        }
        /// An upper bound on the length of the arc from `t0` to `t1`.
        fn arc_length_bound(&self, t0: f64, t1: f64) -> f64 {
            match self {
                SecCurve::Ell(e) => ellipse_arc_length_bound(e, t0, t1),
                SecCurve::Circ(c) => c.radius() * (t1 - t0).abs(),
            }
        }
    }
    let sec = match &raw.curve {
        EdgeCurve::Ellipse(e) => SecCurve::Ell(e),
        EdgeCurve::Circle(c) => SecCurve::Circ(c),
        _ => return None,
    };
    // Must be a closed full section (the raw plane×analytic intersection).
    if (raw.p_start - raw.p_end).length() > 1e-7 {
        return None;
    }

    // Identify the planar face and the analytic (cylinder/cone) face.
    let (plane_face, plane_surf, analytic_face, analytic_surf) = match (surf_a, surf_b) {
        (FaceSurface::Plane { .. }, FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) => {
            (fa, surf_a, fb, surf_b)
        }
        (FaceSurface::Cylinder(_) | FaceSurface::Cone(_), FaceSurface::Plane { .. }) => {
            (fb, surf_b, fa, surf_a)
        }
        _ => return None,
    };
    let FaceSurface::Plane {
        normal: plane_n,
        d: plane_d,
    } = plane_surf
    else {
        return None;
    };

    // Collect exact crossings of the planar face's straight boundary edges
    // with the analytic surface. Each crossing is a point lying on BOTH the
    // plane (it is a plane-boundary edge) and the analytic surface, hence on
    // the section ellipse.
    let face = topo.face(plane_face).ok()?;
    // Each crossing keeps the plane face's boundary edges that met it: a
    // corner meets two, and the analytic face's seam through an edge's
    // crossing adds none of its own.
    let mut crossings: Vec<(Point3, Sources)> = Vec::new();
    let push_crossing = |p: Point3,
                         src: Option<brepkit_topology::edge::EdgeId>,
                         crossings: &mut Vec<(Point3, Sources)>| {
        // Keep only points actually on the section curve (rejects a cone's
        // far-nappe root or a seam-line crossing that misses the ellipse —
        // both land millimetres away). The band is fitted-geometry scale,
        // not exact scale: a swept faceted solid's boundary edges sit up to
        // ~6e-5 off its own fitted face planes, so the edge x surface
        // crossing lands that far off the plane x surface section. A 1e-6
        // gate rejected the TRUE crossing (including the inter-segment
        // triple point), left an ODD crossing count on a closed section,
        // and the surviving over-long arc split the analytic partner along
        // a curve its neighbours never shared (the kumiko strut slivers).
        let foot = sec.evaluate(sec.project(p));
        let off_curve = (foot - p).length();
        if off_curve > 1e-4 {
            if std::env::var("BK_TRIM_ELL").is_ok() {
                log::debug!(
                    "TRIM_ELL reject off-curve d={off_curve:.3e} p=({:.4},{:.4},{:.4})",
                    p.x(),
                    p.y(),
                    p.z()
                );
            }
            return;
        }
        // Dedup tolerance: the SAME geometric crossing reached two ways (an
        // exact seam-line × plane intersection, and the line-cylinder quadratic
        // root for a tread boundary that meets the seam) can disagree by a
        // little over 1e-6 at these coordinates. A tighter threshold leaves
        // both, spawning a near-degenerate sliver arc whose drifted endpoint
        // then fails the downstream 1e-7 boundary split and dangles. Treads
        // are ~1e-4 apart, so 1e-5 collapses the duplicate without merging
        // genuinely-distinct crossings. Seam crossings are pushed first, so the
        // exact-on-seam point is the one kept.
        if let Some((_, sources)) = crossings.iter_mut().find(|(q, _)| (*q - p).length() < 1e-5) {
            sources.extend(src.filter(|e| !sources.contains(e)));
        } else {
            crossings.push((p, src.into_iter().collect()));
        }
    };
    // Split at the analytic FACE's seam boundary FIRST: where the ellipse
    // crosses a seam (the quarter-cylinder's straight u-boundary edge), the
    // arc must terminate so it connects to that seam edge and the part beyond
    // the seam (outside the partial face) is excluded. Each seam line lies in
    // the cylinder surface at constant u; it crosses the tread plane at one
    // point. Collected first so the EXACT-on-seam point wins the dedup over a
    // tread-boundary crossing that coincides with the seam but carries ~1e-6
    // of line-cylinder rounding (else the seam-boundary split, which uses the
    // kernel's 1e-7 tolerance, misses it and the chain end dangles).
    // Holes count as well: the arcs are kept or dropped by where their
    // midpoints fall on the face, holes included, so an arc must end where
    // it enters one.
    // Stretches of the section, as (start, length) in its parameter, that
    // run along a rim of the analytic face the coplanar pair imprints.
    let mut imprinted: Vec<(f64, f64)> = Vec::new();
    // Whether another face of a rim that lies in the plane shares the plane.
    let shares_plane = |rim: brepkit_topology::edge::EdgeId| {
        topo.faces_of_edge(rim).into_iter().any(|f| {
            f != analytic_face
                && topo.face(f).is_ok_and(|f| match f.surface() {
                    FaceSurface::Plane { normal, d } => {
                        let along = normal.dot(*plane_n);
                        along.abs() > 1.0 - 1e-9
                            && (d * along.signum() - *plane_d).abs() <= tol.linear
                    }
                    _ => false,
                })
        })
    };
    let analytic_wires: Vec<_> = topo.face(analytic_face).map_or_else(
        |_| Vec::new(),
        |aface| {
            std::iter::once(aface.outer_wire())
                .chain(aface.inner_wires().iter().copied())
                .collect()
        },
    );
    for wid in analytic_wires {
        for oe in topo.wire(wid).ok()?.edges() {
            let Ok(edge) = topo.edge(oe.edge()) else {
                continue;
            };
            let Ok(sv) = topo.vertex(edge.start()) else {
                continue;
            };
            let Ok(ev) = topo.vertex(edge.end()) else {
                continue;
            };
            match edge.curve() {
                EdgeCurve::Line => {
                    if let Some(p) =
                        line_segment_plane_crossing(sv.point(), ev.point(), *plane_n, *plane_d)
                    {
                        push_crossing(p, None, &mut crossings);
                    }
                }
                // The band's RIM is where the face ends, exactly as its seam
                // is. Without a crossing here the arc is never split at the
                // rim, and one over-long arc reaching past it can still have
                // its midpoint inside the extent's boundary margin — so the
                // whole thing is kept and the two faces end up bounding the
                // same region along different curves (#1517 root a: a corner
                // cylinder ending at z=13.300 kept a section to z=13.912).
                EdgeCurve::Circle(c) => {
                    for p in
                        circle_arc_plane_crossings(c, sv.point(), ev.point(), *plane_n, *plane_d)
                    {
                        push_crossing(p, None, &mut crossings);
                    }
                }
                // A rim circle stored as NURBS (a band carried through a
                // transform refit) ends the face just the same.
                curve @ EdgeCurve::NurbsCurve(_) => {
                    let (sp, ep) = (sv.point(), ev.point());
                    let (t0, t1) = curve.domain_with_endpoints(sp, ep);
                    // A rim lying in the plane (its control net within the
                    // tolerance of it, so the whole curve is) meets the
                    // section all along its length, and a search for sign
                    // changes reads noise as crossings all along it: it ends
                    // the arcs at its two ends only. Where another face of
                    // the rim shares the plane, the coplanar pair imprints
                    // the rim on the plane face, and the arcs along it are
                    // that edge again: they are dropped.
                    if let EdgeCurve::NurbsCurve(spline) = curve
                        && spline.weights().iter().all(|&w| w > 0.0)
                        && spline.control_points().iter().all(|q| {
                            (plane_n.dot(Vec3::new(q.x(), q.y(), q.z())) - *plane_d).abs()
                                <= tol.linear
                        })
                    {
                        push_crossing(sp, None, &mut crossings);
                        push_crossing(ep, None, &mut crossings);
                        if shares_plane(oe.edge()) {
                            let mid = curve.evaluate_with_endpoints(0.5 * (t0 + t1), sp, ep);
                            imprinted.push(along_section(
                                sec.project(sp),
                                sec.project(mid),
                                sec.project(ep),
                            ));
                        }
                        continue;
                    }
                    let found = super::phase_ef::find_edge_plane_crossings(
                        curve, sp, ep, t0, t1, *plane_n, *plane_d, tol,
                    );
                    // A rim that leaves the plane along it from its own end (a
                    // round's contact, where the round is tangent to the
                    // plane) reads as crossing it anywhere it still keeps
                    // within the tolerance: it meets the plane at that end.
                    let on_plane = |q: Point3| {
                        (plane_n.dot(Vec3::new(q.x(), q.y(), q.z())) - *plane_d).abs() <= tol.linear
                    };
                    for (t, p) in found {
                        let at_end = [(t0, sp), (t1, ep)].into_iter().find(|&(end, q)| {
                            on_plane(q)
                                && (p - q).length() <= 1e-2
                                && [0.25, 0.5, 0.75].into_iter().all(|f| {
                                    let between = (t - end).madd(f, end);
                                    on_plane(curve.evaluate_with_endpoints(between, sp, ep))
                                })
                        });
                        push_crossing(at_end.map_or(p, |(_, q)| q), None, &mut crossings);
                    }
                }
                // A rim left by an earlier plane cut (that plane's section of
                // this cylinder) ends the face as well: a later plane's arc
                // across the corner it makes lies on the face only between
                // the two rims.
                // One lying in the plane is the section itself, to a file's
                // digits: read as the B-spline rim above, not by its
                // crossings, which are those digits' noise.
                EdgeCurve::Ellipse(e) => {
                    let (sp, ep) = (sv.point(), ev.point());
                    let (u, v) = (e.u_axis() * e.semi_major(), e.v_axis() * e.semi_minor());
                    let centre = e.center();
                    let off = (plane_n.dot(Vec3::new(centre.x(), centre.y(), centre.z()))
                        - *plane_d)
                        .abs();
                    if off + plane_n.dot(u).hypot(plane_n.dot(v)) <= tol.linear {
                        push_crossing(sp, None, &mut crossings);
                        push_crossing(ep, None, &mut crossings);
                        if (sp - ep).length() > tol.linear && shares_plane(oe.edge()) {
                            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
                            imprinted.push(along_section(
                                sec.project(sp),
                                sec.project(e.evaluate(0.5 * (t0 + t1))),
                                sec.project(ep),
                            ));
                        }
                        continue;
                    }
                    for p in conic_arc_plane_crossings(
                        |t| e.evaluate(t),
                        |q| e.project(q),
                        (u, v),
                        sp,
                        ep,
                        *plane_n,
                        *plane_d,
                    ) {
                        push_crossing(p, None, &mut crossings);
                    }
                }
            }
        }
    }

    let mut plane_poly: Vec<Point3> = Vec::new();
    let mut curved = false;
    for oe in topo.wire(face.outer_wire()).ok()?.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let sp = topo.vertex(edge.start()).ok()?.point();
        let ep = topo.vertex(edge.end()).ok()?.point();
        if matches!(edge.curve(), EdgeCurve::Line) {
            plane_poly.push(if oe.is_forward() { sp } else { ep });
            for p in line_segment_surface_crossings(sp, ep, analytic_surf) {
                push_crossing(p, Some(oe.edge()), &mut crossings);
            }
            continue;
        }
        // A plane square to the axis (a circle section: knuckle ends,
        // rounded floors across corner cylinders) is left to the sampled
        // restriction, which those faces' coaxial rims are calibrated to.
        if matches!(sec, SecCurve::Circ(_)) {
            return None;
        }
        // A curved edge of the plane face (a lid's rounded corner): its
        // crossings with the analytic surface, and the outline sampled
        // along it in wire order. Without them the arc is left to the
        // sampled in-both restriction, which can run past the analytic
        // face's rim.
        curved = true;
        for p in edge_surface_crossings(edge.curve(), sp, ep, analytic_surf, tol.linear) {
            push_crossing(p, Some(oe.edge()), &mut crossings);
        }
    }
    // With curved edges the face's holes bound it too, and it is read on its
    // own lines and arcs: an arc kept by the chord outline could run through
    // a hole, or be lost in the gap between an arc and its chords. A face
    // with a NURBS edge is read on its outline and hole outlines instead,
    // sampled to tolerance.
    let mut hole_polys: Vec<Vec<Point3>> = Vec::new();
    let exact_region = if curved {
        for &wid in face.inner_wires() {
            for oe in topo.wire(wid).ok()?.edges() {
                let edge = topo.edge(oe.edge()).ok()?;
                let sp = topo.vertex(edge.start()).ok()?.point();
                let ep = topo.vertex(edge.end()).ok()?.point();
                let points = if matches!(edge.curve(), EdgeCurve::Line) {
                    line_segment_surface_crossings(sp, ep, analytic_surf)
                } else {
                    edge_surface_crossings(edge.curve(), sp, ep, analytic_surf, tol.linear)
                };
                for p in points {
                    push_crossing(p, Some(oe.edge()), &mut crossings);
                }
            }
        }
        let origin = raw.p_start;
        let exact = brepkit_math::frame::Frame3::from_normal(origin, *plane_n)
            .ok()
            .and_then(|frame| {
                brepkit_topology::planar::face_boundary_2d(
                    topo, plane_face, origin, frame.x, frame.y,
                )
                .ok()
                .flatten()
                .map(|pieces| (pieces, origin, frame))
            });
        if exact.is_none() {
            let ring = |wid: brepkit_topology::wire::WireId| -> Option<Vec<Point3>> {
                let mut pts = Vec::new();
                for oe in topo.wire(wid).ok()?.edges() {
                    let edge = topo.edge(oe.edge()).ok()?;
                    let sp = topo.vertex(edge.start()).ok()?.point();
                    let ep = topo.vertex(edge.end()).ok()?.point();
                    if matches!(edge.curve(), EdgeCurve::Line) {
                        pts.push(if oe.is_forward() { sp } else { ep });
                    } else {
                        pts.extend(sample_edge_to_tolerance(
                            edge.curve(),
                            sp,
                            ep,
                            oe.is_forward(),
                        ));
                    }
                }
                Some(pts)
            };
            plane_poly = ring(face.outer_wire())?;
            for &wid in face.inner_wires() {
                hole_polys.push(ring(wid)?);
            }
        }
        exact
    } else {
        None
    };

    // Exact containment on the PLANE face: its boundary is all straight
    // edges (guaranteed above), so its outer polygon decides whether an arc
    // interval actually lies on the face. The FaceExtent test alone is a
    // boundary-margin box: an arc overshooting past the face's edge into a
    // NEIGHBOURING coplanar-ish segment (a helix-swept strut's next tread)
    // stays inside the box, survives, and splits the analytic partner along
    // a curve the neighbour's own splitter does not share — the two sides
    // then bound the same seam along curves ~0.05 apart (the kumiko strut
    // free-edge slivers). Project along the plane normal's dominant axis;
    // a point within weld distance of the boundary counts as inside so a
    // legitimate arc ending exactly on an edge is never rejected.
    let plane_contains = |p: Point3| -> bool {
        if let Some((pieces, origin, frame)) = &exact_region {
            let d = p - *origin;
            let q = brepkit_math::vec::Point2::new(d.dot(frame.x), d.dot(frame.y));
            return brepkit_math::region2d::point_in_region(pieces, q, tol.linear) != Some(false);
        }
        if plane_poly.len() < 3 {
            return true;
        }
        let (ax0, ax1) = {
            let (nx, ny, nz) = (plane_n.x().abs(), plane_n.y().abs(), plane_n.z().abs());
            if nx >= ny && nx >= nz {
                (1, 2)
            } else if ny >= nx && ny >= nz {
                (0, 2)
            } else {
                (0, 1)
            }
        };
        let c = |q: Point3, a: usize| [q.x(), q.y(), q.z()][a];
        let (px, py) = (c(p, ax0), c(p, ax1));
        let mut inside = false;
        let mut min_d2 = f64::MAX;
        for ring in std::iter::once(&plane_poly).chain(&hole_polys) {
            let n = ring.len();
            for i in 0..n {
                let (x0, y0) = (c(ring[i], ax0), c(ring[i], ax1));
                let (x1, y1) = (c(ring[(i + 1) % n], ax0), c(ring[(i + 1) % n], ax1));
                if (y0 > py) != (y1 > py) {
                    let t = (py - y0) / (y1 - y0);
                    if px < (x1 - x0).madd(t, x0) {
                        inside = !inside;
                    }
                }
                let (dx, dy) = (x1 - x0, y1 - y0);
                let len2 = dx.madd(dx, dy * dy);
                let t = if len2 > 1e-18 {
                    ((px - x0).madd(dx, (py - y0) * dy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let (ex, ey) = (dx.madd(t, x0) - px, dy.madd(t, y0) - py);
                min_d2 = min_d2.min(ex.madd(ex, ey * ey));
            }
        }
        inside || min_d2 < 1e-12
    };

    if std::env::var("BK_TRIM_ELL").is_ok() {
        log::debug!(
            "TRIM_ELL plane={plane_face:?} analytic={analytic_face:?} crossings={} poly={}",
            crossings.len(),
            plane_poly.len()
        );
    }
    // Need at least two crossings to bound an arc.
    if crossings.len() < 2 {
        // A closed section that meets none of the face's edges, its holes'
        // included, lies wholly on the face or wholly off it. One wholly
        // inside a round hole (a bore just inside a boss the face is fused
        // to) is off it, though the face's outline and boxes hold it; left
        // to the sampled restriction, it was kept and split the analytic
        // face along a curve no face shares.
        if crossings.iter().all(|(_, src)| src.is_empty())
            && section_lies_off_face(
                topo,
                plane_face,
                *plane_n,
                sec.evaluate(0.0),
                analytic_surf,
                tol,
            )
        {
            return Some(Vec::new());
        }
        return None;
    }

    // Map each crossing to its angular parameter, sort by angle.
    let mut t_pts: Vec<(f64, Point3, Sources)> = crossings
        .into_iter()
        .map(|(p, src)| (sec.project(p).rem_euclid(std::f64::consts::TAU), p, src))
        .collect();
    t_pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Drop a crossing within the tolerance of the one before it along the
    // curve (a crossing hit by two adjacent edges). Along a long ellipse a
    // small angle is a long way: 1e-9 rad is 0.17 on a semi-major axis of
    // 2e8.
    t_pts.dedup_by(|a, b| {
        let same = sec.arc_length_bound(b.0, a.0) <= tol.linear;
        if same {
            for e in a.2.drain(..) {
                if !b.2.contains(&e) {
                    b.2.push(e);
                }
            }
        }
        same
    });
    if t_pts.len() < 2 {
        return None;
    }

    // The analytic face's extent is a `v` window and one angular gap; a rim
    // that dips into the face between them (a strut groove's mouth on a
    // band's outer wall) is read off its own wires.
    let lateral = crate::classifier::LateralTrim::new(topo, analytic_face)
        .ok()
        .flatten();

    // Walk consecutive crossing pairs (including the wrap-around segment).
    // Emit an arc for each interval whose midpoint lies inside BOTH faces.
    let mut arcs = Vec::new();
    let mut every_arc_off_the_plane = true;
    let mut along_imprint = false;
    let m = t_pts.len();
    for i in 0..m {
        let (t0, p0, ref src0) = t_pts[i];
        let next = (i + 1) % m;
        let (mut t1, p1, ref src1) = t_pts[next];
        if t1 <= t0 {
            t1 += std::f64::consts::TAU;
        }
        let t_mid = 0.5 * (t0 + t1);
        if imprinted
            .iter()
            .any(|&(start, length)| (t_mid - start).rem_euclid(std::f64::consts::TAU) < length)
        {
            along_imprint = true;
            continue;
        }
        let mid = sec.evaluate(t_mid);
        every_arc_off_the_plane &= !plane_contains(mid);
        if !(ext_a.contains(mid)
            && ext_b.contains(mid)
            && plane_contains(mid)
            && lateral
                .as_ref()
                .is_none_or(|t| t.holds(mid, tol.linear * 10.0)))
        {
            continue;
        }
        if sec.is_sliver(t0, t1) {
            continue;
        }
        // Split into sub-arcs each spanning strictly less than π, mirroring
        // the closed-circle window emitter: downstream consumers interpret an
        // open Circle/Ellipse edge as the SHORTER arc between its endpoints,
        // so a span ≥ π would flip to the complementary arc, and a diametric
        // pair would collide in the endpoint-keyed edge merge.
        //
        // An arc whose ends both lie on one of the plane face's straight
        // edges shares both endpoints with that edge's piece (a co-endpoint
        // lens: a rod's floor section over the plate edge it pokes past),
        // which `merge_duplicate_edges` would fold into one edge, so it is
        // split at its midpoint too.
        let span = t1 - t0;
        let lens = src0.iter().any(|e| src1.contains(e));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n_sub = (span / (std::f64::consts::PI * 0.999))
            .ceil()
            .max(if lens { 2.0 } else { 1.0 }) as usize;
        #[allow(clippy::cast_precision_loss)]
        let step = span / n_sub as f64;
        let mut prev_t = t0;
        let mut prev_p = p0;
        for k in 1..=n_sub {
            #[allow(clippy::cast_precision_loss)]
            let tk = if k == n_sub { t1 } else { t0 + step * k as f64 };
            let pk = if k == n_sub { p1 } else { sec.evaluate(tk) };
            arcs.push(RawCurve {
                curve: sec.edge_curve(),
                bbox: raw.bbox,
                t_range: (prev_t, tk),
                p_start: prev_p,
                p_end: pk,
            });
            prev_t = tk;
            prev_p = pk;
        }
    }

    // Between two crossings the section stays on one side of the plane
    // face's outline, so an arc whose middle lies off the face, read on the
    // outline's own arcs, lies off it whole. With every arc off, the section
    // meets the face only at the crossings (a cap whose rim touches a second
    // rod's wall at two points). The sampled restriction cannot see that:
    // the face's box holds the near miss, and it keeps the whole closed
    // curve. A face of lines alone is read on its corners only, and a
    // section with no arc on it goes to the sampled restriction.
    if arcs.is_empty() && !along_imprint && !(exact_region.is_some() && every_arc_off_the_plane) {
        return None;
    }
    Some(arcs)
}

/// The stretch of a closed section from parameter `start` through `mid` to
/// `end`, as its start and its length along the section's parameter, both in
/// one turn.
fn along_section(start: f64, mid: f64, end: f64) -> (f64, f64) {
    let tau = std::f64::consts::TAU;
    let forward = (end - start).rem_euclid(tau);
    if (mid - start).rem_euclid(tau) < forward {
        (start.rem_euclid(tau), forward)
    } else {
        (end.rem_euclid(tau), tau - forward)
    }
}

/// Whether the arc of `ellipse` from `t0` to `t1` is shorter than a
/// millionth of its semi-minor axis. The arc is read by its length, not its
/// angle. A flat leaning 5e-8 off the axis of a bore of radius 10 meets the
/// bore in an ellipse of semi-major axis 2e8, where a millionth of a radian
/// runs 170 along the curve.
fn ellipse_arc_is_sliver(ellipse: &brepkit_math::curves::Ellipse3D, t0: f64, t1: f64) -> bool {
    ellipse_arc_length_bound(ellipse, t0, t1) < 1e-6 * ellipse.semi_minor()
}

/// An upper bound on the length of the arc of `ellipse` from `t0` to `t1`.
/// The speed `|(a sin t, b cos t)|` is at most `|(a S, b C)|`, with `S` and
/// `C` the largest `|sin|` and `|cos|` over the span. The speed at the
/// span's middle can be far less than at its ends, as across the tip of a
/// long ellipse's major axis.
fn ellipse_arc_length_bound(ellipse: &brepkit_math::curves::Ellipse3D, t0: f64, t1: f64) -> f64 {
    use std::f64::consts::{FRAC_PI_2, PI};
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    // Whether the span holds `phase + k π` for some whole `k`.
    let holds = |phase: f64| ((lo - phase) / PI).ceil() <= ((hi - phase) / PI).floor();
    let sin_most = if holds(FRAC_PI_2) {
        1.0
    } else {
        lo.sin().abs().max(hi.sin().abs())
    };
    let cos_most = if holds(0.0) {
        1.0
    } else {
        lo.cos().abs().max(hi.cos().abs())
    };
    let (a, b) = (ellipse.semi_major(), ellipse.semi_minor());
    (a * sin_most).hypot(b * cos_most) * (hi - lo)
}

/// Whether a closed plane section through `point`, crossing none of the
/// plane face's outer edges, lies wholly off the face (in one of its holes,
/// or beyond its outline): no hole edge meets the analytic surface, and
/// `point` is outside the face's exact outline, its lines and arcs.
fn section_lies_off_face(
    topo: &Topology,
    plane_face: FaceId,
    plane_n: Vec3,
    point: Point3,
    analytic_surf: &FaceSurface,
    tol: Tolerance,
) -> bool {
    let Ok(face) = topo.face(plane_face) else {
        return false;
    };
    for &wid in face.inner_wires() {
        let Ok(wire) = topo.wire(wid) else {
            return false;
        };
        for oe in wire.edges() {
            let Ok(edge) = topo.edge(oe.edge()) else {
                return false;
            };
            let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                return false;
            };
            let (sp, ep) = (sv.point(), ev.point());
            let hits = if matches!(edge.curve(), EdgeCurve::Line) {
                line_segment_surface_crossings(sp, ep, analytic_surf)
            } else if edge_lies_on_surface(edge.curve(), sp, ep, analytic_surf, tol.linear) {
                // The section may run along the hole's rim, partly on the
                // face: no crossings here proves nothing.
                return false;
            } else {
                edge_surface_crossings(edge.curve(), sp, ep, analytic_surf, tol.linear)
            };
            if !hits.is_empty() {
                return false;
            }
        }
    }
    let Ok(frame) = brepkit_math::frame::Frame3::from_normal(point, plane_n) else {
        return false;
    };
    let Ok(Some(pieces)) =
        brepkit_topology::planar::face_boundary_2d(topo, plane_face, point, frame.x, frame.y)
    else {
        return false;
    };
    brepkit_math::region2d::point_in_region(
        &pieces,
        brepkit_math::vec::Point2::new(0.0, 0.0),
        tol.linear,
    ) == Some(false)
}

/// Crossings of a circular boundary ARC with the plane `normal·p = d`.
fn circle_arc_plane_crossings(
    circle: &brepkit_math::curves::Circle3D,
    sp: Point3,
    ep: Point3,
    normal: Vec3,
    d: f64,
) -> Vec<Point3> {
    let r = circle.radius();
    conic_arc_plane_crossings(
        |t| circle.evaluate(t),
        |p| circle.project(p),
        (circle.u_axis() * r, circle.v_axis() * r),
        sp,
        ep,
        normal,
        d,
    )
}

/// Crossings of a circular or elliptical boundary ARC with the plane
/// `normal·p = d`.
///
/// `normal·evaluate(t)` is a sinusoid in the conic's own angle, so three
/// evaluations pin it exactly and the crossings are a closed-form
/// `a cos t + b sin t = c` solve. Points outside the arc actually spanned by
/// `[sp, ep]` are discarded; a closed edge (coincident endpoints) spans all of
/// it. The caller re-validates every point against the section curve, so a
/// spurious root cannot survive. Each crossing is settled onto the plane in
/// a frame at its point (`axes` are the conic's `a u` and `b v`), free of
/// the rounding of a far centre.
fn conic_arc_plane_crossings(
    evaluate: impl Fn(f64) -> Point3,
    project: impl Fn(Point3) -> f64,
    axes: (Vec3, Vec3),
    sp: Point3,
    ep: Point3,
    normal: Vec3,
    d: f64,
) -> Vec<Point3> {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    let f = |t: f64| -> f64 {
        let p = evaluate(t);
        normal
            .x()
            .madd(p.x(), normal.y().madd(p.y(), normal.z() * p.z()))
            - d
    };
    let (f0, fq, fp) = (f(0.0), f(FRAC_PI_2), f(PI));
    let c = 0.5 * (f0 + fp);
    let (a, b) = (0.5 * (f0 - fp), fq - c);
    let amp = a.hypot(b);
    if amp <= 1e-12 {
        return Vec::new(); // circle parallel to the plane (or lying in it)
    }
    // A tangency lands exactly on |ratio| = 1, where rounding can put it a
    // hair outside and drop a real (doubled) crossing. Admit the epsilon band
    // and clamp before `acos`; the duplicate root the tangent case yields is
    // collapsed by the caller's dedup.
    let ratio = -c / amp;
    if ratio.abs() > 1.0 + 1e-9 {
        return Vec::new();
    }
    let (phase, delta) = (b.atan2(a), ratio.clamp(-1.0, 1.0).acos());

    // Arc membership follows the kernel's one convention for an open circular
    // edge (`EdgeCurve::domain_with_endpoints`): the CCW span from the start
    // vertex to the end vertex, which is routinely a MAJOR arc. Reading it as
    // the shorter way round instead is wrong in both directions — it drops
    // real crossings on the arc AND invents them on the complement, and an
    // invented crossing splits a section where no face boundary exists.
    let closed = (sp - ep).length() < 1e-9;
    let ts = project(sp);
    let span = {
        let fwd = (project(ep) - ts).rem_euclid(TAU);
        if fwd < 1e-12 { TAU } else { fwd }
    };

    // Each root moves no more than halfway to the other.
    let reach = 0.5 * (evaluate(phase + delta) - evaluate(phase - delta)).length();
    let linear = Tolerance::new().linear;
    let mut out = Vec::new();
    for root in [phase + delta, phase - delta] {
        let t = root.rem_euclid(TAU);
        let (step, settled) =
            super::phase_ef::settle_conic_crossing(evaluate(t), t, axes, normal, d, reach);
        // The settled crossing's angle from the arc's start, the step added
        // to the root's own: the arc holds it where that lies on its span,
        // or where it lies within the tolerance of one of its ends.
        let mut along = (t - ts).rem_euclid(TAU) + step;
        if along >= TAU {
            along -= TAU;
        }
        if closed
            || (0.0..=span).contains(&along)
            || (settled - sp).length() <= linear
            || (settled - ep).length() <= linear
        {
            out.push(settled);
        }
    }
    out
}

/// Whether the line through `p0` and `p1`, lying in a planar face's plane,
/// misses the region of the single closed circle or ellipse bounding that
/// face. `false` for any other face.
fn line_misses_conic_face(topo: &Topology, face: FaceId, p0: Point3, p1: Point3) -> bool {
    let Ok(f) = topo.face(face) else {
        return false;
    };
    let Ok(wire) = topo.wire(f.outer_wire()) else {
        return false;
    };
    let [oe] = wire.edges() else {
        return false;
    };
    let Ok(edge) = topo.edge(oe.edge()) else {
        return false;
    };
    if edge.start() != edge.end() {
        return false;
    }
    let (center, u, v, a, b) = match edge.curve() {
        EdgeCurve::Circle(c) => (c.center(), c.u_axis(), c.v_axis(), c.radius(), c.radius()),
        EdgeCurve::Ellipse(e) => (
            e.center(),
            e.u_axis(),
            e.v_axis(),
            e.semi_major(),
            e.semi_minor(),
        ),
        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => return false,
    };
    // In the conic's frame, scaled to the unit circle: the line meets the
    // region iff its distance from the origin is at most 1.
    let (q, d) = (p0 - center, p1 - p0);
    let (x, y) = (q.dot(u) / a, q.dot(v) / b);
    let (dx, dy) = (d.dot(u) / a, d.dot(v) / b);
    let len = dx.hypot(dy);
    if len < 1e-15 {
        return false;
    }
    let distance = (x * dy - y * dx).abs() / len;
    distance > 1.0 + 1e-9
}

/// Where a torus section circle meets the torus's reference lines: a circle
/// about the axis crosses the meridian `u = 0` (along the torus frame's x
/// axis), and a tube cross-section (a meridian circle) crosses the outer
/// equator `v = 0`. The circle's parameter there and the point.
fn torus_meridian_start(
    surf_a: &FaceSurface,
    surf_b: &FaceSurface,
    curve: &EdgeCurve,
) -> Option<(f64, Point3)> {
    let EdgeCurve::Circle(circle) = curve else {
        return None;
    };
    let torus = match (surf_a, surf_b) {
        (FaceSurface::Torus(t), _) | (_, FaceSurface::Torus(t)) => t,
        _ => return None,
    };
    let axis = torus.z_axis();
    let from_center = circle.center() - torus.center();
    let scale = torus.major_radius();
    let toward = if circle.normal().cross(axis).length() <= 1e-9
        && from_center.cross(axis).length() <= 1e-9 * scale
    {
        torus.x_axis()
    } else if circle.normal().dot(axis).abs() <= 1e-9
        && from_center.dot(axis).abs() <= 1e-9 * scale
        && (from_center.length() - scale).abs() <= 1e-9 * scale
    {
        from_center.normalize().ok()?
    } else {
        return None;
    };
    let t = circle.project(circle.center() + toward * circle.radius());
    Some((t, circle.evaluate(t)))
}

/// Where a closed plane-section ellipse on a cylinder or cone wall meets
/// that wall's seam line (a line its outer wire uses twice): the ellipse's
/// parameter there and the point.
fn ellipse_seam_crossing(
    topo: &Topology,
    fa: FaceId,
    fb: FaceId,
    surf_a: &FaceSurface,
    surf_b: &FaceSurface,
    curve: &EdgeCurve,
) -> Option<(f64, Point3)> {
    let EdgeCurve::Ellipse(ellipse) = curve else {
        return None;
    };
    let (wall, normal, d) = match (surf_a, surf_b) {
        (FaceSurface::Plane { normal, d }, FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) => {
            (fb, *normal, *d)
        }
        (FaceSurface::Cylinder(_) | FaceSurface::Cone(_), FaceSurface::Plane { normal, d }) => {
            (fa, *normal, *d)
        }
        _ => return None,
    };
    let wire = topo.wire(topo.face(wall).ok()?.outer_wire()).ok()?;
    for oe in wire.edges() {
        let uses = wire
            .edges()
            .iter()
            .filter(|o| o.edge() == oe.edge())
            .count();
        let edge = topo.edge(oe.edge()).ok()?;
        if uses != 2 || !matches!(edge.curve(), EdgeCurve::Line) {
            continue;
        }
        let (sp, ep) = (
            topo.vertex(edge.start()).ok()?.point(),
            topo.vertex(edge.end()).ok()?.point(),
        );
        let p = line_segment_plane_crossing(sp, ep, normal, d)?;
        let t = ellipse.project(p);
        if (ellipse.evaluate(t) - p).length() <= 1e-6 {
            return Some((t, p));
        }
    }
    None
}

/// Crossing of a line SEGMENT `[sp, ep]` with the plane `normal·p = d`.
/// Returns the point for the root parameter `s ∈ [0, 1]`, or `None` if the
/// segment is parallel to the plane or crosses outside `[0, 1]`.
fn line_segment_plane_crossing(sp: Point3, ep: Point3, normal: Vec3, d: f64) -> Option<Point3> {
    let dir = ep - sp;
    let denom = dir.dot(normal);
    if denom.abs() < 1e-15 {
        return None;
    }
    let sp_dot = sp.x() * normal.x() + sp.y() * normal.y() + sp.z() * normal.z();
    let s = (d - sp_dot) / denom;
    if !(-1e-9..=1.0 + 1e-9).contains(&s) {
        return None;
    }
    Some(sp + dir * s.clamp(0.0, 1.0))
}

/// Where a plane face's curved edge crosses a cylinder or cone, by the sign
/// of `analytic_signed_distance`. That distance changes no faster than a fixed
/// slope per unit of arc length, so an interval whose end distances sum to
/// more than the slope times its arc length holds no crossing if its ends
/// share a sign and exactly one if they do not; every other interval is
/// halved until it does, or narrows onto a tangency. A circle's or ellipse's arc length is bounded by
/// its parameter span; a NURBS edge's is read from a fine chord path with a
/// margin.
fn edge_surface_crossings(
    curve: &EdgeCurve,
    sp: Point3,
    ep: Point3,
    surface: &FaceSurface,
    tol: f64,
) -> Vec<Point3> {
    let at = |t: f64| curve.evaluate_with_endpoints(t, sp, ep);
    let arc_len = |a: f64, b: f64| -> f64 {
        match curve {
            EdgeCurve::Circle(c) => c.radius() * (b - a),
            EdgeCurve::Ellipse(e) => e.semi_major().max(e.semi_minor()) * (b - a),
            EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => {
                let pts: Vec<Point3> = (0..=8)
                    .map(|k| at((b - a).madd(f64::from(k) / 8.0, a)))
                    .collect();
                1.5 * pts.windows(2).map(|w| (w[1] - w[0]).length()).sum::<f64>()
            }
        }
    };
    let slope = match surface {
        FaceSurface::Cone(cone) => 1.0 / cone.half_angle().cos(),
        _ => 1.0,
    };
    let f = |t: f64| analytic_signed_distance(surface, at(t));
    let (t0, t1) = curve.domain_with_endpoints(sp, ep);
    // An edge lying on the surface crosses nothing; its distance is noise.
    if edge_lies_on_surface(curve, sp, ep, surface, tol) {
        return Vec::new();
    }
    let mut budget = 4096_u32;
    // A NURBS edge's intervals start at its knots, so none straddles a
    // span's bend.
    let mut breaks = vec![t0, t1];
    if let EdgeCurve::NurbsCurve(n) = curve {
        breaks.extend(n.knots().iter().copied().filter(|&k| k > t0 && k < t1));
    }
    breaks.sort_by(f64::total_cmp);
    breaks.dedup_by(|x, y| (*x - *y).abs() <= f64::EPSILON * (1.0 + y.abs()));
    if breaks.len() < 2 {
        return Vec::new();
    }
    let per_span = u32::try_from(32 / (breaks.len() - 1)).unwrap_or(1).max(4);
    let mut stack: Vec<(f64, f64, f64, f64, u32)> = Vec::new();
    for w in breaks.windows(2) {
        let (s0, s1) = (w[0], w[1]);
        for k in 0..per_span {
            let a = (s1 - s0).madd(f64::from(k) / f64::from(per_span), s0);
            let b = (s1 - s0).madd(f64::from(k + 1) / f64::from(per_span), s0);
            stack.push((a, b, f(a), f(b), 0));
        }
    }
    // Each root: its parameter, and whether the distance changes sign there
    // (else it is a touch).
    let mut roots: Vec<(f64, bool)> = Vec::new();
    while let Some((a, b, fa, fb, depth)) = stack.pop() {
        // With room to spare under the slope, the interval could hold more
        // crossings than its end signs show: halve it.
        let room = fa.abs() + fb.abs() <= slope * arc_len(a, b);
        if room && depth < 40 && budget > 0 {
            budget -= 1;
            let m = 0.5 * (a + b);
            let fm = f(m);
            stack.push((a, m, fa, fm, depth + 1));
            stack.push((m, b, fm, fb, depth + 1));
            continue;
        }
        if fa * fb < 0.0 {
            let (mut lo, mut hi, mut flo) = (a, b, fa);
            for _ in 0..60 {
                let m = 0.5 * (lo + hi);
                let fm = f(m);
                if fm * flo < 0.0 {
                    hi = m;
                } else {
                    lo = m;
                    flo = fm;
                }
            }
            roots.push((0.5 * (lo + hi), true));
        } else if fa.abs().min(fb.abs()) <= 4.0 * tol {
            let (t, ft) = if fa.abs() <= fb.abs() {
                (a, fa)
            } else {
                (b, fb)
            };
            // A crossing exactly on a sample reads zero there, so neither
            // interval beside it changes sign: the signs a step to either
            // side say whether the edge crosses there or only touches.
            let (lo, hi) = (t0.min(t1), t0.max(t1));
            let step = b - a;
            let crosses = ft == 0.0 && f((t - step).max(lo)) * f((t + step).min(hi)) < 0.0;
            roots.push((t, crosses));
        }
    }
    // A shallow crossing leaves a run of near-zero leaves around its root:
    // roots within ten tolerances are one, read from its sign changes, or
    // from its closest point when it only touches.
    roots.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out: Vec<Point3> = Vec::new();
    let flush = |group: &mut Vec<(f64, bool)>, out: &mut Vec<Point3>| {
        if group.iter().any(|r| r.1) {
            for &(t, _) in group.iter().filter(|r| r.1) {
                let p = at(t);
                if out
                    .last()
                    .is_none_or(|q: &Point3| (*q - p).length() > 10.0 * tol)
                {
                    out.push(p);
                }
            }
        } else if let Some(&(t, _)) = group
            .iter()
            .min_by(|x, y| f(x.0).abs().total_cmp(&f(y.0).abs()))
        {
            // A near-zero point counts where the distance changes sign across
            // it, at the edge's end when it lies on the surface, or where it
            // dips without changing sign; not on the slope down to a crossing
            // found elsewhere.
            let d = (t1 - t0) * 1e-6;
            let at_end = (t - t0).abs() <= d || (t1 - t).abs() <= d;
            let (fl, fm, fr) = (f(t - d), f(t), f(t + d));
            if at_end && fm.abs() <= tol
                || fl * fr < 0.0
                || fm.abs() <= fl.abs() && fm.abs() <= fr.abs()
            {
                out.push(at(t));
            }
        }
        group.clear();
    };
    // Where the edge touches the surface, its distance stays near zero for
    // far longer than ten tolerances (a circle inside a cylinder and tangent
    // to it), and the touches found along that run are one.
    let near_zero_between =
        |a: f64, b: f64| (1..4).all(|k| f((b - a).madd(f64::from(k) / 4.0, a)).abs() <= 4.0 * tol);
    let mut group: Vec<(f64, bool)> = Vec::new();
    for r in roots {
        if group.last().is_some_and(|g: &(f64, bool)| {
            (at(g.0) - at(r.0)).length() > 10.0 * tol
                && (g.1 || r.1 || !near_zero_between(g.0, r.0))
        }) {
            flush(&mut group, &mut out);
        }
        group.push(r);
    }
    flush(&mut group, &mut out);
    out
}

/// Whether a curved edge lies on a cylinder or cone to within its distance
/// noise at every sample, so that where it crosses the surface is unknown.
fn edge_lies_on_surface(
    curve: &EdgeCurve,
    sp: Point3,
    ep: Point3,
    surface: &FaceSurface,
    tol: f64,
) -> bool {
    let (t0, t1) = curve.domain_with_endpoints(sp, ep);
    (0..=32).all(|k| {
        let t = (t1 - t0).madd(f64::from(k) / 32.0, t0);
        analytic_signed_distance(surface, curve.evaluate_with_endpoints(t, sp, ep)).abs()
            <= 4.0 * tol
    })
}

/// Points along a curved edge in wire order, its end left out, no chord
/// straying more than 5e-7 from the curve: an outline that close reads a
/// point between an arc and its chord as on the boundary.
fn sample_edge_to_tolerance(
    curve: &EdgeCurve,
    sp: Point3,
    ep: Point3,
    forward: bool,
) -> Vec<Point3> {
    let at = |t: f64| curve.evaluate_with_endpoints(t, sp, ep);
    let (t0, t1) = curve.domain_with_endpoints(sp, ep);
    let mut ts: Vec<f64> = Vec::new();
    let mut stack: Vec<(f64, f64, u32)> = (0..8)
        .rev()
        .map(|k| {
            let a = (t1 - t0).madd(f64::from(k) / 8.0, t0);
            let b = (t1 - t0).madd(f64::from(k + 1) / 8.0, t0);
            (a, b, 0)
        })
        .collect();
    while let Some((a, b, depth)) = stack.pop() {
        let (pa, pb, pm) = (at(a), at(b), at(0.5 * (a + b)));
        let chord_mid = pa + (pb - pa) * 0.5;
        if depth < 14 && (pm - chord_mid).length() > 5e-7 {
            let m = 0.5 * (a + b);
            stack.push((m, b, depth + 1));
            stack.push((a, m, depth + 1));
        } else {
            ts.push(a);
        }
    }
    let mut pts: Vec<Point3> = ts.into_iter().map(at).collect();
    if !forward {
        pts.push(at(t1));
        pts.reverse();
        pts.pop();
    }
    pts
}

/// A distance to a cylinder or cone that changes sign across it (both nappes
/// of a cone), matching the quadratics of the segment crossings below; zero
/// for any other surface.
fn analytic_signed_distance(surface: &FaceSurface, p: Point3) -> f64 {
    match surface {
        FaceSurface::Cylinder(cyl) => {
            let w = p - cyl.origin();
            (w - cyl.axis() * cyl.axis().dot(w)).length() - cyl.radius()
        }
        FaceSurface::Cone(cone) => {
            let w = p - cone.apex();
            let h = cone.axis().dot(w);
            cone.half_angle().tan() * (w - cone.axis() * h).length() - h.abs()
        }
        _ => 0.0,
    }
}

/// Exact crossings of a line SEGMENT `[sp, ep]` with an analytic surface
/// (cylinder or cone lateral). Returns the 3D crossing points whose parameter
/// lies within the segment. Other surface types return an empty vec (the
/// caller treats "no crossings" as "fall back to uniform-t").
pub(super) fn line_segment_surface_crossings(
    sp: Point3,
    ep: Point3,
    surface: &FaceSurface,
) -> Vec<Point3> {
    match surface {
        FaceSurface::Cylinder(cyl) => line_segment_cylinder_crossings(sp, ep, cyl),
        FaceSurface::Cone(cone) => line_segment_cone_crossings(sp, ep, cone),
        _ => Vec::new(),
    }
}

/// Solve the quadratic for where the segment `[sp, ep]` crosses an infinite
/// cylinder of `radius` about `axis` through `origin`. Returns crossing points
/// for roots `s ∈ [0, 1]`.
fn line_segment_cylinder_crossings(
    sp: Point3,
    ep: Point3,
    cyl: &brepkit_math::surfaces::CylindricalSurface,
) -> Vec<Point3> {
    let axis = cyl.axis();
    let o = cyl.origin();
    let r = cyl.radius();
    let d = ep - sp;
    let w = sp - o;
    // Component of each vector perpendicular to the axis.
    let perp = |v: Vec3| -> Vec3 { v - axis * axis.dot(v) };
    let dp = perp(d);
    let wp = perp(w);
    let a = dp.dot(dp);
    let b = 2.0 * wp.dot(dp);
    let c = wp.dot(wp) - r * r;
    // A segment reaching no deeper than the tolerance into the cylinder
    // touches it once, as the circle's own solver reads it: at the foot of
    // the perpendicular from the axis, or at an end of the segment on the
    // cylinder within that stretch. The two roots lie far apart beside the
    // tolerance, and a vertex at each would part this contact from the one
    // vertex the other solvers give it.
    let disc = b * b - 4.0 * a * c;
    let tol = Tolerance::default().linear;
    if a > tol * tol && (0.0..=8.0 * r * tol * a).contains(&disc) {
        let foot = -b / (2.0 * a);
        let reach = disc.sqrt() / (2.0 * a) + tol / a.sqrt();
        let on_wall = |s: f64| ((wp + dp * s).length() - r).abs() <= tol;
        let s = [0.0, 1.0]
            .into_iter()
            .find(|&s: &f64| (s - foot).abs() <= reach && on_wall(s))
            .unwrap_or(foot);
        return if (0.0..=1.0).contains(&s) {
            vec![sp + d * s]
        } else {
            Vec::new()
        };
    }
    solve_segment_quadratic(a, b, c, sp, d)
}

/// Crossings of the segment `[sp, ep]` with an infinite cone. With the
/// surface convention `P = apex + v(radial·cos a + axis·sin a)`, a point at
/// perpendicular radial distance `ρ` and axial distance `t = axis·(P-apex)`
/// lies on the cone when `ρ = t·cot(a)`, i.e. `ρ²·tan²(a) = t²`. Solved as a
/// quadratic in the segment parameter `s`.
fn line_segment_cone_crossings(
    sp: Point3,
    ep: Point3,
    cone: &brepkit_math::surfaces::ConicalSurface,
) -> Vec<Point3> {
    let apex = cone.apex();
    let axis = cone.axis();
    let tan_a = cone.half_angle().tan();
    let k = tan_a * tan_a;
    let d = ep - sp;
    let w = sp - apex;
    let perp = |v: Vec3| -> Vec3 { v - axis * axis.dot(v) };
    let dp = perp(d);
    let wp = perp(w);
    let da = axis.dot(d);
    let wa = axis.dot(w);
    // k·|perp(w + s d)|^2 = (axis·(w + s d))^2
    let a = k * dp.dot(dp) - da * da;
    let b = 2.0 * (k * wp.dot(dp) - da * wa);
    let c = k * wp.dot(wp) - wa * wa;
    solve_segment_quadratic(a, b, c, sp, d)
}

/// Solve `a s^2 + b s + c = 0` for `s ∈ [0, 1]` and return the 3D points
/// `sp + s·d`. Handles the near-linear (`a ≈ 0`) and no-real-root cases.
fn solve_segment_quadratic(a: f64, b: f64, c: f64, sp: Point3, d: Vec3) -> Vec<Point3> {
    let mut pts = Vec::new();
    let mut push_s = |s: f64| {
        if (-1e-9..=1.0 + 1e-9).contains(&s) {
            let sc = s.clamp(0.0, 1.0);
            pts.push(sp + d * sc);
        }
    };
    if a.abs() < 1e-15 {
        if b.abs() >= 1e-15 {
            push_s(-c / b);
        }
        return pts;
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return pts;
    }
    let sq = disc.sqrt();
    push_s((-b - sq) / (2.0 * a));
    push_s((-b + sq) / (2.0 * a));
    pts
}

/// Clip an OPEN marched-NURBS section to its in-face span(s) at EXACT
/// crossings with a plane face's straight boundary edges.
///
/// Gated (returns `None`, deferring to the generic sample-clip, otherwise):
/// - the partner is a cone, or a NURBS face with every plane-face boundary
///   edge straight,
/// - `raw` is an open `NurbsCurve` (the plane×cone hyperbola/parabola fit;
///   lines are clipped by `clip_line_to_face`, circles/ellipses have exact
///   paths of their own),
/// - `plane_face`'s extent is planar and ALL its boundary edges (outer and
///   inner wires) are straight `Line` edges — the polygon then IS the exact
///   boundary,
/// - every sampled curve point lies in the face's plane (the section of this
///   pair genuinely lives on the plane face).
///
/// Each boundary crossing is found on the sampled 2D polyline, then refined by
/// bisecting the signed side-of-boundary-line function in curve parameter —
/// machine-precision endpoints ON the boundary edge, so
/// `split_boundary_edges_at_3d_points` anchors them and adjacent faces'
/// sections (which cross the same shared edges at the same 3D points) chain
/// into a closed loop. Kept spans are the intervals between consecutive
/// crossings whose midpoints lie inside the face polygon (outside its holes)
/// AND inside the partner face's extent.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn trim_open_curve_to_plane_face_lines(
    topo: &Topology,
    plane_face: FaceId,
    plane_surf: &FaceSurface,
    other_face: FaceId,
    other_surf: &FaceSurface,
    raw: &RawCurve,
    ext_plane: &FaceExtent,
    ext_other: &FaceExtent,
    tol: Tolerance,
    junctions: &JunctionRegistry,
) -> Option<Vec<RawCurve>> {
    use crate::builder::classify_2d::point_in_polygon_2d;
    use brepkit_math::vec::Point2;

    // Gated to CONE and NURBS partners. The plane x cone conic (the
    // `Points`-fit hyperbola/parabola) is the configuration whose whole-curve
    // sections leave small plane faces unsplit (the dovetail tongue relief).
    // A section of a NURBS patch left whole runs across the patch past a
    // plane face much smaller than it, and the patch's own splitter never
    // trims it there, so it carves the patch outside the plane's solid (a
    // helical strut through a lattice's 0.05-wide sliver planes). Marched
    // sections against cylinder partners stay on the generic path: the
    // honeycomb wall-cut weave is calibrated against those staying whole
    // (clipping them regressed its over-share pin).
    if !matches!(other_surf, FaceSurface::Cone(_) | FaceSurface::Nurbs(_)) {
        return None;
    }
    if !matches!(raw.curve, EdgeCurve::NurbsCurve(_)) {
        return None;
    }
    if (raw.p_start - raw.p_end).length() < 1e-7 {
        return None;
    }
    if !matches!(plane_surf, FaceSurface::Plane { .. }) {
        return None;
    }
    let FaceExtent::Plane {
        frame, poly, holes, ..
    } = ext_plane
    else {
        return None;
    };
    // Exact crossings are only computed against STRAIGHT boundary edges, so
    // the plane face's straight edges must dominate where the conic exits.
    // Curved boundary edges (a prior cut's rim arcs and conics — the second
    // relief cut of a compound-relieved tongue) are tolerated as long as the
    // kept pieces never need a crossing against them: their chords still
    // enter the sampled polygon for containment, and a piece straying into a
    // curved edge's chord/arc ambiguity is rejected below by the dense
    // in-polygon sample check (declining to the generic path as before).
    let face = topo.face(plane_face).ok()?;
    let mut has_curved_boundary = false;
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        let wire = topo.wire(wid).ok()?;
        for oe in wire.edges() {
            if !edge_curve_is_straight(topo.edge(oe.edge()).ok()?.curve()) {
                has_curved_boundary = true;
            }
        }
    }
    // A NURBS partner's section is only trimmed against a polygon that IS
    // the plane face's boundary, and only by the plane: its extent is a `v`
    // band read off a few boundary samples, not a containment test, and the
    // NURBS face trims its sections to its own boundary in its splitter.
    // With curved edges on the plane face, a NURBS partner's section is
    // trimmed only where every crossing lands on a straight edge (checked
    // once the crossings are found): there the sampled polygon is exact.
    let partner_is_cone = matches!(other_surf, FaceSurface::Cone(_));
    let straight_crossings_only = !partner_is_cone && has_curved_boundary;

    let n_samples = 64usize;
    let eval_at =
        |t: f64| -> Point3 { raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end) };
    // The section must lie in the plane (frame round-trip). Sampled check.
    let sample_t = |i: usize| -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let f = i as f64 / n_samples as f64;
        raw.t_range.0 + (raw.t_range.1 - raw.t_range.0) * f
    };
    for i in 0..=n_samples {
        let p = eval_at(sample_t(i));
        let uv = frame.project(p);
        if (frame.evaluate(uv.x(), uv.y()) - p).length() > tol.linear * 10.0 {
            return None;
        }
    }

    // Signed side of a boundary segment's carrier line at a point of the
    // plane, and at curve parameter t.
    let side_at = |uv: Point2, a: Point2, b: Point2| -> f64 {
        (b.x() - a.x()).madd(uv.y() - a.y(), -((b.y() - a.y()) * (uv.x() - a.x())))
    };
    let side = |t: f64, a: Point2, b: Point2| -> f64 { side_at(frame.project(eval_at(t)), a, b) };
    // The samples in the plane, taken once for every boundary segment.
    let sample_uv: Vec<Point2> = (0..=n_samples)
        .map(|i| frame.project(eval_at(sample_t(i))))
        .collect();

    // Collect refined crossing parameters against every boundary segment
    // (outer polygon + hole polygons).
    let mut crossings: Vec<f64> = Vec::new();
    let mut scan_polygon = |ring: &[Point2]| {
        let m = ring.len();
        for j in 0..m {
            let (a, b) = (ring[j], ring[(j + 1) % m]);
            let seg_len = (b.x() - a.x()).hypot(b.y() - a.y());
            if seg_len < tol.linear {
                continue;
            }
            // A sample landing numerically ON the carrier line zeroes BOTH
            // adjacent products, so a pure sign-change test would skip the
            // crossing entirely; record such a sample as the crossing itself.
            let on_eps = seg_len * 1e-12;
            for i in 0..n_samples {
                let (t_lo, t_hi) = (sample_t(i), sample_t(i + 1));
                let (s_lo, s_hi) = (side_at(sample_uv[i], a, b), side_at(sample_uv[i + 1], a, b));
                let t_star = if s_lo.abs() <= on_eps {
                    t_lo
                } else if s_hi.abs() <= on_eps {
                    t_hi
                } else if s_lo * s_hi > 0.0 {
                    continue;
                } else {
                    // Bisect the side function to the carrier-line crossing.
                    let (mut lo, mut hi, mut sl) = (t_lo, t_hi, s_lo);
                    for _ in 0..60 {
                        let mid = f64::midpoint(lo, hi);
                        let sm = side(mid, a, b);
                        if sm * sl < 0.0 {
                            hi = mid;
                        } else {
                            lo = mid;
                            sl = sm;
                        }
                    }
                    f64::midpoint(lo, hi)
                };
                let uv = frame.project(eval_at(t_star));
                // On the SEGMENT (not just its carrier line), with endpoint
                // slack — a crossing at a face corner belongs to both
                // adjacent segments.
                let w = ((uv.x() - a.x()) * (b.x() - a.x()) + (uv.y() - a.y()) * (b.y() - a.y()))
                    / (seg_len * seg_len);
                if !(-1e-6..=1.0 + 1e-6).contains(&w) {
                    continue;
                }
                if !crossings.iter().any(|&c| (c - t_star).abs() < 1e-9) {
                    crossings.push(t_star);
                }
            }
        }
    };
    scan_polygon(poly);
    for h in holes {
        scan_polygon(h);
    }
    let mut straight: Vec<(Point3, Point3)> = Vec::new();
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oe in topo.wire(wid).ok()?.edges() {
            let edge = topo.edge(oe.edge()).ok()?;
            if edge_curve_is_straight(edge.curve()) {
                straight.push((
                    topo.vertex(edge.start()).ok()?.point(),
                    topo.vertex(edge.end()).ok()?.point(),
                ));
            }
        }
    }
    let on_segment = |p: Point3, (a, b): (Point3, Point3)| {
        let ab = b - a;
        let len2 = ab.dot(ab);
        let w = if len2 > 0.0 {
            ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (p - (a + ab * w)).length() <= tol.linear * 10.0
    };
    // A face with curved edges, none of them NURBS, has its boundary taken
    // as its own segments and conic arcs: a piece is read against the curves
    // themselves rather than their chords, whose sag holds a sliver the face
    // does not (a half-ellipse cap grazing a cone by less than that sag).
    let exact_region = if has_curved_boundary {
        brepkit_topology::planar::face_boundary_2d(
            topo,
            plane_face,
            frame.origin(),
            frame.u_axis(),
            frame.v_axis(),
        )
        .ok()
        .flatten()
    } else {
        None
    };
    let inside_exact = |q: Point3| {
        exact_region.as_ref().and_then(|region| {
            brepkit_math::region2d::point_in_region(region, frame.project(q), tol.linear * 10.0)
        })
    };
    // With the boundary exact, the section's crossings of its curved edges
    // are found on the curves, where the inside test flips: a crossing of an
    // arc can lie in its chord's sag, past every chord, and a crossing of a
    // chord is not one of the face. Crossings of straight edges stay as the
    // polygon scan found them.
    if exact_region.is_some() {
        // A chord crossing not on a straight edge witnesses an arc crossing
        // near it; two arc crossings between neighbouring samples flip no
        // inside state, and the witness is all that shows them.
        let witnesses: Vec<f64> = crossings
            .iter()
            .copied()
            .filter(|&t| !straight.iter().any(|&seg| on_segment(eval_at(t), seg)))
            .collect();
        crossings.retain(|&t| straight.iter().any(|&seg| on_segment(eval_at(t), seg)));
        let states: Vec<(f64, bool)> = (0..=n_samples)
            .filter_map(|i| inside_exact(eval_at(sample_t(i))).map(|s| (sample_t(i), s)))
            .collect();
        for w in states.windows(2) {
            let ((mut lo, side), (mut hi, other)) = (w[0], w[1]);
            if side == other {
                continue;
            }
            for _ in 0..60 {
                let mid = f64::midpoint(lo, hi);
                match inside_exact(eval_at(mid)) {
                    Some(s) if s == side => lo = mid,
                    Some(_) => hi = mid,
                    None => {
                        // The piece the section meets here, read alone, so no
                        // probe crosses another: across it, the bracket's
                        // crossing; touching it from one side, a tangency,
                        // which leaves the state as it was, and past which
                        // the bisection goes on toward the state the region
                        // holds on the section's side of the piece. Off every
                        // piece (each trial ray grazing one), or where pieces
                        // meet, there is nothing to read it by.
                        let region = exact_region.as_ref()?;
                        let band = tol.linear * 10.0;
                        let q = frame.project(eval_at(mid));
                        let mut touched = region.iter().filter(|piece| {
                            brepkit_math::region2d::distance_to_piece(piece, q) <= band
                        });
                        let (Some(piece), None) = (touched.next(), touched.next()) else {
                            return None;
                        };
                        let (t_lo, t_hi) = (
                            raw.t_range.0.min(raw.t_range.1),
                            raw.t_range.0.max(raw.t_range.1),
                        );
                        let h = (t_hi - t_lo) * 1e-6;
                        let (a, b) = ((mid - h).max(t_lo), (mid + h).min(t_hi));
                        let speed = (eval_at(b) - eval_at(a)).length() / (b - a);
                        if !speed.is_finite() || speed <= 0.0 {
                            return None;
                        }
                        let step = tol.linear * 100.0;
                        let nudge = step / speed;
                        if mid - nudge < t_lo || mid + nudge > t_hi {
                            return None;
                        }
                        let side_at = |t: f64| piece_side(piece, frame.project(eval_at(t))).0;
                        let (before, after) = (side_at(mid - nudge), side_at(mid + nudge));
                        if before * after < 0.0 {
                            (lo, hi) = (mid, mid);
                            break;
                        }
                        if before * after <= 0.0 {
                            return None;
                        }
                        // The probe off the piece reads the whole region, so it
                        // stops halfway to any other piece, or it would read
                        // that one's side; too close to clear the touched
                        // piece's band, there is nothing to read.
                        let room = region
                            .iter()
                            .filter(|other| !std::ptr::eq(*other, piece))
                            .map(|other| brepkit_math::region2d::distance_to_piece(other, q))
                            .fold(f64::INFINITY, f64::min);
                        let reach = step.min((room - band) / 2.0);
                        if reach <= 2.0 * band {
                            return None;
                        }
                        let normal = piece_side(piece, q).1;
                        let off = q + normal * (reach * before.signum());
                        match brepkit_math::region2d::point_in_region(region, off, band) {
                            Some(s) if s == side => lo = mid,
                            Some(_) => hi = mid,
                            None => return None,
                        }
                    }
                }
            }
            let t_star = f64::midpoint(lo, hi);
            // A straight edge's crossing stays the polygon scan's own: the
            // bisection stops short of the edge, a second root beside it.
            if straight.iter().any(|&seg| on_segment(eval_at(t_star), seg)) {
                continue;
            }
            if !crossings.iter().any(|&c| (c - t_star).abs() < 1e-9) {
                crossings.push(t_star);
            }
        }
        // Each witness is answered by its own exact crossing off the straight
        // edges within a sample of it; a straight edge's crossing nearby, or
        // one curved crossing near two witnesses, leaves a crossing unfound.
        let step = (raw.t_range.1 - raw.t_range.0).abs()
            / f64::from(u32::try_from(n_samples).unwrap_or(u32::MAX));
        let mut curved: Vec<f64> = crossings
            .iter()
            .copied()
            .filter(|&t| !straight.iter().any(|&seg| on_segment(eval_at(t), seg)))
            .collect();
        for &w in &witnesses {
            let nearest = curved
                .iter()
                .enumerate()
                .filter(|&(_, &c)| (c - w).abs() <= step)
                .min_by(|a, b| (a.1 - w).abs().total_cmp(&(b.1 - w).abs()))
                .map(|(k, _)| k)?;
            curved.swap_remove(nearest);
        }
    } else if straight_crossings_only
        && !crossings
            .iter()
            .all(|&t| straight.iter().any(|&seg| on_segment(eval_at(t), seg)))
    {
        return None;
    }

    // Crossings of the PARTNER (cone) face's angular window edges. A conic
    // through a rounded corner spans past the quarter face's seam ruling onto
    // the neighbouring wall — the out-of-window half is a section of the
    // unbounded cone only, and threading it splits a phantom lens off the
    // plane face (the dovetail tongue tip). Bisect the RAW wrapped angular
    // offset to the gap edge (NOT `u_in_gap`, whose 1e-6 rad margin would
    // land the endpoint microns off the seam and mint a fresh vertex instead
    // of snapping to the EF pave vertex the seam ruling already owns).
    if let FaceExtent::Analytic {
        surface: other_surface,
        u_gap: Some(gap),
        ..
    } = ext_other
    {
        let wrap = |d: f64| -> f64 {
            let w = d.rem_euclid(std::f64::consts::TAU);
            if w > std::f64::consts::PI {
                w - std::f64::consts::TAU
            } else {
                w
            }
        };
        let angle_to = |t: f64, g: f64| -> Option<f64> {
            other_surface
                .project_point(eval_at(t))
                .map(|(u, _)| wrap(u - g))
        };
        let ang_eps = 1e-12_f64;
        for &g in &[gap.0, gap.1] {
            for i in 0..n_samples {
                let (t_lo, t_hi) = (sample_t(i), sample_t(i + 1));
                let (Some(s_lo), Some(s_hi)) = (angle_to(t_lo, g), angle_to(t_hi, g)) else {
                    continue;
                };
                // Only local edge crossings: a sign flip π away is the wrap
                // seam of the offset function, not a window-edge crossing. A
                // sample numerically ON the window edge zeroes both adjacent
                // products, defeating the sign-change test — record it as the
                // crossing itself (its companion must still be local).
                let t_star = if s_lo.abs() <= ang_eps && s_hi.abs() <= 1.0 {
                    t_lo
                } else if s_hi.abs() <= ang_eps && s_lo.abs() <= 1.0 {
                    t_hi
                } else if s_lo * s_hi > 0.0 || s_lo.abs() > 1.0 || s_hi.abs() > 1.0 {
                    continue;
                } else {
                    let (mut lo, mut hi, mut sl) = (t_lo, t_hi, s_lo);
                    for _ in 0..60 {
                        let mid = f64::midpoint(lo, hi);
                        let Some(sm) = angle_to(mid, g) else { break };
                        if sm * sl < 0.0 {
                            hi = mid;
                        } else {
                            lo = mid;
                            sl = sm;
                        }
                    }
                    f64::midpoint(lo, hi)
                };
                if !crossings.iter().any(|&c| (c - t_star).abs() < 1e-9) {
                    crossings.push(t_star);
                }
            }
        }
    }

    // Crossings of the partner face's axial `v`-range rims. The conic is
    // clipped to the plane face's boundary above and to the cone's angular
    // window, but a flank conic can also EXIT through the patch's axial
    // extent (the rim circle at v0/v1) between those — the overshoot then
    // dangles past the rim, the splitter's pendant filter removes the whole
    // section chain, and the cone cap never splits out (the A1-corner
    // doubled-dovetail nub). Bisect v(t) to the exact rim crossing so the
    // kept piece ends ON the rim. Only a cone's rims (axial, non-periodic
    // `v`) are exact.
    if partner_is_cone
        && let FaceExtent::Analytic {
            surface: other_surface,
            v0,
            v1,
            ..
        } = ext_other
    {
        let v_of =
            |t: f64| -> Option<f64> { other_surface.project_point(eval_at(t)).map(|(_, v)| v) };
        let v_eps = 1e-12_f64;
        for &vb in &[*v0, *v1] {
            for i in 0..n_samples {
                let (t_lo, t_hi) = (sample_t(i), sample_t(i + 1));
                let (Some(w_lo), Some(w_hi)) = (v_of(t_lo), v_of(t_hi)) else {
                    continue;
                };
                let (s_lo, s_hi) = (w_lo - vb, w_hi - vb);
                let t_star = if s_lo.abs() <= v_eps {
                    t_lo
                } else if s_hi.abs() <= v_eps {
                    t_hi
                } else if s_lo * s_hi > 0.0 {
                    continue;
                } else {
                    let (mut lo, mut hi, mut sl) = (t_lo, t_hi, s_lo);
                    for _ in 0..60 {
                        let mid = f64::midpoint(lo, hi);
                        let Some(sm) = v_of(mid).map(|w| w - vb) else {
                            break;
                        };
                        if sm * sl < 0.0 {
                            hi = mid;
                        } else {
                            lo = mid;
                            sl = sm;
                        }
                    }
                    f64::midpoint(lo, hi)
                };
                if !crossings.iter().any(|&c| (c - t_star).abs() < 1e-9) {
                    crossings.push(t_star);
                }
            }
        }
    }

    // Crossings of the NURBS partner's own boundary. A patch an earlier cut
    // trimmed (a strut wall ending on a band's end plane) carries a section
    // that runs on past that boundary over the rest of its surface; the
    // overhang dangles on this plane face and on the patch. Each boundary
    // edge's crossing with the plane is found exactly as the EF phase finds
    // it, so the kept piece ends on the EF vertex the edge was paved at.
    let mut snaps: Vec<(f64, Point3)> = Vec::new();
    let partner_poly = if partner_is_cone {
        None
    } else {
        nurbs_face_uv_polygon(topo, other_face, other_surf)
    };
    if let (Some(_), FaceSurface::Plane { normal, d }) = (&partner_poly, plane_surf) {
        let near_t = |x: Point3| -> Option<f64> {
            let (mut best_i, mut best_d) = (0usize, f64::INFINITY);
            for i in 0..=n_samples {
                let dist = (eval_at(sample_t(i)) - x).length();
                if dist < best_d {
                    best_d = dist;
                    best_i = i;
                }
            }
            let (mut lo, mut hi) = (
                sample_t(best_i.saturating_sub(1)),
                sample_t((best_i + 1).min(n_samples)),
            );
            for _ in 0..80 {
                let m1 = (hi - lo).madd(1.0 / 3.0, lo);
                let m2 = (hi - lo).madd(2.0 / 3.0, lo);
                if (eval_at(m1) - x).length() < (eval_at(m2) - x).length() {
                    hi = m2;
                } else {
                    lo = m1;
                }
            }
            let t = f64::midpoint(lo, hi);
            ((eval_at(t) - x).length() <= 1e-4).then_some(t)
        };
        let on_plane = |p: Point3| (normal.dot(Vec3::new(p.x(), p.y(), p.z())) - d).abs();
        let pface = topo.face(other_face).ok()?;
        for oe in topo.wire(pface.outer_wire()).ok()?.edges() {
            let edge = topo.edge(oe.edge()).ok()?;
            let sp = topo.vertex(edge.start()).ok()?.point();
            let ep = topo.vertex(edge.end()).ok()?.point();
            let (e0, e1) = edge.curve().domain_with_endpoints(sp, ep);
            // An edge lying in the plane is the section itself, not a
            // crossing of it.
            let in_plane = (0..=8).all(|k| {
                let t = (e1 - e0).madd(f64::from(k) / 8.0, e0);
                on_plane(edge.curve().evaluate_with_endpoints(t, sp, ep)) < tol.linear
            });
            if in_plane {
                continue;
            }
            for (_, x) in super::phase_ef::find_edge_plane_crossings(
                edge.curve(),
                sp,
                ep,
                e0,
                e1,
                *normal,
                *d,
                tol,
            ) {
                let Some(t) = near_t(x) else { continue };
                if t <= raw.t_range.0.min(raw.t_range.1) || t >= raw.t_range.0.max(raw.t_range.1) {
                    continue;
                }
                if !snaps.iter().any(|&(s, _)| (s - t).abs() < 1e-9) {
                    snaps.push((t, x));
                }
                if !crossings.iter().any(|&c| (c - t).abs() < 1e-9) {
                    crossings.push(t);
                }
            }
        }
    }
    // A crossing bisected against a curved boundary edge's chord sits up to
    // the chord's sag off the edge. The section lies on the partner, so it
    // meets that edge where the edge crosses the partner: the EF vertex the
    // edge was paved at, where the piece ends exactly.
    #[allow(clippy::cast_precision_loss)]
    let step = (raw.t_range.1 - raw.t_range.0).abs() / n_samples as f64;
    for t in &mut crossings {
        let p = eval_at(*t);
        if straight.iter().any(|&seg| on_segment(p, seg)) {
            continue;
        }
        if let Some((s, x)) = junctions.crossing_on_curve(
            plane_face,
            other_face,
            raw,
            *t,
            step,
            JunctionRegistry::ADOPT_MAX,
        ) {
            *t = s;
            if !snaps.iter().any(|&(q, _)| (q - s).abs() < 1e-9) {
                snaps.push((s, x));
            }
        }
    }
    // A section riding the partner's boundary keeps a midpoint within the
    // sampled polygon's chord sag of it.
    let partner_band = partner_poly.as_ref().map_or(0.0, |(poly, sag)| {
        sag.madd(2.0, crate::builder::classify_2d::boundary_eps(poly))
    });
    let inside_partner = |p: Point3| -> bool {
        match &partner_poly {
            Some((poly, _)) => other_surf.project_point(p).is_none_or(|(u, v)| {
                let q = Point2::new(u, v);
                point_in_polygon_2d(q, poly)
                    || crate::builder::classify_2d::distance_to_polygon_boundary(q, poly)
                        <= partner_band
            }),
            None => true,
        }
    };
    let at = |t: f64| -> Point3 {
        snaps
            .iter()
            .find(|&&(s, _)| (s - t).abs() < 1e-9)
            .map_or_else(|| eval_at(t), |&(_, x)| x)
    };

    // Whole curve inside (or outside) the face: no crossings — keep or drop
    // by a single interior test; deferring (None) would hand the generic
    // sample-clip a curve this path has already proven in-plane, so decide
    // here for consistency.
    let inside_face = |uv: Point2| -> bool {
        point_in_polygon_2d(uv, poly) && !holes.iter().any(|h| point_in_polygon_2d(uv, h))
    };
    let mut ts: Vec<f64> = Vec::with_capacity(crossings.len() + 2);
    ts.push(raw.t_range.0);
    crossings.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    ts.extend(crossings);
    ts.push(raw.t_range.1);
    ts.dedup_by(|x, y| (*x - *y).abs() < 1e-9);

    // The sampled polygon runs along each curved edge's 16 chords, so where
    // an edge bows into the face the polygon holds a sliver the face does
    // not, and a piece passing through it crosses the edge but no chord. A
    // piece entering that sliver declines like one straying out of the
    // polygon.
    let seg_dist = |q: Point3, a: Point3, b: Point3| {
        let ab = b - a;
        let len2 = ab.dot(ab);
        let w = if len2 > 0.0 {
            ((q - a).dot(ab) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (q - (a + ab * w)).length()
    };
    let mut curved_bands: Vec<(Vec<Point3>, f64)> = Vec::new();
    if has_curved_boundary {
        const CHORDS: u32 = 16;
        const PER_CHORD: u32 = 8;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wid).ok()?.edges() {
                let edge = topo.edge(oe.edge()).ok()?;
                if matches!(edge.curve(), EdgeCurve::Line) {
                    continue;
                }
                let (sp, ep) = (
                    topo.vertex(edge.start()).ok()?.point(),
                    topo.vertex(edge.end()).ok()?.point(),
                );
                let (d0, d1) = edge.curve().domain_with_endpoints(sp, ep);
                let pts: Vec<Point3> = (0..=CHORDS * PER_CHORD)
                    .map(|k| {
                        let f = f64::from(k) / f64::from(CHORDS * PER_CHORD);
                        edge.curve()
                            .evaluate_with_endpoints((d1 - d0).madd(f, d0), sp, ep)
                    })
                    .collect();
                let sag = pts
                    .chunks(PER_CHORD as usize)
                    .zip(
                        pts.iter()
                            .skip(PER_CHORD as usize)
                            .step_by(PER_CHORD as usize),
                    )
                    .map(|(chunk, &b)| {
                        let a = chunk[0];
                        chunk
                            .iter()
                            .map(|&q| seg_dist(q, a, b))
                            .fold(0.0_f64, f64::max)
                    })
                    .fold(0.0_f64, f64::max);
                curved_bands.push((pts, sag + 10.0 * tol.linear));
            }
        }
    }
    let near_curved_edge = |q: Point3| {
        curved_bands
            .iter()
            .any(|(pts, band)| pts.windows(2).any(|w| seg_dist(q, w[0], w[1]) <= *band))
    };
    // The face's wires with each curved edge sampled densely, in traversal
    // order: near a curved edge, a point is read against these rather than
    // the 16 chords, so a section running close inside the edge keeps its
    // trim and only one crossing into the sliver declines.
    let mut dense_loops: Vec<Vec<Point2>> = Vec::new();
    if has_curved_boundary {
        const DENSE: u32 = 512;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let mut loop_uv = Vec::new();
            for oe in topo.wire(wid).ok()?.edges() {
                let edge = topo.edge(oe.edge()).ok()?;
                let (sp, ep) = (
                    topo.vertex(edge.start()).ok()?.point(),
                    topo.vertex(edge.end()).ok()?.point(),
                );
                if matches!(edge.curve(), EdgeCurve::Line) {
                    loop_uv.push(frame.project(if oe.is_forward() { sp } else { ep }));
                    continue;
                }
                let (d0, d1) = edge.curve().domain_with_endpoints(sp, ep);
                for k in 0..DENSE {
                    let f = f64::from(k) / f64::from(DENSE);
                    let f = if oe.is_forward() { f } else { 1.0 - f };
                    loop_uv.push(frame.project(edge.curve().evaluate_with_endpoints(
                        (d1 - d0).madd(f, d0),
                        sp,
                        ep,
                    )));
                }
            }
            dense_loops.push(loop_uv);
        }
    }
    let inside_dense = |q: Point3| {
        let uv = frame.project(q);
        dense_loops.split_first().is_none_or(|(outer, holes)| {
            point_in_polygon_2d(uv, outer) && !holes.iter().any(|h| point_in_polygon_2d(uv, h))
        })
    };
    let mut pieces = Vec::new();
    for w in ts.windows(2) {
        let (t0, t1) = (w[0], w[1]);
        let span_len = {
            let (p0, p1) = (eval_at(t0), eval_at(t1));
            (p1 - p0).length()
        };
        if span_len < tol.linear {
            continue;
        }
        let t_mid = f64::midpoint(t0, t1);
        let p_mid = eval_at(t_mid);
        let mid_inside = inside_exact(p_mid).unwrap_or_else(|| inside_face(frame.project(p_mid)));
        if !mid_inside || (partner_is_cone && !ext_other.contains(p_mid)) || !inside_partner(p_mid)
        {
            continue;
        }
        let (p0, p1) = (at(t0), at(t1));
        let sub_pts: Vec<Point3> = (0..=8)
            .map(|k| eval_at(t0 + (t1 - t0) * (f64::from(k) / 8.0)))
            .collect();
        // With curved boundary edges present, a kept piece must stay inside
        // the face along its whole span: exact crossings were only computed
        // against straight segments, so a piece straying out mid-span would
        // have needed a crossing against a curved edge. It is read against
        // the curves where the face has them exactly, else against the
        // sampled polygon, where the chord is not the real boundary. Decline
        // the whole call (the pre-relaxation behavior) rather than emit it.
        if exact_region.is_some() {
            if (1..32).any(|k| {
                inside_exact(eval_at(t0 + (t1 - t0) * (f64::from(k) / 32.0))) == Some(false)
            }) {
                return None;
            }
        } else {
            if has_curved_boundary
                && sub_pts[1..8]
                    .iter()
                    .any(|p| !inside_face(frame.project(*p)))
            {
                return None;
            }
            if (1..32).any(|k| {
                let q = eval_at(t0 + (t1 - t0) * (f64::from(k) / 32.0));
                near_curved_edge(q) && !inside_dense(q)
            }) {
                return None;
            }
        }
        let bbox = Aabb3::try_from_points(sub_pts)?;
        // Trim the stored NURBS geometry to the kept span. Downstream
        // consumers normalize over `domain_with_endpoints`, which for a NURBS
        // is the FULL knot domain regardless of endpoints — an untrimmed
        // piece would pcurve-fit, UV-project, and tessellate the WHOLE
        // marched conic (garbage UV endpoints on the cone face, a corrupt
        // refit pcurve on the plane face). `curve_split` preserves the
        // parameterization, so `t_range` stays `(t0, t1)` and the trimmed
        // curve's knot domain IS that span. A failed split (numerical, near a
        // knot) must NOT fall back to the untrimmed curve — that is exactly
        // the corrupt state described above — so defer the WHOLE curve to the
        // generic sample-clip instead.
        // A piece whose two ends lie on one straight edge of the face shares
        // both endpoints with that edge's piece between them (a co-endpoint
        // lens), which `merge_duplicate_edges` folds into one edge. Split it
        // at its middle, the sanctioned splitter-side resolution.
        let lens = matches!(raw.curve, EdgeCurve::NurbsCurve(_))
            && straight
                .iter()
                .any(|&seg| on_segment(p0, seg) && on_segment(p1, seg));
        let spans = if lens {
            let tm = f64::midpoint(t0, t1);
            vec![(t0, tm, p0, eval_at(tm)), (tm, t1, eval_at(tm), p1)]
        } else {
            vec![(t0, t1, p0, p1)]
        };
        for (s0, s1, q0, q1) in spans {
            let piece_curve = match &raw.curve {
                EdgeCurve::NurbsCurve(n) => EdgeCurve::NurbsCurve(trim_nurbs_to_span(n, s0, s1)?),
                other => other.clone(),
            };
            let bbox = if lens {
                Aabb3::try_from_points(
                    (0..=8).map(|k| eval_at(s0 + (s1 - s0) * (f64::from(k) / 8.0))),
                )?
            } else {
                bbox
            };
            pieces.push(RawCurve {
                curve: piece_curve,
                bbox: bbox.expanded(tol.linear),
                t_range: (s0, s1),
                p_start: q0,
                p_end: q1,
            });
        }
    }
    Some(pieces)
}

/// A NURBS face's outer boundary sampled into its surface's `(u, v)`, with the
/// largest distance between the boundary and the polygon's chords (measured at
/// each chord's mid-parameter), or `None` for a face with holes or a boundary
/// point the surface cannot project.
fn nurbs_face_uv_polygon(
    topo: &Topology,
    face_id: FaceId,
    surface: &FaceSurface,
) -> Option<(Vec<brepkit_math::vec::Point2>, f64)> {
    if !matches!(surface, FaceSurface::Nurbs(_)) {
        return None;
    }
    let (poly, sag) = outer_wire_uv_polygon(topo, face_id, surface, None)?;
    // A boundary that crosses a closed surface's seam jumps across the
    // parameter domain and is no polygon in (u, v).
    let FaceSurface::Nurbs(n) = surface else {
        return None;
    };
    let ((u0, u1), (v0, v1)) = (n.domain_u(), n.domain_v());
    let seamless = poly.iter().zip(poly.iter().cycle().skip(1)).all(|(a, b)| {
        (a.x() - b.x()).abs() < 0.5 * (u1 - u0) && (a.y() - b.y()).abs() < 0.5 * (v1 - v0)
    });
    (poly.len() >= 3 && seamless).then_some((poly, sag))
}

/// A partial cylinder or cone band's boundary in `(u, v)`, outer polygon,
/// largest sag and hole polygons, `u` read from `u_base` (inside the angle
/// the band leaves out) round a turn, when that boundary is no rectangle: an
/// earlier cut's notch in a corner cylinder's edge, or a strut's window
/// through it, leaves its `v` window and angular gap whole while points in
/// the notch or window are off the face.
#[allow(clippy::type_complexity)]
fn lateral_face_uv_polygon(
    topo: &Topology,
    face_id: FaceId,
    surface: &FaceSurface,
    u_base: f64,
) -> Option<(
    Vec<brepkit_math::vec::Point2>,
    f64,
    Vec<Vec<brepkit_math::vec::Point2>>,
)> {
    if !matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) {
        return None;
    }
    let face = topo.face(face_id).ok()?;
    let (poly, mut sag) = wire_uv_polygon(topo, face.outer_wire(), surface, Some(u_base))?;
    let mut holes = Vec::new();
    for &w in face.inner_wires() {
        let (hole, hole_sag) = wire_uv_polygon(topo, w, surface, Some(u_base))?;
        sag = sag.max(hole_sag);
        holes.push(hole);
    }
    let (mut lo, mut hi) = (
        brepkit_math::vec::Point2::new(f64::INFINITY, f64::INFINITY),
        brepkit_math::vec::Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
    );
    for p in &poly {
        lo = brepkit_math::vec::Point2::new(lo.x().min(p.x()), lo.y().min(p.y()));
        hi = brepkit_math::vec::Point2::new(hi.x().max(p.x()), hi.y().max(p.y()));
    }
    let area = poly
        .iter()
        .zip(poly.iter().cycle().skip(1))
        .map(|(a, b)| a.x().madd(b.y(), -(b.x() * a.y())))
        .sum::<f64>()
        .abs()
        * 0.5;
    let rect = (hi.x() - lo.x()) * (hi.y() - lo.y());
    (poly.len() >= 3 && (!holes.is_empty() || area < rect * (1.0 - 1e-6)))
        .then_some((poly, sag, holes))
}

/// A whole cylinder or cone band's holes in `(u, v)` (a window cut through
/// a tube's wall). Each hole's `u` is read round a turn from half a turn
/// before its own middle, so a hole across the surface's seam stays one
/// polygon. A wire that winds the axis bounds no polygon and is left out.
fn whole_band_uv_holes(topo: &Topology, face_id: FaceId, surface: &FaceSurface) -> Vec<UvHole> {
    use std::f64::consts::{PI, TAU};
    if !matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) {
        return Vec::new();
    }
    let Ok(face) = topo.face(face_id) else {
        return Vec::new();
    };
    let step = |from: f64, to: f64| from + (to - from + PI).rem_euclid(TAU) - PI;
    face.inner_wires()
        .iter()
        .filter_map(|&w| {
            let (raw, _) = wire_uv_polygon(topo, w, surface, None)?;
            let first = raw.first()?.x();
            let (mut lo, mut hi, mut at) = (first, first, first);
            for p in &raw[1..] {
                at = step(at, p.x());
                lo = lo.min(at);
                hi = hi.max(at);
            }
            if (step(at, first) - first).abs() > PI || hi - lo >= TAU {
                return None;
            }
            let base = 0.5f64.madd(lo + hi, -PI);
            let (poly, sag) = wire_uv_polygon(topo, w, surface, Some(base))?;
            Some(UvHole {
                poly,
                base: Some(base),
                band: 2.0f64.madd(sag, 1e-7),
            })
        })
        .collect()
}

/// A face's outer wire sampled into its surface's `(u, v)` with the chords'
/// largest sag, `u` taken round a turn from `u_base` when one is given, or
/// `None` for a face with holes.
fn outer_wire_uv_polygon(
    topo: &Topology,
    face_id: FaceId,
    surface: &FaceSurface,
    u_base: Option<f64>,
) -> Option<(Vec<brepkit_math::vec::Point2>, f64)> {
    let face = topo.face(face_id).ok()?;
    if !face.inner_wires().is_empty() {
        return None;
    }
    wire_uv_polygon(topo, face.outer_wire(), surface, u_base)
}

/// A wire sampled into a surface's `(u, v)` with the chords' largest sag,
/// `u` taken round a turn from `u_base` when one is given.
fn wire_uv_polygon(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
    surface: &FaceSurface,
    u_base: Option<f64>,
) -> Option<(Vec<brepkit_math::vec::Point2>, f64)> {
    let mut poly = Vec::new();
    let mut sag: f64 = 0.0;
    for oe in topo.wire(wire_id).ok()?.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let sp = topo.vertex(edge.start()).ok()?.point();
        let ep = topo.vertex(edge.end()).ok()?.point();
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        // Every edge is sampled: a straight edge need not be straight in
        // (u, v), and the seam test below reads the steps between samples.
        // Odd samples sit at the chords' mid-parameters and measure the sag.
        let n = 32;
        // A whole-curve NURBS edge stored against its curve still reports
        // the curve's own domain, so `t0` can sit at the edge's end: orient
        // the samples by the wire's start vertex instead.
        #[allow(clippy::cast_precision_loss)]
        let mut pts: Vec<Point3> = (0..=n)
            .map(|k| {
                let f = k as f64 / n as f64;
                edge.curve()
                    .evaluate_with_endpoints((t1 - t0).madd(f, t0), sp, ep)
            })
            .collect();
        let start = if oe.is_forward() { sp } else { ep };
        if (pts[0] - start).length() > (pts[n] - start).length() {
            pts.reverse();
        }
        let mut last = None;
        let uv: Vec<brepkit_math::vec::Point2> = pts
            .iter()
            .map(|p| {
                crate::classifier::project_following(surface, *p, &mut last)
                    .map(|(u, v)| brepkit_math::vec::Point2::new(rebase_u(u, u_base), v))
            })
            .collect::<Option<_>>()?;
        for k in (0..n).step_by(2) {
            let (a, m, b) = (uv[k], uv[k + 1], uv[k + 2]);
            sag = sag.max(crate::builder::classify_2d::distance_to_polygon_boundary(
                m,
                &[a, b],
            ));
            poly.push(a);
        }
    }
    Some((poly, sag))
}

/// `u` read round a turn from `base`, or as projected without one.
fn rebase_u(u: f64, base: Option<f64>) -> f64 {
    base.map_or(u, |b| b + (u - b).rem_euclid(std::f64::consts::TAU))
}

/// Extract the `[t0, t1]` sub-curve of a NURBS curve, preserving the original
/// parameterization (the result's knot domain is exactly `[t0, t1]`).
pub(super) fn trim_nurbs_to_span(
    n: &brepkit_math::nurbs::curve::NurbsCurve,
    t0: f64,
    t1: f64,
) -> Option<brepkit_math::nurbs::curve::NurbsCurve> {
    use brepkit_math::nurbs::knot_ops::curve_split;
    use brepkit_math::traits::ParametricCurve;
    let (d0, d1) = ParametricCurve::domain(n);
    let eps = (d1 - d0).abs() * 1e-9;
    let mut cur = n.clone();
    if t1 < d1 - eps {
        cur = curve_split(&cur, t1).ok()?.0;
    }
    if t0 > d0 + eps {
        cur = curve_split(&cur, t0).ok()?.1;
    }
    Some(cur)
}

/// Longest contiguous run of `true` in `inb` (samples `0..=N`). For a closed
/// curve (sample `N` == sample `0`) the run may wrap across the seam, so the
/// search walks the circular sequence and the returned `b1` may exceed `N`
/// (the caller maps it back through the curve's periodic parameterization). A
/// run covering every distinct sample returns the whole span `(0, N)`.
/// Every maximal contiguous in-both run of a sampled curve, in the same
/// index convention as [`longest_inboth_run`] (for a closed curve a run may
/// wrap: its end index exceeds the sample count and maps back periodically).
fn all_inboth_runs(inb: &[bool], closed: bool) -> Vec<(usize, usize)> {
    let n = inb.len();
    if n == 0 {
        return Vec::new();
    }
    if !closed || n < 2 {
        let mut runs = Vec::new();
        let mut start: Option<usize> = None;
        for (i, &v) in inb.iter().enumerate() {
            match (v, start) {
                (true, None) => start = Some(i),
                (false, Some(s)) => {
                    runs.push((s, i - 1));
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            runs.push((s, n - 1));
        }
        return runs;
    }
    // Closed: distinct samples are 0..m (sample m duplicates sample 0). Scan
    // two periods so a seam-wrapping run appears once, starting at its true
    // beginning; runs beginning in the second period are duplicates, and a
    // run beginning at index 0 while `inb[m-1]` is true is the TAIL of the
    // wrapping run — emitting it too would duplicate that window.
    let m = n - 1;
    if inb[..m].iter().all(|&v| v) {
        return vec![(0, m)];
    }
    let wraps = inb[0] && inb[m - 1];
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for k in 0..2 * m {
        if inb[k % m] {
            start.get_or_insert(k);
        } else if let Some(s) = start.take()
            && s < m
            && !(s == 0 && wraps)
        {
            runs.push((s, k - 1));
        }
    }
    if let Some(s) = start
        && s < m
        && !(s == 0 && wraps)
    {
        runs.push((s, 2 * m - 1));
    }
    runs
}

fn longest_inboth_run(inb: &[bool], closed: bool) -> (usize, usize) {
    // A lone in-both sample is a run too: a section whose only sample on
    // both faces is its last (a cylinder's circle reaching a cone's rim
    // just inside the cylinder's quarter) is otherwise read as no run.
    let n = inb.len();
    if !closed || n < 2 {
        let mut best: Option<(usize, usize)> = None;
        let mut start: Option<usize> = None;
        for (i, &v) in inb.iter().enumerate() {
            if v {
                let s = *start.get_or_insert(i);
                if best.is_none_or(|(b0, b1)| i - s > b1 - b0) {
                    best = Some((s, i));
                }
            } else {
                start = None;
            }
        }
        return best.unwrap_or((0, 0));
    }
    // Closed: distinct samples are 0..m (sample m duplicates sample 0).
    let m = n - 1;
    let mut best: Option<(usize, usize)> = None;
    let mut start: Option<usize> = None;
    for k in 0..2 * m {
        if inb[k % m] {
            let s = *start.get_or_insert(k);
            if k - s >= m {
                return (0, m); // whole curve in-both
            }
            if best.is_none_or(|(b0, b1)| k - s > b1 - b0) {
                best = Some((s, k));
            }
        } else {
            start = None;
        }
    }
    best.unwrap_or((0, 0))
}

/// Compute AABB for a face by sampling its boundary edges.
fn compute_face_bbox(topo: &Topology, face_id: FaceId, tol: Tolerance) -> Result<Aabb3, AlgoError> {
    let edges = brepkit_topology::explorer::face_edges(topo, face_id)?;
    let mut points = Vec::new();

    for eid in edges {
        let edge = topo.edge(eid)?;
        let start_pos = topo.vertex(edge.start())?.point();
        let end_pos = topo.vertex(edge.end())?.point();
        let (t0, t1) = edge.curve().domain_with_endpoints(start_pos, end_pos);

        // A sampled arc can miss its own extreme by the sagitta between two
        // samples, enough to drop a section along the face's silhouette (a
        // wall's ruling at its widest).
        let arc = match edge.curve() {
            EdgeCurve::Circle(c) => Some(c.arc_aabb(t0, t1)),
            EdgeCurve::Ellipse(e) => Some(e.arc_aabb(t0, t1)),
            EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => None,
        };
        if let Some(b) = arc {
            points.extend([b.min, b.max]);
            continue;
        }
        let n: usize = 8;
        for i in 0..=n {
            let t = t0 + (t1 - t0) * (i as f64 / n as f64);
            let pt = edge.curve().evaluate_with_endpoints(t, start_pos, end_pos);
            points.push(pt);
        }
    }

    // A sphere, torus or NURBS face bulges beyond its boundary edges (a hemisphere's
    // only boundary is its equatorial circle; a full torus's are two degenerate
    // seam points), so the boundary-sampled bbox underestimates the true extent
    // and the broad-phase would wrongly reject genuinely intersecting pairs.
    // Recover the missing extent from the surface, kept as tight as possible so
    // the box stays a sound superset without admitting unrelated geometry.
    let surface_bbox = match topo.face(face_id)?.surface() {
        // Bound to the hemisphere the face occupies (pole side from the boundary
        // winding) — the full-sphere box would let one hemisphere admit the
        // other's sections. Ambiguous winding falls back to the full sphere.
        FaceSurface::Sphere(s) => Some(match sphere_region_axis(topo, face_id, s.center(), tol) {
            Some(axis) => s.aabb_region(axis),
            None => s.aabb(),
        }),
        // Only a full, untrimmed torus needs the surface box — its boundary is
        // the degenerate fundamental-polygon seam, which collapses to a point. A
        // trimmed torus patch is bounded by its real edges; widening it to the
        // whole torus would admit geometry on omitted angular bands.
        FaceSurface::Torus(t) if face_boundary_all_degenerate(topo, face_id, tol)? => {
            Some(t.aabb())
        }
        // A band of a ring bulges past its edges too: the tube's outer side
        // between two latitudes, whose boundary reaches the outer equator
        // only along the seam.
        FaceSurface::Torus(t) => torus_patch_box(topo, face_id, t).or_else(|| Some(t.aabb())),
        // A NURBS face can bulge far past its boundary (a lofted wall
        // between its two rims); its control net bounds it.
        FaceSurface::Nurbs(n) => {
            super::helpers::weights_bound(face_id, n)?;
            Some(n.aabb())
        }
        // A cone's tip rises past the wire round its base.
        FaceSurface::Cone(_) => super::helpers::analytic_face_box(topo, face_id, tol)?,
        FaceSurface::Plane { .. } | FaceSurface::Cylinder(_) => None,
    };

    let bounds = match (points.is_empty(), surface_bbox) {
        (false, Some(sb)) => Aabb3::from_points(points).union(sb),
        (false, None) => Aabb3::from_points(points),
        (true, Some(sb)) => sb,
        // Degenerate face with no edges and no surface box -- zero-volume box.
        (true, None) => Aabb3 {
            min: Point3::new(0.0, 0.0, 0.0),
            max: Point3::new(0.0, 0.0, 0.0),
        },
    };
    Ok(bounds)
}

/// The box of a ring torus face over the ring and tube angles its outer wire
/// can reach. Holes take material away, so the outer wire alone bounds the
/// face's angles: in each angle, the face spans the turn less the widest arc
/// the wire leaves out. That arc is left out only where the wire bounds a
/// disc in the surface cut across it, and the face is that disc
/// (`wire_bounds_the_face_off`): a whole ring's outer wire runs along its
/// seams, and the arcs between its seam points are the face's. Both read the
/// wire's edges exactly (`torus_edge_reach`); a wire with an edge that does
/// not read so takes the whole torus's box. `None` on a horn or spindle
/// torus where an edge ends on the far sheet, past the axis, whose points do
/// not project to their own angles; a face whose edges end on the near sheet
/// (the round of a rim wider than half the rim) reads as a ring's does.
pub(super) fn torus_patch_box(
    topo: &Topology,
    face_id: FaceId,
    torus: &brepkit_math::surfaces::ToroidalSurface,
) -> Option<Aabb3> {
    use std::f64::consts::TAU;
    let folds = torus.major_radius() <= torus.minor_radius();
    let near = Tolerance::new().linear * torus.minor_radius().max(1.0);
    let on_near_sheet = |p: Point3| {
        let (u, v) = torus.project_point(p);
        (torus.evaluate(u, v) - p).length() <= near
    };
    let face = topo.face(face_id).ok()?;
    let (mut ring, mut tube, mut steps) = (Vec::new(), Vec::new(), Vec::new());
    let mut first: Option<(f64, f64)> = None;
    for oe in topo.wire(face.outer_wire()).ok()?.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let ends = (
            topo.vertex(edge.start()).ok()?.point(),
            topo.vertex(edge.end()).ok()?.point(),
        );
        if folds && !(on_near_sheet(ends.0) && on_near_sheet(ends.1)) {
            return None;
        }
        let Some(reach) = torus_edge_reach(torus, edge.curve(), ends, oe.is_forward()) else {
            return Some(torus.aabb());
        };
        first.get_or_insert_with(|| {
            torus.project_point(if oe.is_forward() { ends.0 } else { ends.1 })
        });
        steps.push(reach.step);
        ring.push(reach.ring);
        tube.push(reach.tube);
    }
    let first = first?;
    let whole = (0.0, TAU);
    let span = |arcs: &[(f64, f64)], along_ring: bool| {
        turn_left_by(arcs)
            .filter(|&kept| wire_bounds_the_face_off(torus, first, &steps, kept, along_ring))
            .unwrap_or(whole)
    };
    Some(torus.patch_aabb(span(&ring, true), span(&tube, false)))
}

/// A circle on a torus along one of its angles: about the axis (its ring
/// angle runs and its tube angle stays at `fixed`), or round the tube in a
/// half-plane through the axis (its tube angle runs and its ring angle stays
/// at `fixed`). `along` says whether that angle grows with the circle's own.
struct IsoCircle {
    about_axis: bool,
    fixed: f64,
    along: bool,
}

/// The circle `c` as an [`IsoCircle`] of `torus`, or `None`.
fn iso_circle(
    torus: &brepkit_math::surfaces::ToroidalSurface,
    c: &brepkit_math::curves::Circle3D,
) -> Option<IsoCircle> {
    let (centre, major, minor) = (torus.center(), torus.major_radius(), torus.minor_radius());
    let (x, y, z) = (torus.x_axis(), torus.y_axis(), torus.z_axis());
    let tol = Tolerance::new().linear * major.max(1.0);
    let to_centre = c.center() - centre;
    let height = to_centre.dot(z);
    let radial = to_centre - z * height;
    let turns = c.u_axis().cross(c.v_axis());
    if c.normal().cross(z).length() <= 1e-12 && radial.length() <= tol {
        return Some(IsoCircle {
            about_axis: true,
            fixed: height.atan2(c.radius() - major),
            along: turns.dot(x.cross(y)) > 0.0,
        });
    }
    let out = radial.normalize().ok()?;
    (height.abs() <= tol
        && (radial.length() - major).abs() <= tol
        && (c.radius() - minor).abs() <= tol
        && c.normal().cross(out.cross(z)).length() <= 1e-12)
        .then(|| IsoCircle {
            about_axis: false,
            fixed: radial.dot(y).atan2(radial.dot(x)),
            along: turns.dot(out.cross(z)) > 0.0,
        })
}

/// How an edge of a torus, `curve` between `ends`, runs in the ring and
/// tube angles the way a wire runs it (`forward` from its start vertex to
/// its end vertex): the step it takes in each, and the arc of each it
/// covers (its first angle and its length).
struct EdgeReach {
    step: (f64, f64),
    ring: (f64, f64),
    tube: (f64, f64),
}

/// The [`EdgeReach`] of an edge of a torus where it is exact: a seam
/// placeholder, a line from a point to itself, takes no step and covers its
/// point, and an [`IsoCircle`] runs its arc along its angle and holds the
/// other. `None` for any other edge.
fn torus_edge_reach(
    torus: &brepkit_math::surfaces::ToroidalSurface,
    curve: &EdgeCurve,
    (start, end): (Point3, Point3),
    forward: bool,
) -> Option<EdgeReach> {
    match curve {
        EdgeCurve::Line => ((start - end).length() <= 1e-9).then(|| {
            let (u, v) = torus.project_point(start);
            EdgeReach {
                step: (0.0, 0.0),
                ring: (u, 0.0),
                tube: (v, 0.0),
            }
        }),
        EdgeCurve::Circle(c) => {
            let iso = iso_circle(torus, c)?;
            let (a, b) = curve.domain_with_endpoints(start, end);
            let (t0, span) = (a.min(b), (b - a).abs());
            let (u, v) = torus.project_point(c.evaluate(t0));
            let first = if iso.about_axis { u } else { v };
            let run = (if iso.along { first } else { first - span }, span);
            let still = (iso.fixed, 0.0);
            let step = if iso.along == forward { span } else { -span };
            Some(if iso.about_axis {
                EdgeReach {
                    step: (step, 0.0),
                    ring: run,
                    tube: still,
                }
            } else {
                EdgeReach {
                    step: (0.0, step),
                    ring: still,
                    tube: run,
                }
            })
        }
        EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => None,
    }
}

/// Whether the face an outer wire bounds keeps out of the arc of one angle
/// the wire leaves out: of the ring angle `along_ring`, else of the tube
/// angle. `kept` is the arc the wire spans, its first angle and its last.
/// The wire runs from `first` (its ring and tube angles) by exact `steps`
/// (`torus_edge_reach`), a polygon in `(u, v)`. Cut across the arc left out,
/// the surface is a band in which the other angle runs round, and the wire
/// must wind round neither angle: it then bounds a disc of the band. An
/// outer wire runs counterclockwise about the surface's normal, so the face
/// is that disc, clear of the arc left out, where the polygon's area has
/// the sign of the turn from `∂u` to `∂v` about that normal; otherwise the
/// face is the rest of the surface.
fn wire_bounds_the_face_off(
    torus: &brepkit_math::surfaces::ToroidalSurface,
    first: (f64, f64),
    steps: &[(f64, f64)],
    kept: (f64, f64),
    along_ring: bool,
) -> bool {
    use std::f64::consts::TAU;
    let span = kept.1 - kept.0;
    let mut corners = Vec::with_capacity(steps.len() + 1);
    let mut at = first;
    corners.push(at);
    for &(du, dv) in steps {
        at = (at.0 + du, at.1 + dv);
        corners.push(at);
    }
    let (net_u, net_v) = (at.0 - first.0, at.1 - first.1);
    if net_u.abs() > 1e-9 || net_v.abs() > 1e-9 {
        return false;
    }
    let inside = corners.iter().all(|&(u, v)| {
        let cut = if along_ring { u } else { v };
        let across = (cut - kept.0).rem_euclid(TAU);
        across <= span + 1e-9 || across >= TAU - 1e-9
    });
    let area: f64 = corners
        .windows(2)
        .map(|w| w[0].0.madd(w[1].1, -w[1].0 * w[0].1))
        .sum::<f64>()
        * 0.5;
    let turn = torus.x_axis().cross(torus.y_axis()).dot(torus.z_axis());
    inside && area * turn > 1e-9 * TAU * TAU
}

/// The arc of a turn that `arcs` (each its first angle and its length)
/// leave out at their widest gap, as the arc that is left: its first angle
/// and its last, after the first by less than a turn. `None` when the arcs
/// leave no gap.
fn turn_left_by(arcs: &[(f64, f64)]) -> Option<(f64, f64)> {
    use std::f64::consts::TAU;
    if arcs.is_empty() || arcs.iter().any(|&(_, len)| len >= TAU) {
        return None;
    }
    // Each arc from its first angle in the first turn; one that runs past
    // the turn's end also from a turn back, so its end covers the start.
    let mut spans: Vec<(f64, f64)> = Vec::with_capacity(2 * arcs.len());
    for &(first, len) in arcs {
        let lo = first.rem_euclid(TAU);
        spans.push((lo, lo + len));
        if lo + len > TAU {
            spans.push((lo - TAU, lo + len - TAU));
        }
    }
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut covered: Vec<(f64, f64)> = Vec::new();
    for (lo, hi) in spans {
        let (lo, hi) = (lo.max(0.0), hi.min(TAU));
        if hi < lo {
            continue;
        }
        match covered.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => covered.push((lo, hi)),
        }
    }
    let wrap = covered.first()?.0 + TAU;
    let mut widest: Option<(f64, f64)> = None;
    for (i, &(_, hi)) in covered.iter().enumerate() {
        let next = covered.get(i + 1).map_or(wrap, |c| c.0);
        if next - hi > widest.map_or(1e-9, |(lo, up)| up - lo) {
            widest = Some((hi, next));
        }
    }
    let (gap_lo, gap_hi) = widest?;
    let shift = if gap_hi >= TAU { TAU } else { 0.0 };
    Some((gap_hi - shift, gap_lo + TAU - shift))
}

/// Pole-side axis of a spherical face, from its boundary winding: the summed
/// `(midpoint − center) × chord` over the outer wire points from the sphere
/// center into the face's hemisphere, reversed faces included: their wire
/// still runs about the sphere's outward normal. Returns `None` when the wire
/// is degenerate or near-planar through the center, so the side is
/// ambiguous, and when the wire does not lie on the side the axis points
/// to, so the face reaches past that hemisphere. Shared by the broad-phase
/// AABB and the section in-both filter so the two stay consistent.
fn sphere_region_axis(
    topo: &Topology,
    face_id: FaceId,
    center: Point3,
    tol: Tolerance,
) -> Option<Vec3> {
    let face = topo.face(face_id).ok()?;
    let wire = topo.wire(face.outer_wire()).ok()?;
    // Sample the outer wire into an oriented closed polyline. Endpoint-only
    // sampling fails for a boundary built from a single closed `Circle` edge
    // (start == end, so every chord is zero); sampling along each edge recovers
    // the loop shape so the winding below still yields the pole-side axis.
    let mut pts: Vec<Point3> = Vec::new();
    for oe in wire.edges() {
        let Ok(edge) = topo.edge(oe.edge()) else {
            continue;
        };
        let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
            continue;
        };
        let (sp, ep) = (sv.point(), ev.point());
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        // Sample in the edge's natural direction (omit the endpoint — it is the
        // next edge's start), then flip for a reversed orientation.
        let n = 8;
        let mut edge_pts: Vec<Point3> = (0..n)
            .map(|i| {
                let t = t0 + (t1 - t0) * (f64::from(i) / f64::from(n));
                edge.curve().evaluate_with_endpoints(t, sp, ep)
            })
            .collect();
        if !oe.is_forward() {
            edge_pts.reverse();
        }
        pts.append(&mut edge_pts);
    }
    if pts.len() < 3 {
        return None;
    }
    // Summed (midpoint − center) × chord around the closed loop ≈ 2·(area
    // vector): its direction is the face's outward pole axis. The cross
    // products have units of length^2, so the degeneracy threshold is derived
    // from the input magnitudes: `scale` sums each term's bound
    // (|mid − center| · |chord|); a near-planar-through-center loop
    // (ambiguous side) leaves `axis` small relative to it.
    let mut axis = Vec3::new(0.0, 0.0, 0.0);
    let mut scale = 0.0;
    let count = pts.len();
    for i in 0..count {
        let a = pts[i];
        let b = pts[(i + 1) % count];
        let mid = a + (b - a) * 0.5;
        let radial = mid - center;
        let chord = b - a;
        scale += radial.length() * chord.length();
        axis += radial.cross(chord);
    }
    let len = axis.length();
    if scale < tol.linear * tol.linear || len < scale * tol.linear {
        return None;
    }
    let axis = axis * (1.0 / len);
    // The wire runs round the side of the face, which lies in the half-ball
    // the axis points into only where the whole wire does: the wire of a ball
    // less a small cap runs round the cap, and the face holds both sides.
    let lowest = lowest_along_wire(topo, face.outer_wire(), center, axis)?;
    (lowest >= -10.0 * tol.linear).then_some(axis)
}

/// The least that `(p - center) . axis` takes over the points `p` of a
/// wire's edges: exact on lines, circles and ellipses, and over the control
/// points of a B-spline edge, whose curve lies in their hull. `None` where a
/// B-spline edge has a weight that is not a positive normal float: one below
/// the least normal float can carry the curve out of that hull.
fn lowest_along_wire(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
    center: Point3,
    axis: Vec3,
) -> Option<f64> {
    use std::f64::consts::{PI, TAU};
    let height = |p: Point3| (p - center).dot(axis);
    let mut lowest = f64::INFINITY;
    for oe in topo.wire(wire_id).ok()?.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let (start, end) = (
            topo.vertex(edge.start()).ok()?.point(),
            topo.vertex(edge.end()).ok()?.point(),
        );
        lowest = lowest.min(height(start)).min(height(end));
        let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
        // A conic `o + a cos t u + b sin t v` stands at `k + A cos t + B sin t`,
        // least where `t` is the angle of `(A, B)` turned half a turn.
        let conic = |o: Point3, (a, u): (f64, Vec3), (b, v): (f64, Vec3)| {
            let (k, big_a, big_b) = (height(o), a * u.dot(axis), b * v.dot(axis));
            let (lo, hi) = (t0.min(t1), t0.max(t1));
            let at = |t: f64| big_b.madd(t.sin(), big_a.madd(t.cos(), k));
            let least = big_b.atan2(big_a) + PI;
            let inside = hi - lo >= TAU || lo + (least - lo).rem_euclid(TAU) <= hi;
            let ends = at(lo).min(at(hi));
            if inside {
                ends.min(k - big_a.hypot(big_b))
            } else {
                ends
            }
        };
        let least = match edge.curve() {
            EdgeCurve::Line => height(start).min(height(end)),
            EdgeCurve::Circle(c) => conic(
                c.center(),
                (c.radius(), c.u_axis()),
                (c.radius(), c.v_axis()),
            ),
            EdgeCurve::Ellipse(e) => conic(
                e.center(),
                (e.semi_major(), e.u_axis()),
                (e.semi_minor(), e.v_axis()),
            ),
            EdgeCurve::NurbsCurve(n) => {
                if n.weights().iter().any(|&w| w <= 0.0 || !w.is_normal()) {
                    return None;
                }
                n.control_points()
                    .iter()
                    .map(|&p| height(p))
                    .fold(f64::INFINITY, f64::min)
            }
        };
        lowest = lowest.min(least);
    }
    Some(lowest)
}

/// True when every edge of the face has zero spatial extent (a degenerate seam
/// point) — the signature of a full, untrimmed torus, whose boundary is the
/// doubly-periodic fundamental-polygon seam built from `Line(v0, v0)` edges.
///
/// Extent (not just endpoint coincidence) is the test: a closed `Circle` or
/// closed NURBS edge also has `start == end`, yet it spans a real loop and
/// bounds a *trimmed* patch — those must return `false` so the patch is not
/// over-widened to the whole torus. Each edge is sampled along its curve and
/// must stay within `tol` of its start point.
fn face_boundary_all_degenerate(
    topo: &Topology,
    face_id: FaceId,
    tol: Tolerance,
) -> Result<bool, AlgoError> {
    let edges = brepkit_topology::explorer::face_edges(topo, face_id)?;
    if edges.is_empty() {
        return Ok(false);
    }
    for eid in edges {
        let edge = topo.edge(eid)?;
        let sp = topo.vertex(edge.start())?.point();
        let ep = topo.vertex(edge.end())?.point();
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        for frac in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let t = t0 + (t1 - t0) * frac;
            let p = edge.curve().evaluate_with_endpoints(t, sp, ep);
            if (p - sp).length() > tol.linear {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// [`face_boundary_all_degenerate`] for one wire: every edge of `wire_id`
/// stays within `tol` of its start, as a torus's seam placeholders do.
fn wire_all_degenerate(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
    tol: Tolerance,
) -> bool {
    let Ok(wire) = topo.wire(wire_id) else {
        return false;
    };
    !wire.edges().is_empty()
        && wire.edges().iter().all(|oe| {
            let Ok(edge) = topo.edge(oe.edge()) else {
                return false;
            };
            let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                return false;
            };
            let (sp, ep) = (sv.point(), ev.point());
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            [0.0, 0.25, 0.5, 0.75, 1.0].iter().all(|&frac| {
                let p = edge
                    .curve()
                    .evaluate_with_endpoints((t1 - t0).madd(frac, t0), sp, ep);
                (p - sp).length() <= tol.linear
            })
        })
}

/// Twice the area of a polygon, positive where it runs counterclockwise.
fn twice_signed_area(polygon: &[brepkit_math::vec::Point2]) -> f64 {
    polygon
        .iter()
        .zip(polygon.iter().cycle().skip(1))
        .map(|(a, b)| a.x() * b.y() - b.x() * a.y())
        .sum()
}

/// A torus patch's wires drawn in its `(u, v)`, and how far inside its
/// wires the polygon drawn from their samples may stray.
struct TorusPatch {
    loops: crate::classifier::FaceLoops2d,
    slack: f64,
}

/// A torus face's wires drawn in its `(u, v)`, when they bound a patch the
/// polygon reads: the face is not read by its angles already (`read`), has
/// no holes, and its outer wire is no seam placeholder, turns round neither
/// of the torus's angles, runs counterclockwise in `(u, v)` (the face lies
/// to its left), and spans less than a turn in each angle. Any other face
/// keeps its box.
fn torus_patch_loops(
    topo: &Topology,
    fid: FaceId,
    read: bool,
    tol: Tolerance,
) -> Option<TorusPatch> {
    use crate::builder::classify_2d::distance_to_polygon_boundary;
    let face = topo.face(fid).ok()?;
    let FaceSurface::Torus(torus) = face.surface() else {
        return None;
    };
    if read
        || !face.inner_wires().is_empty()
        || wire_all_degenerate(topo, face.outer_wire(), tol)
        || torus_wire_turns(topo, face.outer_wire(), torus) != Some((0, 0))
    {
        return None;
    }
    let loops = crate::classifier::FaceLoops2d::new(topo, fid).ok()?;
    let outer = &loops.outer;
    if outer.len() < 3 {
        return None;
    }
    let span = |coord: fn(&brepkit_math::vec::Point2) -> f64| {
        let (lo, hi) = outer
            .iter()
            .map(coord)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), c| {
                (lo.min(c), hi.max(c))
            });
        hi - lo
    };
    let turn = std::f64::consts::TAU - 1e-9;
    if twice_signed_area(outer) <= 0.0 || span(|p| p.x()) >= turn || span(|p| p.y()) >= turn {
        return None;
    }
    // The polygon joins the wires' samples by chords; its farthest from the
    // wires sampled eight times as finely bounds how far a point inside them
    // may stand outside it.
    let mut slack = 0.0f64;
    for p in wire_samples(topo, face.outer_wire(), 128)? {
        slack = slack.max(distance_to_polygon_boundary(loops.to_uv(p)?, outer));
    }
    Some(TorusPatch {
        loops,
        slack: 1.25 * slack,
    })
}

/// Points along a wire in its order, `per_edge` to each edge; `None` on a
/// lookup failure.
fn wire_samples(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
    per_edge: u32,
) -> Option<Vec<Point3>> {
    let mut points = Vec::new();
    for oe in topo.wire(wire_id).ok()?.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let (sp, ep) = (
            topo.vertex(edge.start()).ok()?.point(),
            topo.vertex(edge.end()).ok()?.point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        for k in 0..per_edge {
            let f = f64::from(k) / f64::from(per_edge);
            let f = if oe.is_forward() { f } else { 1.0 - f };
            points.push(
                edge.curve()
                    .evaluate_with_endpoints((t1 - t0).madd(f, t0), sp, ep),
            );
        }
    }
    Some(points)
}

/// How many times a wire turns round a torus's axis and round its tube, read
/// off its samples' angles; `None` on a lookup failure.
fn torus_wire_turns(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
    torus: &brepkit_math::surfaces::ToroidalSurface,
) -> Option<(i64, i64)> {
    let wrap = |d: f64| {
        let d = d.rem_euclid(std::f64::consts::TAU);
        if d > std::f64::consts::PI {
            d - std::f64::consts::TAU
        } else {
            d
        }
    };
    let angles: Vec<(f64, f64)> = wire_samples(topo, wire_id, 64)?
        .into_iter()
        .map(|p| torus.project_point(p))
        .collect();
    let (mut du, mut dv) = (0.0, 0.0);
    for (i, &(u, v)) in angles.iter().enumerate() {
        let (un, vn) = angles[(i + 1) % angles.len()];
        du += wrap(un - u);
        dv += wrap(vn - v);
    }
    #[allow(clippy::cast_possible_truncation)]
    let turns = |d: f64| (d / std::f64::consts::TAU).round() as i64;
    Some((turns(du), turns(dv)))
}

/// Whether `p` lies on the torus patch (inside its polygon, or within the
/// polygon's slack of its boundary), or there is no patch to read.
fn on_torus_patch(patch: Option<&TorusPatch>, p: Point3) -> bool {
    use crate::builder::classify_2d::{boundary_eps, distance_to_polygon_boundary};
    patch.is_none_or(|t| {
        let l = &t.loops;
        l.to_uv(p).is_none_or(|q| {
            l.contains(q)
                || distance_to_polygon_boundary(q, &l.outer) <= boundary_eps(&l.outer) + t.slack
        })
    })
}

/// Compute AABBs for a list of faces.
fn compute_face_bboxes(
    topo: &Topology,
    faces: &[FaceId],
    tol: Tolerance,
) -> Result<Vec<Aabb3>, AlgoError> {
    let mut bboxes = Vec::with_capacity(faces.len());
    for &fid in faces {
        bboxes.push(compute_face_bbox(topo, fid, tol)?);
    }
    Ok(bboxes)
}

/// Compute the v-parameter range of a face by projecting boundary vertices.
/// Returns `None` for planes (which have no UV parameterization) or if projection fails.
/// The extreme of `sign * f` over `[a, b]` by golden-section search, for a
/// function with a single extreme there.
fn golden_extreme(
    f: &impl Fn(f64) -> Option<f64>,
    (mut a, mut b): (f64, f64),
    sign: f64,
) -> Option<f64> {
    let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
    for _ in 0..60 {
        let (c, d) = (b - ratio * (b - a), a + ratio * (b - a));
        if sign * f(c)? > sign * f(d)? {
            b = d;
        } else {
            a = c;
        }
    }
    f(0.5 * (a + b))
}

fn face_v_range(topo: &Topology, face_id: FaceId, surface: &FaceSurface) -> Option<(f64, f64)> {
    let face = topo.face(face_id).ok()?;
    let wire = topo.wire(face.outer_wire()).ok()?;
    let mut v_min = f64::MAX;
    let mut v_max = f64::MIN;
    // A sphere face whose outer loop winds the axis holds the pole on the
    // loop's left, which its boundary never reaches: `u` progress toward +u
    // puts the north pole there.
    let mut u_progress = 0.0;
    let mut u_last: Option<f64> = None;
    let mut foot_last = None;
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let sp = topo.vertex(edge.start()).ok()?.point();
        let ep = topo.vertex(edge.end()).ok()?.point();
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        // Sample 5 points to capture v-extremes on curved/closed edges
        let fracs = if oe.is_forward() {
            [0.0, 0.25, 0.5, 0.75, 1.0]
        } else {
            [1.0, 0.75, 0.5, 0.25, 0.0]
        };
        for frac in fracs {
            let t = t0 + (t1 - t0) * frac;
            let pt = edge.curve().evaluate_with_endpoints(t, sp, ep);
            if let Some((u, v)) = crate::classifier::project_following(surface, pt, &mut foot_last)
            {
                v_min = v_min.min(v);
                v_max = v_max.max(v);
                if v.abs() < std::f64::consts::FRAC_PI_2 - 1e-6 {
                    if let Some(last) = u_last {
                        u_progress += (u - last + std::f64::consts::PI)
                            .rem_euclid(std::f64::consts::TAU)
                            - std::f64::consts::PI;
                    }
                    u_last = Some(u);
                }
            }
        }
        // An oblique ellipse rim on a wall peaks between those samples (a
        // tube cut along a slant, rising 45 degrees from its seam). Along a
        // cylinder's or cone's axis `v` grows with height, so the rim's
        // highest and lowest points, where its arc holds them, bound it.
        let wall_axis = match surface {
            FaceSurface::Cylinder(c) => Some(c.axis()),
            FaceSurface::Cone(c) => Some(c.axis()),
            FaceSurface::Plane { .. }
            | FaceSurface::Nurbs(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_) => None,
        };
        // A NURBS rim on an analytic wall (a slanted tube cut fitted with
        // rational arcs) peaks between those samples too, by more than the
        // extent's margin: sample it densely and refine each sampled local
        // extreme of `v`.
        if matches!(edge.curve(), EdgeCurve::NurbsCurve(_)) && surface.is_analytic() {
            const N: u32 = 32;
            let v_at = |t: f64| {
                surface
                    .project_point(edge.curve().evaluate_with_endpoints(t, sp, ep))
                    .map(|(_, v)| v)
            };
            let ts: Vec<f64> = (0..=N)
                .map(|k| (t1 - t0).madd(f64::from(k) / f64::from(N), t0))
                .collect();
            let vs: Vec<Option<f64>> = ts.iter().map(|&t| v_at(t)).collect();
            for v in vs.iter().flatten() {
                v_min = v_min.min(*v);
                v_max = v_max.max(*v);
            }
            for k in 1..ts.len() - 1 {
                let (Some(a), Some(m), Some(b)) = (vs[k - 1], vs[k], vs[k + 1]) else {
                    continue;
                };
                for sign in [1.0, -1.0] {
                    if sign * m >= sign * a
                        && sign * m >= sign * b
                        && let Some(v) = golden_extreme(&v_at, (ts[k - 1], ts[k + 1]), sign)
                    {
                        v_min = v_min.min(v);
                        v_max = v_max.max(v);
                    }
                }
            }
        }
        if let (EdgeCurve::Ellipse(el), Some(axis)) = (edge.curve(), wall_axis) {
            let rise = el.semi_minor() * el.v_axis().dot(axis);
            let peak = rise.atan2(el.semi_major() * el.u_axis().dot(axis));
            for s in [peak, peak + std::f64::consts::PI] {
                let s = (s - t0).rem_euclid(std::f64::consts::TAU) + t0;
                if s <= t1
                    && let Some((_, v)) =
                        surface.project_point(edge.curve().evaluate_with_endpoints(s, sp, ep))
                {
                    v_min = v_min.min(v);
                    v_max = v_max.max(v);
                }
            }
        }
    }
    if matches!(surface, FaceSurface::Sphere(_)) && u_progress.abs() > std::f64::consts::PI {
        if u_progress > 0.0 {
            v_max = std::f64::consts::FRAC_PI_2;
        } else {
            v_min = -std::f64::consts::FRAC_PI_2;
        }
    }
    // A torus band across the tube's `v = 0` (a round's quarter from its
    // contact on a cap up to its contact on the wall) reads v near 0 and
    // near a turn, which as a range is nearly the whole tube. Its range is
    // the shortest arc of the tube holding every boundary sample, where those
    // reach across the face: along its seam, or round a patch on their left.
    // A loop with the face on its other side bounds the rest of the torus, and
    // a lone rim says nothing of how far the face goes from it.
    if let FaceSurface::Torus(torus) = surface
        && v_max - v_min > std::f64::consts::PI
        && (has_seam(wire) || bounds_a_patch(topo, face_id, torus))
        && let Some(arc) = torus_v_arc(topo, wire, surface)
    {
        (v_min, v_max) = arc;
    }
    // A boundary along one latitude (a hemisphere's equator, a tube's rim)
    // spans no v; on a turned sphere or torus rounding leaves it a sliver
    // wide, which as an extent would clip away every section inside the face.
    // The sliver is measured on the surface, where an angular v spans its
    // radius per radian.
    let bounded = match surface {
        FaceSurface::Sphere(s) => (v_max - v_min) * s.radius() > Tolerance::new().linear,
        FaceSurface::Torus(t) => (v_max - v_min) * t.minor_radius() > Tolerance::new().linear,
        FaceSurface::Plane { .. }
        | FaceSurface::Nurbs(_)
        | FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_) => v_min < v_max,
    };
    bounded.then_some((v_min, v_max))
}

/// Whether `wire` runs along one of its edges twice.
fn has_seam(wire: &brepkit_topology::wire::Wire) -> bool {
    let mut seen = std::collections::HashSet::new();
    wire.edges().iter().any(|oe| !seen.insert(oe.edge()))
}

/// Whether the outer wire of the torus face `face` turns round neither of
/// the torus's angles and runs counterclockwise in `(u, v)`: the face lies
/// within it.
fn bounds_a_patch(
    topo: &Topology,
    face: FaceId,
    torus: &brepkit_math::surfaces::ToroidalSurface,
) -> bool {
    topo.face(face)
        .is_ok_and(|f| torus_wire_turns(topo, f.outer_wire(), torus) == Some((0, 0)))
        && crate::classifier::FaceLoops2d::new(topo, face)
            .is_ok_and(|loops| twice_signed_area(&loops.outer) > 0.0)
}

/// The shortest arc of a torus's `v` holding 128 samples along each edge of
/// `wire`: the largest gap between the samples, read round the tube, is
/// left out. `None` unless that arc is clearly under half a turn: a band
/// between two parallels reads the same from its boundary as the band on
/// the tube's other side, and only the shorter of the two is taken (a
/// half-tube full round, or a band winding the tube, keeps its range).
fn torus_v_arc(
    topo: &Topology,
    wire: &brepkit_topology::wire::Wire,
    surface: &FaceSurface,
) -> Option<(f64, f64)> {
    use std::f64::consts::{PI, TAU};
    let mut vs = Vec::new();
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let sp = topo.vertex(edge.start()).ok()?.point();
        let ep = topo.vertex(edge.end()).ok()?.point();
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        for k in 0..=128 {
            let t = (t1 - t0).madd(f64::from(k) / 128.0, t0);
            let (_, v) = surface.project_point(edge.curve().evaluate_with_endpoints(t, sp, ep))?;
            vs.push(v.rem_euclid(TAU));
        }
    }
    vs.sort_by(f64::total_cmp);
    let (&first, &last) = (vs.first()?, vs.last()?);
    let (mut gap, mut after) = (first + TAU - last, first);
    for w in vs.windows(2) {
        if w[1] - w[0] > gap {
            (gap, after) = (w[1] - w[0], w[1]);
        }
    }
    // A margin of a hundredth of a radian each side, as the samples may fall
    // short of an extreme between them.
    // The tube reads `v` in [0, 2 pi): an arc whose middle lies past a turn
    // (its first sample a hair under 0, read as a turn) is laid a turn back.
    let len = TAU - gap + 0.02;
    let start = after - 0.01;
    let start = if start + 0.5 * len >= TAU {
        start - TAU
    } else {
        start
    };
    (TAU - gap < PI - 0.1).then_some((start, start + len))
}

/// Intermediate intersection result before face IDs are assigned.
#[derive(Clone)]
struct RawCurve {
    /// The 3D curve geometry.
    curve: EdgeCurve,
    /// Bounding box of the curve.
    bbox: Aabb3,
    /// Parameter range on the curve.
    t_range: (f64, f64),
    /// 3D position at the start of the parameter range.
    p_start: Point3,
    /// 3D position at the end of the parameter range.
    p_end: Point3,
}

/// Compute raw intersection curves between two surfaces.
///
/// Dispatches by surface type pair. Raw curves are returned without
/// trimming to face boundaries.
#[allow(clippy::too_many_lines)]
fn compute_raw_curves(
    surf_a: &FaceSurface,
    surf_b: &FaceSurface,
    bbox_a: &Aabb3,
    bbox_b: &Aabb3,
    v_range_a: Option<(f64, f64)>,
    v_range_b: Option<(f64, f64)>,
) -> Result<Vec<RawCurve>, AlgoError> {
    match (surf_a, surf_b) {
        (FaceSurface::Plane { normal: na, d: da }, FaceSurface::Plane { normal: nb, d: db }) => {
            plane_plane_intersection(*na, *da, *nb, *db, bbox_a, bbox_b)
        }

        (FaceSurface::Plane { normal, d }, FaceSurface::Cylinder(cyl))
            if normal.dot(cyl.axis()).abs() < 1e-9 =>
        {
            // Plane parallel to the cylinder axis: the intersection is 0 or 2
            // straight lines along the axis (not a circle/ellipse). The exact
            // analytic path samples the base circle and only keeps points
            // that happen to land on the plane, so it returns nothing for a
            // plane that grazes the lateral surface (e.g. a wall's top edge
            // plane cutting a rounded notch corner). Solve the two contact
            // angles directly and emit axis-parallel lines, bbox-trimmed.
            plane_cylinder_parallel_lines(*normal, *d, cyl, bbox_a, bbox_b)
        }

        (FaceSurface::Cylinder(cyl), FaceSurface::Plane { normal, d })
            if normal.dot(cyl.axis()).abs() < 1e-9 =>
        {
            plane_cylinder_parallel_lines(*normal, *d, cyl, bbox_a, bbox_b)
        }

        (FaceSurface::Plane { normal, d }, FaceSurface::Cone(cone))
            if plane_holds_apex(*normal, *d, cone) =>
        {
            Ok(plane_cone_apex_rulings(*normal, cone, bbox_a, bbox_b))
        }

        (FaceSurface::Cone(cone), FaceSurface::Plane { normal, d })
            if plane_holds_apex(*normal, *d, cone) =>
        {
            Ok(plane_cone_apex_rulings(*normal, cone, bbox_a, bbox_b))
        }

        (FaceSurface::Plane { normal, d }, other) if other.as_analytic().is_some() => {
            if let Some(analytic) = other.as_analytic() {
                plane_analytic_intersection(*normal, *d, &analytic, bbox_a, bbox_b)
            } else {
                Ok(Vec::new())
            }
        }

        (other, FaceSurface::Plane { normal, d }) if other.as_analytic().is_some() => {
            if let Some(analytic) = other.as_analytic() {
                plane_analytic_intersection(*normal, *d, &analytic, bbox_a, bbox_b)
            } else {
                Ok(Vec::new())
            }
        }

        (FaceSurface::Torus(t1), FaceSurface::Torus(t2)) => {
            // Coaxial tori meet in circles about their axis; the marcher's
            // dense chain around such a loop made its fit a dense solve over
            // thousands of points.
            match analytic_intersection::exact_torus_torus(t1, t2)? {
                Some(exacts) if exacts.len() == 1 => Ok(Vec::new()),
                Some(exacts) => Ok(exact_raw_curves(exacts)),
                None => {
                    if let (Some(aa), Some(ab)) = (surf_a.as_analytic(), surf_b.as_analytic()) {
                        analytic_analytic_intersection(
                            &aa, &ab, v_range_a, v_range_b, bbox_a, bbox_b,
                        )
                    } else {
                        Ok(Vec::new())
                    }
                }
            }
        }

        (FaceSurface::Cone(cone), FaceSurface::Torus(torus))
        | (FaceSurface::Torus(torus), FaceSurface::Cone(cone)) => {
            // A cone sharing a torus's axis meets it in circles about that
            // axis (a rolled lip on a funnel's rim).
            match analytic_intersection::exact_cone_torus(cone, torus)? {
                Some(exacts) => Ok(exact_raw_curves(exacts)),
                None => {
                    if let (Some(aa), Some(ab)) = (surf_a.as_analytic(), surf_b.as_analytic()) {
                        analytic_analytic_intersection(
                            &aa, &ab, v_range_a, v_range_b, bbox_a, bbox_b,
                        )
                    } else {
                        Ok(Vec::new())
                    }
                }
            }
        }

        (FaceSurface::Cylinder(cylinder), FaceSurface::Torus(torus))
        | (FaceSurface::Torus(torus), FaceSurface::Cylinder(cylinder)) => {
            // A cylinder sharing a torus's axis meets it in circles about
            // that axis.
            match analytic_intersection::exact_cylinder_torus(cylinder, torus)? {
                Some(exacts) => Ok(exact_raw_curves(exacts)),
                None => {
                    if let (Some(aa), Some(ab)) = (surf_a.as_analytic(), surf_b.as_analytic()) {
                        analytic_analytic_intersection(
                            &aa, &ab, v_range_a, v_range_b, bbox_a, bbox_b,
                        )
                    } else {
                        Ok(Vec::new())
                    }
                }
            }
        }

        (FaceSurface::Sphere(s1), FaceSurface::Sphere(s2)) => {
            // Two spheres meet in a circle on their radical plane. A fitted
            // curve's ends land on the true equator, off a faceted sphere's
            // chords, and no face can take it; the circle crosses the chords
            // where the closed-circle path splits it.
            match analytic_intersection::exact_sphere_sphere(s1, s2)? {
                Some(exacts) => Ok(exact_raw_curves(exacts)),
                None => {
                    if let (Some(aa), Some(ab)) = (surf_a.as_analytic(), surf_b.as_analytic()) {
                        analytic_analytic_intersection(
                            &aa, &ab, v_range_a, v_range_b, bbox_a, bbox_b,
                        )
                    } else {
                        Ok(Vec::new())
                    }
                }
            }
        }

        (FaceSurface::Sphere(sphere), FaceSurface::Torus(torus))
        | (FaceSurface::Torus(torus), FaceSurface::Sphere(sphere)) => {
            // A sphere centred on a torus's axis meets it in circles about
            // that axis; marching one took minutes to fit. Their sections
            // through the axis cross twice or touch once, so a lone circle
            // is where the surfaces touch: a graze, which splits neither
            // face (two coaxial tori alike).
            match analytic_intersection::exact_sphere_torus(sphere, torus)? {
                Some(exacts) if exacts.len() == 1 => Ok(Vec::new()),
                Some(exacts) => Ok(exact_raw_curves(exacts)),
                None => {
                    if let (Some(aa), Some(ab)) = (surf_a.as_analytic(), surf_b.as_analytic()) {
                        analytic_analytic_intersection(
                            &aa, &ab, v_range_a, v_range_b, bbox_a, bbox_b,
                        )
                    } else {
                        Ok(Vec::new())
                    }
                }
            }
        }

        (FaceSurface::Cylinder(c1), FaceSurface::Cylinder(c2))
            if cylinders_side_by_side(c1, c2) =>
        {
            Ok(side_by_side_cylinder_lines(c1, c2, bbox_a, bbox_b))
        }

        (FaceSurface::Cylinder(c1), FaceSurface::Cylinder(c2)) if cylinders_cross(c1, c2) => {
            Ok(crossing_cylinder_arcs(c1, c2)?)
        }

        (FaceSurface::Cone(c1), FaceSurface::Cone(c2)) => {
            // Coaxial cones meet at a single circle that coincides with their
            // shared cap rim. Emit it as an exact Circle so the closed-circle
            // handling (seam adoption + `link_existing`) treats it as the
            // existing shared boundary edge instead of adopting a fresh,
            // redundant section edge. Parallel/anti-parallel offset axes with
            // equal half-angles reduce to a radical-plane conic and arrive as
            // an exact Ellipse (the gridfinity spacer lip's opposed corner
            // cones, #1570 — the marcher shredded that near-tangent quartic
            // into dozens of closed micro-loops). Other configurations (None)
            // fall through to the general marcher.
            match analytic_intersection::exact_cone_cone(c1, c2)? {
                Some(exacts) => {
                    let mut results = Vec::new();
                    for exact in exacts {
                        let domain = (0.0, std::f64::consts::TAU);
                        match exact {
                            analytic_intersection::ExactIntersectionCurve::Circle(circle) => {
                                let bbox = circle_bbox(&circle);
                                let p_start = ParametricCurve::evaluate(&circle, domain.0);
                                let p_end = ParametricCurve::evaluate(&circle, domain.1);
                                results.push(RawCurve {
                                    curve: EdgeCurve::Circle(circle),
                                    bbox,
                                    t_range: domain,
                                    p_start,
                                    p_end,
                                });
                            }
                            analytic_intersection::ExactIntersectionCurve::Ellipse(ellipse) => {
                                let bbox = ellipse_bbox(&ellipse);
                                let p_start = ParametricCurve::evaluate(&ellipse, domain.0);
                                let p_end = ParametricCurve::evaluate(&ellipse, domain.1);
                                results.push(RawCurve {
                                    curve: EdgeCurve::Ellipse(ellipse),
                                    bbox,
                                    t_range: domain,
                                    p_start,
                                    p_end,
                                });
                            }
                            analytic_intersection::ExactIntersectionCurve::Points(_) => {}
                        }
                    }
                    Ok(results)
                }
                None => {
                    if let (Some(aa), Some(ab)) = (surf_a.as_analytic(), surf_b.as_analytic()) {
                        analytic_analytic_intersection(
                            &aa, &ab, v_range_a, v_range_b, bbox_a, bbox_b,
                        )
                    } else {
                        Ok(Vec::new())
                    }
                }
            }
        }

        (FaceSurface::Cone(cone), FaceSurface::Cylinder(cyl))
        | (FaceSurface::Cylinder(cyl), FaceSurface::Cone(cone)) => {
            // A coaxial cone and cylinder meet at the single circle where the
            // cone's radius equals the cylinder's — the gridfinity lip's top
            // knife edge (inner tapered corner = cone, outer corner =
            // cylinder, concentric, matching at Z_PEAK). Emit it as an exact
            // Circle so seam adoption links it to the shared cap rim, instead
            // of letting the marcher fragment the near-tangent contact into
            // degenerate micro-arcs (the 98-free-edge corruption). A pair that
            // is not coaxial (None) goes to the analytic intersection, which
            // traces a cone and a cylinder exactly.
            match analytic_intersection::exact_cone_cylinder(cone, cyl)? {
                Some(exacts) => {
                    let mut results = Vec::new();
                    for exact in exacts {
                        if let analytic_intersection::ExactIntersectionCurve::Circle(circle) = exact
                        {
                            let bbox = circle_bbox(&circle);
                            let domain = (0.0, std::f64::consts::TAU);
                            let p_start = ParametricCurve::evaluate(&circle, domain.0);
                            let p_end = ParametricCurve::evaluate(&circle, domain.1);
                            results.push(RawCurve {
                                curve: EdgeCurve::Circle(circle),
                                bbox,
                                t_range: domain,
                                p_start,
                                p_end,
                            });
                        }
                    }
                    Ok(results)
                }
                None => {
                    if let (Some(aa), Some(ab)) = (surf_a.as_analytic(), surf_b.as_analytic()) {
                        analytic_analytic_intersection(
                            &aa, &ab, v_range_a, v_range_b, bbox_a, bbox_b,
                        )
                    } else {
                        Ok(Vec::new())
                    }
                }
            }
        }

        (FaceSurface::Sphere(sphere), FaceSurface::Cylinder(cyl))
        | (FaceSurface::Cylinder(cyl), FaceSurface::Sphere(sphere)) => {
            // A coaxial sphere and cylinder meet at one or two circles (the
            // tunnel rims of a sphere-with-bore). Emit them as exact Circles
            // so the closed-circle FF split carves each hemisphere into a
            // band-with-hole + cap; the marcher would return NURBS fragments
            // the splitter cannot recognise, dropping the spherical faces.
            // Non-coaxial (None) falls through to the general marcher.
            match analytic_intersection::exact_sphere_cylinder(sphere, cyl)? {
                Some(exacts) => {
                    let mut results = Vec::new();
                    for exact in exacts {
                        if let analytic_intersection::ExactIntersectionCurve::Circle(circle) = exact
                        {
                            let bbox = circle_bbox(&circle);
                            let domain = (0.0, std::f64::consts::TAU);
                            let p_start = ParametricCurve::evaluate(&circle, domain.0);
                            let p_end = ParametricCurve::evaluate(&circle, domain.1);
                            results.push(RawCurve {
                                curve: EdgeCurve::Circle(circle),
                                bbox,
                                t_range: domain,
                                p_start,
                                p_end,
                            });
                        }
                    }
                    Ok(results)
                }
                None => {
                    if let (Some(aa), Some(ab)) = (surf_a.as_analytic(), surf_b.as_analytic()) {
                        analytic_analytic_intersection(
                            &aa, &ab, v_range_a, v_range_b, bbox_a, bbox_b,
                        )
                    } else {
                        Ok(Vec::new())
                    }
                }
            }
        }

        (FaceSurface::Cone(cone), FaceSurface::Sphere(sphere))
        | (FaceSurface::Sphere(sphere), FaceSurface::Cone(cone)) => {
            // A ball on a cone's axis meets it in circles (a ball swallowing
            // the apex, a pin through a ball's centre): exact Circles give the
            // closed-circle split what it carves a cap with, where the
            // marcher's fragments splinter the cone's wall.
            match analytic_intersection::exact_cone_sphere(cone, sphere)? {
                Some(exacts) => Ok(exact_raw_curves(exacts)),
                None => {
                    if let (Some(aa), Some(ab)) = (surf_a.as_analytic(), surf_b.as_analytic()) {
                        analytic_analytic_intersection(
                            &aa, &ab, v_range_a, v_range_b, bbox_a, bbox_b,
                        )
                    } else {
                        Ok(Vec::new())
                    }
                }
            }
        }

        (a, b) if a.as_analytic().is_some() && b.as_analytic().is_some() => {
            if let (Some(aa), Some(ab)) = (a.as_analytic(), b.as_analytic()) {
                analytic_analytic_intersection(&aa, &ab, v_range_a, v_range_b, bbox_a, bbox_b)
            } else {
                Ok(Vec::new())
            }
        }

        (FaceSurface::Plane { normal, d }, FaceSurface::Nurbs(nurbs))
        | (FaceSurface::Nurbs(nurbs), FaceSurface::Plane { normal, d }) => {
            plane_nurbs_intersection_in(*normal, *d, nurbs, bbox_a, bbox_b)
        }

        (analytic_surf, FaceSurface::Nurbs(nurbs)) if analytic_surf.as_analytic().is_some() => {
            analytic_nurbs_intersection(analytic_surf, v_range_a, nurbs)
        }
        (FaceSurface::Nurbs(nurbs), analytic_surf) if analytic_surf.as_analytic().is_some() => {
            analytic_nurbs_intersection(analytic_surf, v_range_b, nurbs)
        }

        (FaceSurface::Nurbs(na), FaceSurface::Nurbs(nb)) => nurbs_nurbs_intersection(na, nb),

        // Fallback: unsupported pair
        _ => Ok(Vec::new()),
    }
}

/// Plane-plane intersection: direction = cross product of normals.
#[allow(clippy::unnecessary_wraps)]
fn plane_plane_intersection(
    na: Vec3,
    da: f64,
    nb: Vec3,
    db: f64,
    bbox_a: &Aabb3,
    bbox_b: &Aabb3,
) -> Result<Vec<RawCurve>, AlgoError> {
    let dir = na.cross(nb);
    let dir_len = dir.length();

    if dir_len < 1e-12 {
        // Planes are parallel or coplanar -- no line intersection.
        // Coplanar case is handled separately by the builder.
        return Ok(Vec::new());
    }

    let dir = dir * (1.0 / dir_len);

    // Find a point on the intersection line.
    let point = find_plane_plane_point(na, da, nb, db, dir);

    // Trim parameter range to the combined face AABBs.
    let t_range = trim_t_range_to_aabb(point, dir, bbox_a, bbox_b);
    let p0 = point + dir * t_range.0;
    let p1 = point + dir * t_range.1;

    let bbox = Aabb3 {
        min: Point3::new(p0.x().min(p1.x()), p0.y().min(p1.y()), p0.z().min(p1.z())),
        max: Point3::new(p0.x().max(p1.x()), p0.y().max(p1.y()), p0.z().max(p1.z())),
    };

    Ok(vec![RawCurve {
        curve: EdgeCurve::Line,
        bbox,
        t_range,
        p_start: p0,
        p_end: p1,
    }])
}

/// Trim a line's parameter range to the combined extent of two AABBs.
///
/// Projects the eight corners of the union of `bbox_a` and `bbox_b` onto
/// the line `origin + t * dir` and returns the (min, max) parameter range.
/// `dir` must be unit-length.
fn trim_t_range_to_aabb(origin: Point3, dir: Vec3, bbox_a: &Aabb3, bbox_b: &Aabb3) -> (f64, f64) {
    let cmin = Point3::new(
        bbox_a.min.x().min(bbox_b.min.x()),
        bbox_a.min.y().min(bbox_b.min.y()),
        bbox_a.min.z().min(bbox_b.min.z()),
    );
    let cmax = Point3::new(
        bbox_a.max.x().max(bbox_b.max.x()),
        bbox_a.max.y().max(bbox_b.max.y()),
        bbox_a.max.z().max(bbox_b.max.z()),
    );

    let mut t_min = f64::MAX;
    let mut t_max = f64::MIN;
    for &x in &[cmin.x(), cmax.x()] {
        for &y in &[cmin.y(), cmax.y()] {
            for &z in &[cmin.z(), cmax.z()] {
                let corner = Point3::new(x, y, z);
                let t = (corner - origin).dot(dir);
                t_min = t_min.min(t);
                t_max = t_max.max(t);
            }
        }
    }

    (t_min, t_max)
}

/// Find a point on the plane-plane intersection line.
///
/// The point lies in the plane spanned by the two normals and satisfies
/// both plane equations.
fn find_plane_plane_point(na: Vec3, da: f64, nb: Vec3, db: f64, dir: Vec3) -> Point3 {
    // P = (da * (nb x dir) + db * (dir x na)) / dot(dir, na x nb)
    let na_cross_nb = na.cross(nb);
    let denom = dir.dot(na_cross_nb);

    if denom.abs() < 1e-15 {
        // Degenerate -- return origin as fallback
        return Point3::new(0.0, 0.0, 0.0);
    }

    let nb_cross_dir = nb.cross(dir);
    let dir_cross_na = dir.cross(na);

    Point3::new(
        (da * nb_cross_dir.x() + db * dir_cross_na.x()) / denom,
        (da * nb_cross_dir.y() + db * dir_cross_na.y()) / denom,
        (da * nb_cross_dir.z() + db * dir_cross_na.z()) / denom,
    )
}

/// Plane-analytic surface intersection using exact curves.
/// Split a sampled section chain into the runs that can reach the two faces'
/// AABB overlap.
///
/// Downstream (the in-both sample filter and `restrict_curves_to_faces`)
/// keeps only curve spans inside both faces' inflated AABBs, so chain points
/// whose adjacent segments cannot touch the overlap contribute nothing but
/// interpolation cost. Each segment is tested against the boxes expanded by
/// its own chord length (absorbing sampling sagitta) plus a fixed guard; kept
/// runs are dilated by two neighbors per side so a sub-pitch boundary
/// crossing keeps enough support for the fit and the downstream refinement
/// to find it.
fn clip_chain_to_pair_boxes(pts: &[Point3], bbox_a: &Aabb3, bbox_b: &Aabb3) -> Vec<Vec<Point3>> {
    const GUARD: f64 = 1e-3;
    const DILATE: usize = 2;
    let n = pts.len();
    if n < 8 {
        return vec![pts.to_vec()];
    }
    // A closed chain (sampled loop, first point repeated last) is circular:
    // segment tests, dilation, and run extraction must wrap through the
    // arbitrary chain start, or a kept span crossing it gets split into two
    // open curves whose seam endpoints lie on no face boundary.
    let closed = (pts[0] - pts[n - 1]).length() < 1e-9;
    let m = if closed { n - 1 } else { n };
    let seg_count = if closed { m } else { n - 1 };
    let mut keep = vec![false; m];
    for i in 0..seg_count {
        let j = (i + 1) % m;
        let (p, q) = (pts[i], pts[if closed { j } else { i + 1 }]);
        let g = (q - p).length() + GUARD;
        if segment_meets_both_boxes(p, q, bbox_a.expanded(g), bbox_b.expanded(g)) {
            keep[i] = true;
            keep[j] = true;
        }
    }
    if !keep.iter().any(|&k| k) {
        return Vec::new();
    }
    // A closed section loop stays whole: the band splitters downstream
    // consume the closed curve (seam handling, tube severing), and open
    // sub-arcs with endpoints on no face boundary break them. The win is
    // still the common one — a loop that never reaches the overlap is
    // dropped above, and unbounded conic branches (the expensive 512-point
    // chains) are open and get clipped below.
    if closed {
        return vec![pts.to_vec()];
    }
    let mut dilated = keep.clone();
    for (i, d) in dilated.iter_mut().enumerate() {
        if !*d {
            *d = (1..=DILATE).any(|off| keep[i.saturating_sub(off)] || keep[(i + off).min(m - 1)]);
        }
    }
    if dilated.iter().all(|&k| k) {
        return vec![pts.to_vec()];
    }
    let mut runs: Vec<Vec<Point3>> = Vec::new();
    let mut current: Vec<Point3> = Vec::new();
    for (i, &k) in dilated.iter().enumerate() {
        if k {
            current.push(pts[i]);
        } else if !current.is_empty() {
            runs.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        runs.push(current);
    }
    runs
}

fn plane_analytic_intersection(
    normal: Vec3,
    d: f64,
    analytic: &analytic_intersection::AnalyticSurface<'_>,
    bbox_a: &Aabb3,
    bbox_b: &Aabb3,
) -> Result<Vec<RawCurve>, AlgoError> {
    // A cone's hyperbola must reach past every corner of the two faces'
    // overlap, with room for the fit to carry it across the rims there.
    let reach = 1.25
        * match analytic {
            analytic_intersection::AnalyticSurface::Cone(cone) => {
                let (lo, hi) = (
                    Point3::new(
                        bbox_a.min.x().max(bbox_b.min.x()),
                        bbox_a.min.y().max(bbox_b.min.y()),
                        bbox_a.min.z().max(bbox_b.min.z()),
                    ),
                    Point3::new(
                        bbox_a.max.x().min(bbox_b.max.x()),
                        bbox_a.max.y().min(bbox_b.max.y()),
                        bbox_a.max.z().min(bbox_b.max.z()),
                    ),
                );
                (0..8_u8)
                    .map(|k| {
                        let corner = Point3::new(
                            if k & 1 == 0 { lo.x() } else { hi.x() },
                            if k & 2 == 0 { lo.y() } else { hi.y() },
                            if k & 4 == 0 { lo.z() } else { hi.z() },
                        );
                        (corner - cone.apex()).length()
                    })
                    .fold(0.0_f64, f64::max)
            }
            _ => 0.0,
        };
    let exact_curves =
        analytic_intersection::exact_plane_analytic_reaching(*analytic, normal, d, reach)?;

    let mut results = Vec::new();
    for exact in exact_curves {
        match exact {
            // A plane within 1e-10 of touching a sphere only grazes it.
            analytic_intersection::ExactIntersectionCurve::Circle(_)
                if matches!(analytic, analytic_intersection::AnalyticSurface::Sphere(sphere)
                    if sphere.radius()
                        - (normal.dot(sphere.center() - Point3::new(0.0, 0.0, 0.0)) - d).abs()
                        < 1e-10) => {}
            analytic_intersection::ExactIntersectionCurve::Circle(circle) => {
                let bbox = circle_bbox(&circle);
                let domain = (0.0, std::f64::consts::TAU);
                let p_start = ParametricCurve::evaluate(&circle, domain.0);
                let p_end = ParametricCurve::evaluate(&circle, domain.1);
                results.push(RawCurve {
                    curve: EdgeCurve::Circle(circle),
                    bbox,
                    t_range: domain,
                    p_start,
                    p_end,
                });
            }
            analytic_intersection::ExactIntersectionCurve::Ellipse(ellipse) => {
                let bbox = ellipse_bbox(&ellipse);
                let domain = (0.0, std::f64::consts::TAU);
                let p_start = ParametricCurve::evaluate(&ellipse, domain.0);
                let p_end = ParametricCurve::evaluate(&ellipse, domain.1);
                results.push(RawCurve {
                    curve: EdgeCurve::Ellipse(ellipse),
                    bbox,
                    t_range: domain,
                    p_start,
                    p_end,
                });
            }
            analytic_intersection::ExactIntersectionCurve::Points(pts) => {
                // The sampled chain spans the UNBOUNDED section conic (a
                // hyperbola from a wall plane grazing a taper cone covers
                // 8x the vertex radius), while everything downstream keeps
                // only spans inside both faces' inflated AABBs. Fitting the
                // full chain feeds `interpolate`'s dense O(n^3) solve with
                // ~512 points per pair — the whole baseplate fuse budget
                // (#1488). Clip to the segments that can reach the pair's
                // AABB overlap first (with neighbor padding so boundary
                // crossings keep local shape support) and fit per run.
                let lin_tol = brepkit_math::tolerance::Tolerance::new().linear;
                let halves = match analytic {
                    analytic_intersection::AnalyticSurface::Cone(cone) => {
                        split_cone_section_at_vertices(&pts, cone, normal, d)
                    }
                    _ => vec![pts],
                };
                for pts in halves
                    .iter()
                    .flat_map(|half| clip_chain_to_pair_boxes(half, bbox_a, bbox_b))
                {
                    // A tangential contact can sample as one point repeated N
                    // times (adjacent half-socket corner cylinders touching the
                    // body wall): interpolation through duplicate points is
                    // singular and used to abort the whole boolean into the mesh
                    // fallback. Deduplicate first; fewer than 2 distinct points
                    // is a point contact, not a section curve — skip it (point
                    // interferences are EE/EF/VF territory).
                    let mut pts_dedup: Vec<Point3> = Vec::with_capacity(pts.len());
                    for &p in &pts {
                        if pts_dedup.last().is_none_or(|&q| (p - q).length() > lin_tol) {
                            pts_dedup.push(p);
                        }
                    }
                    // Fewer than 3 distinct survivors from a dense sample means
                    // the whole "curve" spans tolerance scale — a chord through
                    // 2 barely-distinct points would only mint micro edges.
                    if pts_dedup.len() < 3 {
                        continue;
                    }
                    let pts = pts_dedup;
                    crate::perf::bump_section_fit_points(pts.len() as u64);
                    // A cone's parabola or hyperbola between two of its samples
                    // is exactly a rational quadratic; a torus's section takes
                    // a cubic through as many of its points as keep it on the
                    // section; other runs take a cubic through the samples,
                    // which only meets the curve at them.
                    let exact = match analytic {
                        analytic_intersection::AnalyticSurface::Cone(cone) => {
                            analytic_intersection::plane_cone_conic_arc(
                                cone,
                                normal,
                                d,
                                pts[0],
                                pts[pts.len() - 1],
                            )?
                        }
                        analytic_intersection::AnalyticSurface::Torus(torus) => Some(
                            analytic_intersection::fit_plane_torus_section(torus, normal, d, &pts)
                                .map_err(|e| {
                                    AlgoError::IntersectionFailed(format!("NURBS fit failed: {e}"))
                                })?,
                        ),
                        _ => None,
                    };
                    let nurbs = if let Some(arc) = exact {
                        arc
                    } else {
                        brepkit_math::nurbs::fitting::interpolate(&pts, 3.min(pts.len() - 1))
                            .map_err(|e| {
                                AlgoError::IntersectionFailed(format!("NURBS fit failed: {e}"))
                            })?
                    };
                    let t_range = nurbs.domain();
                    let bbox = Aabb3::try_from_points(pts.iter().copied()).ok_or_else(|| {
                        AlgoError::IntersectionFailed("empty points for NURBS fit".into())
                    })?;
                    let end_pt = pts[pts.len() - 1];
                    results.push(RawCurve {
                        curve: EdgeCurve::NurbsCurve(nurbs),
                        bbox,
                        t_range,
                        p_start: pts[0],
                        p_end: end_pt,
                    });
                }
            }
        }
    }

    Ok(results)
}

/// A plane's section of a cone split at its vertices, where it crosses the
/// plane through the cone's axis and the section plane's normal: the section
/// is symmetric across that plane. A conic arc running from a cap's rim back
/// to the same rim shares both ends with the cap's chord between them, and
/// the assembler's endpoint-keyed edge merge would weld the two; halves meeting
/// at the vertex never share both ends with anything.
fn split_cone_section_at_vertices(
    pts: &[Point3],
    cone: &brepkit_math::surfaces::ConicalSurface,
    normal: Vec3,
    d: f64,
) -> Vec<Vec<Point3>> {
    let (apex, axis) = (cone.apex(), cone.axis());
    let (Ok(n), Ok(m)) = (normal.normalize(), axis.cross(normal).normalize()) else {
        return vec![pts.to_vec()];
    };
    let d = d / normal.length();
    let side = |p: Point3| (p - apex).dot(m);
    // The vertex on the line where the two planes meet, solved exactly on
    // the cone: along it `w = w0 + s e`, and on the cone `(w.a)^2 =
    // sin^2(alpha) |w|^2`.
    let vertex_near = |q: Point3| -> Option<Point3> {
        let e = n.cross(m);
        let p0 = apex + n * (d - n.dot(apex - Point3::new(0.0, 0.0, 0.0)));
        let w0 = p0 - apex;
        let sin2 = cone.half_angle().sin().powi(2);
        let qa = e.dot(axis).powi(2) - sin2 * e.dot(e);
        let qb = 2.0 * (w0.dot(axis) * e.dot(axis) - sin2 * w0.dot(e));
        let qc = w0.dot(axis).powi(2) - sin2 * w0.dot(w0);
        let s_near = (q - p0).dot(e);
        let roots: Vec<f64> = if qa.abs() < 1e-12 {
            if qb.abs() < 1e-300 {
                return None;
            }
            vec![-qc / qb]
        } else {
            let disc = qb.madd(qb, -4.0 * qa * qc);
            if disc < 0.0 {
                return None;
            }
            let r = disc.sqrt();
            vec![(-qb + r) / (2.0 * qa), (-qb - r) / (2.0 * qa)]
        };
        let s = roots
            .into_iter()
            .min_by(|x, y| (x - s_near).abs().total_cmp(&(y - s_near).abs()))?;
        Some(p0 + e * s)
    };
    let scale = pts
        .iter()
        .map(|&p| (p - apex).length())
        .fold(1.0_f64, f64::max);
    let on = |x: f64| x.abs() <= 1e-12 * scale;
    let Some(&first) = pts.first() else {
        return Vec::new();
    };
    // Each half keeps at least three samples, which its fit needs.
    let n = pts.len();
    let mut halves = Vec::new();
    let mut current = vec![first];
    for i in 1..n {
        let (a, b) = (pts[i - 1], pts[i]);
        let (sa, sb) = (side(a), side(b));
        let split = if on(sb) {
            (i >= 2 && i + 2 < n).then_some(b)
        } else if !on(sa) && sa * sb < 0.0 && i >= 2 && i + 1 < n {
            Some(a + (b - a) * (sa / (sa - sb)))
        } else {
            None
        };
        if let Some(q) = split
            && let Some(v) = vertex_near(q)
            && (v - q).length() <= (b - a).length()
        {
            current.push(v);
            halves.push(std::mem::take(&mut current));
            current.push(v);
            if on(sb) {
                continue;
            }
        }
        current.push(b);
    }
    halves.push(current);
    halves
}

/// Intersect a plane parallel to a cylinder's axis with the cylinder.
///
/// When the plane normal is perpendicular to the cylinder axis the contact is
/// 0 or 2 straight lines running along the axis (not a circle/ellipse). Solve
/// the contact angle(s) `u` from `r·(cos u·(n·X) + sin u·(n·Y)) = d − n·O` and
/// emit each as an axis-parallel `Line` raw curve, with its parameter range
/// trimmed to the two faces' combined AABBs (mirrors `plane_plane_intersection`).
///
/// Returns `Result` to match the other `compute_raw_curves` arms (uniform
/// dispatch); it never actually fails.
#[allow(clippy::unnecessary_wraps)]
fn plane_cylinder_parallel_lines(
    normal: Vec3,
    d: f64,
    cyl: &brepkit_math::surfaces::CylindricalSurface,
    bbox_a: &Aabb3,
    bbox_b: &Aabb3,
) -> Result<Vec<RawCurve>, AlgoError> {
    let axis = cyl.axis();
    let r = cyl.radius();
    let origin = cyl.origin();
    let x = cyl.x_axis();
    let y = cyl.y_axis();

    // n·P(u,v) = n·O + v·(n·axis) + r·(cos u·(n·X) + sin u·(n·Y)); n·axis ≈ 0.
    let a = normal.dot(x);
    let b = normal.dot(y);
    let n_dot_o = normal.x() * origin.x() + normal.y() * origin.y() + normal.z() * origin.z();
    let amp = a.hypot(b);
    if amp < 1e-12 {
        return Ok(Vec::new());
    }
    // R·cos(u − φ) = C, φ = atan2(b, a), C = (d − n·O) / r.
    let c = (d - n_dot_o) / r;
    let ratio = c / amp;
    // |ratio| > 1: the plane misses the cylinder; |ratio| ≈ 1: tangent (single
    // grazing line that never splits a face — skip).
    // So is a plane reaching no deeper than the tolerance into it: the two
    // lines bound a strip where the surfaces coincide, one contact.
    let depth = r * (1.0 - ratio.abs());
    if ratio.abs() > 1.0 - 1e-9 || depth <= Tolerance::default().linear {
        return Ok(Vec::new());
    }
    let phi = b.atan2(a);
    let delta = ratio.clamp(-1.0, 1.0).acos();
    let dir = {
        let len = axis.length();
        if len < 1e-12 {
            return Ok(Vec::new());
        }
        axis * (1.0 / len)
    };

    let mut results = Vec::new();
    for u in [phi + delta, phi - delta] {
        // A point on the contact line at v = 0.
        let base = cyl.evaluate(u, 0.0);
        let t_range = trim_t_range_to_aabb(base, dir, bbox_a, bbox_b);
        if (t_range.1 - t_range.0).abs() < 1e-9 {
            continue;
        }
        let p0 = base + dir * t_range.0;
        let p1 = base + dir * t_range.1;
        let bbox = Aabb3 {
            min: Point3::new(p0.x().min(p1.x()), p0.y().min(p1.y()), p0.z().min(p1.z())),
            max: Point3::new(p0.x().max(p1.x()), p0.y().max(p1.y()), p0.z().max(p1.z())),
        };
        results.push(RawCurve {
            curve: EdgeCurve::Line,
            bbox,
            t_range,
            p_start: p0,
            p_end: p1,
        });
    }
    Ok(results)
}

/// Whether two cylinders have parallel axes that are not the same line.
fn cylinders_side_by_side(
    c1: &brepkit_math::surfaces::CylindricalSurface,
    c2: &brepkit_math::surfaces::CylindricalSurface,
) -> bool {
    let (a1, a2) = (c1.axis(), c2.axis());
    if a1.cross(a2).length() > 1e-9 {
        return false;
    }
    let w = c2.origin() - c1.origin();
    (w - a1 * w.dot(a1)).length() > Tolerance::new().linear
}

/// The section of two cylinders with parallel axes: the lines along the
/// axis through the points where their circles cross, trimmed to both
/// faces' boxes. Their circles crossing twice give two lines; touching or
/// apart, none (a grazing line splits neither face). Marched instead, each
/// line came back as overlapping fitted pieces short of both rims.
fn side_by_side_cylinder_lines(
    c1: &brepkit_math::surfaces::CylindricalSurface,
    c2: &brepkit_math::surfaces::CylindricalSurface,
    bbox_a: &Aabb3,
    bbox_b: &Aabb3,
) -> Vec<RawCurve> {
    let axis = c1.axis();
    let Ok(dir) = axis.normalize() else {
        return Vec::new();
    };
    let w = c2.origin() - c1.origin();
    let across = w - dir * w.dot(dir);
    let gap = across.length();
    let (r1, r2) = (c1.radius(), c2.radius());
    if gap >= r1 + r2 - 1e-9 || gap <= (r1 - r2).abs() + 1e-9 {
        return Vec::new();
    }
    let e = across * (1.0 / gap);
    let f = dir.cross(e);
    // Along `e` from axis 1 to the chord through both crossings, and half
    // the chord's length.
    let along = (gap * gap + r1 * r1 - r2 * r2) / (2.0 * gap);
    let half = (r1 * r1 - along * along).max(0.0).sqrt();
    let mut lines = Vec::with_capacity(2);
    for side in [1.0, -1.0] {
        let base = c1.origin() + e * along + f * (side * half);
        let t_range = trim_t_range_to_aabb(base, dir, bbox_a, bbox_b);
        if (t_range.1 - t_range.0).abs() < 1e-9 {
            continue;
        }
        let (p0, p1) = (base + dir * t_range.0, base + dir * t_range.1);
        lines.push(RawCurve {
            curve: EdgeCurve::Line,
            bbox: Aabb3::from_points([p0, p1]),
            t_range,
            p_start: p0,
            p_end: p1,
        });
    }
    lines
}

/// Whether two cylinders of one radius cross: their axes meet at an angle.
/// They then meet in two ellipses that touch each other where the
/// cylinders touch, at the two ends of the axes' common perpendicular.
fn cylinders_cross(
    c1: &brepkit_math::surfaces::CylindricalSurface,
    c2: &brepkit_math::surfaces::CylindricalSurface,
) -> bool {
    let tol = Tolerance::new();
    let cross = c1.axis().cross(c2.axis());
    let sin = cross.length();
    if sin < 1e-6 || (c1.radius() - c2.radius()).abs() > tol.linear {
        return false;
    }
    let gap = (c2.origin() - c1.origin()).dot(cross) / sin;
    gap.abs() <= tol.linear
}

/// The section of two crossing cylinders of one radius `r`, as the four
/// half ellipses between the points where they touch, each in two quarters. With `a1`, `a2` the
/// axes at angle `θ` meeting at `o`, and `m` their common perpendicular, the
/// ellipses lie in the planes bisecting the axes: one has semi-axes
/// `r / sin(θ/2)` along `a1 + a2` and `r` along `m`, the other
/// `r / cos(θ/2)` along `a1 - a2` and `r` along `m`. Both pass through the
/// touch points `o ± r m`; split there, each wall sees two saddles that wind
/// it and two lenses inside the other cylinder, joined at those points.
fn crossing_cylinder_arcs(
    c1: &brepkit_math::surfaces::CylindricalSurface,
    c2: &brepkit_math::surfaces::CylindricalSurface,
) -> Result<Vec<RawCurve>, AlgoError> {
    use std::f64::consts::{FRAC_PI_2, PI};

    let (a1, a2) = (c1.axis(), c2.axis());
    let r = c1.radius();
    let m = a1.cross(a2).normalize()?;
    // Where the axes meet: the point of axis 1 closest to axis 2.
    let w = c1.origin() - c2.origin();
    let alpha = a1.dot(a2);
    let s = (alpha * w.dot(a2) - w.dot(a1)) / (1.0 - alpha * alpha);
    let o = c1.origin() + a1 * s;
    let mut arcs = Vec::with_capacity(8);
    for d in [a1 + a2, a1 - a2] {
        let d = d.normalize()?;
        // `d` leans from axis 1 by half the angle to axis 2 (or its
        // supplement); its component across axis 1 reaches radius `r`.
        let across = (1.0 - d.dot(a1).powi(2)).max(0.0).sqrt();
        let ellipse =
            brepkit_math::curves::Ellipse3D::with_axes(o, d.cross(m), r / across, r, d, m)?;
        // Each half in two at its major vertex: an open arc reads as its
        // shorter way round between its ends, which a half turn lacks.
        for t_range in [
            (-FRAC_PI_2, 0.0),
            (0.0, FRAC_PI_2),
            (FRAC_PI_2, PI),
            (PI, PI + FRAC_PI_2),
        ] {
            let p_start = ParametricCurve::evaluate(&ellipse, t_range.0);
            let p_end = ParametricCurve::evaluate(&ellipse, t_range.1);
            let samples = (0..=16).map(|k| {
                let t = t_range.0 + (t_range.1 - t_range.0) * f64::from(k) / 16.0;
                ParametricCurve::evaluate(&ellipse, t)
            });
            arcs.push(RawCurve {
                bbox: Aabb3::from_points(samples),
                curve: EdgeCurve::Ellipse(ellipse.clone()),
                t_range,
                p_start,
                p_end,
            });
        }
    }
    Ok(arcs)
}

/// Whether each end of `arcs` that both faces reach lies on the boundary of
/// one of them: two rounds of one plane face touch where they leave it, and
/// their section starts there. A touch inside both faces (a rod through a
/// ring) is a crossing of two sections that no face's outline holds, which
/// the face splitter does not take apart. An edge a face runs along twice is
/// its seam, not its boundary.
///
/// The touches lie a tube radius over and under the torus's middle plane. A
/// face reaches one only where its outline does: the line, or the circle, of
/// a tube's highest points runs off a face over the outline (a whole ring's
/// over its seam). Boxes alone would let in the touch on the tubes' far
/// side, for a part turned out of square.
fn meet_on_an_edge(
    topo: &Topology,
    (fa, box_a): (FaceId, &Aabb3),
    (fb, box_b): (FaceId, &Aabb3),
    torus: &brepkit_math::surfaces::ToroidalSurface,
    arcs: &[RawCurve],
    tol: Tolerance,
) -> Result<bool, AlgoError> {
    const SAMPLES: u32 = 32;
    let near = tol.linear * 10.0;
    let height = |p: Point3| (p - torus.center()).dot(torus.z_axis());
    let mut heights = Vec::with_capacity(2);
    for face in [fa, fb] {
        let mut range = (f64::INFINITY, f64::NEG_INFINITY);
        for edge in face_boundary_edges(topo, face) {
            let (a, b) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            // A whole ring's seams can be placeholders of no length, its
            // outline then nowhere: it reaches every height.
            if edge.start() == edge.end() && matches!(edge.curve(), EdgeCurve::Line) {
                range = (f64::NEG_INFINITY, f64::INFINITY);
                break;
            }
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            for k in 0..=SAMPLES {
                let t = (t1 - t0).madd(f64::from(k) / f64::from(SAMPLES), t0);
                let h = height(edge.curve().evaluate_with_endpoints(t, a, b));
                range = (range.0.min(h), range.1.max(h));
            }
        }
        heights.push(range);
    }
    // More than the samples can fall short of a tube's highest point.
    let slack = 0.1 * torus.minor_radius();
    let mut edges = Vec::new();
    for face in [fa, fb] {
        let uses = brepkit_topology::explorer::face_edges(topo, face)?;
        for edge in uses {
            let data = topo.face(face)?;
            let mut turns = 0;
            for wire in std::iter::once(data.outer_wire()).chain(data.inner_wires().iter().copied())
            {
                turns += topo
                    .wire(wire)?
                    .edges()
                    .iter()
                    .filter(|oe| oe.edge() == edge)
                    .count();
            }
            if turns == 1 {
                edges.push(edge);
            }
        }
    }
    for p in arcs.iter().flat_map(|arc| [arc.p_start, arc.p_end]) {
        let reached = |b: &Aabb3| {
            let (lo, hi) = (b.min, b.max);
            (lo.x() - near..=hi.x() + near).contains(&p.x())
                && (lo.y() - near..=hi.y() + near).contains(&p.y())
                && (lo.z() - near..=hi.z() + near).contains(&p.z())
        };
        let h = height(p);
        let level = heights
            .iter()
            .all(|&(lo, hi)| h >= lo - slack && h <= hi + slack);
        if !level || !reached(box_a) || !reached(box_b) {
            continue;
        }
        let mut held = false;
        for &id in &edges {
            let t = super::phase_ve::project_point_on_edge(topo, id, p)?;
            let edge = topo.edge(id)?;
            let (a, b) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            if (edge.curve().evaluate_with_endpoints(t, a, b) - p).length() <= near {
                held = true;
                break;
            }
        }
        if !held {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The section of a cylinder and a torus of one tube radius `r`, the
/// cylinder's axis lying in the torus's middle plane and crossing its centre
/// circle (two rounds of one radius on one plane face, one along a line and
/// one along an arc). At each height the cylinder is `w` from its axis and
/// the torus `w` from its centre circle, the same `w`, so the section lies
/// where those two distances are equal: over the middle plane, on curves
/// that cross where the axis crosses the centre circle, and in space at the
/// two points above and below, where the surfaces touch. Marched, a curve
/// turns from one branch to the other there. Each branch comes back in the
/// arcs between its touch points, fitted within 1e-9 of both surfaces.
///
/// At `w` a branch lies `q` along the axis from the centre's foot, where
/// `q^2 = (R - t off)(R + t off + 2 w)` for the ring's radius `R`, the axis
/// `off` from the centre and `t` the side the branch takes. Where that runs
/// out before the tube's inside (`w = -r`), the branch turns back there: its
/// inner arcs join the touches at one height, on either side of the foot,
/// rather than the two over each other.
///
/// `None` for any other pair, where the axis passes too near the centre
/// circle's edge, a branch turns back too near the tube's inside, or a fit
/// falls short.
fn level_tube_arcs(
    cylinder: &brepkit_math::surfaces::CylindricalSurface,
    torus: &brepkit_math::surfaces::ToroidalSurface,
) -> Result<Option<Vec<RawCurve>>, AlgoError> {
    use std::f64::consts::{FRAC_PI_2, PI};
    const MOST_SPANS: u32 = 1024;
    let tol = Tolerance::new().linear;
    let (ring, r) = (torus.major_radius(), torus.minor_radius());
    let (up, along) = (torus.z_axis(), cylinder.axis());
    let from_centre = cylinder.origin() - torus.center();
    if (cylinder.radius() - r).abs() > tol
        || ring <= r
        || along.dot(up).abs() * (ring + r) > tol
        || (from_centre - along * from_centre.dot(along)).dot(up).abs() > tol
    {
        return Ok(None);
    }
    let across = up.cross(along).normalize()?;
    let along = across.cross(up);
    let off = from_centre.dot(across);
    let margin = 1e-3 * r;
    let mut branches: Vec<Box<dyn Fn(f64) -> Point3 + '_>> = Vec::with_capacity(8);
    let at = move |turn: f64, w: f64, q: f64, height: f64| {
        torus.center() + across * turn.madd(w, off) + along * q + up * height
    };
    for turn in [1.0, -1.0] {
        let (steady, foot) = (ring - turn * off, ring + turn * off);
        if steady < margin || foot < margin || (foot - 2.0 * r).abs() < margin {
            return Ok(None);
        }
        let round = move |side: f64, from: f64, f: f64| {
            let (sin, cos) = PI.madd(f, from).sin_cos();
            let w = r * cos;
            let q = (steady * 2.0f64.madd(w, foot)).max(0.0).sqrt();
            at(turn, w, side * q, r * sin)
        };
        for side in [1.0, -1.0] {
            branches.push(Box::new(move |f| round(side, -FRAC_PI_2, f)));
        }
        if foot > 2.0 * r {
            for side in [1.0, -1.0] {
                branches.push(Box::new(move |f| round(side, FRAC_PI_2, f)));
            }
        } else {
            let widest = (steady * foot).sqrt();
            for side in [1.0, -1.0] {
                branches.push(Box::new(move |f| {
                    let q = widest * (-2.0f64).madd(f, 1.0);
                    let w = 0.5 * (q * q / steady - foot);
                    at(turn, w, q, side * ((r - w) * (r + w)).max(0.0).sqrt())
                }));
            }
        }
    }
    let mut arcs = Vec::with_capacity(8);
    for at in branches {
        let off_both = |p: Point3| -> f64 {
            let q = p - cylinder.origin();
            let axial = cylinder.axis() * q.dot(cylinder.axis());
            let c = p - torus.center();
            let height = c.dot(up);
            let tube = ((c - up * height).length() - ring).hypot(height);
            ((q - axial).length() - cylinder.radius())
                .abs()
                .max((tube - r).abs())
        };
        let mut spans = 32;
        let curve = loop {
            let points: Vec<Point3> = (0..=spans)
                .map(|k| at(f64::from(k) / f64::from(spans)))
                .collect();
            let curve = brepkit_math::nurbs::fitting::interpolate(&points, 3)?;
            let (t0, t1) = curve.domain();
            // The surfaces' own mismatch is no fault of the fit.
            let own = points.iter().map(|&p| off_both(p)).fold(0.0, f64::max);
            let checks = 4 * spans;
            let gap = (0..=checks)
                .map(|k| {
                    let f = f64::from(k) / f64::from(checks);
                    off_both(curve.evaluate((t1 - t0).madd(f, t0)))
                })
                .fold(0.0, f64::max);
            if gap <= 1e-9_f64.max(1e-12 * (ring + r)) + own {
                break Some(curve);
            }
            spans *= 2;
            if spans > MOST_SPANS {
                break None;
            }
        };
        let Some(curve) = curve else {
            return Ok(None);
        };
        let t_range = curve.domain();
        arcs.push(RawCurve {
            bbox: Aabb3::from_points(curve.control_points().iter().copied()),
            p_start: curve.evaluate(t_range.0),
            p_end: curve.evaluate(t_range.1),
            curve: EdgeCurve::NurbsCurve(curve),
            t_range,
        });
    }
    Ok(Some(arcs))
}

/// Exact section circles and ellipses as raw curves over their full turn.
fn exact_raw_curves(exacts: Vec<analytic_intersection::ExactIntersectionCurve>) -> Vec<RawCurve> {
    let domain = (0.0, std::f64::consts::TAU);
    exacts
        .into_iter()
        .filter_map(|exact| match exact {
            analytic_intersection::ExactIntersectionCurve::Circle(circle) => Some(RawCurve {
                bbox: circle_bbox(&circle),
                p_start: ParametricCurve::evaluate(&circle, domain.0),
                p_end: ParametricCurve::evaluate(&circle, domain.1),
                curve: EdgeCurve::Circle(circle),
                t_range: domain,
            }),
            analytic_intersection::ExactIntersectionCurve::Ellipse(ellipse) => Some(RawCurve {
                bbox: ellipse_bbox(&ellipse),
                p_start: ParametricCurve::evaluate(&ellipse, domain.0),
                p_end: ParametricCurve::evaluate(&ellipse, domain.1),
                curve: EdgeCurve::Ellipse(ellipse),
                t_range: domain,
            }),
            analytic_intersection::ExactIntersectionCurve::Points(_) => None,
        })
        .collect()
}

/// Whether a plane (not perpendicular to the axis) passes through a cone's
/// apex, where its section is a pair of rulings rather than a conic.
fn plane_holds_apex(normal: Vec3, d: f64, cone: &brepkit_math::surfaces::ConicalSurface) -> bool {
    let apex = cone.apex() - Point3::new(0.0, 0.0, 0.0);
    let Ok(unit) = normal.normalize() else {
        return false;
    };
    let offset = unit.dot(apex) - d / normal.length();
    // The linear tolerance, widened only by the rounding of far-off
    // coordinates: a plane a model unit from the apex never qualifies.
    let tol = Tolerance::new().linear.max(1e-12 * apex.length());
    offset.abs() <= tol && unit.dot(cone.axis()).abs() < 1.0 - 1e-9
}

/// The rulings a plane through a cone's apex cuts: the generators `g(u)`
/// lying in the plane, `n·g(u) = 0`, each a line from the apex along its
/// real nappe, trimmed to the two faces' AABBs. A plane touching the cone
/// along a single ruling never splits a face and is skipped.
fn plane_cone_apex_rulings(
    normal: Vec3,
    cone: &brepkit_math::surfaces::ConicalSurface,
    bbox_a: &Aabb3,
    bbox_b: &Aabb3,
) -> Vec<RawCurve> {
    // g(u) = cos a·(cos u·X + sin u·Y) + sin a·axis, so n·g(u) = 0 reads
    // A cos u + B sin u = −C.
    let (sin_a, cos_a) = cone.half_angle().sin_cos();
    let a = cos_a * normal.dot(cone.x_axis());
    let b = cos_a * normal.dot(cone.y_axis());
    let c = sin_a * normal.dot(cone.axis());
    let amp = a.hypot(b);
    if amp < 1e-12 {
        return Vec::new();
    }
    let ratio = -c / amp;
    if ratio.abs() > 1.0 - 1e-9 {
        return Vec::new();
    }
    let phi = b.atan2(a);
    let delta = ratio.acos();
    let apex = cone.apex();
    let mut results = Vec::new();
    for u in [phi + delta, phi - delta] {
        let Ok(dir) = (cone.evaluate(u, 1.0) - apex).normalize() else {
            continue;
        };
        let (t0, t1) = trim_t_range_to_aabb(apex, dir, bbox_a, bbox_b);
        let t_range = (t0.max(0.0), t1);
        if t_range.1 - t_range.0 < 1e-9 {
            continue;
        }
        let p0 = apex + dir * t_range.0;
        let p1 = apex + dir * t_range.1;
        let bbox = Aabb3 {
            min: Point3::new(p0.x().min(p1.x()), p0.y().min(p1.y()), p0.z().min(p1.z())),
            max: Point3::new(p0.x().max(p1.x()), p0.y().max(p1.y()), p0.z().max(p1.z())),
        };
        results.push(RawCurve {
            curve: EdgeCurve::Line,
            bbox,
            t_range,
            p_start: p0,
            p_end: p1,
        });
    }
    results
}

/// Analytic-analytic surface intersection using marching.
fn analytic_analytic_intersection(
    a: &analytic_intersection::AnalyticSurface<'_>,
    b: &analytic_intersection::AnalyticSurface<'_>,
    v_range_a: Option<(f64, f64)>,
    v_range_b: Option<(f64, f64)>,
    bbox_a: &Aabb3,
    bbox_b: &Aabb3,
) -> Result<Vec<RawCurve>, AlgoError> {
    // The two faces meet only inside both their boxes; a pair whose boxes
    // merely touch collapses the overlap to a point on that axis.
    let span = |lo_a: f64, lo_b: f64, hi_a: f64, hi_b: f64| {
        let (lo, hi) = (lo_a.max(lo_b), hi_a.min(hi_b));
        if lo <= hi {
            (lo, hi)
        } else {
            let mid = 0.5 * (lo + hi);
            (mid, mid)
        }
    };
    let (x0, x1) = span(
        bbox_a.min.x(),
        bbox_b.min.x(),
        bbox_a.max.x(),
        bbox_b.max.x(),
    );
    let (y0, y1) = span(
        bbox_a.min.y(),
        bbox_b.min.y(),
        bbox_a.max.y(),
        bbox_b.max.y(),
    );
    let (z0, z1) = span(
        bbox_a.min.z(),
        bbox_b.min.z(),
        bbox_a.max.z(),
        bbox_b.max.z(),
    );
    let region = Aabb3 {
        min: Point3::new(x0, y0, z0),
        max: Point3::new(x1, y1, z1),
    };
    let isect_curves = analytic_intersection::intersect_analytic_analytic_in_region(
        *a, *b, 32, v_range_a, v_range_b, region,
    )?;

    let mut results = Vec::new();
    for ic in isect_curves {
        let domain = ic.curve.domain();
        let bbox = nurbs_curve_bbox(&ic.curve);
        let p_start = ParametricCurve::evaluate(&ic.curve, domain.0);
        let p_end = ParametricCurve::evaluate(&ic.curve, domain.1);
        results.push(RawCurve {
            curve: EdgeCurve::NurbsCurve(ic.curve),
            bbox,
            t_range: domain,
            p_start,
            p_end,
        });
    }

    Ok(results)
}

/// Whether every point lies on one edge of `nurbs`'s parameter domain, as
/// a section does where the plane holds that edge of the face.
fn runs_along_an_edge(
    nurbs: &brepkit_math::nurbs::surface::NurbsSurface,
    points: &[nurbs_isect::IntersectionPoint],
) -> bool {
    let (u_lo, u_hi) = nurbs.domain_u();
    let (v_lo, v_hi) = nurbs.domain_v();
    let (du, dv) = (1e-9 * (u_hi - u_lo), 1e-9 * (v_hi - v_lo));
    let along = |at: fn(&nurbs_isect::IntersectionPoint) -> f64, edge: f64, slack: f64| {
        points.iter().all(|p| (at(p) - edge).abs() <= slack)
    };
    along(|p| p.param1.0, u_lo, du)
        || along(|p| p.param1.0, u_hi, du)
        || along(|p| p.param1.1, v_lo, dv)
        || along(|p| p.param1.1, v_hi, dv)
}

/// How far, in spans of the domain, `mid` lies from the nearest of the
/// section's `curves` other than the one at `index`, measured round a closed
/// direction's seam the shorter way. A contact along the seam itself comes
/// back as two curves, one at each of its sides: the curve at the other
/// side is the same one, not a neighbour.
fn gap_to_others(
    curves: &[nurbs_isect::IntersectionCurve],
    index: usize,
    mid: (f64, f64),
    ((u_lo, u_hi), (v_lo, v_hi)): ((f64, f64), (f64, f64)),
    (u_closed, v_closed): (bool, bool),
) -> f64 {
    let (wide, tall) = (u_hi - u_lo, v_hi - v_lo);
    let short = |x: f64, closed: bool| if closed { x - x.round() } else { x };
    let from = |q: &nurbs_isect::IntersectionPoint| {
        (
            short((q.param1.0 - mid.0) / wide, u_closed),
            short((q.param1.1 - mid.1) / tall, v_closed),
        )
    };
    // Which side of a closed direction's seam all of a curve lies on.
    let side = |c: &[nurbs_isect::IntersectionPoint],
                (lo, hi): (f64, f64),
                at: fn(&nurbs_isect::IntersectionPoint) -> f64| {
        let on = |edge: f64| c.iter().all(|q| (at(q) - edge).abs() <= 1e-12 * (hi - lo));
        if on(lo) {
            Some(false)
        } else if on(hi) {
            Some(true)
        } else {
            None
        }
    };
    let ours = &curves[index].points;
    let copy = |c: &[nurbs_isect::IntersectionPoint]| {
        let across = |closed: bool,
                      range: (f64, f64),
                      at: fn(&nurbs_isect::IntersectionPoint) -> f64| {
            closed
                && matches!((side(ours, range, at), side(c, range, at)), (Some(a), Some(b)) if a != b)
        };
        across(u_closed, (u_lo, u_hi), |q| q.param1.0)
            || across(v_closed, (v_lo, v_hi), |q| q.param1.1)
    };
    curves
        .iter()
        .enumerate()
        .filter(|&(j, c)| j != index && !copy(&c.points))
        .map(|(_, c)| {
            let single = (c.points.len() == 1).then(|| {
                let (x, y) = from(&c.points[0]);
                x.hypot(y)
            });
            let spans = c.points.windows(2).map(|pair| {
                // The segment's far end on the near end's side of a seam.
                let (ax, ay) = from(&pair[0]);
                let (bx, by) = (
                    ax + short((pair[1].param1.0 - pair[0].param1.0) / wide, u_closed),
                    ay + short((pair[1].param1.1 - pair[0].param1.1) / tall, v_closed),
                );
                let (dx, dy) = (bx - ax, by - ay);
                let length = dx.madd(dx, dy * dy);
                let t = if length > 0.0 {
                    (-ax.madd(dx, ay * dy) / length).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                t.madd(dx, ax).hypot(t.madd(dy, ay))
            });
            single
                .into_iter()
                .chain(spans)
                .fold(f64::INFINITY, f64::min)
        })
        .fold(f64::INFINITY, f64::min)
}

/// Whether the plane only touches `nurbs` along the section through
/// `points`, without crossing it.
///
/// The surface's normal lies along the plane's at every point, and across
/// the curve at its middle point the surface stays on one side of the
/// plane. Where the surface crosses with its normal along the plane's, as
/// `z = x³` crosses `z = 0`, the curve parts the regions either side. Each
/// side's probe starts a billionth of the domain across and widens tenfold
/// while the surface stays within rounding of the plane, as across
/// `z = x⁷`, but stops short of halfway to the section's nearest other
/// curve, so that it tells the side before another branch comes between;
/// a curve whose sides no probe tells stays. On a closed surface the probes
/// wrap round its seam.
fn touches_along(
    nurbs: &brepkit_math::nurbs::surface::NurbsSurface,
    normal: Vec3,
    d: f64,
    curves: &[nurbs_isect::IntersectionCurve],
    index: usize,
) -> bool {
    let points = &curves[index].points;
    let tangent = |p: &nurbs_isect::IntersectionPoint| {
        nurbs
            .normal(p.param1.0, p.param1.1)
            .is_ok_and(|n| n.cross(normal).length() <= 1e-9 * normal.length())
    };
    if points.len() < 2 || !points.iter().all(tangent) {
        return false;
    }
    let (u_lo, u_hi) = nurbs.domain_u();
    let (v_lo, v_hi) = nurbs.domain_v();
    let (wide, tall) = (u_hi - u_lo, v_hi - v_lo);
    let k = points.len() / 2;
    let (a, b) = (
        points[k - 1].param1,
        points[(k + 1).min(points.len() - 1)].param1,
    );
    // Across the curve in parameters scaled to the domain.
    let (tu, tv) = ((b.0 - a.0) / wide, (b.1 - a.1) / tall);
    let len = tu.hypot(tv);
    if len == 0.0 {
        return false;
    }
    let mid = points[k].param1;
    let rounding = 4.0
        * f64::EPSILON
        * nurbs
            .control_points()
            .iter()
            .flatten()
            .map(|p| {
                (normal.x() * p.x()).abs()
                    + (normal.y() * p.y()).abs()
                    + (normal.z() * p.z()).abs()
                    + d.abs()
            })
            .fold(0.0, f64::max);
    // Round a closed direction's seam, onto the domain's far side.
    let wrap = |x: f64, lo: f64, hi: f64, closed: bool| {
        if closed {
            (x - lo).rem_euclid(hi - lo) + lo
        } else {
            x.clamp(lo, hi)
        }
    };
    let (u_closed, v_closed) = (nurbs.is_periodic_u(), nurbs.is_periodic_v());
    let side = |reach: f64| {
        let u = wrap((reach * wide).madd(-tv / len, mid.0), u_lo, u_hi, u_closed);
        let v = wrap((reach * tall).madd(tu / len, mid.1), v_lo, v_hi, v_closed);
        let p = nurbs.evaluate(u, v);
        normal.dot(Vec3::new(p.x(), p.y(), p.z())) - d
    };
    // No probe reaches halfway to another curve of the section, so that
    // none passes beyond it.
    let gap = gap_to_others(
        curves,
        index,
        mid,
        ((u_lo, u_hi), (v_lo, v_hi)),
        (u_closed, v_closed),
    );
    let nearest = |sign: f64| {
        [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
            .into_iter()
            .take_while(|&reach| reach < 0.5 * gap)
            .map(|reach| side(sign * reach))
            .find(|f| f.abs() > rounding)
    };
    match (nearest(1.0), nearest(-1.0)) {
        (Some(left), Some(right)) => left * right > 0.0,
        _ => false,
    }
}

/// Plane-NURBS intersection over the whole surface.
#[cfg(test)]
fn plane_nurbs_intersection(
    normal: Vec3,
    d: f64,
    nurbs: &brepkit_math::nurbs::surface::NurbsSurface,
) -> Result<Vec<RawCurve>, AlgoError> {
    plane_nurbs_section(normal, d, nurbs, None)
}

/// Plane-NURBS intersection between two faces.
///
/// Only the section within both faces' boxes can lie on both faces, so only
/// its runs there are kept, refined to hold to the true section.
fn plane_nurbs_intersection_in(
    normal: Vec3,
    d: f64,
    nurbs: &brepkit_math::nurbs::surface::NurbsSurface,
    bbox_a: &Aabb3,
    bbox_b: &Aabb3,
) -> Result<Vec<RawCurve>, AlgoError> {
    let region = Aabb3 {
        min: Point3::new(
            bbox_a.min.x().max(bbox_b.min.x()),
            bbox_a.min.y().max(bbox_b.min.y()),
            bbox_a.min.z().max(bbox_b.min.z()),
        ),
        max: Point3::new(
            bbox_a.max.x().min(bbox_b.max.x()),
            bbox_a.max.y().min(bbox_b.max.y()),
            bbox_a.max.z().min(bbox_b.max.z()),
        ),
    }
    .expanded(Tolerance::new().linear * 10.0);
    plane_nurbs_section(normal, d, nurbs, Some(region))
}

/// The section of `nurbs` by the plane, kept within `region` if given.
fn plane_nurbs_section(
    normal: Vec3,
    d: f64,
    nurbs: &brepkit_math::nurbs::surface::NurbsSurface,
    region: Option<Aabb3>,
) -> Result<Vec<RawCurve>, AlgoError> {
    let isect_curves =
        nurbs_isect::intersect_plane_nurbs_in_region(nurbs, normal, d, NURBS_SAMPLES, region)?;

    let mut results = Vec::new();
    let touching: Vec<bool> = (0..isect_curves.len())
        .map(|k| touches_along(nurbs, normal, d, &isect_curves, k))
        .collect();
    for (ic, touches) in isect_curves.into_iter().zip(touching) {
        // A point where the plane touches the surface splits neither face,
        // nor a curve along which the surface touches the plane from one
        // side, and a curve along one of the face's own edges is that edge.
        if ic.points.len() < 2 || touches || runs_along_an_edge(nurbs, &ic.points) {
            continue;
        }
        let domain = ic.curve.domain();
        let bbox = nurbs_curve_bbox(&ic.curve);
        let p_start = ParametricCurve::evaluate(&ic.curve, domain.0);
        let p_end = ParametricCurve::evaluate(&ic.curve, domain.1);
        results.push(RawCurve {
            curve: EdgeCurve::NurbsCurve(ic.curve),
            bbox,
            t_range: domain,
            p_start,
            p_end,
        });
    }

    Ok(results)
}

/// NURBS-NURBS intersection.
/// The sections of two coincident B-spline faces: each face's boundary
/// edges lying on the other's surface. Where one face lies on the other
/// (a tool's side flush on a part's wall) these are the outline the wall
/// is split along; the trim to both faces that follows keeps the stretch
/// inside each.
fn coincident_boundary_curves(
    topo: &Topology,
    (fa, na): (FaceId, &brepkit_math::nurbs::surface::NurbsSurface),
    (fb, nb): (FaceId, &brepkit_math::nurbs::surface::NurbsSurface),
) -> Vec<RawCurve> {
    const GAP: f64 = 1e-6;
    let mut out: Vec<RawCurve> = Vec::new();
    for (face, onto) in [(fb, na), (fa, nb)] {
        for edge in face_boundary_edges(topo, face) {
            let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                continue;
            };
            let (sp, ep) = (sv.point(), ev.point());
            let curve = edge.curve();
            let (t0, t1) = curve.domain_with_endpoints(sp, ep);
            let samples: Vec<Point3> = (0..=16)
                .map(|k| {
                    curve.evaluate_with_endpoints(t0 + (t1 - t0) * f64::from(k) / 16.0, sp, ep)
                })
                .collect();
            let lies = samples.iter().all(|&p| {
                brepkit_math::nurbs::projection::project_point_to_surface(onto, p, GAP * 1e-2)
                    .is_ok_and(|proj| proj.distance <= GAP)
            });
            // An edge both faces hold is already shared.
            let dup = out.iter().any(|r| {
                ((r.p_start - sp).length() <= GAP && (r.p_end - ep).length() <= GAP)
                    || ((r.p_start - ep).length() <= GAP && (r.p_end - sp).length() <= GAP)
            });
            if !lies || dup || (sp - ep).length() <= GAP {
                continue;
            }
            out.push(forward_raw(
                curve.clone(),
                Aabb3::from_points(samples.iter().copied()),
                (t0, t1),
                (sp, ep),
            ));
        }
    }
    out
}

fn nurbs_nurbs_intersection(
    na: &brepkit_math::nurbs::surface::NurbsSurface,
    nb: &brepkit_math::nurbs::surface::NurbsSurface,
) -> Result<Vec<RawCurve>, AlgoError> {
    let isect_curves = nurbs_isect::intersect_nurbs_nurbs(na, nb, NURBS_SAMPLES, NURBS_MARCH_STEP)?;

    let mut results = Vec::new();
    for ic in isect_curves {
        // A point where the patches touch splits neither face.
        if ic.points.len() < 2 {
            continue;
        }
        let domain = ic.curve.domain();
        let bbox = nurbs_curve_bbox(&ic.curve);
        let p_start = ParametricCurve::evaluate(&ic.curve, domain.0);
        let p_end = ParametricCurve::evaluate(&ic.curve, domain.1);
        results.push(RawCurve {
            curve: EdgeCurve::NurbsCurve(ic.curve),
            bbox,
            t_range: domain,
            p_start,
            p_end,
        });
    }

    Ok(results)
}

/// Quadric × NURBS intersection: convert the analytic surface to its exact
/// rational NURBS (over the face's v-range for a cylinder or cone) and march
/// it against the partner. This arm used to return no curves ("deferred to
/// later phases" — no such phase existed), so any boolean pairing a quadric
/// with a NURBS face silently never split either side: the NURBS solid's
/// kept pieces and the quadric's kept pieces shared no seam and the result
/// shelled apart (the kumiko wedge × ruled-strut fuse).
fn analytic_nurbs_intersection(
    surf: &FaceSurface,
    v_range: Option<(f64, f64)>,
    nurbs: &brepkit_math::nurbs::surface::NurbsSurface,
) -> Result<Vec<RawCurve>, AlgoError> {
    // Cylinder and cone are unbounded along their axis; without a stored
    // v-range, bound the band by the NURBS partner's control-point extent
    // projected on the axis (convex hull property), padded so a curve
    // grazing the ends is not clipped.
    let axial_range = |origin: Point3, axis: Vec3| -> (f64, f64) {
        let mut lo = f64::MAX;
        let mut hi = f64::MIN;
        for row in nurbs.control_points() {
            for p in row {
                let v = (*p - origin).dot(axis);
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        let pad = (hi - lo).abs().madd(0.1, 1.0);
        (lo - pad, hi + pad)
    };
    // The partner's control points hold it, so they bound where along the
    // axis it can meet the surface; a band much longer than that leaves the
    // intersector seeding a long patch for a short crossing near one end.
    let band = |near: (f64, f64)| v_range.map_or(near, |(v0, v1)| (v0.max(near.0), v1.min(near.1)));
    let converted = match surf {
        FaceSurface::Cylinder(c) => {
            let (v0, v1) = band(axial_range(c.origin(), c.axis()));
            if v0 >= v1 {
                return Ok(Vec::new());
            }
            c.to_nurbs(v0, v1)
        }
        FaceSurface::Cone(c) => {
            // A cone's `v` runs along its generator, `sin(half_angle)` of it
            // along the axis.
            let (h0, h1) = axial_range(c.apex(), c.axis());
            let along = c.half_angle().sin();
            let (v0, v1) = band((h0 / along, h1 / along));
            if v0 >= v1 {
                return Ok(Vec::new());
            }
            c.to_rational_nurbs(v0, v1)
        }
        FaceSurface::Sphere(s) => s.to_rational_nurbs(),
        FaceSurface::Torus(t) => t.to_rational_nurbs(),
        _ => return Ok(Vec::new()),
    };
    nurbs_nurbs_intersection(&converted?, nurbs)
}

/// Compute AABB for a circle.
fn circle_bbox(circle: &brepkit_math::curves::Circle3D) -> Aabb3 {
    let n = 16;
    let points: Vec<Point3> = (0..=n)
        .map(|i| {
            let t = std::f64::consts::TAU * (i as f64 / n as f64);
            ParametricCurve::evaluate(circle, t)
        })
        .collect();
    Aabb3::from_points(points)
}

/// Compute AABB for an ellipse.
fn ellipse_bbox(ellipse: &brepkit_math::curves::Ellipse3D) -> Aabb3 {
    let n = 16;
    let points: Vec<Point3> = (0..=n)
        .map(|i| {
            let t = std::f64::consts::TAU * (i as f64 / n as f64);
            ParametricCurve::evaluate(ellipse, t)
        })
        .collect();
    Aabb3::from_points(points)
}

/// Find an existing vertex on a face's boundary within tolerance of a point.
///
/// Iterates the face's outer wire vertices and returns the first one
/// within `tol.linear` of `point`. This implements the "PutPavesOnCurve"
/// vertex snapping: intersection curve endpoints at face boundaries reuse
/// the face's existing boundary vertices instead of creating duplicates.
pub(super) fn find_nearby_face_vertex(
    topo: &Topology,
    face_id: FaceId,
    point: Point3,
    tol: Tolerance,
) -> Option<brepkit_topology::vertex::VertexId> {
    let face = topo.face(face_id).ok()?;
    let wire = topo.wire(face.outer_wire()).ok()?;
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        for &vid in &[edge.start(), edge.end()] {
            let vpt = topo.vertex(vid).ok()?.point();
            if (vpt - point).length() < tol.linear {
                return Some(vid);
            }
        }
    }
    None
}

/// Find an existing boundary vertex of either face that lies on a closed
/// section curve, returning the vertex, its curve parameter, and its 3D
/// position.
///
/// Scans the outer and inner wires of both faces and returns the first
/// vertex whose distance to the curve is within `tol.linear`. Only
/// analytic closed curves (Circle, Ellipse) are supported.
fn find_boundary_vertex_on_curve(
    topo: &Topology,
    face_a: FaceId,
    face_b: FaceId,
    curve: &EdgeCurve,
    tol: Tolerance,
) -> Option<(brepkit_topology::vertex::VertexId, f64, Point3)> {
    let project_eval = |p: Point3| -> Option<(f64, Point3)> {
        match curve {
            EdgeCurve::Circle(c) => {
                let t = c.project(p);
                Some((t, c.evaluate(t)))
            }
            EdgeCurve::Ellipse(e) => {
                let t = e.project(p);
                Some((t, e.evaluate(t)))
            }
            EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => None,
        }
    };

    for fid in [face_a, face_b] {
        let Ok(face) = topo.face(fid) else {
            continue;
        };
        let wires: Vec<brepkit_topology::wire::WireId> = std::iter::once(face.outer_wire())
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
                for vid in [edge.start(), edge.end()] {
                    let Ok(v) = topo.vertex(vid) else {
                        continue;
                    };
                    let p = v.point();
                    let (t, foot) = project_eval(p)?;
                    if (foot - p).length() < tol.linear {
                        return Some((vid, t, p));
                    }
                }
            }
        }
    }
    None
}

/// Check whether a closed section circle properly crosses any boundary
/// edge (outer or inner wire) of either face.
///
/// Line boundary edges count via segment intersection, ignoring hits at
/// the segment endpoints (a seam line legitimately starts on the circle).
/// Circle boundary edges count via the coplanar circle-circle relation:
/// two distinct coplanar circles cross when the in-plane center distance
/// lies strictly between `|r1 - r2|` and `r1 + r2`. Other curve types are
/// not checked.
fn closed_circle_crosses_face_boundaries(
    topo: &Topology,
    face_a: FaceId,
    face_b: FaceId,
    circle: &brepkit_math::curves::Circle3D,
    tol: Tolerance,
) -> bool {
    for fid in [face_a, face_b] {
        let Ok(face) = topo.face(fid) else {
            continue;
        };
        let wires: Vec<brepkit_topology::wire::WireId> = std::iter::once(face.outer_wire())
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
                match edge.curve() {
                    EdgeCurve::Line => {
                        let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end()))
                        else {
                            continue;
                        };
                        let (sp, ep) = (sv.point(), ev.point());
                        for (p, _) in circle.intersect_segment(sp, ep, tol.linear) {
                            let at_endpoint = (p - sp).length() < tol.linear * 10.0
                                || (p - ep).length() < tol.linear * 10.0;
                            if !at_endpoint {
                                return true;
                            }
                        }
                    }
                    EdgeCurve::Circle(b) => {
                        let coplanar = circle.normal().dot(b.normal()).abs() > 1.0 - 1e-9
                            && (b.center() - circle.center()).dot(circle.normal()).abs()
                                < tol.linear;
                        if !coplanar {
                            continue;
                        }
                        let d = (b.center() - circle.center()).length();
                        let (r1, r2) = (circle.radius(), b.radius());
                        if d > (r1 - r2).abs() + tol.linear && d < r1 + r2 - tol.linear {
                            return true;
                        }
                    }
                    EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => {}
                }
            }
        }
    }
    false
}

/// Find where a closed `Circle3D` section crosses the outer-wire
/// boundaries of the face pair.
///
/// Returns crossings as `(t_on_circle, point_3d)` sorted by `t`, with
/// duplicates removed. Only `Line`-curve boundary edges are considered.
///
/// Hits are collected per face. A face whose boundary yields more than
/// 4 hits is treated as circle-coincident (a chord polygon inscribed in
/// the circle — every chord endpoint lies on the circle, e.g. the
/// equator polygon of a faceted sphere whose great circle IS the
/// section): its hits describe the boundary itself rather than
/// entry/exit points, so they are excluded and only the other face's
/// crossings are used.
///
/// When the pair contains a sphere face, the surviving hits from BOTH
/// faces are unioned so the arcs are trimmed to the mutual overlap of
/// the two face regions (a sphere face has no seam structure, so its
/// noseam splitter needs arcs whose endpoints all land on the mutual
/// region boundary). For other analytic pairs (cylinder/cone laterals)
/// only the non-plane face's crossings are used — those surfaces keep
/// full closed section circles for the periodic band splitter, and
/// their seam-line hit must not combine with plane-boundary hits.
/// `pieces + 1` even samples of `0..=1`, with one more wherever `gap` turns
/// between them past zero by more than `clear`: a long edge can cross a small
/// circle and come back within one piece, the gap keeping its sign at both of
/// the piece's ends.
fn samples_with_dips(gap: &impl Fn(f64) -> f64, pieces: u32, clear: f64) -> Vec<f64> {
    let even: Vec<f64> = (0..=pieces)
        .map(|k| f64::from(k) / f64::from(pieces))
        .collect();
    let gaps: Vec<f64> = even.iter().map(|&f| gap(f)).collect();
    let mut samples = even.clone();
    for (k, &g) in gaps.iter().enumerate() {
        let (before, after) = (k.saturating_sub(1), (k + 1).min(gaps.len() - 1));
        // The gap is least about here, on one side of zero.
        if [gaps[before], gaps[after]]
            .iter()
            .any(|n| n * g <= 0.0 || n.abs() < g.abs())
        {
            continue;
        }
        let (mut lo, mut hi) = (even[before], even[after]);
        for _ in 0..80 {
            let third = (hi - lo) / 3.0;
            if gap(lo + third) * g.signum() < gap(hi - third) * g.signum() {
                hi -= third;
            } else {
                lo += third;
            }
        }
        let turn = f64::midpoint(lo, hi);
        if gap(turn) * g.signum() < -clear {
            samples.push(turn);
        }
    }
    samples.sort_by(f64::total_cmp);
    samples
}

/// Whether a closed section circle leaves a plane face: crosses a LINE
/// boundary edge at a point interior to that edge (not at a shared endpoint),
/// or runs off the face elsewhere.
///
/// Used to distinguish a prism-corner section arc that exits a plane face's
/// boundary (e.g. a notch corner straddling a wall's top edge) from a
/// periodic-band section circle that stays inside the plane face.
fn circle_exits_plane_boundary(
    topo: &Topology,
    plane_face: FaceId,
    circle: &brepkit_math::curves::Circle3D,
    tol: Tolerance,
) -> bool {
    let Ok(face) = topo.face(plane_face) else {
        return false;
    };
    let wires: Vec<brepkit_topology::wire::WireId> = std::iter::once(face.outer_wire())
        .chain(face.inner_wires().iter().copied())
        .collect();
    let tau = std::f64::consts::TAU;
    let mut probes: Vec<f64> = (0..32).map(|k| tau * f64::from(k) / 32.0).collect();
    for wid in wires {
        let Ok(wire) = topo.wire(wid) else {
            continue;
        };
        for oe in wire.edges() {
            let Ok(edge) = topo.edge(oe.edge()) else {
                continue;
            };
            let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                continue;
            };
            let (sp, ep) = (sv.point(), ev.point());
            if !matches!(edge.curve(), EdgeCurve::Line) {
                // A curved edge in the plane crosses the circle where its
                // distance from the centre passes the radius (a wall's
                // junction with the plane, bulging past it by a fraction of
                // a millimetre over an arc no probe below lands in).
                const PIECES: u32 = 64;
                let curve = edge.curve();
                let (t0, t1) = curve.domain_with_endpoints(sp, ep);
                let at = |f: f64| curve.evaluate_with_endpoints((t1 - t0).madd(f, t0), sp, ep);
                let off = |f: f64| (at(f) - circle.center()).length() - circle.radius();
                let samples = samples_with_dips(&off, PIECES, tol.linear * 10.0);
                for w in samples.windows(2) {
                    let (mut lo, mut hi) = (w[0], w[1]);
                    let (mut f_lo, f_hi) = (off(lo), off(hi));
                    if f_lo * f_hi >= 0.0 {
                        continue;
                    }
                    for _ in 0..60 {
                        let mid = f64::midpoint(lo, hi);
                        let f_mid = off(mid);
                        if (f_mid > 0.0) == (f_lo > 0.0) {
                            (lo, f_lo) = (mid, f_mid);
                        } else {
                            hi = mid;
                        }
                    }
                    let p = at(f64::midpoint(lo, hi));
                    let at_endpoint = (p - sp).length() < tol.linear * 10.0
                        || (p - ep).length() < tol.linear * 10.0;
                    if !at_endpoint {
                        return true;
                    }
                    probes.push(circle.project(p).rem_euclid(tau));
                }
                continue;
            }
            for (p, t) in circle.intersect_segment(sp, ep, tol.linear) {
                let at_endpoint =
                    (p - sp).length() < tol.linear * 10.0 || (p - ep).length() < tol.linear * 10.0;
                if !at_endpoint {
                    return true;
                }
                probes.push(t.rem_euclid(tau));
            }
        }
    }
    // A circle through two of the face's corners leaves it without crossing
    // an edge's interior (a bore's rim through the ends of a notch in the
    // face's top edge): it exits where any of it lies off the face. Each span
    // between consecutive corner hits and samples is probed at its middle as
    // well, so an off-face arc between two corners is read however narrow.
    let Ok(loops) = crate::classifier::FaceLoops2d::new(topo, plane_face) else {
        return false;
    };
    probes.sort_by(f64::total_cmp);
    let mut ts = (0..probes.len()).flat_map(|i| {
        let next = probes.get(i + 1).copied().unwrap_or(probes[0] + tau);
        [probes[i], 0.5 * (probes[i] + next)]
    });
    // The loops are sampled chords, so a sample off them must also be off the
    // face's true edges: a circle running along a convex rim lies outside
    // that rim's chords by their sagitta.
    ts.any(|t| {
        let p = circle.evaluate(t);
        loops.to_uv(p).is_some_and(|q| {
            !loops.contains(q)
                && std::iter::once(&loops.outer)
                    .chain(loops.holes.iter())
                    .filter(|lp| lp.len() >= 3)
                    .all(|lp| {
                        crate::builder::classify_2d::distance_to_polygon_boundary(q, lp)
                            > tol.linear * 100.0
                    })
                && !point_on_face_edges(topo, plane_face, p, tol.linear * 100.0)
        })
    })
}

/// Where a line parallel to `circle`'s axis crosses the circle, when it
/// stands on the circle's cylinder only to a fit's accuracy: a fitted wall's
/// rulings (a glyph's rounded corner) sit a few microns off the cylinder its
/// arcs were fitted to, past the exact crossing test, yet they bound the very
/// face the circle is cut from. The crossing is taken on the circle.
fn ruling_crossing(
    circle: &brepkit_math::curves::Circle3D,
    a: Point3,
    b: Point3,
    tol: Tolerance,
) -> Option<(f64, Point3)> {
    const FIT_BAND: f64 = 1e-4;
    let n = circle.normal();
    let d = b - a;
    let len = d.length();
    if len < tol.linear || (d.dot(n) / len).abs() < 1.0 - 1e-9 {
        return None;
    }
    let (h0, h1) = ((a - circle.center()).dot(n), (b - circle.center()).dot(n));
    if h0.min(h1) > tol.linear || h0.max(h1) < -tol.linear {
        return None;
    }
    // Read the fit where the line meets the circle's plane: a slight tilt
    // moves that point along the line's length.
    let q = a + d * (h0 / (h0 - h1)).clamp(0.0, 1.0);
    let v = q - circle.center();
    let radial = v - n * v.dot(n);
    let r = radial.length();
    if (r - circle.radius()).abs() > FIT_BAND || r < tol.linear {
        return None;
    }
    let t = circle.project(q).rem_euclid(std::f64::consts::TAU);
    Some((t, circle.evaluate(t)))
}

/// Where a closed section circle meets a face's outer boundary: each hit's
/// circle parameter, point, and the boundary edge it lies on. With
/// `rim_ends`, a rim on the circle itself meets it at the rim's ends.
fn circle_face_hits(
    topo: &Topology,
    fid: FaceId,
    circle: &brepkit_math::curves::Circle3D,
    rim_ends: bool,
    tol: Tolerance,
) -> Vec<(f64, Point3, Option<brepkit_topology::edge::EdgeId>)> {
    let mut hits: Vec<(f64, Point3, Option<brepkit_topology::edge::EdgeId>)> = Vec::new();
    let Ok(face) = topo.face(fid) else {
        return hits;
    };
    // A plane face's holes bound it as its rim does: a circle entering one
    // (a bore circle through a keyhole's tail) leaves the face there.
    let mut wire_ids = vec![face.outer_wire()];
    if matches!(face.surface(), FaceSurface::Plane { .. }) {
        wire_ids.extend(face.inner_wires().iter().copied());
    }
    let edges: Vec<brepkit_topology::wire::OrientedEdge> = wire_ids
        .iter()
        .filter_map(|&wid| topo.wire(wid).ok())
        .flat_map(|w| w.edges().iter().copied())
        .collect();
    for oe in &edges {
        let Ok(edge) = topo.edge(oe.edge()) else {
            continue;
        };
        let Ok(sv) = topo.vertex(edge.start()) else {
            continue;
        };
        let Ok(ev) = topo.vertex(edge.end()) else {
            continue;
        };
        let mut edge_hits: Vec<(f64, Point3, Option<brepkit_topology::edge::EdgeId>)> = Vec::new();
        match edge.curve() {
            EdgeCurve::Line => {
                for (p, t) in circle.intersect_segment(sv.point(), ev.point(), tol.linear) {
                    edge_hits.push((t, p, Some(oe.edge())));
                }
                if edge_hits.is_empty()
                    && let Some(hit) = ruling_crossing(circle, sv.point(), ev.point(), tol)
                {
                    edge_hits.push((hit.0, hit.1, Some(oe.edge())));
                }
            }
            // Arc boundary edges (a plane face rimmed by a cone/cylinder
            // corner): a section circle crossing them was invisible to the
            // Line-only scan, leaving an ODD crossing set: the arcs then
            // desynchronize `emit_split_circle_arcs`' cyclic pairing and
            // whole in-face spans vanish (the lite magnet-pad fuse).
            EdgeCurve::Circle(bc) => {
                const NS: usize = 128;
                let full = (sv.point() - ev.point()).length() < tol.linear;
                // A rim on the circle itself meets it everywhere: its ends
                // are where the face's boundary breaks, and the section
                // breaks there too, as it does where it runs along the other
                // face's boundary (a ball on a rod's end, whose end cap and
                // wall both meet the ball along the cap's rim).
                let near = tol.linear * 10.0;
                if rim_ends
                    && bc.normal().cross(circle.normal()).length() < 1e-9
                    && (bc.center() - circle.center()).length() < near
                    && (bc.radius() - circle.radius()).abs() < near
                {
                    for p in [sv.point(), ev.point()] {
                        let t = circle.project(p).rem_euclid(std::f64::consts::TAU);
                        edge_hits.push((t, p, Some(oe.edge())));
                    }
                } else {
                    let cand = circle.intersect_circle(bc, tol.linear);
                    if cand.is_empty() {
                        continue;
                    }
                    // Filter to the edge's actual arc by proximity to its
                    // sampled polyline (skipped for a full-circle edge). The
                    // band covers the sampling sagitta plus the fit weld.
                    let mut samples: Vec<Point3> = Vec::new();
                    if !full {
                        let (t0, t1) = edge.curve().domain_with_endpoints(sv.point(), ev.point());
                        for i in 0..=NS {
                            #[allow(clippy::cast_precision_loss)]
                            let t = t0 + (t1 - t0) * (i as f64) / (NS as f64);
                            samples.push(edge.curve().evaluate_with_endpoints(
                                t,
                                sv.point(),
                                ev.point(),
                            ));
                        }
                    }
                    let band = {
                        let step = if samples.len() > 1 {
                            (samples[1] - samples[0]).length()
                        } else {
                            0.0
                        };
                        (step * step / (8.0 * bc.radius().max(tol.linear)))
                            .madd(2.0, tol.linear * 100.0)
                    };
                    for (p, t) in cand {
                        let on_arc = full
                            || samples.windows(2).any(|w| {
                                let d = w[1] - w[0];
                                let l2 = d.length_squared();
                                let f = if l2 > 1e-20 {
                                    ((p - w[0]).dot(d) / l2).clamp(0.0, 1.0)
                                } else {
                                    0.0
                                };
                                (p - (w[0] + d * f)).length() <= band
                            });
                        if on_arc {
                            edge_hits.push((t, p, Some(oe.edge())));
                        }
                    }
                }
            }
            // An oblique rim (a tube cut along a slant): a circle of the
            // wall crossing it below the rim's peak leaves the face there,
            // and uncounted it would be kept whole as an internal loop.
            EdgeCurve::Ellipse(el) => {
                let full = (sv.point() - ev.point()).length() < tol.linear;
                let (t0, t1) = edge.curve().domain_with_endpoints(sv.point(), ev.point());
                let slack = tol.linear / el.semi_minor().max(tol.linear);
                for (p, t) in circle.intersect_ellipse(el, tol.linear) {
                    let s = (el.project(p) - t0).rem_euclid(std::f64::consts::TAU) + t0;
                    // A hit at the arc's first end can round to just short
                    // of it and wrap a whole turn.
                    if full || s <= t1 + slack || s >= t0 + std::f64::consts::TAU - slack {
                        edge_hits.push((t, p, Some(oe.edge())));
                    }
                }
            }
            // A NURBS boundary edge ending on the circle and leaving it: the
            // face leaves the circle at that vertex, as a wall strip's corner
            // under a lip cone does where the cone's plane section starts. An
            // edge running along the circle (a fillet's contact curve) adds no
            // crossing, as a coincident arc does not.
            curve @ EdgeCurve::NurbsCurve(_) => {
                const PIECES: u32 = 64;
                let off_circle = |p: Point3| (circle.evaluate(circle.project(p)) - p).length();
                let (t0, t1) = curve.domain_with_endpoints(sv.point(), ev.point());
                let mid = curve.evaluate_with_endpoints(0.5 * (t0 + t1), sv.point(), ev.point());
                if off_circle(mid) > tol.linear * 10.0 {
                    for p in [sv.point(), ev.point()] {
                        if off_circle(p) < tol.linear * 10.0 {
                            let t = circle.project(p).rem_euclid(std::f64::consts::TAU);
                            edge_hits.push((t, p, Some(oe.edge())));
                        }
                    }
                }
                // An edge in the circle's plane crossing it between its
                // ends (a wall's junction with a plane face, bulging past a
                // bore's circle over a short arc): where its distance from
                // the centre passes the radius by more than the tolerance on
                // both sides. One running along the circle (a fillet's
                // contact curve) only wavers about it.
                let at = |f: f64| {
                    curve.evaluate_with_endpoints((t1 - t0).madd(f, t0), sv.point(), ev.point())
                };
                let in_plane = (0..=PIECES).all(|k| {
                    circle
                        .normal()
                        .dot(at(f64::from(k) / f64::from(PIECES)) - circle.center())
                        .abs()
                        <= tol.linear * 100.0
                });
                if in_plane && off_circle(mid) > tol.linear * 10.0 {
                    let clear = tol.linear * 10.0;
                    let gap = |f: f64| (at(f) - circle.center()).length() - circle.radius();
                    let samples = samples_with_dips(&gap, PIECES, clear);
                    for w in samples.windows(2) {
                        let (mut lo, mut hi) = (w[0], w[1]);
                        let (mut g_lo, g_hi) = (gap(lo), gap(hi));
                        if g_lo * g_hi >= 0.0 || g_lo.abs() <= clear || g_hi.abs() <= clear {
                            continue;
                        }
                        for _ in 0..60 {
                            let m = f64::midpoint(lo, hi);
                            let g = gap(m);
                            if (g > 0.0) == (g_lo > 0.0) {
                                (lo, g_lo) = (m, g);
                            } else {
                                hi = m;
                            }
                        }
                        let p = circle.evaluate(circle.project(at(f64::midpoint(lo, hi))));
                        let t = circle.project(p).rem_euclid(std::f64::consts::TAU);
                        edge_hits.push((t, p, Some(oe.edge())));
                    }
                }
                // An edge passing through the circle's plane between its
                // ends, at a point on the circle: the face leaves the circle
                // there, as a round's face does where its mitre with the next
                // round crosses a plane cutting both rounds. A crossing at a
                // sample, or within `clear` of one, lies between the samples
                // on either side clear of the plane. An edge within the fit's
                // reach of the circle all along, running with it (a contact
                // curve wavering about the circle's plane), only runs along
                // it. An edge so short it lies within the plane's band crosses
                // it only standing steeply across it.
                let along = (0..=PIECES).all(|k| {
                    let f = f64::from(k) / f64::from(PIECES);
                    let q = at(f);
                    let run =
                        curve.tangent_with_endpoints((t1 - t0).madd(f, t0), sv.point(), ev.point());
                    off_circle(q) <= tol.linear * 1e3
                        && run.normalize().is_ok_and(|run| {
                            run.dot(circle.tangent(circle.project(q))).abs() >= 0.99
                        })
                });
                let chord = ev.point() - sv.point();
                let steep = circle.normal().dot(chord).abs() >= 0.5 * chord.length()
                    && chord.length() > 0.0;
                if !along && (!in_plane || steep) {
                    let clear = tol.linear * 10.0;
                    let side = |f: f64| circle.normal().dot(at(f) - circle.center());
                    let mut last: Option<(f64, f64)> = None;
                    for k in 0..=PIECES {
                        let f = f64::from(k) / f64::from(PIECES);
                        let s = side(f);
                        if s.abs() <= clear {
                            continue;
                        }
                        if let Some((mut lo, mut s_lo)) = last
                            && s_lo * s < 0.0
                        {
                            let mut hi = f;
                            for _ in 0..60 {
                                let m = f64::midpoint(lo, hi);
                                let sm = side(m);
                                if (sm > 0.0) == (s_lo > 0.0) {
                                    (lo, s_lo) = (m, sm);
                                } else {
                                    hi = m;
                                }
                            }
                            let q = at(f64::midpoint(lo, hi));
                            if off_circle(q) <= tol.linear * 100.0 {
                                let p = circle.evaluate(circle.project(q));
                                let t = circle.project(p).rem_euclid(std::f64::consts::TAU);
                                edge_hits.push((t, p, Some(oe.edge())));
                            } else if let Some(gap) = edge.tolerance()
                                && gap > tol.linear
                                && gap <= 1e-2
                                && off_circle(q) <= gap
                            {
                                // A file's edge passes the circle within its
                                // recorded gap: the crossing is where the
                                // circle meets the edge's other face, as
                                // phase EE put the vertex there.
                                let th = circle.project(q);
                                let (th, p) = super::phase_ee::onto_spline_faces(
                                    topo,
                                    oe.edge(),
                                    circle,
                                    (th, circle.evaluate(th)),
                                    gap,
                                    tol,
                                );
                                edge_hits.push((
                                    th.rem_euclid(std::f64::consts::TAU),
                                    p,
                                    Some(oe.edge()),
                                ));
                            }
                        }
                        last = Some((f, s));
                    }
                }
            }
        }
        for (t, p, src) in edge_hits {
            let dup = hits
                .iter()
                .any(|(_, q, _)| (*q - p).length() < tol.linear * 10.0);
            if !dup {
                hits.push((t, p, src));
            }
        }
    }
    hits
}

fn closed_circle_boundary_crossings(
    topo: &Topology,
    face_a: FaceId,
    face_b: FaceId,
    circle: &brepkit_math::curves::Circle3D,
    tol: Tolerance,
) -> Vec<(f64, Point3)> {
    // Hits carry the boundary edge they came from (`Some(edge_id)`); the
    // seam-plane crossings carry `None`. Adjacent hit pairs from one edge get
    // a midpoint inserted below: the kept span between them would otherwise
    // share BOTH endpoints with that edge's piece (a co-endpoint lens: an arc
    // over an arc, or over a line, as a box wall's circle through a ball over
    // the wall's bottom edge), which `merge_duplicate_edges` folds into one
    // edge, collapsing the lens region to a zero-area slit. The midpoint split
    // is the sanctioned splitter-side resolution (never make the shared merge
    // smarter).
    let surface_of = |fid: FaceId| topo.face(fid).ok().map(|f| f.surface().clone());
    let surf_a = surface_of(face_a);
    let surf_b = surface_of(face_b);
    let is_plane = |s: &Option<FaceSurface>| matches!(s, Some(FaceSurface::Plane { .. }));
    let is_sphere = |s: &Option<FaceSurface>| matches!(s, Some(FaceSurface::Sphere(_)));

    let pair_has_sphere = is_sphere(&surf_a) || is_sphere(&surf_b);
    // Each pair of faces about one ball splits the ball's circle on its own,
    // and an arc another pair already gave the ball is taken again only where
    // its ends match: a rim on the circle breaks it the same for each pair.
    let face_hits = |fid: FaceId| circle_face_hits(topo, fid, circle, pair_has_sphere, tol);
    let faces_to_check: Vec<FaceId> = if pair_has_sphere {
        vec![face_a, face_b]
    } else {
        match (is_plane(&surf_a), is_plane(&surf_b)) {
            // Plane x lateral-analytic (cylinder/cone): the analytic face's
            // boundary alone splits a section circle that stays inside the
            // plane face (the periodic band case — its seam-line hits drive
            // the band splitter). But when the circle is a prism CORNER
            // arc that crosses the plane face's own boundary (e.g. a
            // rounded-rect notch whose top corner straddles a wall's top
            // edge), the analytic boundary splits it only at the corner's
            // angular limits, leaving an arc that bulges past the plane
            // boundary — `emit_split_circle_arcs` then rejects it by its
            // midpoint and the corner section is lost. Add the plane face's
            // crossings too, but only when the circle genuinely exits the
            // plane boundary, so the in-plane band case is unaffected (it
            // yields no plane-boundary hits).
            (true, false) => {
                if circle_exits_plane_boundary(topo, face_a, circle, tol) {
                    vec![face_a, face_b]
                } else {
                    vec![face_b]
                }
            }
            (false, true) => {
                if circle_exits_plane_boundary(topo, face_b, circle, tol) {
                    vec![face_a, face_b]
                } else {
                    vec![face_a]
                }
            }
            _ => vec![face_a, face_b],
        }
    };

    let mut hits: Vec<(f64, Point3, Option<brepkit_topology::edge::EdgeId>)> = Vec::new();
    for &fid in &faces_to_check {
        // A sphere hemisphere's boundary is a polygon inscribed in the seam
        // (equator) circle. A section circle that genuinely crosses the seam
        // does so at points that lie ON the seam circle but OUTSIDE the
        // inscribed chords (by the polygon sagitta, which is ~5e-2 for 24
        // facets ≫ tol), so the chord-based `face_hits` misses them entirely.
        // Compute those crossings analytically against the seam *plane*
        // instead — exact and independent of the boundary's facet count.
        if matches!(surface_of(fid), Some(FaceSurface::Sphere(_))) {
            let seam = sphere_seam_plane_crossings(topo, fid, circle, tol);
            // Only take the analytic-seam path (and skip the chord-based
            // `face_hits`) when the section actually crosses this face's seam —
            // i.e. a hemisphere whose faceted equator's chords miss the true
            // crossings by the sagitta. A section that doesn't cross the seam (a
            // latitude-circle, or a non-hemisphere sphere face) falls through to
            // the normal `face_hits` path below.
            if !seam.is_empty() {
                for (t, p) in seam {
                    let dup = hits
                        .iter()
                        .any(|(_, q, _)| (*q - p).length() < tol.linear * 10.0);
                    if !dup {
                        hits.push((t, p, None));
                    }
                }
                continue;
            }
        }
        let fh = face_hits(fid);
        if boundary_is_inscribed(topo, fid, &fh, circle, tol) {
            log::debug!(
                "closed_circle_boundary_crossings: {fid:?} has {} hits evenly distributed on \
                 the circle — boundary coincident with circle, excluding its hits",
                fh.len()
            );
            continue;
        }
        for (t, p, src) in fh {
            let dup = hits
                .iter()
                .any(|(_, q, _)| (*q - p).length() < tol.linear * 10.0);
            if !dup {
                hits.push((t, p, src));
            }
        }
    }

    hits.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Midpoint-split spans whose BOTH ends were minted by the same boundary
    // edge: the span between them shares both endpoints with that edge's
    // piece (a co-endpoint lens) and `merge_duplicate_edges` would fold the
    // pair, collapsing the lens region into a zero-area slit face. Inserting
    // the angular midpoint keeps the section as two sub-arcs, with no shared
    // endpoint pair. A span between two seam crossings is split the same
    // way: it shares both ends with the seam arc under it.
    let n = hits.len();
    if n >= 2 {
        let mut mids: Vec<(f64, Point3)> = Vec::new();
        for i in 0..n {
            let (t0, _, s0) = hits[i];
            let (t1, _, s1) = hits[(i + 1) % n];
            let mut t1u = t1;
            if t1u <= t0 {
                t1u += std::f64::consts::TAU;
            }
            let one_edge = matches!((s0, s1), (Some(a), Some(b)) if a == b);
            let seam_to_seam = s0.is_none() && s1.is_none();
            if one_edge || seam_to_seam {
                let tm = 0.5 * (t0 + t1u);
                mids.push((tm.rem_euclid(std::f64::consts::TAU), circle.evaluate(tm)));
            }
        }
        for (t, p) in mids {
            hits.push((t, p, None));
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    }

    log::trace!(
        "closed_circle_boundary_crossings: face_a={face_a:?} face_b={face_b:?} hits={}",
        hits.len()
    );

    hits.into_iter().map(|(t, p, _)| (t, p)).collect()
}

/// Crossings of a section `circle` with a sphere face's seam (boundary) plane.
///
/// A sphere hemisphere produced by the primitive builder is bounded by a
/// polygon inscribed in its seam circle. Testing a section circle against
/// those chords misses the true seam crossings by the polygon sagitta, so this
/// computes the crossings analytically: fit the seam plane to the boundary
/// vertices (independent of facet count and sphere orientation), then solve for
/// the circle parameters `t` where the circle pierces that plane.
///
/// Returns the `(t, point)` crossings (0, 1 for a tangent, or 2) where the
/// circle meets the seam plane and the crossing point lies on the sphere.
fn sphere_seam_plane_crossings(
    topo: &Topology,
    fid: FaceId,
    circle: &brepkit_math::curves::Circle3D,
    tol: Tolerance,
) -> Vec<(f64, Point3)> {
    let Ok(face) = topo.face(fid) else {
        return Vec::new();
    };
    let FaceSurface::Sphere(sphere) = face.surface() else {
        return Vec::new();
    };
    let Ok(wire) = topo.wire(face.outer_wire()) else {
        return Vec::new();
    };
    // Only chords approximate a seam circle: a patch bounded by exact arcs (an
    // octant a boolean cut) has no seam plane, and its arcs' own crossings are
    // exact.
    if wire.edges().iter().any(|oe| {
        topo.edge(oe.edge())
            .is_ok_and(|e| !matches!(e.curve(), EdgeCurve::Line))
    }) {
        return Vec::new();
    }

    // Seam-plane normal + a point on it, from the boundary polygon (Newell's
    // method), so the result is independent of facet count and orientation.
    let verts: Vec<Point3> = wire
        .edges()
        .iter()
        .filter_map(|oe| {
            let edge = topo.edge(oe.edge()).ok()?;
            let start = if oe.is_forward() {
                edge.start()
            } else {
                edge.end()
            };
            topo.vertex(start)
                .ok()
                .map(brepkit_topology::vertex::Vertex::point)
        })
        .collect();
    if verts.len() < 3 {
        return Vec::new();
    }
    let mut normal = Vec3::new(0.0, 0.0, 0.0);
    let mut centroid = Vec3::new(0.0, 0.0, 0.0);
    let n = verts.len();
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        normal += Vec3::new(
            (a.y() - b.y()) * (a.z() + b.z()),
            (a.z() - b.z()) * (a.x() + b.x()),
            (a.x() - b.x()) * (a.y() + b.y()),
        );
        centroid += Vec3::new(a.x(), a.y(), a.z());
    }
    let Ok(plane_n) = normal.normalize() else {
        return Vec::new();
    };
    #[allow(clippy::cast_precision_loss)]
    let inv_n = 1.0 / n as f64;
    let plane_pt = Point3::new(
        centroid.x() * inv_n,
        centroid.y() * inv_n,
        centroid.z() * inv_n,
    );

    // Solve A·cos t + B·sin t = -D for the circle parameter t, where the circle
    // is C(t) = center + r(u·cos t + v·sin t) and the plane is
    // (P - plane_pt)·plane_n = 0.
    let cc = circle.center();
    let r = circle.radius();
    let a = r * circle.u_axis().dot(plane_n);
    let b = r * circle.v_axis().dot(plane_n);
    let d = (cc - plane_pt).dot(plane_n);
    let amp = (a * a + b * b).sqrt();
    if amp < tol.linear {
        // Circle lies in (or parallel to) the seam plane — not a transversal
        // crossing; defer to the chord-based path / interior treatment.
        return Vec::new();
    }
    let rhs = -d / amp;
    if rhs.abs() > 1.0 + 1e-9 {
        return Vec::new();
    }
    let rhs = rhs.clamp(-1.0, 1.0);
    let phase = b.atan2(a);
    let alpha = rhs.acos();
    let mut out: Vec<(f64, Point3)> = Vec::new();
    for &t in &[phase + alpha, phase - alpha] {
        let p = circle.evaluate(t);
        let on_sphere =
            ((p - sphere.center()).length() - sphere.radius()).abs() < tol.linear * 100.0;
        if !on_sphere {
            continue;
        }
        if !out
            .iter()
            .any(|(_, q)| (*q - p).length() < tol.linear * 10.0)
        {
            out.push((t.rem_euclid(std::f64::consts::TAU), p));
        }
    }
    out
}

/// The face of a pair whose own boundary a closed section circle crossing
/// neither face runs along, the other face being a plane: a polygon
/// inscribed in the circle with every edge in its plane (a ball's chordal
/// equator in a plane through it). The circle does not section that face:
/// in `(u, v)` it is the face's boundary, so as a section it would split the
/// face into nothing or into the region across it.
fn inscribed_boundary_traced_by(
    topo: &Topology,
    fa: FaceId,
    fb: FaceId,
    circle: &brepkit_math::curves::Circle3D,
    tol: Tolerance,
) -> Option<FaceId> {
    let slack = tol.linear * 100.0;
    let in_plane = |p: Point3| (p - circle.center()).dot(circle.normal()).abs() <= slack;
    let is_plane = |fid: FaceId| {
        topo.face(fid)
            .is_ok_and(|face| matches!(face.surface(), FaceSurface::Plane { .. }))
    };
    [(fa, fb), (fb, fa)].into_iter().find_map(|(fid, other)| {
        if !is_plane(other) {
            return None;
        }
        let hits = circle_face_hits(topo, fid, circle, false, tol);
        let traced = boundary_is_inscribed(topo, fid, &hits, circle, tol)
            && topo
                .face(fid)
                .and_then(|face| topo.wire(face.outer_wire()))
                .is_ok_and(|wire| {
                    wire.edges().iter().all(|oe| {
                        let Ok(edge) = topo.edge(oe.edge()) else {
                            return false;
                        };
                        let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end()))
                        else {
                            return false;
                        };
                        let (a, b) = (sv.point(), ev.point());
                        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                        let mid = edge.curve().evaluate_with_endpoints(0.5 * (t0 + t1), a, b);
                        in_plane(a) && in_plane(b) && in_plane(mid)
                    })
                });
        traced.then_some(fid)
    })
}

/// Whether a closed circle coincident with `circle` already sections `face`.
fn closed_circle_sections(
    arena: &GfaArena,
    face: FaceId,
    circle: &brepkit_math::curves::Circle3D,
    tol: Tolerance,
) -> bool {
    let near = tol.linear * 10.0;
    arena.curves.iter().enumerate().any(|(idx, c)| {
        let EdgeCurve::Circle(existing) = &c.curve else {
            return false;
        };
        let skipped = arena
            .curve_skip_faces
            .get(&idx)
            .is_some_and(|faces| faces.contains(&face));
        (c.face_a == face || c.face_b == face)
            && !skipped
            && (c.t_range.1 - c.t_range.0 - std::f64::consts::TAU).abs() < 1e-9
            && (existing.center() - circle.center()).length() <= near
            && (existing.radius() - circle.radius()).abs() <= near
            && existing.normal().cross(circle.normal()).length() <= 1e-9
    })
}

/// Whether a face's boundary is a polygon inscribed in a section circle,
/// so its hits on the circle are the polygon's corners rather than
/// crossings. A bare `len > 4` count misses a 4-segment inscribed polygon
/// (a square equator gives exactly 4 hits), so the hits must be evenly
/// spread; but a square column's walls cross a ball's section circle at
/// four points 83 and 97 degrees apart, so each hit must also be a vertex of
/// the boundary, and a boundary that bulges past the circle between its
/// vertices crosses it there, so every edge's midpoint must lie within it.
/// The boundary stands for the circle only on a curved face (a sphere's
/// chordal equator): a plane face's inscribed polygon is its true edge, and
/// the circle in its plane runs outside it between the corners.
fn boundary_is_inscribed(
    topo: &Topology,
    fid: FaceId,
    hits: &[(f64, Point3, Option<brepkit_topology::edge::EdgeId>)],
    circle: &brepkit_math::curves::Circle3D,
    tol: Tolerance,
) -> bool {
    if topo
        .face(fid)
        .is_ok_and(|face| matches!(face.surface(), FaceSurface::Plane { .. }))
    {
        return false;
    }
    let slack = tol.linear * 100.0;
    let at_vertices = hits.iter().all(|&(_, p, src)| {
        src.and_then(|e| topo.edge(e).ok()).is_some_and(|edge| {
            [edge.start(), edge.end()].into_iter().any(|v| {
                topo.vertex(v)
                    .is_ok_and(|v| (v.point() - p).length() <= slack)
            })
        })
    });
    let within = || {
        let Ok(wire) = topo.face(fid).and_then(|face| topo.wire(face.outer_wire())) else {
            return false;
        };
        wire.edges().iter().all(|oe| {
            let Ok(edge) = topo.edge(oe.edge()) else {
                return false;
            };
            let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                return false;
            };
            let (a, b) = (sv.point(), ev.point());
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            let mid = edge.curve().evaluate_with_endpoints(0.5 * (t0 + t1), a, b);
            (mid - circle.center()).length() <= circle.radius() + slack
        })
    };
    let plain: Vec<(f64, Point3)> = hits.iter().map(|&(t, p, _)| (t, p)).collect();
    at_vertices && hits_are_inscribed_polygon(&plain) && within()
}

/// Whether boundary/circle hits describe an inscribed polygon (the boundary
/// is coincident with the section circle) rather than a small set of
/// entry/exit crossings.
///
/// Hits store the circle parameter `t` (an angle). An inscribed polygon's
/// vertices spread evenly around the full circle, so the sorted angular gaps
/// between consecutive hits (including the wrap-around gap) are all
/// approximately equal and there are at least three of them. Two entry/exit
/// crossings, or a few unevenly clustered hits, fail this test.
fn hits_are_inscribed_polygon(hits: &[(f64, Point3)]) -> bool {
    use std::f64::consts::TAU;
    if hits.len() < 3 {
        return false;
    }
    let mut angles: Vec<f64> = hits.iter().map(|(t, _)| t.rem_euclid(TAU)).collect();
    angles.sort_by(f64::total_cmp);
    #[allow(clippy::cast_precision_loss)]
    let expected = TAU / angles.len() as f64;
    // Relative slack so coarse polygons (few segments) and fine ones (many)
    // are both accepted; a clustered entry/exit pattern has a dominant gap
    // far from `expected` and fails.
    let slack = expected * 0.25;
    for i in 0..angles.len() {
        let next = if i + 1 == angles.len() {
            angles[0] + TAU
        } else {
            angles[i + 1]
        };
        if (next - angles[i] - expected).abs() > slack {
            return false;
        }
    }
    true
}

/// Emit N arc edges + `IntersectionCurveDS` entries for a closed-circle
/// section split at `crossings` (≥ 2 entries, sorted by circle parameter
/// `t`).
///
/// Each arc becomes its own `IntersectionCurveDS` so that the downstream
/// `build_section_edges` path sees N separate (open) section sources
/// instead of one closed curve. `build_section_edges` reconstructs each
/// section's start/end from the curve's `t_range`, so the per-arc t-range
/// here is what carries the split through.
///
/// Arcs whose midpoints fall outside the AABB of either face are dropped
/// — those portions of the original closed curve are not geometrically
/// "on" the face pair, so emitting them as sections would confuse the
/// face splitter.
#[allow(clippy::too_many_arguments)]
fn emit_split_circle_arcs(
    topo: &mut Topology,
    arena: &mut GfaArena,
    face_a: FaceId,
    face_b: FaceId,
    raw: &RawCurve,
    circle: &brepkit_math::curves::Circle3D,
    crossings: &[(f64, Point3)],
    tol: Tolerance,
) {
    // Compute AABBs for each face. For analytic faces the outer wire
    // alone doesn't enclose the face region (e.g. a sphere hemisphere has
    // its outer wire on the equator plane while the surface extends to
    // the pole) — so we union the wire AABB with the surface's AABB to
    // get a usable bounding region.
    let face_aabb = |fid: FaceId| -> Option<Aabb3> {
        let face = topo.face(fid).ok()?;
        let wire = topo.wire(face.outer_wire()).ok()?;
        let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut any = false;
        for oe in wire.edges() {
            if let Ok(edge) = topo.edge(oe.edge()) {
                let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                    continue;
                };
                let (sp, ep) = (sv.point(), ev.point());
                let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
                // Sample along the curve, not just endpoints: a cylinder/cone
                // lateral face's circular edges are closed (start == end at the
                // seam vertex), so endpoint-only bounds collapse to a line at
                // the seam and the face's radial extent is lost — which then
                // wrongly rejects every in-face section-arc midpoint.
                // Samples of an arc miss its extreme by the sagitta between
                // them: a cap's rim then leaves the arc along its bottom out
                // of the cap's box.
                let arc = match edge.curve() {
                    EdgeCurve::Circle(c) => Some(c.arc_aabb(t0, t1)),
                    EdgeCurve::Ellipse(e) => Some(e.arc_aabb(t0, t1)),
                    EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => None,
                };
                let n = 8;
                let samples = (0..=n).map(|i| {
                    let frac = f64::from(i) / f64::from(n);
                    edge.curve()
                        .evaluate_with_endpoints(t0 + (t1 - t0) * frac, sp, ep)
                });
                let points: Vec<Point3> = match arc {
                    Some(b) => vec![b.min, b.max],
                    None => samples.collect(),
                };
                for p in points {
                    min = Point3::new(min.x().min(p.x()), min.y().min(p.y()), min.z().min(p.z()));
                    max = Point3::new(max.x().max(p.x()), max.y().max(p.y()), max.z().max(p.z()));
                    any = true;
                }
            }
        }
        if !any {
            return None;
        }
        // For analytic surfaces with finite extent, union the wire AABB
        // with the surface AABB. This expands a "degenerate-in-Z hemisphere
        // wire" (z=0 only) up to the actual hemisphere extent.
        if let FaceSurface::Sphere(sphere) = face.surface() {
            let r = sphere.radius();
            let c = sphere.center();
            min = Point3::new(
                min.x().min(c.x() - r),
                min.y().min(c.y() - r),
                min.z().min(c.z() - r),
            );
            max = Point3::new(
                max.x().max(c.x() + r),
                max.y().max(c.y() + r),
                max.z().max(c.z() + r),
            );
        }
        // A whole torus has no outline: its wire is the seam placeholders at
        // one point, whose box holds no arc on the ring.
        if let FaceSurface::Torus(torus) = face.surface()
            && face_boundary_all_degenerate(topo, fid, tol).unwrap_or(false)
        {
            let r = torus.major_radius() + torus.minor_radius();
            let c = torus.center();
            min = Point3::new(
                min.x().min(c.x() - r),
                min.y().min(c.y() - r),
                min.z().min(c.z() - r),
            );
            max = Point3::new(
                max.x().max(c.x() + r),
                max.y().max(c.y() + r),
                max.z().max(c.z() + r),
            );
        } else if let FaceSurface::Torus(torus) = face.surface()
            && let Some(patch) = torus_patch_box(topo, fid, torus)
        {
            let joined = Aabb3 { min, max }.union(patch);
            (min, max) = (joined.min, joined.max);
        }
        Some(Aabb3 { min, max }.expanded(tol.linear * 10.0))
    };
    let bbox_a = face_aabb(face_a);
    let bbox_b = face_aabb(face_b);

    // A sphere face's wire+surface AABB covers the whole ball, so the AABB
    // filter alone cannot tell its hemisphere from its twin's. Derive the
    // hemisphere axis from the boundary wire orientation (region lies to
    // the left of the wire under the outward surface normal): the sum of
    // normal x edge-direction over the wire points into the face's region.
    let sphere_side = |fid: FaceId| -> Option<(Point3, Vec3)> {
        let face = topo.face(fid).ok()?;
        let FaceSurface::Sphere(s) = face.surface() else {
            return None;
        };
        let center = s.center();
        sphere_region_axis(topo, fid, center, tol).map(|axis| (center, axis))
    };
    let side_a = sphere_side(face_a);
    let side_b = sphere_side(face_b);
    let side_eps = tol.linear * 10.0;
    // A planar face's trimmed region, so an arc of the circle that lies in a
    // COPLANAR sibling face is not handed to this pair: two coplanar
    // sub-faces of one disc (a knuckle's end split by a bracket plane
    // through its axis) both meet the pin bore, and the AABB of either
    // covers the whole circle. Without this the first pair took every arc,
    // the duplicate check below then denied the sibling its own arc, and the
    // keyhole never closed on that face. Arcs riding a face's boundary keep
    // going through: the loops are sampled sixteen points per curved edge,
    // so a point on a rim arc sits up to the sampling sagitta outside the
    // inscribed polygon, and the admitting band is widened to that sagitta
    // (of this circle, which is the rim's when the arc rides it).
    let planar_loops = |fid: FaceId| -> Option<crate::classifier::FaceLoops2d> {
        let face = topo.face(fid).ok()?;
        matches!(face.surface(), FaceSurface::Plane { .. })
            .then(|| crate::classifier::FaceLoops2d::new(topo, fid).ok())
            .flatten()
    };
    let loops_a = planar_loops(face_a);
    let loops_b = planar_loops(face_b);
    // A cylinder or cone face's region read against its own wires: its box
    // holds the arc of a wall's circle that runs above an oblique rim.
    let lateral = |fid: FaceId| {
        crate::classifier::LateralTrim::new(topo, fid)
            .ok()
            .flatten()
    };
    let (trim_a, trim_b) = (lateral(face_a), lateral(face_b));
    // A ball's patch read against its own wires: one half-space from the
    // whole outline holds the arcs a quarter of the ball leaves out.
    let ball = |fid: FaceId| {
        crate::classifier::SphereFaceTrim::new(topo, fid)
            .ok()
            .flatten()
    };
    let (ball_a, ball_b) = (ball(face_a), ball(face_b));
    // The sagitta band applies per chord, and only to a chord short enough to
    // be one of a rim arc's sixteen samples on this circle: a straight side
    // (a turned box face's ten-unit edge) would otherwise widen the band by
    // its own sagitta, several units.
    let in_region = |loops: &Option<crate::classifier::FaceLoops2d>, p: Point3| -> bool {
        use crate::builder::classify_2d::{boundary_eps, distance_to_polygon_boundary};
        let radius = circle.radius();
        loops.as_ref().is_none_or(|l| {
            l.to_uv(p).is_none_or(|q| {
                l.contains(q)
                    || std::iter::once(&l.outer).chain(l.holes.iter()).any(|lp| {
                        if lp.len() < 3 {
                            return false;
                        }
                        distance_to_polygon_boundary(q, lp) <= boundary_eps(lp)
                            || lp.iter().zip(lp.iter().cycle().skip(1)).any(|(a, b)| {
                                let d = *b - *a;
                                let chord = d.length();
                                if chord > 0.5 * radius || chord <= 0.0 {
                                    return false;
                                }
                                let f = ((q - *a).dot(d) / (chord * chord)).clamp(0.0, 1.0);
                                let foot = *a + d * f;
                                // The whole sagitta: `chord^2 / 8r` falls
                                // short of it, and an arc's point near the
                                // middle of a chord lies beyond that.
                                let half = 0.5 * chord;
                                let sagitta = radius - radius.madd(radius, -half * half).sqrt();
                                (q - foot).length() <= sagitta + side_eps
                            })
                    })
            })
        })
    };
    // A ring torus face is read in its own angles. Its box, in the world's
    // axes, grows as the torus turns, and can hold an arc off the face: a
    // groove's meridian arc round the outside of the tube.
    let (torus_a, torus_b) = (TorusRegion::of(topo, face_a), TorusRegion::of(topo, face_b));
    // A torus face those angles do not give (a round's piece ending on its
    // mitres with the next rounds) is read against its own wires in its
    // `(u, v)` (see [`torus_patch_loops`]): its box holds the arc of the
    // circle that runs on along the next pieces of the same torus.
    let (tloops_a, tloops_b) = (
        torus_patch_loops(topo, face_a, torus_a.is_some(), tol),
        torus_patch_loops(topo, face_b, torus_b.is_some(), tol),
    );
    // A wall's trim stands in for its box, which samples an oblique rim
    // too coarsely to hold the arcs just under its peak.
    let in_both = |p: Point3| -> bool {
        let a_ok = trim_a.is_some()
            || torus_a.is_some()
            || bbox_a.as_ref().is_none_or(|b| b.contains_point(p));
        let b_ok = trim_b.is_some()
            || torus_b.is_some()
            || bbox_b.as_ref().is_none_or(|b| b.contains_point(p));
        let side_ok = |side: &Option<(Point3, Vec3)>| {
            side.as_ref()
                .is_none_or(|(c, axis)| (p - *c).dot(*axis) >= -side_eps)
        };
        // A ball face's trim reads it whole; the half-space its outline
        // gives holds the face only while the face lies within a hemisphere
        // (a ball less a narrow slot runs past the half-space all round).
        a_ok && b_ok
            && (ball_a.is_some() || side_ok(&side_a))
            && (ball_b.is_some() || side_ok(&side_b))
            && in_region(&loops_a, p)
            && in_region(&loops_b, p)
            && trim_a.as_ref().is_none_or(|t| t.holds(p, side_eps))
            && trim_b.as_ref().is_none_or(|t| t.holds(p, side_eps))
            && ball_a.as_ref().is_none_or(|t| t.holds(p, side_eps))
            && ball_b.as_ref().is_none_or(|t| t.holds(p, side_eps))
            && torus_a.as_ref().is_none_or(|t| t.holds(p, side_eps))
            && torus_b.as_ref().is_none_or(|t| t.holds(p, side_eps))
            && on_torus_patch(tloops_a.as_ref(), p)
            && on_torus_patch(tloops_b.as_ref(), p)
    };

    // Pass 1: determine which arcs survive the AABB filter, *before*
    // allocating any topology vertices. Otherwise dropping an arc could
    // leave its crossing vertices orphaned in the topology (no edges
    // reference them) — visible to any downstream pass that iterates all
    // vertices. We also split each surviving arc into sub-arcs of span
    // ≤ π so the resulting `EdgeCurve::Circle` is unambiguous to any
    // consumer that reads an open circle edge as the *shorter* arc between
    // its endpoints, where a span > π would flip to the complementary arc
    // and break face splitting/classification.
    //
    // Each survivor records the inserted crossing points along with
    // their (t, 3D) values; pass 2 then materialises just those
    // vertices (in order) and builds the edges.
    //
    // Each point is `(t, 3D point, original-crossing-index-or-None)`.
    // Endpoints carry `Some(crossing_index)` so we can dedup with
    // adjacent arcs sharing the same crossing vertex; midpoints
    // (inserted to keep span ≤ π) carry `None` and always get a fresh
    // vertex allocation.
    let n = crossings.len();
    let mut survivors: Vec<Vec<(f64, Point3, Option<usize>)>> = Vec::new();
    for i in 0..n {
        let (t0, _p0) = crossings[i];
        // Wrap to next crossing; for the last arc that means going back to
        // the first crossing through the seam (t0 → t1 + 2π).
        let next_i = (i + 1) % n;
        let (mut t1, _p1) = crossings[next_i];
        if t1 <= t0 {
            t1 += std::f64::consts::TAU;
        }

        let t_mid = (t0 + t1) * 0.5;
        let mid_3d = circle.evaluate(t_mid);
        if !in_both(mid_3d) {
            log::debug!(
                "FF: drop closed-circle arc {i}/{n} (midpoint {mid_3d:?} outside face pair)"
            );
            continue;
        }

        // Split into sub-arcs each spanning STRICTLY less than π by inserting
        // midpoint vertices at evenly spaced t-values. A span of exactly π is a
        // diametric semicircle: its two endpoints cannot distinguish it from its
        // complement, so the downstream "shorter arc" interpretation is
        // ambiguous AND the assembler's endpoint-keyed edge merge would collapse
        // two distinct semicircles (e.g. the north/south halves of a sphere's
        // section circle) into one edge. Dividing by a hair under π forces a
        // midpoint vertex for any span ≥ π, giving each piece distinct
        // endpoints.
        let arc_span = t1 - t0;
        let n_sub = (arc_span / (std::f64::consts::PI * 0.999)).ceil().max(1.0) as usize;
        let step = arc_span / n_sub as f64;
        let mut points: Vec<(f64, Point3, Option<usize>)> = Vec::with_capacity(n_sub + 1);
        points.push((t0, crossings[i].1, Some(i)));
        for k in 1..n_sub {
            let tk = t0 + step * k as f64;
            points.push((tk, circle.evaluate(tk), None));
        }
        points.push((t1, crossings[next_i].1, Some(next_i)));

        survivors.push(points);
    }

    // Pass 2: allocate vertices only for crossings/midpoints used by
    // surviving arcs, then materialise edges + pave blocks.
    let mut crossing_vids: Vec<Option<brepkit_topology::vertex::VertexId>> = vec![None; n];
    let resolve_crossing =
        |topo: &mut Topology, arena: &GfaArena, p: Point3| -> brepkit_topology::vertex::VertexId {
            super::helpers::find_nearby_pave_vertex(topo, arena, p, tol)
                .or_else(|| find_nearby_face_vertex(topo, face_a, p, tol))
                .or_else(|| find_nearby_face_vertex(topo, face_b, p, tol))
                .or_else(|| super::helpers::ef_crossing_vertex(topo, arena, (face_a, face_b), p))
                .or_else(|| {
                    super::helpers::pave_vertex_within_tolerance(topo, arena, p, tol.linear, tol)
                })
                .unwrap_or_else(|| topo.add_vertex(Vertex::new(p, tol.linear)))
        };

    // A geometrically identical arc may already exist from an earlier pair
    // sharing a face (e.g. both hemispheres of a faceted sphere paired with
    // the same coplanar box face yield the same equator arc). Re-emitting it
    // would hand the shared face two coincident sections and corrupt its
    // split, so the earlier curve stays the only one; the later pair's other
    // face still needs it (the arc closes the loop of whichever hemisphere
    // the result keeps) and is recorded as a face that curve also sections.
    let close_pts = |a: Point3, b: Point3| (a - b).length() < tol.linear * 10.0;
    let arc_exists = |arena: &GfaArena, p_s: Point3, p_e: Point3, p_m: Point3| -> Option<usize> {
        arena.curves.iter().enumerate().position(|(idx, c)| {
            let EdgeCurve::Circle(existing) = &c.curve else {
                return false;
            };
            let extra = arena.curve_extra_faces.get(&idx);
            let shares_face = [c.face_a, c.face_b]
                .iter()
                .chain(extra.into_iter().flatten())
                .any(|&f| f == face_a || f == face_b);
            if !shares_face
                || (existing.center() - circle.center()).length() > tol.linear * 10.0
                || (existing.radius() - circle.radius()).abs() > tol.linear * 10.0
            {
                return false;
            }
            let s = existing.evaluate(c.t_range.0);
            let e = existing.evaluate(c.t_range.1);
            let m = existing.evaluate(0.5 * (c.t_range.0 + c.t_range.1));
            close_pts(m, p_m)
                && ((close_pts(s, p_s) && close_pts(e, p_e))
                    || (close_pts(s, p_e) && close_pts(e, p_s)))
        })
    };

    let mut emitted = 0_usize;
    let num_survivors = survivors.len();
    for (a_idx, arc_points) in survivors.into_iter().enumerate() {
        // Walk consecutive (t, point) pairs to emit one edge per sub-arc.
        for w in arc_points.windows(2) {
            let (t_s, p_s, idx_s) = w[0];
            let (t_e, p_e, idx_e) = w[1];

            let p_m = circle.evaluate(0.5 * (t_s + t_e));
            if let Some(existing) = arc_exists(arena, p_s, p_e, p_m) {
                log::debug!(
                    "FF: skip duplicate closed-circle arc t=[{t_s:.4},{t_e:.4}] \
                     for {face_a:?}/{face_b:?}"
                );
                let (c_a, c_b) = (arena.curves[existing].face_a, arena.curves[existing].face_b);
                let extra = arena.curve_extra_faces.entry(existing).or_default();
                for face in [face_a, face_b] {
                    if face != c_a && face != c_b && !extra.contains(&face) {
                        extra.push(face);
                    }
                }
                continue;
            }

            let start_vid = match idx_s {
                Some(ci) => {
                    *crossing_vids[ci].get_or_insert_with(|| resolve_crossing(topo, arena, p_s))
                }
                None => topo.add_vertex(Vertex::new(p_s, tol.linear)),
            };
            let end_vid = match idx_e {
                Some(ci) => {
                    *crossing_vids[ci].get_or_insert_with(|| resolve_crossing(topo, arena, p_e))
                }
                None => topo.add_vertex(Vertex::new(p_e, tol.linear)),
            };

            let edge = Edge::new(start_vid, end_vid, EdgeCurve::Circle(circle.clone()));
            let edge_id = topo.add_edge(edge);

            let start_pave = Pave::new(start_vid, t_s);
            let end_pave = Pave::new(end_vid, t_e);
            let pb = PaveBlock::new(edge_id, start_pave, end_pave);
            let pb_id = arena.pave_blocks.alloc(pb);

            let curve_index = arena.curves.len();
            arena.curves.push(IntersectionCurveDS {
                curve: EdgeCurve::Circle(circle.clone()),
                face_a,
                face_b,
                // The full-circle bbox is a safe over-approximation for any arc.
                bbox: raw.bbox,
                pave_blocks: vec![pb_id],
                t_range: (t_s, t_e),
            });

            arena.interference.ff.push(Interference::FF {
                f1: face_a,
                f2: face_b,
                curve_index,
            });
            emitted += 1;

            log::debug!(
                "FF: split closed circle arc {a_idx}/{num_survivors}: \
                 faces {face_a:?}/{face_b:?} t=[{t_s:.4},{t_e:.4}] \
                 edge={edge_id:?} pb={pb_id:?}"
            );
        }
    }

    log::debug!("FF: emitted {emitted}/{n} arcs after AABB filter for {face_a:?}/{face_b:?}");
}

/// A ring torus face read in its own angles: the arc of the tube its
/// outline spans and the turn about the axis it leaves out, each `None` when
/// the face leaves none of it out. Only faces whose region those two arcs
/// give exactly are read so: a whole ring, a band round the tube between two
/// whole meridian circles, and a band round the axis between two whole
/// latitude circles.
struct TorusRegion {
    torus: brepkit_math::surfaces::ToroidalSurface,
    window: Option<(f64, f64)>,
    gap: Option<(f64, f64)>,
}

impl TorusRegion {
    /// The region of a whole ring or a band of a ring torus, `None` for any
    /// other face.
    fn of(topo: &Topology, face_id: FaceId) -> Option<Self> {
        let face = topo.face(face_id).ok()?;
        let FaceSurface::Torus(torus) = face.surface() else {
            return None;
        };
        if torus.minor_radius() >= torus.major_radius() || !face.inner_wires().is_empty() {
            return None;
        }
        let region = |window, gap| Self {
            torus: torus.clone(),
            window,
            gap,
        };
        if face_boundary_all_degenerate(topo, face_id, Tolerance::new()).unwrap_or(false) {
            return Some(region(None, None));
        }
        let outline = TorusOutline::of(topo, face_id, torus)?;
        let turn = std::f64::consts::TAU;
        let arc_holding = |a: f64, b: f64, m: f64| {
            let (a, b, m) = (a.rem_euclid(turn), b.rem_euclid(turn), m.rem_euclid(turn));
            let len = (b - a).rem_euclid(turn);
            if (m - a).rem_euclid(turn) < len {
                (a, a + len)
            } else {
                (b, b + (turn - len))
            }
        };
        let meridians: Vec<f64> = outline.whole_meridians().collect();
        let latitudes: Vec<f64> = outline.whole_latitudes().collect();
        match (meridians.as_slice(), latitudes.as_slice()) {
            // Round the tube between two meridians: the face holds the arc
            // about the axis its seam's latitude arcs run along.
            ([a, b], []) if outline.other_meridians.is_empty() && outline.latitudes.is_empty() => {
                let seam = outline.seam_latitudes.first()?;
                let (lo, hi) = arc_holding(*a, *b, seam.mid_u);
                Some(region(None, Some((hi, lo + turn))))
            }
            // Round the axis between two latitudes: the face holds the arc of
            // the tube its seam's meridian arcs run along.
            ([], [a, b]) if outline.other_latitudes.is_empty() && outline.meridians.is_empty() => {
                let seam = outline.seam_meridians.first()?;
                Some(region(Some(arc_holding(*a, *b, seam.mid_v)), None))
            }
            _ => None,
        }
    }

    /// Whether `p`, a point of the torus, lies on the face or within `near`
    /// of its tube window.
    fn holds(&self, p: Point3, near: f64) -> bool {
        let (u, v) = self.torus.project_point(p);
        self.window
            .is_none_or(|w| in_window(v, w, near / self.torus.minor_radius(), true))
            && self.gap.is_none_or(|g| !crate::classifier::u_in_gap(u, g))
    }
}

/// One edge of a torus face's outline lying on a meridian (a tube circle at
/// one azimuth `u`) or a latitude (a circle about the axis at one tube angle
/// `v`): that angle, the turn of its circle it covers, and the other angle
/// at its middle.
struct IsoPiece {
    at: f64,
    turn: f64,
    mid_u: f64,
    mid_v: f64,
}

/// A ring torus face's outline read as meridian and latitude pieces. An edge
/// the outline runs twice, one way and back, is its seam. `None` when an
/// outline edge lies on neither (a plane's section), or a point is not read.
struct TorusOutline {
    meridians: Vec<IsoPiece>,
    latitudes: Vec<IsoPiece>,
    seam_meridians: Vec<IsoPiece>,
    seam_latitudes: Vec<IsoPiece>,
    /// Azimuths of meridian pieces outside every whole meridian circle.
    other_meridians: Vec<f64>,
    /// Tube angles of latitude pieces outside every whole latitude circle.
    other_latitudes: Vec<f64>,
}

impl TorusOutline {
    fn of(
        topo: &Topology,
        face_id: FaceId,
        torus: &brepkit_math::surfaces::ToroidalSurface,
    ) -> Option<Self> {
        use std::f64::consts::TAU;
        let tol = Tolerance::new().linear;
        let face = topo.face(face_id).ok()?;
        let wire = topo.wire(face.outer_wire()).ok()?;
        let (axis, centre) = (torus.z_axis(), torus.center());
        let (big, small) = (torus.major_radius(), torus.minor_radius());
        let mut outline = Self {
            meridians: Vec::new(),
            latitudes: Vec::new(),
            seam_meridians: Vec::new(),
            seam_latitudes: Vec::new(),
            other_meridians: Vec::new(),
            other_latitudes: Vec::new(),
        };
        for oe in wire.edges() {
            let uses = wire
                .edges()
                .iter()
                .filter(|o| o.edge() == oe.edge())
                .count();
            if uses == 2 && !oe.is_forward() {
                continue;
            }
            let edge = topo.edge(oe.edge()).ok()?;
            let (sp, ep) = (
                topo.vertex(edge.start()).ok()?.point(),
                topo.vertex(edge.end()).ok()?.point(),
            );
            let closed = edge.start() == edge.end();
            if matches!(edge.curve(), EdgeCurve::Line) && closed {
                continue;
            }
            let EdgeCurve::Circle(c) = edge.curve() else {
                return None;
            };
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            let turn = if closed { TAU } else { (t1 - t0).abs() };
            let (mid_u, mid_v) = torus.project_point(edge.curve().evaluate_with_endpoints(
                f64::midpoint(t0, t1),
                sp,
                ep,
            ));
            let w = c.center() - centre;
            let height = axis.dot(w);
            let off_axis = (w - axis * height).length();
            let latitude = c.normal().cross(axis).length() <= 1e-9 && off_axis <= tol;
            let meridian = c.normal().dot(axis).abs() <= 1e-9
                && height.abs() <= tol
                && (off_axis - big).abs() <= tol
                && (c.radius() - small).abs() <= tol;
            let piece = if latitude {
                IsoPiece {
                    at: height.atan2(c.radius() - big),
                    turn,
                    mid_u,
                    mid_v,
                }
            } else if meridian {
                IsoPiece {
                    at: torus.y_axis().dot(w).atan2(torus.x_axis().dot(w)),
                    turn,
                    mid_u,
                    mid_v,
                }
            } else {
                return None;
            };
            match (latitude, uses == 2) {
                (true, true) => outline.seam_latitudes.push(piece),
                (true, false) => outline.latitudes.push(piece),
                (false, true) => outline.seam_meridians.push(piece),
                (false, false) => outline.meridians.push(piece),
            }
        }
        outline.other_meridians = Self::partial(&outline.meridians);
        outline.other_latitudes = Self::partial(&outline.latitudes);
        Some(outline)
    }

    /// The angles of the circles whose pieces cover a whole turn.
    fn whole(pieces: &[IsoPiece]) -> Vec<f64> {
        let mut angles: Vec<f64> = Vec::new();
        for p in pieces {
            if !angles.iter().any(|&a| same_angle(a, p.at)) {
                angles.push(p.at);
            }
        }
        angles
            .into_iter()
            .filter(|&a| {
                let covered: f64 = pieces
                    .iter()
                    .filter(|p| same_angle(p.at, a))
                    .map(|p| p.turn)
                    .sum();
                (covered - std::f64::consts::TAU).abs() <= 1e-9
            })
            .collect()
    }

    /// The angles of pieces off every circle the pieces cover whole.
    fn partial(pieces: &[IsoPiece]) -> Vec<f64> {
        let whole = Self::whole(pieces);
        pieces
            .iter()
            .map(|p| p.at)
            .filter(|&a| !whole.iter().any(|&w| same_angle(w, a)))
            .collect()
    }

    fn whole_meridians(&self) -> impl Iterator<Item = f64> {
        Self::whole(&self.meridians).into_iter()
    }

    fn whole_latitudes(&self) -> impl Iterator<Item = f64> {
        Self::whole(&self.latitudes).into_iter()
    }
}

/// Whether two angles are one, read round a turn.
fn same_angle(a: f64, b: f64) -> bool {
    let d = (a - b).rem_euclid(std::f64::consts::TAU);
    d.min(std::f64::consts::TAU - d) <= 1e-9
}

/// Compute AABB for a NURBS curve.
fn nurbs_curve_bbox(curve: &brepkit_math::nurbs::curve::NurbsCurve) -> Aabb3 {
    let (t0, t1) = curve.domain();
    let n: usize = 32;
    let points: Vec<Point3> = (0..=n)
        .map(|i| {
            let t = t0 + (t1 - t0) * (i as f64 / n as f64);
            ParametricCurve::evaluate(curve, t)
        })
        .collect();
    Aabb3::from_points(points)
}

// ── FF curve boundary filtering ──────────────────────────────────────

/// Apply the plane-side polygon clips to a band-trimmed Line raw curve.
/// Mirrors the plane×plane combination arms for a curve that already went
/// through the exact band-window trim.
fn clip_trimmed_line_to_planes(
    topo: &Topology,
    fa: FaceId,
    fb: FaceId,
    raw: RawCurve,
    tol: Tolerance,
) -> Option<RawCurve> {
    let clip_a = clip_line_to_face(topo, fa, &raw);
    let clip_b = clip_line_to_face(topo, fb, &raw);
    match (clip_a, clip_b) {
        (FaceClip::Empty, _) | (_, FaceClip::Empty) => None,
        (FaceClip::Range(a), FaceClip::Range(b)) => {
            trim_raw_line(&raw, a.0.max(b.0), a.1.min(b.1), tol)
        }
        (FaceClip::Range(r), FaceClip::Indeterminate) => {
            trim_line_short_of_hole(topo, fb, fa, &raw, r, tol)
        }
        (FaceClip::Indeterminate, FaceClip::Range(r)) => {
            trim_line_short_of_hole(topo, fa, fb, &raw, r, tol)
        }
        (FaceClip::Indeterminate, FaceClip::Indeterminate) => {
            (!exact_runs_disjoint(topo, fa, fb, &raw, tol.linear)).then_some(raw)
        }
    }
}

/// `raw` trimmed to `range`, the extent the polygon clip read on `partner`, and
/// further to where `curved` (whose arcs that clip cannot read) actually runs, if
/// the part beyond would cross a hole in `partner`. Such a section stops short of
/// the hole, which it would otherwise cut through where no face meets it. Any
/// other runs on past `curved`: the splits downstream are calibrated on the whole
/// line, and trim against the true arc themselves. A face that cannot be read (a
/// NURBS boundary) leaves the range as it stands.
fn trim_line_short_of_hole(
    topo: &Topology,
    curved: FaceId,
    partner: FaceId,
    raw: &RawCurve,
    range: (f64, f64),
    tol: Tolerance,
) -> Option<RawCurve> {
    let whole = trim_raw_line(raw, range.0, range.1, tol);
    let (Some(on_curved), Some(on_partner)) = (
        line_face_intervals(topo, curved, raw.p_start, raw.p_end, tol.linear),
        line_face_intervals(topo, partner, raw.p_start, raw.p_end, tol.linear),
    ) else {
        return whole;
    };
    let (Some(first), Some(last)) = (on_curved.first(), on_curved.last()) else {
        return whole;
    };
    let (lo, hi) = (range.0.max(first.0), range.1.min(last.1));
    let overruns_a_hole = on_partner.windows(2).any(|w| w[0].1 < lo || hi < w[1].0);
    if overruns_a_hole && lo < hi {
        trim_raw_line(raw, lo, hi, tol)
    } else {
        whole
    }
}

/// The sampled crossings of a spline edge with a plane, less each one that
/// stands for an end of the edge on that plane: the end is a cut of its own,
/// at the vertex. The search puts such a root in the last part of the edge's
/// range and within its own error of the vertex, where a crossing of its own
/// cannot be told from the end. A crossing further along the range stays,
/// however near the vertex the edge comes back, and so does one further from
/// the vertex, however early in the range.
fn roots_off_the_ends(
    roots: Vec<(f64, Point3)>,
    (t0, t1): (f64, f64),
    (start, end): (Option<Point3>, Option<Point3>),
) -> Vec<(f64, Point3)> {
    const END_SPAN: f64 = 1e-4;
    const END_SNAP: f64 = 1e-6;
    let band = END_SPAN * (t1 - t0).abs();
    let stands_for = |t: f64, p: Point3, t_end: f64, v: Option<Point3>| {
        v.is_some_and(|v| (t - t_end).abs() <= band && (p - v).length() <= END_SNAP)
    };
    roots
        .into_iter()
        .filter(|&(t, p)| !stands_for(t, p, t0, start) && !stands_for(t, p, t1, end))
        .collect()
}

/// A section line on a plane face, split where it crosses that face's
/// boundary when the boundary carries an elliptical or NURBS edge, with the
/// pieces outside the face dropped. The polygon clips cannot represent such a
/// boundary (`clip_line_to_face` is indeterminate there), so the line
/// otherwise runs on past the face (a band's end plane, bounded by its bore
/// and strut grooves) and splits its partner where no face meets it. A
/// boundary edge lies in its face's plane, so it crosses the line exactly
/// where it crosses a plane through the line: the partner's own plane, or
/// for a cylinder or cone ruling the plane through it square to the face.
/// For a plane x plane line only the outer wires count: outlines of lines and
/// circular arcs, which the face splitter trims against on the true arc, and
/// holes keep the whole-line paths those splits are calibrated on. A ruling
/// also stops at holes (a bevel face around the knuckles a coaxial pin
/// passes through).
#[allow(clippy::too_many_lines)]
fn split_plane_line_at_curved_boundaries(
    topo: &Topology,
    fa: FaceId,
    fb: FaceId,
    surf_a: &FaceSurface,
    surf_b: &FaceSurface,
    raw: RawCurve,
    tol: Tolerance,
) -> Vec<RawCurve> {
    if !matches!(raw.curve, EdgeCurve::Line) {
        return vec![raw];
    }
    let seg = raw.p_end - raw.p_start;
    let len2 = seg.dot(seg);
    if len2 < tol.linear * tol.linear {
        return vec![raw];
    }
    let banded = |s: &FaceSurface| matches!(s, FaceSurface::Cylinder(_) | FaceSurface::Cone(_));
    let through_line = |n: &Vec3| -> Option<(Vec3, f64)> {
        let q = n.cross(seg).normalize().ok()?;
        Some((
            q,
            q.dot(Vec3::new(raw.p_start.x(), raw.p_start.y(), raw.p_start.z())),
        ))
    };
    // Each face to split against, with the plane its boundary crosses the
    // line on and whether its holes count.
    let targets: Vec<(FaceId, &FaceSurface, Vec3, f64, bool)> = match (surf_a, surf_b) {
        (FaceSurface::Plane { normal: na, d: da }, FaceSurface::Plane { normal: nb, d: db }) => {
            vec![(fa, surf_a, *nb, *db, false), (fb, surf_b, *na, *da, false)]
        }
        (FaceSurface::Plane { normal, .. }, other) if banded(other) => {
            let Some((q, dq)) = through_line(normal) else {
                return vec![raw];
            };
            vec![(fa, surf_a, q, dq, true)]
        }
        (other, FaceSurface::Plane { normal, .. }) if banded(other) => {
            let Some((q, dq)) = through_line(normal) else {
                return vec![raw];
            };
            vec![(fb, surf_b, q, dq, true)]
        }
        _ => return vec![raw],
    };
    let mut cuts: Vec<f64> = Vec::new();
    let mut extents: Vec<(FaceExtent, bool)> = Vec::new();
    for (face_id, surf, partner_n, partner_d, with_holes) in targets {
        let Ok(face) = topo.face(face_id) else {
            return vec![raw];
        };
        let wire_ids: Vec<_> = std::iter::once(face.outer_wire())
            .chain(face.inner_wires().iter().copied().filter(|_| with_holes))
            .collect();
        let mut wires = Vec::with_capacity(wire_ids.len());
        for wid in wire_ids {
            let Ok(w) = topo.wire(wid) else {
                return vec![raw];
            };
            wires.push(w);
        }
        let curved = wires.iter().flat_map(|w| w.edges()).any(|oe| {
            topo.edge(oe.edge()).is_ok_and(|e| {
                matches!(e.curve(), EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_))
            })
        });
        // A hole the polygon clips cannot see either: they bound the line by
        // the outline alone, and a ruling across a hole's mouth (a pin
        // straddling a wall where a bore opens, or a pin through a part's
        // underside where a boss's square foot joins it) ran on through it.
        let holed = with_holes && !face.inner_wires().is_empty();
        if !curved && !holed {
            continue;
        }
        let mut hits: Vec<Point3> = Vec::new();
        // An edge's end on the partner's plane is where the boundary meets the
        // line, whatever the edge does there. The sampled search on a spline
        // loses the root at an end the edge leaves square to the line (an
        // aerofoil's nose), and lands near an end it leaves at an angle, a
        // sliver off the vertex.
        let mut ends: Vec<Point3> = Vec::new();
        for oe in wires.iter().flat_map(|w| w.edges()) {
            let Ok(edge) = topo.edge(oe.edge()) else {
                return vec![raw];
            };
            let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
                return vec![raw];
            };
            let (sp, ep) = (sv.point(), ev.point());
            let on_partner = |p: Point3, v: &brepkit_topology::vertex::Vertex| {
                let off = partner_n.dot(Vec3::new(p.x(), p.y(), p.z())) - partner_d;
                off.abs() <= v.tolerance().max(tol.linear)
            };
            let (start_on, end_on) = (on_partner(sp, sv), on_partner(ep, ev));
            ends.extend(start_on.then_some(sp));
            ends.extend(end_on.then_some(ep));
            match edge.curve() {
                EdgeCurve::Line => {
                    hits.extend(line_segment_plane_crossing(sp, ep, partner_n, partner_d));
                }
                EdgeCurve::Circle(c) => {
                    hits.extend(circle_arc_plane_crossings(c, sp, ep, partner_n, partner_d));
                }
                EdgeCurve::Ellipse(e) => {
                    hits.extend(conic_arc_plane_crossings(
                        |t| e.evaluate(t),
                        |q| e.project(q),
                        (e.u_axis() * e.semi_major(), e.v_axis() * e.semi_minor()),
                        sp,
                        ep,
                        partner_n,
                        partner_d,
                    ));
                }
                curve @ EdgeCurve::NurbsCurve(_) => {
                    let (t0, t1) = curve.domain_with_endpoints(sp, ep);
                    let roots = super::phase_ef::find_edge_plane_crossings(
                        curve, sp, ep, t0, t1, partner_n, partner_d, tol,
                    );
                    hits.extend(
                        roots_off_the_ends(
                            roots,
                            (t0, t1),
                            (start_on.then_some(sp), end_on.then_some(ep)),
                        )
                        .into_iter()
                        .map(|(_, p)| p),
                    );
                }
            }
        }
        let Some(extent @ FaceExtent::Plane { .. }) =
            FaceExtent::new(topo, face_id, surf, None, tol)
        else {
            return vec![raw];
        };
        extents.push((extent, with_holes));
        hits.extend(ends);
        for p in hits {
            let f = (p - raw.p_start).dot(seg) / len2;
            let foot = raw.p_start + seg * f;
            // A fitted NURBS boundary sits up to its fit error off the face
            // plane, so its crossing sits that far off the line.
            if (p - foot).length() <= 1e-4 && f > 0.0 && f < 1.0 {
                cuts.push(f);
            }
        }
    }
    if extents.is_empty() {
        return vec![raw];
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    let mut bounds = vec![0.0];
    bounds.extend(cuts);
    bounds.push(1.0);
    let mut kept: Vec<(f64, f64)> = Vec::new();
    for w in bounds.windows(2) {
        let mid = raw.p_start + seg * f64::midpoint(w[0], w[1]);
        let inside = extents.iter().all(|(extent, with_holes)| match extent {
            FaceExtent::Plane { .. } if *with_holes => extent.contains(mid),
            FaceExtent::Plane {
                frame,
                poly,
                margin,
                ..
            } => {
                let uv = frame.project(mid);
                crate::builder::classify_2d::point_in_polygon_2d(uv, poly)
                    || point_to_polygon_dist(uv, poly) <= *margin
            }
            FaceExtent::Analytic { .. } => true,
        });
        if !inside {
            continue;
        }
        match kept.last_mut() {
            Some(last) if (last.1 - w[0]).abs() < 1e-12 => last.1 = w[1],
            _ => kept.push((w[0], w[1])),
        }
    }
    if kept == [(0.0, 1.0)] {
        return vec![raw];
    }
    kept.into_iter()
        .filter_map(|(f0, f1)| trim_raw_line(&raw, f0, f1, tol))
        .collect()
}

/// Shrink a `Line` raw curve to the fractional sub-range `[f0, f1]` of its
/// current extent, recomputing endpoints, parameter range, and bbox.
///
/// Returns `None` when the trimmed segment is shorter than `tol.linear`
/// (touching or disjoint clip ranges — no real overlap).
fn trim_raw_line(raw: &RawCurve, f0: f64, f1: f64, tol: Tolerance) -> Option<RawCurve> {
    let span = raw.t_range.1 - raw.t_range.0;
    let t0 = raw.t_range.0 + f0 * span;
    let t1 = raw.t_range.0 + f1 * span;
    let seg = raw.p_end - raw.p_start;
    if (f1 - f0) * seg.length() < tol.linear {
        return None;
    }
    let p0 = raw.p_start + seg * f0;
    let p1 = raw.p_start + seg * f1;
    let bbox = Aabb3 {
        min: Point3::new(p0.x().min(p1.x()), p0.y().min(p1.y()), p0.z().min(p1.z())),
        max: Point3::new(p0.x().max(p1.x()), p0.y().max(p1.y()), p0.z().max(p1.z())),
    };
    Some(RawCurve {
        curve: raw.curve.clone(),
        bbox,
        t_range: (t0, t1),
        p_start: p0,
        p_end: p1,
    })
}

/// Outcome of clipping a Line raw curve to a planar face's outer polygon.
///
/// The two "no overlap" causes are kept distinct: `Empty` means a valid
/// convex polygon was built and the line provably lies outside it (the
/// section should be dropped), while `Indeterminate` means the polygon
/// could not be built or is non-convex (the caller should conservatively
/// keep the untrimmed curve, since the Cyrus-Beck clip is only correct
/// for convex polygons).
enum FaceClip {
    /// Fractional `[t_min, t_max]` sub-range of the raw line inside the face.
    Range((f64, f64)),
    /// Convex polygon built; line lies entirely outside it.
    Empty,
    /// Polygon could not be built or is non-convex — keep raw curve.
    Indeterminate,
}

/// Clip a Line curve to a planar face's boundary polygon.
fn clip_line_to_face(topo: &Topology, face_id: FaceId, raw: &RawCurve) -> FaceClip {
    let Ok(face) = topo.face(face_id) else {
        return FaceClip::Indeterminate;
    };
    let FaceSurface::Plane { normal, .. } = face.surface() else {
        return FaceClip::Indeterminate;
    };
    let Ok(wire) = topo.wire(face.outer_wire()) else {
        return FaceClip::Indeterminate;
    };
    if !wire.edges().iter().all(|oe| {
        topo.edge(oe.edge())
            .is_ok_and(|e| matches!(e.curve(), EdgeCurve::Line))
    }) {
        return FaceClip::Indeterminate;
    }

    // Chain edges by shared vertex IDs rather than trusting stored
    // orientation flags — wires from external builders may carry
    // inconsistent `is_forward` flags, and a mis-ordered polygon makes
    // the clip silently truncate the range.
    let mut remaining: Vec<(
        brepkit_topology::vertex::VertexId,
        brepkit_topology::vertex::VertexId,
    )> = Vec::new();
    for oe in wire.edges() {
        let Ok(edge) = topo.edge(oe.edge()) else {
            return FaceClip::Indeterminate;
        };
        remaining.push((edge.start(), edge.end()));
    }
    if remaining.len() < 3 {
        return FaceClip::Indeterminate;
    }
    let (first_start, first_end) = remaining.swap_remove(0);
    let mut vert_ids = vec![first_start, first_end];
    while !remaining.is_empty() {
        let Some(&cur) = vert_ids.last() else {
            return FaceClip::Indeterminate;
        };
        let Some(pos) = remaining.iter().position(|&(s, e)| s == cur || e == cur) else {
            return FaceClip::Indeterminate;
        };
        let (s, e) = remaining.swap_remove(pos);
        vert_ids.push(if s == cur { e } else { s });
    }
    if vert_ids.first() == vert_ids.last() {
        vert_ids.pop();
    }
    let mut verts = Vec::with_capacity(vert_ids.len());
    for vid in vert_ids {
        let Ok(v) = topo.vertex(vid) else {
            return FaceClip::Indeterminate;
        };
        verts.push(v.point());
    }
    if verts.len() < 3 {
        return FaceClip::Indeterminate;
    }

    let frame =
        super::super::builder::plane_frame::PlaneFrame::from_normal_and_point(*normal, verts[0]);
    let poly: Vec<(f64, f64)> = verts
        .iter()
        .map(|v| {
            let uv = frame.project(*v);
            (uv.x(), uv.y())
        })
        .collect();
    let s = frame.project(raw.p_start);
    let e = frame.project(raw.p_end);
    // Cyrus-Beck is only correct for convex polygons. For a non-convex
    // outline (e.g. a faceted scoop-ramp side face, whose profile is a
    // staircase, or a notched cavity floor) use the general crossing-based
    // clip so the section is still trimmed to the face's true extent. Leaving
    // it untrimmed lets a perpendicular plane×plane section span the union of
    // both faces' bounding boxes and cross a rounded-rect corner arc mid-edge,
    // which forces the downstream planar arrangement to bail.
    if !polygon_is_convex(&poly) {
        return match clip_line_to_polygon_general((s.x(), s.y()), (e.x(), e.y()), &poly) {
            Some(range) => FaceClip::Range(range),
            None => FaceClip::Empty,
        };
    }
    match clip_line_to_polygon((s.x(), s.y()), (e.x(), e.y()), &poly) {
        Some(range) => FaceClip::Range(range),
        None => FaceClip::Empty,
    }
}

/// The fractions of the segment `p0` to `p1`, lying in a planar face's
/// plane, where it runs through that face, read on the face's own lines and
/// arcs, holes included. A run along the boundary counts as inside. `None`
/// when the face is not a plane or has a NURBS edge.
fn line_face_intervals(
    topo: &Topology,
    face_id: FaceId,
    p0: Point3,
    p1: Point3,
    tol: f64,
) -> Option<Vec<(f64, f64)>> {
    use brepkit_math::region2d::{Boundary2, point_in_region};
    use brepkit_math::vec::{Point2, Vec2};

    let face = topo.face(face_id).ok()?;
    let FaceSurface::Plane { normal, .. } = face.surface() else {
        return None;
    };
    let frame = brepkit_math::frame::Frame3::from_normal(p0, *normal).ok()?;
    let pieces =
        brepkit_topology::planar::face_boundary_2d(topo, face_id, p0, frame.x, frame.y).ok()??;
    let span = p1 - p0;
    let d = Vec2::new(span.dot(frame.x), span.dot(frame.y));
    let len = d.length();
    if len <= tol {
        return None;
    }
    let cross = |x: Vec2, y: Vec2| x.x().madd(y.y(), -(x.y() * y.x()));
    let mut cuts = vec![0.0, 1.0];
    // An arc ending on the line divides it there however it arrives: one
    // tangent to the line at its end has a root pair rounding can lose.
    let foot = |p: Vec2| (cross(p, d).abs() <= tol * len).then(|| p.dot(d) / (len * len));
    for piece in &pieces {
        match *piece {
            Boundary2::Segment(a, b) => {
                let ab = b - a;
                let det = cross(d, ab);
                if det.abs() <= 1e-12 * len * ab.length() {
                    continue;
                }
                let ap = Vec2::new(a.x(), a.y());
                let s = cross(ap, ab) / det;
                let w = cross(ap, d) / det;
                if (-1e-9..=1.0 + 1e-9).contains(&w) {
                    cuts.push(s);
                }
            }
            Boundary2::Arc {
                center,
                u,
                v,
                a,
                b,
                t0,
                t1,
            } => {
                for t in [t0, t1] {
                    let on_arc =
                        Vec2::new(center.x(), center.y()) + u * (a * t.cos()) + v * (b * t.sin());
                    cuts.extend(foot(on_arc));
                }
                let q = Vec2::new(-center.x(), -center.y());
                let (x0, y0) = (q.dot(u) / a, q.dot(v) / b);
                let (dx, dy) = (d.dot(u) / a, d.dot(v) / b);
                let qa = dx.madd(dx, dy * dy);
                let qb = 2.0 * x0.madd(dx, y0 * dy);
                let qc = x0.madd(x0, y0 * y0) - 1.0;
                let disc = qb.madd(qb, -4.0 * qa * qc);
                // A line tangent to the arc's conic: its two roots, a
                // rounding apart (or none, a rounding short), bound a chord
                // whose sagitta (on the conic's tightest bend, `b^2 / a`
                // for `a >= b`) is within tolerance. It touches the conic
                // at one point, which cuts it there: a run between the two
                // roots would read as a meeting, and with no cut the run
                // through the touch point reads as on the boundary.
                let half_chord = disc.abs().sqrt() / (2.0 * qa) * len;
                let tightest = a.min(b) * a.min(b) / a.max(b);
                let roots = if half_chord * half_chord <= 2.0 * tightest * tol {
                    vec![-qb / (2.0 * qa)]
                } else if disc < 0.0 {
                    continue;
                } else {
                    vec![
                        (-qb - disc.sqrt()) / (2.0 * qa),
                        (-qb + disc.sqrt()) / (2.0 * qa),
                    ]
                };
                for s in roots {
                    let t = s.madd(dy, y0).atan2(s.madd(dx, x0));
                    if t0 + (t - t0).rem_euclid(std::f64::consts::TAU) <= t1 + 1e-9 {
                        cuts.push(s);
                    }
                }
            }
        }
    }
    let mut cuts: Vec<f64> = cuts
        .into_iter()
        .filter(|s| (0.0..=1.0).contains(s))
        .collect();
    cuts.sort_by(f64::total_cmp);
    let mut runs: Vec<(f64, f64)> = Vec::new();
    for w in cuts.windows(2) {
        let (s0, s1) = (w[0], w[1]);
        if (s1 - s0) * len <= tol {
            continue;
        }
        let mid = 0.5 * (s0 + s1);
        let p = Point2::new(d.x() * mid, d.y() * mid);
        if point_in_region(&pieces, p, tol) == Some(false) {
            continue;
        }
        match runs.last_mut() {
            Some(last) if (s0 - last.1) * len <= tol => last.1 = s1,
            _ => runs.push((s0, s1)),
        }
    }
    Some(runs)
}

/// Whether the segment `p0` to `p1`, lying in a planar face's plane, misses
/// that face entirely, read on the face's own lines and arcs. `false` when
/// the face is not a plane or cannot be read.
///
/// Every run [`line_face_intervals`] returns is already longer than `tol`,
/// so any run is a meeting, however small a fraction of a long segment it is.
fn line_misses_plane_face(
    topo: &Topology,
    face_id: FaceId,
    p0: Point3,
    p1: Point3,
    tol: f64,
) -> bool {
    line_face_intervals(topo, face_id, p0, p1, tol).is_some_and(|runs| runs.is_empty())
}

/// Interior points a straight section is read at against a B-spline face's
/// trim, at the fractions `k / LINE_SAMPLES` of its length.
const LINE_SAMPLES: u32 = 8;

/// Whether the segment `p0` to `p1`, lying on a B-spline face's surface,
/// lies off the face along its whole interior: each of its interior points
/// at [`LINE_SAMPLES`] even fractions lies outside the face's wires drawn in
/// the surface's `(u, v)`, farther from them than twice their chords' sag.
///
/// A surface closed round `u` is read about each point's own `u`: each
/// wire's samples are moved by whole periods to within half a period of it,
/// and a step that then jumps across that window (a seam crossing half a
/// period away) is left out. A point is inside where a ray from it along
/// `+v` crosses the wires an odd number of times. `false` where the face is
/// not a B-spline, its surface is closed round `v`, a wire or a point
/// cannot be placed in `(u, v)`, a point lies off the surface, or a point
/// lies within the sag margin of a wire.
fn line_off_nurbs_face(
    topo: &Topology,
    face_id: FaceId,
    surface: &FaceSurface,
    p0: Point3,
    p1: Point3,
) -> bool {
    use brepkit_math::vec::Point2;
    let FaceSurface::Nurbs(n) = surface else {
        return false;
    };
    if n.is_periodic_v() {
        return false;
    }
    let Ok(face) = topo.face(face_id) else {
        return false;
    };
    let mut wires = Vec::new();
    let mut sag: f64 = 0.0;
    for &w in std::iter::once(&face.outer_wire()).chain(face.inner_wires()) {
        let Some((poly, s)) = wire_uv_polygon(topo, w, surface, None) else {
            return false;
        };
        if poly.len() < 2 {
            return false;
        }
        sag = sag.max(s);
        wires.push(poly);
    }
    let (u0, u1) = n.domain_u();
    let period = n.is_periodic_u().then_some(u1 - u0);
    let margin = 2.0 * sag;
    let scale = (p1 - p0).length().max(1.0);
    let mut last = None;
    for k in 1..LINE_SAMPLES {
        let f = f64::from(k) / f64::from(LINE_SAMPLES);
        let p = p0 + (p1 - p0) * f;
        let Some((u, v)) = crate::classifier::project_following(surface, p, &mut last) else {
            return false;
        };
        if !surface
            .evaluate(u, v)
            .is_some_and(|q| (q - p).length() <= 1e-6 * scale)
        {
            return false;
        }
        let near = |x: f64| match period {
            Some(t) => u + (x - u + 0.5 * t).rem_euclid(t) - 0.5 * t,
            None => x,
        };
        let q = Point2::new(u, v);
        let mut crossings = 0_usize;
        for poly in &wires {
            for (a, b) in poly.iter().zip(poly.iter().cycle().skip(1)) {
                let (a, b) = (
                    Point2::new(near(a.x()), a.y()),
                    Point2::new(near(b.x()), b.y()),
                );
                if period.is_some_and(|t| (a.x() - b.x()).abs() > 0.5 * t) {
                    continue;
                }
                if crate::builder::classify_2d::distance_to_polygon_boundary(q, &[a, b]) <= margin {
                    return false;
                }
                if (a.x() > u) != (b.x() > u) {
                    let at = (u - a.x()) / (b.x() - a.x());
                    if (b.y() - a.y()).madd(at, a.y()) > v {
                        crossings += 1;
                    }
                }
            }
        }
        if crossings % 2 == 1 {
            return false;
        }
    }
    true
}

/// Whether two plane faces, both read on their own lines and arcs, run along
/// a line section at no common point: a face across a knuckle's end, say,
/// whose plane passes through the hinge axis but whose material stops short
/// of the knuckle's rim. `false` when either face cannot be read.
fn exact_runs_disjoint(topo: &Topology, fa: FaceId, fb: FaceId, raw: &RawCurve, tol: f64) -> bool {
    let len = (raw.p_end - raw.p_start).length();
    if len <= tol {
        return false;
    }
    let slack = tol / len;
    match (
        line_face_intervals(topo, fa, raw.p_start, raw.p_end, tol),
        line_face_intervals(topo, fb, raw.p_start, raw.p_end, tol),
    ) {
        (Some(ia), Some(ib)) => !ia
            .iter()
            .any(|a| ib.iter().any(|b| a.0.max(b.0) <= a.1.min(b.1) + slack)),
        _ => false,
    }
}

/// Test whether a simple polygon is convex via a signed-cross-product
/// sweep: all consecutive edge turns must share the same sign.
///
/// Collinear vertices (zero cross product) are tolerated. Degenerate
/// polygons (< 3 vertices) are reported non-convex.
fn polygon_is_convex(polygon: &[(f64, f64)]) -> bool {
    let n = polygon.len();
    if n < 3 {
        return false;
    }
    let mut sign: i32 = 0;
    for i in 0..n {
        let a = polygon[i];
        let b = polygon[(i + 1) % n];
        let c = polygon[(i + 2) % n];
        let cross = (b.0 - a.0) * (c.1 - b.1) - (b.1 - a.1) * (c.0 - b.0);
        if cross.abs() < 1e-12 {
            continue;
        }
        let s = if cross > 0.0 { 1 } else { -1 };
        if sign == 0 {
            sign = s;
        } else if s != sign {
            return false;
        }
    }
    true
}

/// Cyrus-Beck line-polygon clipping. Handles CCW and CW winding.
///
/// Only correct for convex polygons — callers must gate non-convex
/// outlines (see [`polygon_is_convex`]).
fn clip_line_to_polygon(
    start: (f64, f64),
    end: (f64, f64),
    polygon: &[(f64, f64)],
) -> Option<(f64, f64)> {
    let n = polygon.len();
    if n < 3 {
        return None;
    }
    let dx = end.0 - start.0;
    let dy = end.1 - start.1;
    let area2: f64 = (0..n)
        .map(|i| {
            let j = (i + 1) % n;
            polygon[i].0 * polygon[j].1 - polygon[j].0 * polygon[i].1
        })
        .sum();
    let sign = if area2 >= 0.0 { 1.0 } else { -1.0 };
    let d_len = dx.hypot(dy);
    if d_len < 1e-12 {
        return None;
    }
    let mut t_min = 0.0_f64;
    let mut t_max = 1.0_f64;
    for i in 0..n {
        let j = (i + 1) % n;
        let ex = polygon[j].0 - polygon[i].0;
        let ey = polygon[j].1 - polygon[i].1;
        let nx = -ey * sign;
        let ny = ex * sign;
        let denom = nx * dx + ny * dy;
        let num = nx * (start.0 - polygon[i].0) + ny * (start.1 - polygon[i].1);
        // Parallelism must be judged relative to |n|·|d|: `denom` is an
        // unnormalized dot product, so an absolute epsilon misreads a section
        // line COLLINEAR with a polygon edge (a coplanar partner face meeting
        // the clip face exactly along that edge — e.g. a lofted wall's top
        // chord lying in the partner cap's plane) as a genuine crossing. The
        // ratio −num/denom of two roundoff residues then clips the span to a
        // garbage sliver or empties it, and which of the two happens varies
        // per edge — nondeterministic partial section emission.
        let n_len = nx.hypot(ny);
        if n_len < 1e-12 {
            continue;
        }
        if denom.abs() < n_len * d_len * 1e-9 {
            // A near-parallel segment can still drift across the edge by up
            // to d_len·1e-9 over its length, so dropping on the start point
            // alone would discard a segment that genuinely enters the face —
            // reject only when BOTH endpoints sit outside the band
            // (num + denom is the end point's signed offset).
            if num < -n_len * 1e-9 && num + denom < -n_len * 1e-9 {
                return None;
            }
            continue;
        }
        let t = -num / denom;
        if denom > 0.0 {
            t_min = t_min.max(t);
        } else {
            t_max = t_max.min(t);
        }
        if t_min > t_max + 1e-6 {
            return None;
        }
    }
    if t_max - t_min < 1e-6 {
        return None;
    }
    Some((t_min.max(0.0), t_max.min(1.0)))
}

/// Clip a line segment `start`→`end` to an arbitrary (possibly non-convex)
/// simple polygon, returning the fractional `[t_min, t_max]` range that bounds
/// the in-polygon portion(s), or `None` when the segment never enters the
/// polygon.
///
/// The intersection of a line with a non-convex polygon can be several disjoint
/// intervals; this returns their convex hull (first entry to last exit). That
/// is exactly what section trimming needs — a conservative single span that no
/// longer over-reaches past the face, while still covering every in-face part.
/// Crossings are found at each polygon edge; the parametric midpoints between
/// consecutive crossings are classified by a point-in-polygon test so that
/// grazing/collinear touches do not spuriously open an interval.
fn clip_line_to_polygon_general(
    start: (f64, f64),
    end: (f64, f64),
    polygon: &[(f64, f64)],
) -> Option<(f64, f64)> {
    use brepkit_math::predicates::point_in_polygon;
    use brepkit_math::vec::Point2;

    let n = polygon.len();
    if n < 3 {
        return None;
    }
    let dx = end.0 - start.0;
    let dy = end.1 - start.1;
    if dx.hypot(dy) < 1e-12 {
        return None;
    }

    // Collect t-parameters along the segment where it crosses a polygon edge.
    let mut ts: Vec<f64> = vec![0.0, 1.0];
    for i in 0..n {
        let j = (i + 1) % n;
        let (ax, ay) = polygon[i];
        let (bx, by) = polygon[j];
        let ex = bx - ax;
        let ey = by - ay;
        // Solve start + t*d = a + u*e for t (segment param) and u (edge param).
        let denom = dx * ey - dy * ex;
        if denom.abs() < 1e-15 {
            continue; // parallel
        }
        let t = ((ax - start.0) * ey - (ay - start.1) * ex) / denom;
        let u = ((ax - start.0) * dy - (ay - start.1) * dx) / denom;
        if (-1e-9..=1.0 + 1e-9).contains(&u) {
            ts.push(t.clamp(0.0, 1.0));
        }
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ts.dedup_by(|a, b| (*a - *b).abs() < 1e-9);

    let poly_pts: Vec<Point2> = polygon.iter().map(|&(x, y)| Point2::new(x, y)).collect();
    let mut lo = f64::MAX;
    let mut hi = f64::MIN;
    for w in ts.windows(2) {
        let (ta, tb) = (w[0], w[1]);
        if tb - ta < 1e-9 {
            continue;
        }
        let tm = 0.5 * (ta + tb);
        let mid = Point2::new(start.0 + dx * tm, start.1 + dy * tm);
        if point_in_polygon(mid, &poly_pts) {
            lo = lo.min(ta);
            hi = hi.max(tb);
        }
    }
    if hi - lo < 1e-6 {
        return None;
    }
    Some((lo.max(0.0), hi.min(1.0)))
}

/// Which side of `piece`'s curve `p` lies, by sign, and the curve's unit
/// normal there toward the positive side: a segment's left, an arc's outside.
fn piece_side(
    piece: &brepkit_math::region2d::Boundary2,
    p: brepkit_math::vec::Point2,
) -> (f64, brepkit_math::vec::Vec2) {
    use brepkit_math::region2d::Boundary2;
    use brepkit_math::vec::Vec2;
    let unit = |n: Vec2| {
        let len = n.length();
        if len > 0.0 { n * (1.0 / len) } else { n }
    };
    match *piece {
        Boundary2::Segment(a, b) => {
            let d = b - a;
            let normal = unit(Vec2::new(-d.y(), d.x()));
            ((p - a).dot(normal), normal)
        }
        Boundary2::Arc {
            center, u, v, a, b, ..
        } => {
            let q = p - center;
            let (x, y) = (q.dot(u) / a, q.dot(v) / b);
            (x.madd(x, y * y) - 1.0, unit(u * (x / a) + v * (y / b)))
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    /// A face on a flat B-spline sheet over the unit square, bounded by the
    /// square's four sides, whose sheet has a weight that is zero, or below
    /// the least normal float, has no box its control points prove: phase
    /// FF refuses it, as it boxes the face with a weight of one.
    #[test]
    fn a_nurbs_face_with_a_weight_that_bounds_nothing_has_no_box() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        for weight in [1.0, 0.0, 1e-310] {
            let mut topo = Topology::new();
            let rows = [0.0, 1.0]
                .iter()
                .map(|&x| [0.0, 1.0].iter().map(|&y| Point3::new(x, y, 0.0)).collect())
                .collect();
            let knots = vec![0.0, 0.0, 1.0, 1.0];
            let sheet = NurbsSurface::new(
                1,
                1,
                knots.clone(),
                knots,
                rows,
                vec![vec![1.0, 1.0], vec![1.0, weight]],
            )
            .unwrap();
            let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
            let v =
                corners.map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)));
            let sides = (0..4)
                .map(|k| {
                    let e = topo.add_edge(Edge::new(v[k], v[(k + 1) % 4], EdgeCurve::Line));
                    OrientedEdge::new(e, true)
                })
                .collect();
            let wire = topo.add_wire(Wire::new(sides, true).unwrap());
            let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(sheet)));
            let boxed = compute_face_bbox(&topo, face, Tolerance::new());
            assert_eq!(boxed.is_ok(), weight > 0.5, "weight {weight}: {boxed:?}");
        }
    }

    /// On a closed rational unit circle sampled 512 times from 0 to 1, the
    /// points at 0.99999 and at 0.00001 are both nearest the sample at the
    /// seam. Each is found on its own side of the seam, to within rounding.
    #[test]
    fn a_point_beside_a_closed_curves_seam_is_found_on_its_side() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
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
        let circle = brepkit_math::nurbs::curve::NurbsCurve::new(
            2,
            vec![
                0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
            ],
            corners
                .iter()
                .map(|&(x, y)| Point3::new(x, y, 0.0))
                .collect(),
            vec![1.0, s, 1.0, s, 1.0, s, 1.0, s, 1.0],
        )
        .unwrap();
        let point_at = |t: f64| circle.evaluate(t);
        #[allow(clippy::cast_precision_loss)]
        let ts: Vec<f64> = (0..=512).map(|i| i as f64 / 512.0).collect();
        for t in [0.99999, 0.00001] {
            let p = point_at(t);
            let found = parameter_nearest(&point_at, &ts, p).unwrap();
            assert!((found - t).abs() < 1e-9, "{found} against {t}");
            assert!((point_at(found) - p).length() < 1e-12, "{found}");
        }
    }

    /// An arc of a long thin ellipse across the tip of its major axis is
    /// slow at its middle and fast at its ends: over 8e-7 radians about the
    /// tip of the ellipse with semi-axes 2e9 and 100, the speed at the
    /// middle times the span is 8e-5, but the two chords from the tip to
    /// the ends alone are 3.3e-4 long, more than a millionth of 100.
    #[test]
    fn an_ellipse_arc_is_a_sliver_only_when_it_is_short() {
        use brepkit_math::curves::Ellipse3D;
        use std::f64::consts::PI;
        let z = Vec3::new(0.0, 0.0, 1.0);
        let origin = Point3::new(0.0, 0.0, 0.0);
        let long = Ellipse3D::new(origin, z, 2e9, 100.0).unwrap();
        let (t0, t1) = (PI - 4e-7, PI + 4e-7);
        let chords = (long.evaluate(t0) - long.evaluate(PI)).length()
            + (long.evaluate(PI) - long.evaluate(t1)).length();
        assert!(chords > 3e-4, "chords {chords}");
        assert!(!ellipse_arc_is_sliver(&long, t0, t1));
        assert!(ellipse_arc_is_sliver(&long, PI - 1e-10, PI + 1e-10));
        let bore = Ellipse3D::new(origin, z, 2e8, 10.0).unwrap();
        let t = 2.0 * PI / 3.0;
        assert!(!ellipse_arc_is_sliver(&bore, t, t + 6.9e-7));
        assert!(ellipse_arc_is_sliver(&bore, t, t + 1e-15));
    }

    /// A strip 1e-3 wide of a flat leaning 5e-8 off a bore's axis crosses
    /// the bore's wall twice at each side, 1e-3 apart along an ellipse of
    /// semi-major axis 2e8, where they lie 6e-12 radians apart. Each side of
    /// the strip keeps its arc between its two crossings.
    #[test]
    fn crossings_close_in_angle_on_a_long_ellipse_both_stay() {
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let tol = Tolerance::new();
        let mut topo = Topology::new();
        let z = Vec3::new(0.0, 0.0, 1.0);
        let wall = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), z, 10.0).unwrap();
        let (bottom, top) = (
            topo.add_vertex(Vertex::new(wall.evaluate(0.0, 0.0), 1e-7)),
            topo.add_vertex(Vertex::new(wall.evaluate(0.0, 40.0), 1e-7)),
        );
        let rim = |topo: &mut Topology, h: f64, v| {
            let circle =
                brepkit_math::curves::Circle3D::new(Point3::new(0.0, 0.0, h), z, 10.0).unwrap();
            topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle)))
        };
        let (low, high) = (rim(&mut topo, 0.0, bottom), rim(&mut topo, 40.0, top));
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
        let bore = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(wall)));

        let tilt = 5e-8;
        let flat_y = |h: f64| (-tilt).madd(h, 5.0);
        let normal = Vec3::new(0.0, 1.0, tilt).normalize().unwrap();
        let (low_z, high_z) = (20.0, 20.001);
        let corners: Vec<Point3> = [
            (-12.0, low_z),
            (12.0, low_z),
            (12.0, high_z),
            (-12.0, high_z),
        ]
        .iter()
        .map(|&(x, h)| Point3::new(x, flat_y(h), h))
        .collect();
        let outline =
            brepkit_topology::builder::make_polygon_wire(&mut topo, &corners, 1e-7).unwrap();
        let d = normal.dot(Vec3::new(0.0, 5.0, 0.0));
        let strip = topo.add_face(Face::new(outline, vec![], FaceSurface::Plane { normal, d }));

        let surf_p = topo.face(strip).unwrap().surface().clone();
        let surf_c = topo.face(bore).unwrap().surface().clone();
        let room = Aabb3 {
            min: Point3::new(-20.0, -20.0, -10.0),
            max: Point3::new(20.0, 20.0, 50.0),
        };
        let raws = compute_raw_curves(&surf_p, &surf_c, &room, &room, None, None).unwrap();
        let raw = raws
            .iter()
            .find(|r| matches!(r.curve, EdgeCurve::Ellipse(_)))
            .expect("the flat meets the bore in an ellipse");
        let ext_p = FaceExtent::new(&topo, strip, &surf_p, None, tol).unwrap();
        let ext_c = FaceExtent::new(&topo, bore, &surf_c, Some((0.0, 40.0)), tol).unwrap();
        let arcs = trim_ellipse_to_boundary_crossings(
            &topo, strip, bore, &surf_p, &surf_c, raw, &ext_p, &ext_c, tol,
        )
        .expect("the strip keeps two arcs");
        assert_eq!(arcs.len(), 2, "one arc at each side of the strip");
        for arc in &arcs {
            let (lo, hi) = (
                arc.p_start.z().min(arc.p_end.z()),
                arc.p_start.z().max(arc.p_end.z()),
            );
            assert!(
                (lo - low_z).abs() < 1e-6 && (hi - high_z).abs() < 1e-6,
                "arc from z {lo} to z {hi}"
            );
        }
    }

    /// The ring in `z = 0` between radii 10 and 10.02 about the origin, its
    /// rims whole circles, or rational quadratics in four quarters when
    /// `spline`.
    fn thin_ring(topo: &mut Topology, spline: bool) -> FaceId {
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let z = Vec3::new(0.0, 0.0, 1.0);
        let mut rim = |radius: f64, forward: bool| {
            let circle = Circle3D::new(Point3::new(0.0, 0.0, 0.0), z, radius).unwrap();
            let start = topo.add_vertex(Vertex::new(circle.evaluate(0.0), 1e-7));
            let curve = if spline {
                let s = std::f64::consts::FRAC_1_SQRT_2;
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
                    brepkit_math::nurbs::curve::NurbsCurve::new(
                        2,
                        vec![
                            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
                        ],
                        corners
                            .iter()
                            .map(|&(x, y)| Point3::new(radius * x, radius * y, 0.0))
                            .collect(),
                        vec![1.0, s, 1.0, s, 1.0, s, 1.0, s, 1.0],
                    )
                    .unwrap(),
                )
            } else {
                EdgeCurve::Circle(circle)
            };
            let edge = topo.add_edge(Edge::new(start, start, curve));
            topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, forward)], true).unwrap())
        };
        let outer = rim(10.02, true);
        let hole = rim(10.0, false);
        topo.add_face(Face::new(
            outer,
            vec![hole],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ))
    }

    /// The frustum of the cone `x^2 + y^2 = z^2` from z = 2 to 6, its seam at
    /// `+x`, with a window from z = 3 to 4.5 and from -0.5 to 0.5 about the
    /// axis: two coaxial arcs and two rulings across the seam. Also the cone.
    fn holed_frustum(topo: &mut Topology) -> (FaceId, brepkit_math::surfaces::ConicalSurface) {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ConicalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let z = Vec3::new(0.0, 0.0, 1.0);
        let x = Vec3::new(1.0, 0.0, 0.0);
        let cone = ConicalSurface::with_ref_dir(
            Point3::new(0.0, 0.0, 0.0),
            z,
            std::f64::consts::FRAC_PI_4,
            x,
        )
        .unwrap();
        let at = |u: f64, h: f64| Point3::new(h * u.cos(), h * u.sin(), h);
        let arc = |h: f64| Circle3D::new_with_ref(Point3::new(0.0, 0.0, h), z, h, x).unwrap();
        let mut vertex = |p: Point3| topo.add_vertex(Vertex::new(p, 1e-7));
        let (bottom, top) = (vertex(at(0.0, 2.0)), vertex(at(0.0, 6.0)));
        let corners = [
            vertex(at(-0.5, 3.0)),
            vertex(at(0.5, 3.0)),
            vertex(at(0.5, 4.5)),
            vertex(at(-0.5, 4.5)),
        ];
        let mut edge = |a, b, curve| topo.add_edge(Edge::new(a, b, curve));
        let low = edge(bottom, bottom, EdgeCurve::Circle(arc(2.0)));
        let seam = edge(bottom, top, EdgeCurve::Line);
        let high = edge(top, top, EdgeCurve::Circle(arc(6.0)));
        let sill = edge(corners[0], corners[1], EdgeCurve::Circle(arc(3.0)));
        let right = edge(corners[1], corners[2], EdgeCurve::Line);
        let lintel = edge(corners[3], corners[2], EdgeCurve::Circle(arc(4.5)));
        let left = edge(corners[3], corners[0], EdgeCurve::Line);
        let outer = topo.add_wire(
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
        let window = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(left, false),
                    OrientedEdge::new(lintel, true),
                    OrientedEdge::new(right, false),
                    OrientedEdge::new(sill, false),
                ],
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(
            outer,
            vec![window],
            FaceSurface::Cone(cone.clone()),
        ));
        (face, cone)
    }

    /// The holed frustum's extent leaves out the window across the seam, on
    /// both sides of the seam and on it, and keeps the frustum round it:
    /// under, over and beside the window and on the far side of the axis.
    #[test]
    fn a_frustums_extent_leaves_out_a_window_across_its_seam() {
        let tol = Tolerance::default();
        let mut topo = Topology::new();
        let (face, cone) = holed_frustum(&mut topo);
        let surface = FaceSurface::Cone(cone.clone());
        let range = face_v_range(&topo, face, &surface);
        let extent = FaceExtent::new(&topo, face, &surface, range, tol).unwrap();
        let on = |u: f64, h: f64| cone.evaluate(u, h * std::f64::consts::SQRT_2);
        for (u, h) in [
            (0.0, 3.75),
            (0.3, 3.75),
            (-0.3, 3.75),
            (0.45, 3.1),
            (-0.45, 4.4),
        ] {
            let p = on(u, h);
            assert!(!extent.contains(p), "in the window at u {u}, z {h}");
            assert!(
                !extent.contains_strict(p, 0.0),
                "in the window at u {u}, z {h}"
            );
        }
        for (u, h) in [
            (0.0, 2.5),
            (0.0, 5.25),
            (0.8, 3.75),
            (-0.8, 3.75),
            (std::f64::consts::PI, 3.75),
            (0.3, 2.9),
            (-0.3, 4.6),
        ] {
            let p = on(u, h);
            assert!(extent.contains(p), "on the frustum at u {u}, z {h}");
            assert!(
                extent.contains_strict(p, 0.01),
                "on the frustum at u {u}, z {h}"
            );
        }
    }

    /// A circle of radius 9.99 whose centre lies 0.01001 off the thin ring's
    /// runs into the ring along a short arc between 24 samples of it. It
    /// is not off the ring, whichever way the rims are stored. A circle of
    /// radius 9.9 about the ring's centre lies in its hole: off the ring with
    /// circle rims, and not read off it with spline rims, whose crossings
    /// with the circle the check does not compute.
    #[test]
    fn a_circle_into_a_thin_ring_between_its_samples_is_not_off_it() {
        use brepkit_math::curves::Circle3D;
        let tol = Tolerance::default();
        let z = Vec3::new(0.0, 0.0, 1.0);
        // Its centre lies off the ring's halfway between two of the samples'
        // directions, where it reaches radius 10.00001.
        let (sin, cos) = (std::f64::consts::PI / 24.0).sin_cos();
        let into = Circle3D::new(Point3::new(0.01001 * cos, 0.01001 * sin, 0.0), z, 9.99).unwrap();
        let in_hole = Circle3D::new(Point3::new(0.0, 0.0, 0.0), z, 9.9).unwrap();
        for spline in [false, true] {
            let mut topo = Topology::new();
            let ring = thin_ring(&mut topo, spline);
            assert!(
                !plane_face_clear_of(&topo, ring, &into, tol),
                "spline {spline}: the circle into the ring reads off it"
            );
            assert_eq!(
                plane_face_clear_of(&topo, ring, &in_hole, tol),
                !spline,
                "spline {spline}: the circle in the hole"
            );
        }
    }

    /// A closed spline loop round the thin ring's centre at radius 9.95 lies
    /// in the ring's hole, off the ring. With a bump to radius 10.01 along an
    /// arc of a few hundredths of a radian it runs into the ring, and lifted
    /// off the ring's plane it is not read at all.
    #[test]
    fn a_spline_loop_in_a_thin_rings_hole_is_off_it() {
        let tol = Tolerance::default();
        let looped = |bump: f64, lift: f64| {
            let n = 2000;
            let points: Vec<Point3> = (0..=n)
                .map(|k| {
                    let at = std::f64::consts::TAU * f64::from(k % n) / f64::from(n);
                    let r = bump.madd((-((at - 1.0) / 0.02).powi(2)).exp(), 9.95);
                    Point3::new(r * at.cos(), r * at.sin(), lift)
                })
                .collect();
            let curve = brepkit_math::nurbs::fitting::interpolate(&points, 3).unwrap();
            let t_range = curve.domain();
            RawCurve {
                bbox: Aabb3::from_points(points.iter().copied()),
                p_start: curve.evaluate(t_range.0),
                p_end: curve.evaluate(t_range.1),
                curve: EdgeCurve::NurbsCurve(curve),
                t_range,
            }
        };
        let mut topo = Topology::new();
        let ring = thin_ring(&mut topo, false);
        assert!(plane_face_clear_of_loop(
            &topo,
            ring,
            &looped(0.0, 0.0),
            tol
        ));
        assert!(!plane_face_clear_of_loop(
            &topo,
            ring,
            &looped(0.06, 0.0),
            tol
        ));
        assert!(!plane_face_clear_of_loop(
            &topo,
            ring,
            &looped(0.0, 1.0),
            tol
        ));
    }

    /// A closed polygon of 2048 sides round the thin ring's centre at radius
    /// 9 runs one corner out to radius 10.01, into the ring, and back. Read
    /// at eight points of each piece, the corner lies between two of them,
    /// and their chords run well clear of the ring. The loop is not off the
    /// ring. Without the corner it is.
    #[test]
    fn a_loop_into_a_thin_ring_between_its_samples_is_not_off_it() {
        let tol = Tolerance::default();
        let polygon = |reach: f64| {
            let n = 2048_u32;
            let points: Vec<Point3> = (0..=n)
                .map(|k| {
                    let at = std::f64::consts::TAU * f64::from(k % n) / f64::from(n);
                    let r = if k == 1001 { reach } else { 9.0 };
                    Point3::new(r * at.cos(), r * at.sin(), 0.0)
                })
                .collect();
            let mut knots = vec![0.0, 0.0];
            knots.extend((1..n).map(|k| f64::from(k) / f64::from(n)));
            knots.extend([1.0, 1.0]);
            let weights = vec![1.0; points.len()];
            let curve =
                brepkit_math::nurbs::curve::NurbsCurve::new(1, knots, points.clone(), weights)
                    .unwrap();
            let t_range = curve.domain();
            RawCurve {
                bbox: Aabb3::from_points(points),
                p_start: curve.evaluate(t_range.0),
                p_end: curve.evaluate(t_range.1),
                curve: EdgeCurve::NurbsCurve(curve),
                t_range,
            }
        };
        let mut topo = Topology::new();
        let ring = thin_ring(&mut topo, false);
        assert!(!plane_face_clear_of_loop(&topo, ring, &polygon(10.01), tol));
        assert!(plane_face_clear_of_loop(&topo, ring, &polygon(9.0), tol));
    }

    /// An ellipse in the thin ring's hole, its semi-axes 9.99 and 5, comes
    /// within 0.01 of the ring and stays off it. One whose major semi-axis
    /// reaches 10.01 runs into the ring.
    #[test]
    fn an_ellipse_in_a_thin_rings_hole_is_off_it() {
        use brepkit_math::curves::Ellipse3D;
        let tol = Tolerance::default();
        let ellipse = |major: f64| {
            let curve = Ellipse3D::new(
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                major,
                5.0,
            )
            .unwrap();
            let start = curve.evaluate(0.0);
            RawCurve {
                bbox: curve.aabb(),
                curve: EdgeCurve::Ellipse(curve),
                t_range: (0.0, std::f64::consts::TAU),
                p_start: start,
                p_end: start,
            }
        };
        let mut topo = Topology::new();
        let ring = thin_ring(&mut topo, false);
        assert!(plane_face_clear_of_loop(&topo, ring, &ellipse(9.99), tol));
        assert!(!plane_face_clear_of_loop(&topo, ring, &ellipse(10.01), tol));
    }

    /// The outer half of the tube of a ring (10, 2), between its top and
    /// bottom latitudes, its seam the meridian at the ring angle 0. Each rim
    /// is a rational quadratic circle whose four quarters run over the
    /// parameters 0 to 0.001, 0.001 to 0.002, 0.002 to 0.003 and 0.003 to
    /// 1, counterclockwise about the axis or clockwise. Read at even steps
    /// of its parameter, such a rim reached one quarter of the ring.
    fn torus_band_with_skewed_rims(
        topo: &mut Topology,
        clockwise: bool,
    ) -> (FaceId, brepkit_math::surfaces::ToroidalSurface) {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let torus = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 10.0, 2.0).unwrap();
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let mut rim = |z: f64| {
            let mut corners = vec![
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
            if clockwise {
                corners.reverse();
            }
            let curve = brepkit_math::nurbs::curve::NurbsCurve::new(
                2,
                vec![
                    0.0, 0.0, 0.0, 0.001, 0.001, 0.002, 0.002, 0.003, 0.003, 1.0, 1.0, 1.0,
                ],
                corners
                    .iter()
                    .map(|&(x, y)| Point3::new(10.0 * x, 10.0 * y, z))
                    .collect(),
                vec![1.0, s, 1.0, s, 1.0, s, 1.0, s, 1.0],
            )
            .unwrap();
            let start = topo.add_vertex(Vertex::new(Point3::new(10.0, 0.0, z), 1e-7));
            (
                topo.add_edge(Edge::new(start, start, EdgeCurve::NurbsCurve(curve))),
                start,
            )
        };
        let (bottom, low) = rim(-2.0);
        let (top, high) = rim(2.0);
        let meridian =
            Circle3D::new(Point3::new(10.0, 0.0, 0.0), Vec3::new(0.0, -1.0, 0.0), 2.0).unwrap();
        let seam = topo.add_edge(Edge::new(low, high, EdgeCurve::Circle(meridian)));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(bottom, true),
                    OrientedEdge::new(seam, true),
                    OrientedEdge::new(top, false),
                    OrientedEdge::new(seam, false),
                ],
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Torus(torus.clone())));
        (face, torus)
    }

    /// A band's box holds the whole band, the outer equator on the far side
    /// of the ring from the seam included, however its rims' quarters are
    /// spread over their parameters and whichever way they run.
    #[test]
    fn a_torus_band_with_skewed_spline_rims_keeps_its_whole_box() {
        for clockwise in [false, true] {
            let mut topo = Topology::new();
            let (face, torus) = torus_band_with_skewed_rims(&mut topo, clockwise);
            let bound = torus_patch_box(&topo, face, &torus).unwrap();
            for i in 0..=64 {
                for j in 0..=16 {
                    let u = std::f64::consts::TAU * f64::from(i) / 64.0;
                    let v = std::f64::consts::PI
                        .madd(f64::from(j) / 16.0, -std::f64::consts::FRAC_PI_2);
                    let p = torus.evaluate(u, v);
                    assert!(
                        bound.expanded(1e-9).contains_point(p),
                        "clockwise {clockwise}: {p:?} off {bound:?}"
                    );
                }
            }
            assert!(bound.max.x() - bound.min.x() < 24.0 + 1e-6);
            assert!(bound.max.z() - bound.min.z() < 4.0 + 1e-6);
        }
    }

    /// The quarter of a ring (10, 2) from its outer equator up to its top,
    /// between two circles about its axis and along the meridian at the ring
    /// angle 0, run counterclockwise about the surface's normal. Its wire's
    /// steps are exact, so its box keeps the tube's top quarter alone.
    #[test]
    fn a_torus_band_between_circles_keeps_a_tight_box() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let torus = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 10.0, 2.0).unwrap();
        let z = Vec3::new(0.0, 0.0, 1.0);
        let mut topo = Topology::new();
        let low = topo.add_vertex(Vertex::new(Point3::new(12.0, 0.0, 0.0), 1e-7));
        let high = topo.add_vertex(Vertex::new(Point3::new(10.0, 0.0, 2.0), 1e-7));
        let equator = Circle3D::new(Point3::new(0.0, 0.0, 0.0), z, 12.0).unwrap();
        let top = Circle3D::new(Point3::new(0.0, 0.0, 2.0), z, 10.0).unwrap();
        let meridian =
            Circle3D::new(Point3::new(10.0, 0.0, 0.0), Vec3::new(0.0, -1.0, 0.0), 2.0).unwrap();
        let equator = topo.add_edge(Edge::new(low, low, EdgeCurve::Circle(equator)));
        let top = topo.add_edge(Edge::new(high, high, EdgeCurve::Circle(top)));
        let seam = topo.add_edge(Edge::new(low, high, EdgeCurve::Circle(meridian)));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(equator, true),
                    OrientedEdge::new(seam, true),
                    OrientedEdge::new(top, false),
                    OrientedEdge::new(seam, false),
                ],
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Torus(torus.clone())));
        let bound = torus_patch_box(&topo, face, &torus).unwrap();
        for i in 0..=64 {
            for j in 0..=16 {
                let u = std::f64::consts::TAU * f64::from(i) / 64.0;
                let v = std::f64::consts::FRAC_PI_2 * f64::from(j) / 16.0;
                let p = torus.evaluate(u, v);
                assert!(
                    bound.expanded(1e-9).contains_point(p),
                    "{p:?} off {bound:?}"
                );
            }
        }
        assert!(bound.min.z() > -1e-9, "{bound:?}");
    }

    /// The round of a rim of radius 10 at 7: the quarter of a torus of ring
    /// radius 3 and tube radius 7 from its outer equator to its top, a whole
    /// turn about an axis off the world's. It bulges past both circles that
    /// bound it, and its box holds the bulge but not the whole torus.
    #[test]
    fn a_spindle_torus_band_keeps_its_bulge_and_a_tight_box() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let axis = Vec3::new(-0.6, 0.8, 0.0);
        let centre = Point3::new(1.0, 2.0, 3.0);
        let torus = ToroidalSurface::with_axis(centre, 3.0, 7.0, axis).unwrap();
        let (z, x) = (torus.z_axis(), torus.x_axis());
        let mut topo = Topology::new();
        let low = topo.add_vertex(Vertex::new(centre + x * 10.0, 1e-7));
        let high = topo.add_vertex(Vertex::new(centre + x * 3.0 + z * 7.0, 1e-7));
        let circle = |c: Point3, n: Vec3, r: f64| {
            EdgeCurve::Circle(Circle3D::new_with_ref(c, n, r, x).unwrap())
        };
        let equator = topo.add_edge(Edge::new(low, low, circle(centre, z, 10.0)));
        let top = topo.add_edge(Edge::new(high, high, circle(centre + z * 7.0, z, 3.0)));
        let meridian = circle(centre + x * 3.0, x.cross(z), 7.0);
        let seam = topo.add_edge(Edge::new(low, high, meridian));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(equator, true),
                    OrientedEdge::new(seam, true),
                    OrientedEdge::new(top, false),
                    OrientedEdge::new(seam, false),
                ],
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Torus(torus.clone())));
        let bound = compute_face_bbox(&topo, face, Tolerance::new()).unwrap();
        for i in 0..=64 {
            for j in 0..=16 {
                let u = std::f64::consts::TAU * f64::from(i) / 64.0;
                let v = std::f64::consts::FRAC_PI_2 * f64::from(j) / 16.0;
                let p = torus.evaluate(u, v);
                assert!(
                    bound.expanded(1e-9).contains_point(p),
                    "{p:?} off {bound:?}"
                );
            }
        }
        let whole = torus.aabb();
        assert!(
            bound.min.y() > whole.min.y() + 1.0,
            "{bound:?} in {whole:?}"
        );
    }

    /// A face of a ring (10, 2) whose outer wire is one closed spline: a
    /// unit square about the outer equator's point on `x`, in the plane
    /// tangent there, run clockwise about the surface's normal, with a dent
    /// in its top side. The square's sides run over the parameters 0 to
    /// 0.005 and the dent over the rest, so even samples of the parameter
    /// read the dent alone, which runs counterclockwise. The face is the
    /// ring less the square, and its box holds the whole ring.
    #[test]
    fn a_clockwise_spline_loop_with_clustered_knots_keeps_the_whole_box() {
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let torus = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 10.0, 2.0).unwrap();
        let corners = [
            (0.3, 0.5),
            (0.5, 0.5),
            (0.5, -0.5),
            (-0.5, -0.5),
            (-0.5, 0.5),
            (-0.3, 0.5),
            (-0.3, 0.1),
            (0.3, 0.1),
            (0.3, 0.5),
        ];
        let points: Vec<Point3> = corners
            .iter()
            .map(|&(y, z)| Point3::new(12.0, y, z))
            .collect();
        let knots = vec![
            0.0, 0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.34, 0.67, 1.0, 1.0,
        ];
        let curve =
            brepkit_math::nurbs::curve::NurbsCurve::new(1, knots, points, vec![1.0; 9]).unwrap();
        let mut topo = Topology::new();
        let start = topo.add_vertex(Vertex::new(Point3::new(12.0, 0.3, 0.5), 1e-7));
        let edge = topo.add_edge(Edge::new(start, start, EdgeCurve::NurbsCurve(curve)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Torus(torus.clone())));
        let bound = torus_patch_box(&topo, face, &torus).unwrap();
        for i in 0..=64 {
            for j in 0..=64 {
                let u = std::f64::consts::TAU * f64::from(i) / 64.0;
                let v = std::f64::consts::TAU * f64::from(j) / 64.0;
                let p = torus.evaluate(u, v);
                assert!(
                    bound.expanded(1e-9).contains_point(p),
                    "{p:?} off {bound:?}"
                );
            }
        }
    }

    /// Arcs of a turn leave out their widest gap, and an arc that runs past
    /// the turn's end covers the start of the next.
    #[test]
    fn arcs_of_a_turn_leave_out_their_widest_gap() {
        let left = turn_left_by(&[(0.1, 0.1), (0.5, 0.1)]).unwrap();
        assert!(
            (left.0 - 0.1).abs() < 1e-12 && (left.1 - 0.6).abs() < 1e-12,
            "{left:?}"
        );
        let wrapped = turn_left_by(&[(0.1, 0.1), (0.5, 0.1), (6.0, 1.0)]).unwrap();
        assert!(
            (wrapped.0 - 6.0).abs() < 1e-12 && (wrapped.1 - 7.0).abs() < 1e-12,
            "{wrapped:?}"
        );
        assert!(turn_left_by(&[(0.0, 3.2), (3.1, 3.2)]).is_none());
    }

    /// A point on a torus and a plane lies on their section: its error is
    /// rounding, on a spindle torus's sheet across the axis as on a ring's
    /// tube.
    #[test]
    fn a_point_of_the_section_has_no_error_on_either_sheet() {
        use brepkit_math::surfaces::ToroidalSurface;
        for (major, minor) in [(4.0, 1.5), (1.0, 2.0), (0.1, 2.45)] {
            let torus = ToroidalSurface::new(Point3::new(0.3, -0.2, 0.5), major, minor).unwrap();
            for i in 0..12 {
                for j in 0..12 {
                    let (u, v) = (0.5 + f64::from(i) * 0.5, 0.25 + f64::from(j) * 0.5);
                    let q = torus.evaluate(u, v);
                    // A plane through the point, across the surface there.
                    let normal = Vec3::new(0.6, 0.0, 0.8);
                    let d = normal.dot(Vec3::new(q.x(), q.y(), q.z()));
                    let error = section_sample_error(&torus, (normal, d), q);
                    assert!(
                        error < 1e-9,
                        "torus ({major}, {minor}) at ({u}, {v}): error {error}"
                    );
                }
            }
        }
    }

    /// A plane's equation need not have a unit normal: the same plane
    /// written at twice the scale gives the same error.
    #[test]
    fn a_scaled_plane_equation_gives_the_same_error() {
        use brepkit_math::surfaces::ToroidalSurface;
        let torus = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 4.0, 1.5).unwrap();
        // A point on the torus, 0.25 above the plane z = 0.5.
        let q = torus.evaluate(0.7, 0.5);
        let level = q.z() - 0.25;
        let unit = section_sample_error(&torus, (Vec3::new(0.0, 0.0, 1.0), level), q);
        let scaled = section_sample_error(&torus, (Vec3::new(0.0, 0.0, 2.0), 2.0 * level), q);
        assert!(unit > 0.0);
        assert!(
            (scaled - unit).abs() <= 1e-12 * unit,
            "unit {unit}, scaled {scaled}"
        );
    }

    /// A cone about z with half-angle π/6 from its radial plane, stored over
    /// its generator from 18 to 22, meets the flat NURBS rectangle x = 16 to
    /// 19, y = -1 to 1 at z = 10, the height 20 along its generator reaches.
    /// The crossing is found, on the cone and in the plane z = 10 to its
    /// fit's 1e-5.
    #[test]
    fn a_nurbs_face_meets_a_cone_where_its_generator_reaches_it() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::surfaces::ConicalSurface;
        let cone = ConicalSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            std::f64::consts::FRAC_PI_6,
        )
        .unwrap();
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let at = |x: f64, y: f64| Point3::new(x, y, 10.0);
        let plate = NurbsSurface::new(
            1,
            1,
            knots.clone(),
            knots,
            vec![
                vec![at(16.0, -1.0), at(16.0, 1.0)],
                vec![at(19.0, -1.0), at(19.0, 1.0)],
            ],
            vec![vec![1.0; 2]; 2],
        )
        .unwrap();
        let wall = FaceSurface::Cone(cone);
        let curves = analytic_nurbs_intersection(&wall, Some((18.0, 22.0)), &plate).unwrap();
        assert!(!curves.is_empty(), "no crossing");
        let radius = 20.0 * std::f64::consts::FRAC_PI_6.cos();
        for raw in &curves {
            let (t0, t1) = raw.t_range;
            for k in 0..=8 {
                let t = (t1 - t0).madd(f64::from(k) / 8.0, t0);
                let p = raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end);
                // A marched section, fitted through its points.
                assert!(
                    (p.x().hypot(p.y()) - radius).abs() < 1e-5 && (p.z() - 10.0).abs() < 1e-5,
                    "{p:?}"
                );
            }
        }
    }

    /// A flat face in z = 0 between two cubic splines from (0, 0) to (10, 0).
    /// Each leaves the first vertex square to the chord and comes to the
    /// second at a slant. The chord's line, in the plane y = 0 of a wide
    /// partner, ends at the two vertices.
    #[test]
    fn a_section_through_two_spline_edges_common_ends_stops_at_each() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_topology::builder::make_polygon_wire;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let tol = Tolerance::new();
        let mut topo = Topology::default();
        let (nose, tail) = (Point3::new(0.0, 0.0, 0.0), Point3::new(10.0, 0.0, 0.0));
        let side = |s: f64, from: Point3, to: Point3, lead: f64, trail: f64| {
            NurbsCurve::new(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                vec![
                    from,
                    Point3::new(lead, 4.0 * s, 0.0),
                    Point3::new(trail, 4.0 * s, 0.0),
                    to,
                ],
                vec![1.0; 4],
            )
            .unwrap()
        };
        let v0 = topo.add_vertex(Vertex::new(nose, 1e-7));
        let v1 = topo.add_vertex(Vertex::new(tail, 1e-7));
        let upper = topo.add_edge(Edge::new(
            v0,
            v1,
            EdgeCurve::NurbsCurve(side(1.0, nose, tail, 0.0, 6.0)),
        ));
        let lower = topo.add_edge(Edge::new(
            v1,
            v0,
            EdgeCurve::NurbsCurve(side(-1.0, tail, nose, 6.0, 0.0)),
        ));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(lower, true),
                    OrientedEdge::new(upper, true),
                ],
                true,
            )
            .unwrap(),
        );
        let lens_surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let lens = topo.add_face(Face::new(wire, vec![], lens_surface.clone()));
        let wide = make_polygon_wire(
            &mut topo,
            &[
                Point3::new(-5.0, 0.0, -5.0),
                Point3::new(-5.0, 0.0, 5.0),
                Point3::new(15.0, 0.0, 5.0),
                Point3::new(15.0, 0.0, -5.0),
            ],
            1e-7,
        )
        .unwrap();
        let wide_surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, 1.0, 0.0),
            d: 0.0,
        };
        let partner = topo.add_face(Face::new(wide, vec![], wide_surface.clone()));
        let (a, b) = (Point3::new(-5.0, 0.0, 0.0), Point3::new(15.0, 0.0, 0.0));
        let raw = RawCurve {
            curve: EdgeCurve::Line,
            bbox: Aabb3::from_points([a, b]),
            t_range: (0.0, 20.0),
            p_start: a,
            p_end: b,
        };
        for (fa, fb, sa, sb) in [
            (lens, partner, &lens_surface, &wide_surface),
            (partner, lens, &wide_surface, &lens_surface),
        ] {
            let pieces =
                split_plane_line_at_curved_boundaries(&topo, fa, fb, sa, sb, raw.clone(), tol);
            assert_eq!(pieces.len(), 1, "{} pieces", pieces.len());
            let (p, q) = (pieces[0].p_start, pieces[0].p_end);
            assert!((p - nose).length() < 1e-9, "starts at {p:?}");
            assert!((q - tail).length() < 1e-9, "ends at {q:?}");
        }
    }

    /// A spline that leaves the plane y = 0 at its start and comes back
    /// through it 5e-7 from that start, halfway along its range. That
    /// crossing is not the start.
    #[test]
    fn a_spline_crossing_near_its_own_start_is_kept() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let at = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let pts = vec![
            at(0.0, 0.0),
            at(0.0, 1.0),
            at(5e-7, 1.0),
            at(5e-7, -1.0),
            at(-10.0, -1.0),
        ];
        let (start, end) = (pts[0], pts[4]);
        let curve = EdgeCurve::NurbsCurve(
            NurbsCurve::new(
                1,
                vec![0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0],
                pts,
                vec![1.0; 5],
            )
            .unwrap(),
        );
        let roots = crate::pave_filler::phase_ef::find_edge_plane_crossings(
            &curve,
            start,
            end,
            0.0,
            4.0,
            Vec3::new(0.0, 1.0, 0.0),
            0.0,
            Tolerance::new(),
        );
        let kept = roots_off_the_ends(roots, (0.0, 4.0), (Some(start), None));
        assert_eq!(kept.len(), 1, "{kept:?}");
        assert!((kept[0].0 - 2.5).abs() < 1e-6, "{kept:?}");
        assert!((kept[0].1 - at(5e-7, 0.0)).length() < 1e-6, "{kept:?}");
    }

    /// A root early in an edge's range stands for the start only within the
    /// search's error of the vertex. The curve (100 t, 1000 t^2 - 0.05 t)
    /// crosses y = 0 again at t = 5e-5, 0.005 from its start.
    #[test]
    fn a_spline_crossing_early_in_its_range_is_kept() {
        let at = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let start = at(0.0, 0.0);
        let roots = vec![(2e-9, at(2e-7, 0.0)), (5e-5, at(0.005, 0.0))];
        for range in [(0.0, 1.0), (0.0, 37.5)] {
            let kept = roots_off_the_ends(roots.clone(), range, (Some(start), None));
            assert_eq!(kept.len(), 1, "{kept:?}");
            assert!((kept[0].1 - at(0.005, 0.0)).length() < 1e-12, "{kept:?}");
        }
        let kept = roots_off_the_ends(roots, (0.0, 1.0), (None, None));
        assert_eq!(kept.len(), 2, "{kept:?}");
    }

    /// The line x = -100 + 200 t on a NURBS face standing in the plane y = 0,
    /// trimmed to the plane face `plane_face` in z = 0.
    fn trim_line_across(topo: &mut Topology, plane_face: FaceId) -> Option<Vec<RawCurve>> {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_topology::builder::make_polygon_wire;
        use brepkit_topology::face::Face;
        let tol = Tolerance::new();
        let corners = [
            Point3::new(-100.0, 0.0, -1.0),
            Point3::new(100.0, 0.0, -1.0),
            Point3::new(100.0, 0.0, 1.0),
            Point3::new(-100.0, 0.0, 1.0),
        ];
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let wall = NurbsSurface::new(
            1,
            1,
            knots.clone(),
            knots.clone(),
            vec![vec![corners[0], corners[3]], vec![corners[1], corners[2]]],
            vec![vec![1.0; 2]; 2],
        )
        .unwrap();
        let wire = make_polygon_wire(topo, &corners, 1e-7).unwrap();
        let wall_face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(wall)));
        let (a, b) = (Point3::new(-100.0, 0.0, 0.0), Point3::new(100.0, 0.0, 0.0));
        let line = NurbsCurve::new(1, knots, vec![a, b], vec![1.0; 2]).unwrap();
        let raw = RawCurve {
            curve: EdgeCurve::NurbsCurve(line),
            bbox: Aabb3::from_points([a, b]),
            t_range: (0.0, 1.0),
            p_start: a,
            p_end: b,
        };
        let plane_surface = topo.face(plane_face).unwrap().surface().clone();
        let wall_surface = topo.face(wall_face).unwrap().surface().clone();
        let ext_plane = FaceExtent::new(topo, plane_face, &plane_surface, None, tol).unwrap();
        let wall_range = face_v_range(topo, wall_face, &wall_surface);
        let ext_wall = FaceExtent::new(topo, wall_face, &wall_surface, wall_range, tol).unwrap();
        trim_open_curve_to_plane_face_lines(
            topo,
            plane_face,
            &plane_surface,
            wall_face,
            &wall_surface,
            &raw,
            &ext_plane,
            &ext_wall,
            tol,
            &JunctionRegistry::default(),
        )
    }

    /// That line crosses the unit disc about (1.5, 0, 0) at t = 0.5025 and
    /// 0.5125, both between the trim's neighbouring samples. The trim keeps
    /// the span across the disc or leaves the section to the generic trim;
    /// it never drops the section.
    #[test]
    fn a_section_crossing_an_arc_twice_between_samples_is_kept() {
        use brepkit_topology::builder::{make_circle_edge, make_face_from_wire};
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::new();
        let rim = make_circle_edge(
            &mut topo,
            Point3::new(1.5, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.0,
            1e-7,
        )
        .unwrap();
        let rim = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap());
        let disc = make_face_from_wire(&mut topo, rim).unwrap();
        if let Some(pieces) = trim_line_across(&mut topo, disc) {
            assert!(
                !pieces.is_empty(),
                "the section across the disc was dropped"
            );
            for piece in &pieces {
                assert!(
                    piece.p_start.x() > 0.5 - 1e-6 && piece.p_end.x() < 2.5 + 1e-6,
                    "{:?}..{:?}",
                    piece.p_start,
                    piece.p_end
                );
            }
        }
    }

    /// A thread's flank between two tooth sections, a twisted bilinear patch
    /// from z = -0.3 to 0.7, crosses a cylinder of radius 7 stored from z = 0
    /// up to 2, 20 or 127 only over its last 0.041 above z = 0. However long
    /// the cylinder, the crossing is found, on the cylinder and above z = 0.
    #[test]
    fn a_short_crossing_near_a_long_cylinders_end_is_found() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        use brepkit_math::surfaces::CylindricalSurface;
        let at = |turn: f64, r: f64, z: f64| Point3::new(r * turn.cos(), r * turn.sin(), z);
        let (t7, t8) = (126.0_f64.to_radians(), 144.0_f64.to_radians());
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let flank = NurbsSurface::new(
            1,
            1,
            knots.clone(),
            knots,
            vec![
                vec![at(t7, 6.7, -0.3), at(t8, 6.7, -0.1)],
                vec![at(t7, 8.4, 0.5), at(t8, 8.4, 0.7)],
            ],
            vec![vec![1.0; 2]; 2],
        )
        .unwrap();
        let wall = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 7.0)
                .unwrap(),
        );
        for top in [2.0, 20.0, 127.0] {
            let curves = analytic_nurbs_intersection(&wall, Some((0.0, top)), &flank).unwrap();
            assert!(!curves.is_empty(), "stored up to {top}: no crossing");
            for raw in &curves {
                let (t0, t1) = raw.t_range;
                for k in 0..=8 {
                    let t = (t1 - t0).madd(f64::from(k) / 8.0, t0);
                    let p = raw.curve.evaluate_with_endpoints(t, raw.p_start, raw.p_end);
                    let r = p.x().hypot(p.y());
                    assert!(
                        (r - 7.0).abs() < 1e-6 && p.z() > -1e-6 && p.z() < 0.05,
                        "stored up to {top}: {p:?} at radius {r}"
                    );
                }
            }
        }
    }

    /// That line across the half disc of radius 2 about (0, -5e-6), its flat
    /// side 5e-6 under the line, with a hole of radius 0.25 about
    /// (1.5625, 0.25) the line touches at x = 1.5625. Off the hole's touch,
    /// toward the line, the flat side lies 5e-6 away, within a probe's reach
    /// of the region. The trim keeps the line to the disc's edge.
    #[test]
    fn a_section_touching_a_hole_by_another_side_keeps_its_span() {
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::builder::make_circle_edge_with_ref;
        use brepkit_topology::edge::Edge;
        use brepkit_topology::face::Face;
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::new();
        let low = -5e-6;
        let (a, b) = (Point3::new(-2.0, low, 0.0), Point3::new(2.0, low, 0.0));
        let (va, vb) = (
            topo.add_vertex(Vertex::new(a, 1e-9)),
            topo.add_vertex(Vertex::new(b, 1e-9)),
        );
        let flat = topo.add_edge(Edge::new(va, vb, EdgeCurve::Line));
        let dome =
            Circle3D::new(Point3::new(0.0, low, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0).unwrap();
        let dome = topo.add_edge(Edge::new(vb, va, EdgeCurve::Circle(dome)));
        let outer = topo.add_wire(
            Wire::new(
                vec![OrientedEdge::new(flat, true), OrientedEdge::new(dome, true)],
                true,
            )
            .unwrap(),
        );
        let start = 7.0_f64.to_radians();
        let hole = make_circle_edge_with_ref(
            &mut topo,
            Point3::new(1.5625, 0.25, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            0.25,
            Vec3::new(start.cos(), start.sin(), 0.0),
            1e-9,
        )
        .unwrap();
        let hole = topo.add_wire(Wire::new(vec![OrientedEdge::new(hole, true)], true).unwrap());
        let half = topo.add_face(Face::new(
            outer,
            vec![hole],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        let pieces = trim_line_across(&mut topo, half).expect("a trimmed section");
        let end = pieces
            .iter()
            .map(|p| p.p_start.x().max(p.p_end.x()))
            .fold(f64::NEG_INFINITY, f64::max);
        assert!((end - 2.0).abs() < 1e-6, "ends at {end}");
    }

    /// That line across the disc of radius 1.5625 + 6e-6 about the origin with
    /// a hole of radius 4e-6 about (1.5625, 4e-6), which the line touches at
    /// x = 1.5625, 6e-6 short of the disc's edge. Bisecting lands on the
    /// touch, and a point 1e-5 along the line past it is off the disc: read
    /// against the region, the touch would pass for the line's exit. The
    /// trim keeps the line to the disc's edge.
    #[test]
    fn a_section_touching_a_hole_by_the_edge_keeps_its_span_to_the_edge() {
        use brepkit_topology::builder::{make_circle_edge, make_circle_edge_with_ref};
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let radius = 1.5625 + 6e-6;
        let mut topo = Topology::new();
        let rim = make_circle_edge(
            &mut topo,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            radius,
            1e-9,
        )
        .unwrap();
        let start = 7.0_f64.to_radians();
        let hole = make_circle_edge_with_ref(
            &mut topo,
            Point3::new(1.5625, 4e-6, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            4e-6,
            Vec3::new(start.cos(), start.sin(), 0.0),
            1e-9,
        )
        .unwrap();
        let rim = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap());
        let hole = topo.add_wire(Wire::new(vec![OrientedEdge::new(hole, true)], true).unwrap());
        let disc = topo.add_face(Face::new(
            rim,
            vec![hole],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        let pieces = trim_line_across(&mut topo, disc).expect("a trimmed section");
        let end = pieces
            .iter()
            .map(|p| p.p_start.x().max(p.p_end.x()))
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (end - radius).abs() < 1e-6,
            "ends at {end}, the edge at {radius}"
        );
    }

    /// That line across the disc of radius 2 about the origin with a hole of
    /// radius 0.25 about (1.5625, 0.25), which the line touches at x = 1.5625
    /// without crossing, the hole's samples starting 7 degrees round so that
    /// none lands on the touch. Bisecting the samples about x = 0 and 3.125
    /// lands on the touch first. The trim keeps the line from -2 to 2.
    #[test]
    fn a_section_touching_a_hole_keeps_its_span_past_it() {
        use brepkit_topology::builder::{make_circle_edge, make_circle_edge_with_ref};
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::new();
        let rim = make_circle_edge(
            &mut topo,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2.0,
            1e-7,
        )
        .unwrap();
        let start = 7.0_f64.to_radians();
        let hole = make_circle_edge_with_ref(
            &mut topo,
            Point3::new(1.5625, 0.25, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            0.25,
            Vec3::new(start.cos(), start.sin(), 0.0),
            1e-7,
        )
        .unwrap();
        let rim = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap());
        let hole = topo.add_wire(Wire::new(vec![OrientedEdge::new(hole, true)], true).unwrap());
        let disc = topo.add_face(Face::new(
            rim,
            vec![hole],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        let pieces = trim_line_across(&mut topo, disc).expect("a trimmed section");
        let mut spans: Vec<(f64, f64)> = pieces
            .iter()
            .map(|p| {
                (
                    p.p_start.x().min(p.p_end.x()),
                    p.p_start.x().max(p.p_end.x()),
                )
            })
            .collect();
        spans.sort_by(|a, b| a.0.total_cmp(&b.0));
        let covered = spans.first().is_some_and(|s| (s.0 + 2.0).abs() < 1e-6)
            && spans.last().is_some_and(|s| (s.1 - 2.0).abs() < 1e-6)
            && spans.windows(2).all(|w| (w[0].1 - w[1].0).abs() < 1e-6);
        assert!(covered, "{spans:?}");
    }

    /// That line across the rectangle x = -0.5 to 2.5, y = -2 to 2 with a
    /// hole of radius 0.25 about (1, 1), off the line: the hole gives the face
    /// a curved boundary, and the line crosses only its straight edges. The
    /// trim keeps the one span from -0.5 to 2.5, with no sliver beside an
    /// edge, or leaves the section to the generic trim.
    #[test]
    fn a_section_crossing_only_straight_edges_keeps_one_span() {
        use brepkit_topology::builder::{make_circle_edge, make_polygon_wire};
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::new();
        let outer = make_polygon_wire(
            &mut topo,
            &[
                Point3::new(-0.5, -2.0, 0.0),
                Point3::new(2.5, -2.0, 0.0),
                Point3::new(2.5, 2.0, 0.0),
                Point3::new(-0.5, 2.0, 0.0),
            ],
            1e-7,
        )
        .unwrap();
        let rim = make_circle_edge(
            &mut topo,
            Point3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            0.25,
            1e-7,
        )
        .unwrap();
        let hole = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap());
        let plate = topo.add_face(Face::new(
            outer,
            vec![hole],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        if let Some(pieces) = trim_line_across(&mut topo, plate) {
            let spans: Vec<(f64, f64)> = pieces
                .iter()
                .map(|p| {
                    (
                        p.p_start.x().min(p.p_end.x()),
                        p.p_start.x().max(p.p_end.x()),
                    )
                })
                .collect();
            assert_eq!(spans.len(), 1, "{spans:?}");
            assert!(
                (spans[0].0 + 0.5).abs() < 1e-6 && (spans[0].1 - 2.5).abs() < 1e-6,
                "{spans:?}"
            );
        }
    }

    /// That line across the rectangle x = -0.5 to 2.5, y = -2 to 2 with a
    /// hole of radius 0.25 about (1, 0): the hole's crossings at x = 0.75
    /// and 1.25 lie between samples, each within a sample of a straight
    /// edge's. The trim keeps the spans either side of the hole and nothing
    /// through it, or leaves the section to the generic trim.
    #[test]
    fn a_section_crossing_a_small_hole_between_samples_keeps_its_spans() {
        use brepkit_topology::builder::{make_circle_edge, make_polygon_wire};
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::new();
        let outer = make_polygon_wire(
            &mut topo,
            &[
                Point3::new(-0.5, -2.0, 0.0),
                Point3::new(2.5, -2.0, 0.0),
                Point3::new(2.5, 2.0, 0.0),
                Point3::new(-0.5, 2.0, 0.0),
            ],
            1e-7,
        )
        .unwrap();
        let rim = make_circle_edge(
            &mut topo,
            Point3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            0.25,
            1e-7,
        )
        .unwrap();
        let hole = topo.add_wire(Wire::new(vec![OrientedEdge::new(rim, true)], true).unwrap());
        let plate = topo.add_face(Face::new(
            outer,
            vec![hole],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        if let Some(pieces) = trim_line_across(&mut topo, plate) {
            let mut spans: Vec<(f64, f64)> = pieces
                .iter()
                .map(|p| {
                    (
                        p.p_start.x().min(p.p_end.x()),
                        p.p_start.x().max(p.p_end.x()),
                    )
                })
                .collect();
            spans.sort_by(|a, b| a.0.total_cmp(&b.0));
            assert_eq!(spans.len(), 2, "{spans:?}");
            let close = |a: f64, b: f64| (a - b).abs() < 1e-6;
            assert!(
                close(spans[0].0, -0.5)
                    && close(spans[0].1, 0.75)
                    && close(spans[1].0, 1.25)
                    && close(spans[1].1, 2.5),
                "{spans:?}"
            );
        }
    }

    fn boxes(
        a: ([f64; 3], [f64; 3]),
        b: ([f64; 3], [f64; 3]),
    ) -> (brepkit_math::aabb::Aabb3, brepkit_math::aabb::Aabb3) {
        let mk = |(lo, hi): ([f64; 3], [f64; 3])| {
            brepkit_math::aabb::Aabb3::from_points([
                Point3::new(lo[0], lo[1], lo[2]),
                Point3::new(hi[0], hi[1], hi[2]),
            ])
        };
        (mk(a), mk(b))
    }

    /// A rounded glyph corner's wall is fitted: its rulings stand microns off
    /// the cylinder its arcs were fitted to, and the plate's top circle has to
    /// cross them there all the same.
    #[test]
    fn a_fitted_ruling_crosses_its_circle() {
        let circle = unit_circle_xy();
        let tol = Tolerance::default();
        let off = |x: f64, z: f64| Point3::new(x, 0.0, z);
        assert!(
            circle
                .intersect_segment(off(1.0 + 1e-5, -1.0), off(1.0 + 1e-5, 1.0), tol.linear)
                .is_empty(),
            "the exact test misses the fitted ruling"
        );
        let (t, p) = ruling_crossing(&circle, off(1.0 + 1e-5, -1.0), off(1.0 + 1e-5, 1.0), tol)
            .expect("a crossing");
        assert!(
            t.abs() < 1e-9 && (p - off(1.0, 0.0)).length() < 1e-12,
            "{t} {p:?}"
        );
        assert!(ruling_crossing(&circle, off(1.01, -1.0), off(1.01, 1.0), tol).is_none());
        assert!(ruling_crossing(&circle, off(1.0, 0.5), off(1.0, 1.0), tol).is_none());
        // Parallel to the axis within the gate but tilted: it meets the
        // circle's plane at radius 1.01.
        assert!(ruling_crossing(&circle, off(1.0, -500.0), off(1.02, 500.0), tol).is_none());
        // Below the circle's u axis the crossing reads in [0, TAU), as the
        // exact boundary hits do.
        let below = |z: f64| Point3::new(0.0, -1.0 - 1e-5, z);
        let (t, p) = ruling_crossing(&circle, below(-1.0), below(1.0), tol).expect("a crossing");
        assert!(
            (t - 1.5 * std::f64::consts::PI).abs() < 1e-9
                && (p - Point3::new(0.0, -1.0, 0.0)).length() < 1e-12,
            "{t} {p:?}"
        );
    }

    /// A face whose outer wire runs along `spline` from its start to its end,
    /// then by lines through `rest` back to the start.
    fn face_with_spline_side(
        topo: &mut Topology,
        spline: brepkit_math::nurbs::curve::NurbsCurve,
        rest: &[Point3],
    ) -> FaceId {
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let (t0, t1) = spline.domain();
        let mut points = vec![spline.evaluate(t0), spline.evaluate(t1)];
        points.extend_from_slice(rest);
        let vertices: Vec<_> = points
            .iter()
            .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
            .collect();
        let mut edges = vec![OrientedEdge::new(
            topo.add_edge(Edge::new(
                vertices[0],
                vertices[1],
                EdgeCurve::NurbsCurve(spline),
            )),
            true,
        )];
        for k in 1..vertices.len() {
            let next = vertices[(k + 1) % vertices.len()];
            edges.push(OrientedEdge::new(
                topo.add_edge(Edge::new(vertices[k], next, EdgeCurve::Line)),
                true,
            ));
        }
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        topo.add_face(Face::new(
            wire,
            Vec::new(),
            FaceSurface::Plane {
                normal: Vec3::new(1.0, 0.0, 0.0),
                d: 1.0,
            },
        ))
    }

    /// A straight spline from `(1, 0, -1)` up to `(1, 0, top)`, the face's
    /// other corners at `y = 1`.
    fn face_up_through_the_circle(topo: &mut Topology, top: f64) -> FaceId {
        let spline = brepkit_math::nurbs::curve::NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![Point3::new(1.0, 0.0, -1.0), Point3::new(1.0, 0.0, top)],
            vec![1.0, 1.0],
        )
        .unwrap();
        face_with_spline_side(
            topo,
            spline,
            &[Point3::new(1.0, 1.0, top), Point3::new(1.0, 1.0, -1.0)],
        )
    }

    /// A spline edge crossing the circle's plane on the circle at its
    /// middle, where a sample of the scan falls, or a little off it, within
    /// the scan's clearance of that sample: the face leaves the circle there.
    #[test]
    fn a_spline_crossing_the_circle_at_a_sample_is_found() {
        let circle = unit_circle_xy();
        let tol = Tolerance::default();
        for top in [1.0, 1.0 + 1e-6] {
            let mut topo = Topology::new();
            let face = face_up_through_the_circle(&mut topo, top);
            let hits = circle_face_hits(&topo, face, &circle, false, tol);
            assert_eq!(hits.len(), 1, "top {top}: {hits:?}");
            assert!(
                (hits[0].1 - Point3::new(1.0, 0.0, 0.0)).length() < 1e-9,
                "top {top}: {hits:?}"
            );
        }
    }

    /// A straight spline 1e-4 long, and one 1e-5 long that lies within the
    /// plane's band, each standing across the circle's plane at the circle:
    /// each stays within the fit's reach of the circle, but runs across it,
    /// and the face leaves the circle where it crosses.
    #[test]
    fn a_short_spline_across_the_circle_crosses_it() {
        let circle = unit_circle_xy();
        let tol = Tolerance::default();
        for half in [5e-5, 5e-6] {
            let spline = brepkit_math::nurbs::curve::NurbsCurve::new(
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![Point3::new(1.0, 0.0, -half), Point3::new(1.0, 0.0, half)],
                vec![1.0, 1.0],
            )
            .unwrap();
            let mut topo = Topology::new();
            let face = face_with_spline_side(
                &mut topo,
                spline,
                &[Point3::new(1.0, 1.0, half), Point3::new(1.0, 1.0, -half)],
            );
            let hits = circle_face_hits(&topo, face, &circle, false, tol);
            assert_eq!(hits.len(), 1, "half length {half}: {hits:?}");
            assert!(
                (hits[0].1 - Point3::new(1.0, 0.0, 0.0)).length() < 1e-9,
                "half length {half}: {hits:?}"
            );
        }
    }

    /// A quarter of the circle as a spline wavering up to 6e-5 about its
    /// plane, crossing it twice: it runs along the circle, and the face
    /// does not leave the circle where it crosses.
    #[test]
    fn a_spline_wavering_along_the_circle_does_not_cross_it() {
        let circle = unit_circle_xy();
        let tol = Tolerance::default();
        let spline = brepkit_math::nurbs::curve::NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(1.0, 0.0, -6e-5),
                Point3::new(1.0, 1.0, 2e-4),
                Point3::new(0.0, 1.0, -6e-5),
            ],
            vec![1.0, std::f64::consts::FRAC_1_SQRT_2, 1.0],
        )
        .unwrap();
        let mut topo = Topology::new();
        let face = face_with_spline_side(&mut topo, spline, &[Point3::new(0.0, 0.0, -6e-5)]);
        let hits = circle_face_hits(&topo, face, &circle, false, tol);
        assert!(hits.is_empty(), "{hits:?}");
    }

    fn unit_circle_xy() -> brepkit_math::curves::Circle3D {
        // `new` picks u_axis from a derived frame; pin it to +X so the test can
        // name parameters and points interchangeably.
        brepkit_math::curves::Circle3D::new_with_ref(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.0,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap()
    }

    #[test]
    fn major_rim_arc_crosses_its_own_span_not_the_complement() {
        // A rim arc is an ordinary major arc whenever the band keeps more than
        // half its circumference. Reading it as the shorter way round fails in
        // both directions at once, so one plane pins both: y = -0.5 meets the
        // unit circle at 210° and 330°, and a CCW edge from 0° to 270° spans
        // the first and not the second.
        let circle = unit_circle_xy();
        let hits = circle_arc_plane_crossings(
            &circle,
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, -1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            -0.5,
        );
        assert_eq!(hits.len(), 1, "got {hits:?}");
        let expected = circle.evaluate(std::f64::consts::PI * 7.0 / 6.0);
        assert!(
            (hits[0] - expected).length() < 1e-9,
            "crossing landed on the complement: {:?}",
            hits[0]
        );
    }

    #[test]
    fn minor_rim_arc_still_discards_the_crossing_beyond_it() {
        // The guard the span check exists for: the same plane, but an edge
        // that really does stop short of either root.
        let circle = unit_circle_xy();
        let hits = circle_arc_plane_crossings(
            &circle,
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            -0.5,
        );
        assert!(hits.is_empty(), "got {hits:?}");
    }

    /// An arc of the ellipse where a flat leaning 5e-12 off a bore meets
    /// it, its centre 1e12 along the axis, starting where it crosses
    /// `z = 0`: a crossing settled onto the plane behind the arc's start,
    /// farther than the tolerance, is not the arc's.
    #[test]
    fn a_rim_crossing_settled_past_the_arcs_start_is_not_the_arcs() {
        let tilt = 5e-12;
        let flat = Vec3::new(0.0, 1.0, tilt).normalize().unwrap();
        let along = Vec3::new(0.0, -tilt, 1.0).normalize().unwrap();
        let ellipse = brepkit_math::curves::Ellipse3D::new_with_ref(
            Point3::new(0.0, 0.0, 5.0 / tilt),
            flat,
            10.0 / flat.z(),
            10.0,
            along,
        )
        .unwrap();
        let t0 = 2.094_395_102_393_195_7;
        let (sp, ep) = (ellipse.evaluate(t0), ellipse.evaluate(t0 + 5e-11));
        let hits = conic_arc_plane_crossings(
            |t| ellipse.evaluate(t),
            |q| ellipse.project(q),
            (
                ellipse.u_axis() * ellipse.semi_major(),
                ellipse.v_axis() * ellipse.semi_minor(),
            ),
            sp,
            ep,
            Vec3::new(0.0, 0.0, 1.0),
            0.0,
        );
        assert!(hits.is_empty(), "hits {hits:?}");
    }

    /// An arc of an ellipse centred 1e12 up `z`, its major axis 2e12 along
    /// `z`, starting at an angle of 2.0943951023931966: `z = -0.001953`
    /// meets it 1.25e-7 behind its start, a step in angle under the
    /// spacing of floats near the start's, so it is not the arc's.
    #[test]
    fn a_rim_crossing_a_sub_spacing_step_behind_the_start_is_not_the_arcs() {
        let ellipse = brepkit_math::curves::Ellipse3D::new_with_ref(
            Point3::new(0.0, 0.0, 1e12),
            Vec3::new(0.0, 1.0, 0.0),
            2e12,
            10.0,
            Vec3::new(0.0, 0.0, 1.0),
        )
        .unwrap();
        let t0 = 2.094_395_102_393_196_6;
        let (sp, ep) = (ellipse.evaluate(t0), ellipse.evaluate(t0 + 5e-11));
        let hits = conic_arc_plane_crossings(
            |t| ellipse.evaluate(t),
            |q| ellipse.project(q),
            (
                ellipse.u_axis() * ellipse.semi_major(),
                ellipse.v_axis() * ellipse.semi_minor(),
            ),
            sp,
            ep,
            Vec3::new(0.0, 0.0, 1.0),
            -0.001_953,
        );
        assert!(hits.is_empty(), "hits {hits:?}");
    }

    #[test]
    fn elliptical_rim_arc_crosses_a_plane_within_its_span() {
        // An earlier plane cut leaves an elliptical rim on a cylinder; a later
        // plane crossing that rim must end its section there. x = 1 meets the
        // ellipse x^2/4 + y^2 = 1 at t = +-60 degrees, and a CCW edge from
        // t = 0 to t = 90 degrees spans only the first.
        let ellipse = brepkit_math::curves::Ellipse3D::new_with_ref(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2.0,
            1.0,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap();
        let hits = conic_arc_plane_crossings(
            |t| ellipse.evaluate(t),
            |q| ellipse.project(q),
            (
                ellipse.u_axis() * ellipse.semi_major(),
                ellipse.v_axis() * ellipse.semi_minor(),
            ),
            Point3::new(2.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            1.0,
        );
        assert_eq!(hits.len(), 1, "got {hits:?}");
        let expected = Point3::new(1.0, 3.0_f64.sqrt() / 2.0, 0.0);
        assert!((hits[0] - expected).length() < 1e-9, "got {:?}", hits[0]);
    }

    #[test]
    fn segment_meets_window_far_shorter_than_sample_pitch() {
        // The goma root: a 20mm generator whose only in-both span is a 0.8mm
        // window. A 16-sample scan (1.27mm pitch) can step right over it; the
        // exact slab clip cannot.
        let (a, b) = boxes(
            ([-1.0, -1.0, 0.0], [1.0, 1.0, 20.3]),
            ([-1.0, -1.0, 11.507], [1.0, 1.0, 12.338]),
        );
        assert!(segment_meets_both_boxes(
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 20.3),
            a,
            b
        ));
    }

    #[test]
    fn segment_misses_when_boxes_are_disjoint() {
        let (a, b) = boxes(
            ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            ([5.0, 5.0, 5.0], [6.0, 6.0, 6.0]),
        );
        assert!(!segment_meets_both_boxes(
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 1.0, 1.0),
            a,
            b
        ));
    }

    #[test]
    fn segment_stopping_short_of_the_window_is_rejected() {
        // Overlap exists but lies beyond the segment's end: the clip must
        // respect t in [0,1], not treat the segment as an infinite line.
        let (a, b) = boxes(
            ([-1.0, -1.0, 0.0], [1.0, 1.0, 20.0]),
            ([-1.0, -1.0, 15.0], [1.0, 1.0, 16.0]),
        );
        assert!(!segment_meets_both_boxes(
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 10.0),
            a,
            b
        ));
    }

    #[test]
    fn axis_parallel_segment_outside_the_slab_is_rejected() {
        // Zero direction component: the degenerate axis is decided by
        // containment alone, and here the segment sits outside the overlap.
        let (a, b) = boxes(
            ([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]),
            ([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]),
        );
        assert!(!segment_meets_both_boxes(
            Point3::new(-5.0, 20.0, 5.0),
            Point3::new(15.0, 20.0, 5.0),
            a,
            b
        ));
        // Same segment, inside the slab this time.
        assert!(segment_meets_both_boxes(
            Point3::new(-5.0, 5.0, 5.0),
            Point3::new(15.0, 5.0, 5.0),
            a,
            b
        ));
    }

    #[test]
    fn longest_run_open_middle() {
        // Open curve: longest contiguous in-both run, no wrap-around.
        let inb = [false, true, true, true, false, true, false];
        assert_eq!(longest_inboth_run(&inb, false), (1, 3));
    }

    #[test]
    fn longest_run_closed_wraps_seam() {
        // Closed curve (sample N duplicates sample 0): in-both at samples 4, 0,
        // 1 — the longest run wraps the seam, so b1 extends past the distinct
        // sample count (the caller maps it back via periodic parameterization).
        let inb = [true, true, false, false, true, true];
        assert_eq!(longest_inboth_run(&inb, true), (4, 6));
    }

    #[test]
    fn longest_run_closed_whole() {
        // A closed curve entirely in-both returns the whole span (0, m).
        let inb = [true, true, true, true, true];
        assert_eq!(longest_inboth_run(&inb, true), (0, 4));
    }

    #[test]
    fn trim_partial_ellipse_to_single_open_arc() {
        // A closed Ellipse whose in-both run is a genuine NON-wrapping partial
        // (b0..b1 strictly inside [0, N]) trims to ONE open arc with those exact
        // parameters — NOT kept whole. Domain [0, 2π], N=24, run = samples 6..18.
        use brepkit_math::curves::Ellipse3D;
        let e = Ellipse3D::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            4.0,
            3.0,
        )
        .unwrap();
        let raw = RawCurve {
            curve: EdgeCurve::Ellipse(e),
            bbox: Aabb3 {
                min: Point3::new(-4.0, -3.0, 0.0),
                max: Point3::new(4.0, 3.0, 0.0),
            },
            t_range: (0.0, std::f64::consts::TAU),
            p_start: Point3::new(0.0, 0.0, 0.0),
            p_end: Point3::new(0.0, 0.0, 0.0),
        };
        let out = trim_closed_curve_to_inboth_arc(&raw, 6, 18, 24);
        assert_eq!(out.len(), 1, "non-wrapping partial → one open arc");
        let tau = std::f64::consts::TAU;
        assert!((out[0].t_range.0 - tau * 6.0 / 24.0).abs() < 1e-9);
        assert!((out[0].t_range.1 - tau * 18.0 / 24.0).abs() < 1e-9);
        // The arc is OPEN (endpoints differ), so the splitter trims it rather
        // than treating it as a closed internal loop.
        assert!((out[0].p_start - out[0].p_end).length() > 1e-6);
    }

    #[test]
    fn trim_wrapping_nurbs_preserves_both_pieces() {
        // A closed NURBS whose in-both run WRAPS the seam (b1 > N) must emit TWO
        // in-domain arcs (head [t0, domain_end] + tail [domain_start, t1−span]),
        // NOT a clamp-dropped single arc, since a clamped NURBS can't evaluate
        // past its domain. Run = samples 22..28 (i.e. 22,23,0,1,2,3,4 wrapping),
        // N=24, domain [0, 1].
        use brepkit_math::nurbs::fitting::interpolate;
        // A closed NURBS through 8 points around a circle (start == end).
        let mut pts: Vec<Point3> = (0..8)
            .map(|k| {
                let a = std::f64::consts::TAU * f64::from(k) / 8.0;
                Point3::new(3.0 * a.cos(), 3.0 * a.sin(), 0.0)
            })
            .collect();
        pts.push(pts[0]);
        let nurbs = interpolate(&pts, 3).unwrap();
        let (d0, d1) = nurbs.domain();
        let raw = RawCurve {
            curve: EdgeCurve::NurbsCurve(nurbs),
            bbox: Aabb3 {
                min: Point3::new(-3.0, -3.0, 0.0),
                max: Point3::new(3.0, 3.0, 0.0),
            },
            t_range: (d0, d1),
            p_start: pts[0],
            p_end: pts[0],
        };
        let out = trim_closed_curve_to_inboth_arc(&raw, 22, 28, 24);
        assert_eq!(out.len(), 2, "wrapping NURBS run → two in-domain arcs");
        // Both arcs stay within the curve's domain (no out-of-domain garbage).
        for arc in &out {
            assert!(arc.t_range.0 >= d0 - 1e-9 && arc.t_range.0 <= d1 + 1e-9);
            assert!(arc.t_range.1 >= d0 - 1e-9 && arc.t_range.1 <= d1 + 1e-9);
        }
        // Head ends at the domain end; tail starts at the domain start — they
        // join at the seam where the closed curve's endpoints coincide.
        assert!((out[0].t_range.1 - d1).abs() < 1e-9);
        assert!((out[1].t_range.0 - d0).abs() < 1e-9);
    }

    /// A wire of one straight B-spline edge whose control points stand at
    /// height 1 over a unit ball's centre: with weights of 1 its least
    /// height is 1, and with weights below the least normal float it is not
    /// read, as the curve can then fall out of its control points' hull.
    #[test]
    fn a_wire_with_subnormal_weights_has_no_least_height() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let least = |weight: f64| {
            let mut topo = Topology::default();
            let (a, b) = (Point3::new(-1.0, 0.0, 1.0), Point3::new(1.0, 0.0, 1.0));
            let curve =
                NurbsCurve::new(1, vec![0.0, 0.0, 1.0, 1.0], vec![a, b], vec![weight; 2]).unwrap();
            let (va, vb) = (
                topo.add_vertex(Vertex::new(a, 1e-7)),
                topo.add_vertex(Vertex::new(b, 1e-7)),
            );
            let edge = topo.add_edge(Edge::new(va, vb, EdgeCurve::NurbsCurve(curve)));
            let wire =
                topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], false).unwrap());
            lowest_along_wire(
                &topo,
                wire,
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            )
        };
        assert!(least(1.0).is_some_and(|h| (h - 1.0).abs() < 1e-12));
        assert_eq!(least(f64::from_bits(1)), None);
        assert_eq!(least(f64::MIN_POSITIVE * 0.5), None);
    }

    #[test]
    fn sphere_region_axis_closed_circle_boundary() {
        // A sphere face bounded by a single closed `Circle` edge has start ==
        // end, so endpoint-only winding gives a zero chord and no axis. Sampling
        // along the edge must recover the circle's plane normal as the pole axis
        // (otherwise the broad-phase falls back to the loose full-sphere box).
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::SphericalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::default();
        let v0 = topo.add_vertex(Vertex::new(Point3::new(6.0, 0.0, 0.0), 1e-7));
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 6.0).unwrap();
        let edge = topo.add_edge(Edge::new(v0, v0, EdgeCurve::Circle(circle)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap());
        let sphere = SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 6.0).unwrap();
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Sphere(sphere)));
        let axis = sphere_region_axis(
            &topo,
            face,
            Point3::new(0.0, 0.0, 0.0),
            Tolerance::default(),
        )
        .expect("closed-circle boundary should yield a pole axis");
        // The equatorial circle's plane normal is ±z; sampling recovers it.
        assert!(axis.z().abs() > 0.99, "axis not aligned with z: {axis:?}");
        assert!(axis.x().abs() < 0.05 && axis.y().abs() < 0.05);
    }

    #[test]
    fn closed_circle_torus_boundary_is_not_full_torus() {
        // A torus patch bounded by a closed `Circle` edge has coincident
        // endpoints but real spatial extent — it must NOT be treated as a full
        // (untrimmed) torus, which would over-widen its AABB to the whole torus.
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::default();
        let v0 = topo.add_vertex(Vertex::new(Point3::new(13.0, 0.0, 0.0), 1e-7));
        // A tube cross-section circle at u=0: centered on the tube center
        // (10,0,0), in the x-z plane, radius = minor radius 3.
        let circle =
            Circle3D::new(Point3::new(10.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), 3.0).unwrap();
        let edge = topo.add_edge(Edge::new(v0, v0, EdgeCurve::Circle(circle)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap());
        let torus = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 10.0, 3.0).unwrap();
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Torus(torus)));
        assert!(!face_boundary_all_degenerate(&topo, face, Tolerance::default()).unwrap());
    }

    /// A lone in-both sample is the run, wherever it falls.
    #[test]
    fn a_lone_in_both_sample_is_a_run() {
        let mut inb = vec![false; 25];
        inb[24] = true;
        assert_eq!(longest_inboth_run(&inb, false), (24, 24));
        inb[24] = false;
        inb[7] = true;
        assert_eq!(longest_inboth_run(&inb, true), (7, 7));
        inb[8] = true;
        inb[20] = true;
        assert_eq!(longest_inboth_run(&inb, false), (7, 8));
    }

    /// A spindle torus's other sheet (its tube swung across the axis)
    /// projects onto this sheet's azimuth and tube angle, a sheet's spacing
    /// off the point; a point on this sheet projects onto itself.
    #[test]
    fn a_spindle_torus_other_sheet_is_off_its_own_sheet() {
        use brepkit_math::surfaces::ToroidalSurface;
        let torus = ToroidalSurface::new(Point3::new(41.0, -17.0, 4.7), 0.1, 2.45).unwrap();
        let surface = FaceSurface::Torus(torus.clone());
        let on = |u: f64, v: f64| {
            let p = torus.evaluate(u, v);
            let (pu, pv) = surface.project_point(p).unwrap();
            on_own_sheet(&surface, p, pu, pv)
        };
        assert!(on(5.5, -0.6));
        assert!(!on(2.36, std::f64::consts::PI + 0.6));
    }

    /// A rounded pocket's corner tori (corner radius 2.55, floor fillet
    /// 2.45: spindle tori) beside a tapered wall that ends at each torus's
    /// meridian: the wall's plane cuts the whole torus in an oval, but the
    /// torus face holds none of it, and the wall's edge along that meridian
    /// meets the quartic on the tube swung across the axis as well.
    #[test]
    fn torus_corners_beside_a_tapered_wall_take_no_section() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::default();
        let corners = [
            Point3::new(41.03, -17.0, 0.0),
            Point3::new(41.03, 17.0, 0.0),
            Point3::new(44.03, 17.0, 6.0),
            Point3::new(44.03, -17.0, 6.0),
        ];
        let ws: Vec<_> = corners
            .iter()
            .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
            .collect();
        let sides: Vec<_> = (0..4)
            .map(|i| {
                let e = topo.add_edge(Edge::new(ws[i], ws[(i + 1) % 4], EdgeCurve::Line));
                OrientedEdge::new(e, true)
            })
            .collect();
        let normal = Vec3::new(2.0, 0.0, -1.0).normalize().unwrap();
        let taper = FaceSurface::Plane {
            normal,
            d: normal.x() * 41.03,
        };
        let wall_wire = topo.add_wire(Wire::new(sides, true).unwrap());
        let wall = topo.add_face(Face::new(wall_wire, vec![], taper.clone()));

        let tol = Tolerance::default();
        let (big, small) = (2.55, 0.1);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        for side in [1.0, -1.0] {
            // The quarter of the corner from the wall's meridian a half turn
            // of the corner round, from the floor up to the outer equator.
            let c = Point3::new(41.0, 17.0 * side, 4.7);
            let at = |rho: f64, cos: f64, sin: f64, z: f64| {
                Point3::new(c.x() + rho * cos, c.y() + rho * sin * side, z)
            };
            let vs: Vec<_> = [
                at(small, 1.0, 0.0, 2.25),
                at(big, 1.0, 0.0, 4.7),
                at(big, h, h, 4.7),
                at(small, h, h, 2.25),
            ]
            .iter()
            .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
            .collect();
            let arc = |topo: &mut Topology, s, e, center, normal, r| {
                let circle = Circle3D::new(center, normal, r).unwrap();
                topo.add_edge(Edge::new(s, e, EdgeCurve::Circle(circle)))
            };
            let around = Vec3::new(0.0, 0.0, side);
            let meridian = Vec3::new(0.0, -1.0, 0.0);
            let m0 = arc(
                &mut topo,
                vs[0],
                vs[1],
                at(small, 1.0, 0.0, 4.7),
                meridian,
                2.45,
            );
            let eq = arc(
                &mut topo,
                vs[1],
                vs[2],
                Point3::new(c.x(), c.y(), 4.7),
                around,
                big,
            );
            let diagonal = Vec3::new(side * h, -h, 0.0);
            let m45 = arc(
                &mut topo,
                vs[3],
                vs[2],
                at(small, h, h, 4.7),
                diagonal,
                2.45,
            );
            let floor = Point3::new(c.x(), c.y(), 2.25);
            let bottom = arc(&mut topo, vs[0], vs[3], floor, around, small);
            let wire = topo.add_wire(
                Wire::new(
                    vec![
                        OrientedEdge::new(m0, true),
                        OrientedEdge::new(eq, true),
                        OrientedEdge::new(m45, false),
                        OrientedEdge::new(bottom, false),
                    ],
                    true,
                )
                .unwrap(),
            );
            let torus = FaceSurface::Torus(ToroidalSurface::new(c, big - 2.45, 2.45).unwrap());
            let corner = topo.add_face(Face::new(wire, vec![], torus.clone()));

            let boxes = compute_face_bboxes(&topo, &[corner, wall], tol).unwrap();
            let vr_t = face_v_range(&topo, corner, &torus);
            let vr_p = face_v_range(&topo, wall, &taper);
            let raw = compute_raw_curves(&torus, &taper, &boxes[0], &boxes[1], vr_t, vr_p).unwrap();
            assert!(!raw.is_empty(), "the plane meets the whole torus");
            let ext_t = FaceExtent::new(&topo, corner, &torus, vr_t, tol).unwrap();
            let ext_p = FaceExtent::new(&topo, wall, &taper, vr_p, tol).unwrap();
            let kept = restrict_curves_to_faces(
                &topo,
                corner,
                wall,
                &torus,
                &taper,
                Some(&ext_t),
                Some(&ext_p),
                raw,
                tol,
                &mut JunctionRegistry::default(),
                None,
            );
            assert!(kept.is_empty(), "side {side}: {} sections kept", kept.len());
        }
    }

    /// A plane inside a large box face cuts a whole torus in two circles, and
    /// a quarter patch of its outer upper tube holds none of the inner one:
    /// the box face holding that circle whole does not make it a section.
    /// (The outer circle passes whole; closed circles split downstream.)
    /// A plane face round a hole of `hole_radius` centred `offset` along x,
    /// and the section of a unit cylinder about z: whether that section is
    /// judged wholly off the face, read at its point (1, 0, 0).
    fn unit_section_lies_off_face(hole_radius: f64, offset: f64) -> bool {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::default();
        let up = Vec3::new(0.0, 0.0, 1.0);
        let corners: Vec<_> = [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)]
            .iter()
            .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)))
            .collect();
        let sides: Vec<_> = (0..4)
            .map(|i| {
                let e = topo.add_edge(Edge::new(corners[i], corners[(i + 1) % 4], EdgeCurve::Line));
                OrientedEdge::new(e, true)
            })
            .collect();
        let outer = topo.add_wire(Wire::new(sides, true).unwrap());
        let rim = Circle3D::new(Point3::new(offset, 0.0, 0.0), up, hole_radius).unwrap();
        let v = topo.add_vertex(Vertex::new(rim.evaluate(0.0), 1e-7));
        let rim_edge = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(rim)));
        let hole =
            topo.add_wire(Wire::new(vec![OrientedEdge::new(rim_edge, false)], true).unwrap());
        let face = topo.add_face(Face::new(
            outer,
            vec![hole],
            FaceSurface::Plane { normal: up, d: 0.0 },
        ));
        let cylinder = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), up, 1.0).unwrap(),
        );
        section_lies_off_face(
            &topo,
            face,
            up,
            Point3::new(1.0, 0.0, 0.0),
            &cylinder,
            Tolerance::default(),
        )
    }

    #[test]
    fn a_section_well_inside_a_hole_lies_off_the_face() {
        assert!(unit_section_lies_off_face(2.0, 0.0));
    }

    /// A rim within distance noise of the cylinder crosses it nowhere that
    /// can be told, though here it crosses twice and the section runs on the
    /// face beyond them: the section is kept.
    #[test]
    fn a_section_along_a_hole_rim_is_not_judged_off_the_face() {
        let tol = Tolerance::default().linear;
        assert!(!unit_section_lies_off_face(1.0 + tol, 2.5 * tol));
    }

    #[test]
    fn a_torus_patch_takes_no_plane_circle_lying_off_it() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::default();
        let up = Vec3::new(0.0, 0.0, 1.0);
        let vs: Vec<_> = [
            Point3::new(13.0, 0.0, 0.0),
            Point3::new(0.0, 13.0, 0.0),
            Point3::new(0.0, 10.0, 3.0),
            Point3::new(10.0, 0.0, 3.0),
        ]
        .iter()
        .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
        .collect();
        let arc = |topo: &mut Topology, s, e, center, normal, r| {
            let circle = Circle3D::new(center, normal, r).unwrap();
            topo.add_edge(Edge::new(s, e, EdgeCurve::Circle(circle)))
        };
        let equator = arc(
            &mut topo,
            vs[0],
            vs[1],
            Point3::new(0.0, 0.0, 0.0),
            up,
            13.0,
        );
        let at_y = arc(
            &mut topo,
            vs[1],
            vs[2],
            Point3::new(0.0, 10.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            3.0,
        );
        let top = arc(
            &mut topo,
            vs[3],
            vs[2],
            Point3::new(0.0, 0.0, 3.0),
            up,
            10.0,
        );
        let at_x = arc(
            &mut topo,
            vs[0],
            vs[3],
            Point3::new(10.0, 0.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            3.0,
        );
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(equator, true),
                    OrientedEdge::new(at_y, true),
                    OrientedEdge::new(top, false),
                    OrientedEdge::new(at_x, false),
                ],
                true,
            )
            .unwrap(),
        );
        let torus = FaceSurface::Torus(
            ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 10.0, 3.0).unwrap(),
        );
        let patch = topo.add_face(Face::new(wire, vec![], torus.clone()));

        let ws: Vec<_> = [(-20.0, -20.0), (20.0, -20.0), (20.0, 20.0), (-20.0, 20.0)]
            .iter()
            .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 1.5), 1e-7)))
            .collect();
        let sides: Vec<_> = (0..4)
            .map(|i| {
                let e = topo.add_edge(Edge::new(ws[i], ws[(i + 1) % 4], EdgeCurve::Line));
                OrientedEdge::new(e, true)
            })
            .collect();
        let level = FaceSurface::Plane { normal: up, d: 1.5 };
        let plane_wire = topo.add_wire(Wire::new(sides, true).unwrap());
        let plane = topo.add_face(Face::new(plane_wire, vec![], level.clone()));

        let tol = Tolerance::default();
        let boxes = compute_face_bboxes(&topo, &[patch, plane], tol).unwrap();
        let (vr_t, vr_p) = (
            face_v_range(&topo, patch, &torus),
            face_v_range(&topo, plane, &level),
        );
        let raw = compute_raw_curves(&torus, &level, &boxes[0], &boxes[1], vr_t, vr_p).unwrap();
        assert!(!raw.is_empty(), "the plane meets the whole torus");
        let ext_t = FaceExtent::new(&topo, patch, &torus, vr_t, tol).unwrap();
        let ext_p = FaceExtent::new(&topo, plane, &level, vr_p, tol).unwrap();
        let kept = restrict_curves_to_faces(
            &topo,
            patch,
            plane,
            &torus,
            &level,
            Some(&ext_t),
            Some(&ext_p),
            raw,
            tol,
            &mut JunctionRegistry::default(),
            None,
        );
        let outer = 10.0 + 3.0 * 0.75_f64.sqrt();
        assert!(!kept.is_empty(), "the outer circle crosses the patch");
        for section in &kept {
            let t = f64::midpoint(section.t_range.0, section.t_range.1);
            let p = section
                .curve
                .evaluate_with_endpoints(t, section.p_start, section.p_end);
            assert!(
                (p.x().hypot(p.y()) - outer).abs() < 1e-3,
                "section at {p:?} is not the outer circle"
            );
        }
    }

    #[test]
    fn a_slanted_nurbs_rim_bounds_its_wall_at_its_peak() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::surfaces::CylindricalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        // A radius 10 tube cut by z = 20 + cos(0.58) x + sin(0.58) y: its rim's
        // first quarter as a rational quadratic arc, peaking at z = 30 between
        // the arc's quarter samples.
        let rim_z = |x: f64, y: f64| 20.0 + 0.58_f64.cos() * x + 0.58_f64.sin() * y;
        let at = |x: f64, y: f64| Point3::new(x, y, rim_z(x, y));
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let arc = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![at(10.0, 0.0), at(10.0, 10.0), at(0.0, 10.0)],
            vec![1.0, w, 1.0],
        )
        .unwrap();
        let mut topo = Topology::default();
        let v0 = topo.add_vertex(Vertex::new(at(10.0, 0.0), 1e-7));
        let v1 = topo.add_vertex(Vertex::new(at(0.0, 10.0), 1e-7));
        let edge = topo.add_edge(Edge::new(v0, v1, EdgeCurve::NurbsCurve(arc)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], false).unwrap());
        let wall = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 10.0)
                .unwrap(),
        );
        let face = topo.add_face(Face::new(wire, vec![], wall.clone()));
        let (_, v1) = face_v_range(&topo, face, &wall).unwrap();
        assert!((v1 - 30.0).abs() < 1e-6, "rim peak read as {v1}");
    }

    #[test]
    fn point_seam_boundary_is_full_torus() {
        // Degenerate `Line(v0, v0)` seam edges (zero extent) are the full-torus
        // signature and must return true.
        use brepkit_math::surfaces::ToroidalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::default();
        let v0 = topo.add_vertex(Vertex::new(Point3::new(13.0, 0.0, 0.0), 1e-7));
        let e0 = topo.add_edge(Edge::new(v0, v0, EdgeCurve::Line));
        let e1 = topo.add_edge(Edge::new(v0, v0, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![OrientedEdge::new(e0, true), OrientedEdge::new(e1, true)],
                true,
            )
            .unwrap(),
        );
        let torus = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 10.0, 3.0).unwrap();
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Torus(torus)));
        assert!(face_boundary_all_degenerate(&topo, face, Tolerance::default()).unwrap());
    }

    #[test]
    fn clip_inside_square() {
        let poly = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        let r = clip_line_to_polygon((0.2, 0.5), (0.8, 0.5), &poly).unwrap();
        assert!((r.0).abs() < 1e-6 && (r.1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn clip_crossing() {
        let poly = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        let r = clip_line_to_polygon((-1.0, 0.5), (2.0, 0.5), &poly).unwrap();
        assert!((r.0 - 1.0 / 3.0).abs() < 1e-6);
        assert!((r.1 - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn clip_outside() {
        let poly = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        assert!(clip_line_to_polygon((2.0, 0.5), (3.0, 0.5), &poly).is_none());
    }

    #[test]
    fn clip_collinear_with_edge_keeps_full_span() {
        // Roundoff-scale residues off the bottom edge of a scale-100 square:
        // the natural scale of the unnormalized denom is |n|·|d| ≈ 8000, so
        // an absolute parallel epsilon reads this as a genuine crossing and
        // clips the span to the ratio of two residues (t_max = 0.5 here).
        let poly = vec![(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)];
        let r = clip_line_to_polygon((10.0, 1e-13), (90.0, -1e-13), &poly).unwrap();
        assert!(r.0.abs() < 1e-9 && (r.1 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn clip_near_parallel_entering_segment_is_kept() {
        // Within the parallel band (sin(angle) < 1e-9) a long segment can
        // still drift across the edge: start 2e-8 outside, end 2e-8 inside.
        // Rejecting on the start point alone would drop it entirely.
        let poly = vec![(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)];
        let r = clip_line_to_polygon((10.0, -2e-8), (90.0, 2e-8), &poly).unwrap();
        assert!((r.1 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn clip_parallel_outside_edge_is_dropped() {
        let poly = vec![(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)];
        assert!(clip_line_to_polygon((10.0, -0.5), (90.0, -0.5), &poly).is_none());
    }

    #[test]
    fn clip_zero_length_segment_is_dropped() {
        let poly = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        assert!(clip_line_to_polygon((0.5, 0.5), (0.5, 0.5), &poly).is_none());
    }

    #[test]
    fn clip_cw_polygon() {
        let poly = vec![(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)];
        let r = clip_line_to_polygon((-1.0, 0.5), (2.0, 0.5), &poly).unwrap();
        assert!((r.0 - 1.0 / 3.0).abs() < 1e-6);
        assert!((r.1 - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn clip_outside_means_drop() {
        // A line provably outside a built (convex) polygon yields `None`,
        // which the FF trim path maps to `FaceClip::Empty` → drop the curve.
        let poly = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        assert!(clip_line_to_polygon((2.0, 0.5), (3.0, 0.5), &poly).is_none());
    }

    #[test]
    fn convex_square_is_convex() {
        let poly = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        assert!(polygon_is_convex(&poly));
    }

    #[test]
    fn convex_check_tolerates_collinear() {
        let poly = vec![(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        assert!(polygon_is_convex(&poly));
    }

    #[test]
    fn arrow_polygon_is_non_convex() {
        // A concave "arrowhead": the reflex vertex flips the turn sign.
        let poly = vec![(0.0, 0.0), (2.0, 1.0), (0.0, 2.0), (1.0, 1.0)];
        assert!(!polygon_is_convex(&poly));
    }

    #[test]
    fn general_clip_trims_to_nonconvex_extent() {
        // An L-shaped (non-convex) polygon: the staircase profile of a scoop
        // side face. A horizontal section line spanning well past the polygon
        // must be trimmed to the polygon's actual x-extent, not the line's full
        // length — this is what stops a perpendicular plane×plane section from
        // over-reaching across a rounded-rect corner arc.
        // L: (0,0)-(2,0)-(2,1)-(1,1)-(1,2)-(0,2)
        let poly = vec![
            (0.0, 0.0),
            (2.0, 0.0),
            (2.0, 1.0),
            (1.0, 1.0),
            (1.0, 2.0),
            (0.0, 2.0),
        ];
        // Line at y=0.5 (in the wide lower arm): inside for x in [0,2].
        let r = clip_line_to_polygon_general((-5.0, 0.5), (5.0, 0.5), &poly).unwrap();
        let x0 = -5.0 + 10.0 * r.0;
        let x1 = -5.0 + 10.0 * r.1;
        assert!((x0 - 0.0).abs() < 1e-6, "x0={x0}");
        assert!((x1 - 2.0).abs() < 1e-6, "x1={x1}");

        // Line at y=1.5 (in the narrow upper arm): inside only for x in [0,1].
        let r = clip_line_to_polygon_general((-5.0, 1.5), (5.0, 1.5), &poly).unwrap();
        let x0 = -5.0 + 10.0 * r.0;
        let x1 = -5.0 + 10.0 * r.1;
        assert!((x0 - 0.0).abs() < 1e-6, "x0={x0}");
        assert!((x1 - 1.0).abs() < 1e-6, "x1={x1}");

        // A line entirely outside returns None.
        assert!(clip_line_to_polygon_general((-5.0, 3.0), (5.0, 3.0), &poly).is_none());
    }

    /// A unit circle in the plane of a square inscribed in it meets the
    /// square only at its corners, and a hexagon through the same four points
    /// whose other two corners lie outside the circle crosses it at each of
    /// them. A plane face's boundary is its true edge, so both keep the four
    /// corners: between them the circle runs outside the square.
    #[test]
    fn a_plane_face_keeps_its_corners_on_a_section_circle() {
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::builder::make_planar_face;

        let pt = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let circle = Circle3D::new(pt(0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
        let far = [pt(5.0, 5.0), pt(6.0, 5.0), pt(6.0, 6.0), pt(5.0, 6.0)];
        let corners = [pt(1.0, 0.0), pt(0.0, 1.0), pt(-1.0, 0.0), pt(0.0, -1.0)];
        let lobed = [
            pt(1.0, 0.0),
            pt(1.06, 1.06),
            pt(0.0, 1.0),
            pt(-1.0, 0.0),
            pt(-1.06, -1.06),
            pt(0.0, -1.0),
        ];
        for boundary in [&corners[..], &lobed[..]] {
            let mut topo = Topology::new();
            let face = make_planar_face(&mut topo, boundary, 1e-7).unwrap();
            let other = make_planar_face(&mut topo, &far, 1e-7).unwrap();
            let hits =
                closed_circle_boundary_crossings(&topo, face, other, &circle, Tolerance::default());
            for c in corners {
                let kept = hits.iter().any(|&(_, p)| (p - c).length() < 1e-6);
                assert!(kept, "{} corners: {c:?}", boundary.len());
            }
        }
    }

    /// A circle leaves a square only through the two bottom corners of a
    /// narrow notch in its top edge, the arc between them 2 degrees wide and
    /// centred between two even probes (`TAU / 64` apart). Without the notch
    /// the circle stays on the square, and one running along a disc's own rim
    /// stays on the disc.
    #[test]
    fn a_circle_through_the_corners_of_a_narrow_notch_leaves_the_face() {
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::builder::make_planar_face;
        use brepkit_topology::edge::{Edge, EdgeCurve as EC};
        use brepkit_topology::face::{Face, FaceSurface as FS};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        use std::f64::consts::{FRAC_PI_2, PI};

        let up = Vec3::new(0.0, 0.0, 1.0);
        let pt = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let circle =
            Circle3D::new_with_ref(pt(0.0, 0.0), up, 2.0, Vec3::new(1.0, 0.0, 0.0)).unwrap();
        let (mid, half) = (FRAC_PI_2 + PI / 64.0, 1f64.to_radians());
        let [c1, c2] = [mid - half, mid + half].map(|t| circle.evaluate(t));
        let out = |c: Point3| pt(c.x() * 5.0 / c.y(), 5.0);
        let notched = [
            pt(-5.0, -5.0),
            pt(5.0, -5.0),
            pt(5.0, 5.0),
            out(c1),
            c1,
            c2,
            out(c2),
            pt(-5.0, 5.0),
        ];
        let square = [pt(-5.0, -5.0), pt(5.0, -5.0), pt(5.0, 5.0), pt(-5.0, 5.0)];
        for (boundary, exits) in [(&notched[..], true), (&square[..], false)] {
            let mut topo = Topology::new();
            let face = make_planar_face(&mut topo, boundary, 1e-7).unwrap();
            let got = circle_exits_plane_boundary(&topo, face, &circle, Tolerance::default());
            assert_eq!(got, exits, "{} corners", boundary.len());
        }
        let mut topo = Topology::new();
        let v = topo.add_vertex(Vertex::new(circle.evaluate(0.0), 1e-7));
        let e = topo.add_edge(Edge::new(v, v, EC::Circle(circle.clone())));
        let w = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap());
        let disc = topo.add_face(Face::new(w, vec![], FS::Plane { normal: up, d: 0.0 }));
        assert!(!circle_exits_plane_boundary(
            &topo,
            disc,
            &circle,
            Tolerance::default()
        ));
    }

    /// A unit circle meeting a cylinder twice 0.06 rad apart, closer than one
    /// sampling interval: both crossings are found.
    #[test]
    fn conic_edge_crossings_find_a_close_pair() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;

        let z = Vec3::new(0.0, 0.0, 1.0);
        let circle =
            Circle3D::new_with_ref(Point3::new(0.0, 0.0, 0.0), z, 1.0, Vec3::new(1.0, 0.0, 0.0))
                .unwrap();
        let cylinder = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(1.999, 0.0, -1.0), z, 1.0).unwrap(),
        );
        let (sp, ep) = (circle.evaluate(-1.0), circle.evaluate(1.0));
        let hits = edge_surface_crossings(&EdgeCurve::Circle(circle), sp, ep, &cylinder, 1e-7);
        assert_eq!(hits.len(), 2, "{hits:?}");
        for p in hits {
            assert!((p.x() - 0.9995).abs() < 1e-6, "{p:?}");
            assert!((p.y().abs() - 0.031_61).abs() < 1e-4, "{p:?}");
        }
    }

    /// A unit circle meeting a cylinder twice 0.001 rad apart, with the
    /// circle under four tolerances inside the cylinder between the two
    /// crossings: both crossings are found, and are not read as one touch.
    #[test]
    fn conic_edge_crossings_keep_a_shallow_pair() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;

        let z = Vec3::new(0.0, 0.0, 1.0);
        let circle =
            Circle3D::new_with_ref(Point3::new(0.0, 0.0, 0.0), z, 1.0, Vec3::new(1.0, 0.0, 0.0))
                .unwrap();
        let (c, half) = (0.5_f64, 0.0005_f64);
        let radius = (1.0 - 2.0 * c * half.cos() + c * c).sqrt();
        let cylinder = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(c, 0.0, -1.0), z, radius).unwrap(),
        );
        let (sp, ep) = (circle.evaluate(-1.0), circle.evaluate(1.0));
        let mut hits = edge_surface_crossings(&EdgeCurve::Circle(circle), sp, ep, &cylinder, 1e-7);
        hits.sort_by(|a, b| a.y().total_cmp(&b.y()));
        assert_eq!(hits.len(), 2, "{hits:?}");
        for (p, y) in hits.iter().zip([-half.sin(), half.sin()]) {
            assert!((p.y() - y).abs() < 1e-6, "{p:?}");
        }
    }

    /// A line meeting a cylinder twice, each time exactly at one of its
    /// samples, and under four tolerances inside the cylinder between the two
    /// crossings: both crossings are found, and are not read as one touch.
    #[test]
    fn line_edge_crossings_keep_a_shallow_pair_on_samples() {
        use brepkit_math::surfaces::CylindricalSurface;

        // 2001, 2002000 and 2002001 are a Pythagorean triple, so the line
        // y = h meets the cylinder of radius r exactly at x = ±x0.
        let scale = 2.0_f64.powi(-22);
        let (x0, h, r) = (2001.0 * scale, 2_002_000.0 * scale, 2_002_001.0 * scale);
        let cylinder = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 0.0, 1.0), r)
                .unwrap(),
        );
        let (sp, ep) = (
            Point3::new(-16.0 * x0, h, 0.0),
            Point3::new(16.0 * x0, h, 0.0),
        );
        let mut hits = edge_surface_crossings(&EdgeCurve::Line, sp, ep, &cylinder, 1e-7);
        hits.sort_by(|a, b| a.x().total_cmp(&b.x()));
        assert_eq!(hits.len(), 2, "{hits:?}");
        for (p, x) in hits.iter().zip([-x0, x0]) {
            assert!((p.x() - x).abs() < 1e-9, "{p:?}");
        }
    }

    /// A quarter of a unit circle stored as a rational NURBS arc, meeting a
    /// cylinder twice between two neighbouring samples whose distances share
    /// a sign: both crossings are found.
    #[test]
    fn nurbs_edge_crossings_find_a_pair_between_samples() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::surfaces::CylindricalSurface;

        let h = std::f64::consts::FRAC_1_SQRT_2;
        let arc = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(h, -h, 0.0),
                Point3::new(2.0f64.sqrt(), 0.0, 0.0),
                Point3::new(h, h, 0.0),
            ],
            vec![1.0, h, 1.0],
        )
        .unwrap();
        let cylinder = FaceSurface::Cylinder(
            CylindricalSurface::new(
                Point3::new(1.999_822_456_219_826_6, 0.025_887_133_848_673_357, -1.0),
                Vec3::new(0.0, 0.0, 1.0),
                1.0,
            )
            .unwrap(),
        );
        let (sp, ep) = (Point3::new(h, -h, 0.0), Point3::new(h, h, 0.0));
        let mut hits = edge_surface_crossings(&EdgeCurve::NurbsCurve(arc), sp, ep, &cylinder, 1e-7);
        hits.sort_by(|a, b| a.y().total_cmp(&b.y()));
        assert_eq!(hits.len(), 2, "{hits:?}");
        for (p, y) in hits.iter().zip([0.009_783_49, 0.016_111_86]) {
            assert!((p.y() - y).abs() < 1e-5, "{p:?}");
        }
    }

    /// A unit circle arc ending exactly on a cylinder it crosses there, and
    /// crossing another exactly at one of its first samples: both crossings
    /// are kept.
    #[test]
    fn edge_crossings_keep_a_crossing_on_a_sample_or_an_end() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::CylindricalSurface;

        let z = Vec3::new(0.0, 0.0, 1.0);
        let circle =
            Circle3D::new_with_ref(Point3::new(0.0, 0.0, 0.0), z, 1.0, Vec3::new(1.0, 0.0, 0.0))
                .unwrap();
        let (sp, ep) = (circle.evaluate(0.0), circle.evaluate(1.6));
        // Through the arc's start, crossing it there.
        let at_start = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(1.0, -1.0, -1.0), z, 1.0).unwrap(),
        );
        let hits =
            edge_surface_crossings(&EdgeCurve::Circle(circle.clone()), sp, ep, &at_start, 1e-7);
        assert!(hits.iter().any(|p| (*p - sp).length() < 1e-6), "{hits:?}");
        // Through the point at angle 0.05 (the first sample of 32 over 1.6).
        let q = circle.evaluate(0.05);
        let r = 0.5;
        let through = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(q.x() + r, q.y(), -1.0), z, r).unwrap(),
        );
        let hits = edge_surface_crossings(&EdgeCurve::Circle(circle), sp, ep, &through, 1e-7);
        assert!(hits.iter().any(|p| (*p - q).length() < 1e-6), "{hits:?}");
    }

    /// Two discs in crossing planes along the z axis: apart, overlapping, and
    /// touching at a point. Only the first reads as two faces that never meet
    /// on their common line.
    #[test]
    fn exact_runs_disjoint_reads_faces_apart_on_their_common_line() {
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::edge::{Edge, EdgeCurve as EC};
        use brepkit_topology::face::{Face, FaceSurface as FS};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let disc = |topo: &mut Topology, centre: Point3, normal: Vec3, r: f64| {
            let circle =
                Circle3D::new_with_ref(centre, normal, r, Vec3::new(0.0, 0.0, 1.0)).unwrap();
            let v = topo.add_vertex(Vertex::new(circle.evaluate(0.0), 1e-7));
            let e = topo.add_edge(Edge::new(v, v, EC::Circle(circle)));
            let w = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap());
            topo.add_face(Face::new(
                w,
                vec![],
                FS::Plane {
                    normal,
                    d: normal.dot(centre - Point3::new(0.0, 0.0, 0.0)),
                },
            ))
        };
        let (p0, p1) = (Point3::new(0.0, 0.0, -10.0), Point3::new(0.0, 0.0, 10.0));
        let raw = RawCurve {
            curve: EdgeCurve::Line,
            bbox: brepkit_math::aabb::Aabb3::from_points([p0, p1]),
            t_range: (0.0, 1.0),
            p_start: p0,
            p_end: p1,
        };
        for (z, apart) in [(4.0, true), (2.0, false), (2.8, false)] {
            let mut topo = Topology::new();
            let a = disc(
                &mut topo,
                Point3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                1.8,
            );
            let b = disc(
                &mut topo,
                Point3::new(0.0, 0.0, z),
                Vec3::new(0.0, 1.0, 0.0),
                1.0,
            );
            assert_eq!(
                exact_runs_disjoint(&topo, a, b, &raw, 1e-7),
                apart,
                "z = {z}"
            );
        }
    }

    /// A strip 0.0005 wide crossed by a line a million long: the run is a
    /// 5e-10 sliver of the line but 5,000 times the tolerance, so the line
    /// meets the face. The same line beside the strip misses it.
    #[test]
    fn a_long_line_crossing_a_narrow_face_meets_it() {
        use brepkit_topology::builder::{make_face_from_wire, make_polygon_wire};

        let mut topo = Topology::new();
        let corners = [(0.0, -1.0), (5e-4, -1.0), (5e-4, 1.0), (0.0, 1.0)]
            .map(|(x, y)| Point3::new(x, y, 0.0));
        let wire = make_polygon_wire(&mut topo, &corners, 1e-7).unwrap();
        let strip = make_face_from_wire(&mut topo, wire).unwrap();
        let along = |y: f64, half: f64| (Point3::new(-half, y, 0.0), Point3::new(half, y, 0.0));
        for (y, half, misses) in [(0.0, 5e5, false), (0.0, 1.0, false), (2.0, 5e5, true)] {
            let (p0, p1) = along(y, half);
            assert_eq!(
                line_misses_plane_face(&topo, strip, p0, p1, 1e-7),
                misses,
                "y = {y}, half length {half}"
            );
        }
    }

    /// A disc bounded by one closed rim of radius 3: every point on the rim
    /// reads on the face's edge, between the rim's chords too, and a point
    /// a hundredth inside does not.
    #[test]
    fn a_point_on_a_closed_rim_reads_on_the_face_edge_between_chords() {
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::edge::{Edge, EdgeCurve as EC};
        use brepkit_topology::face::{Face, FaceSurface as FS};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let up = Vec3::new(0.0, 0.0, 1.0);
        let rim = Circle3D::new(Point3::new(0.0, 0.0, 0.0), up, 3.0).unwrap();
        let mut topo = Topology::new();
        let v = topo.add_vertex(Vertex::new(rim.evaluate(0.0), 1e-7));
        let e = topo.add_edge(Edge::new(v, v, EC::Circle(rim.clone())));
        let w = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap());
        let face = topo.add_face(Face::new(w, vec![], FS::Plane { normal: up, d: 0.0 }));
        let near = 1e-5 * 4.0;
        for k in 0..64 {
            let t = (f64::from(k) + 0.37) * std::f64::consts::TAU / 64.0;
            let p = rim.evaluate(t);
            assert!(point_on_face_edges(&topo, face, p, near), "t {t}: {p:?}");
        }
        assert!(!point_on_face_edges(
            &topo,
            face,
            Point3::new(2.99, 0.0, 0.0),
            near
        ));
    }

    fn hit_at(angle: f64) -> (f64, Point3) {
        (angle, Point3::new(angle.cos(), angle.sin(), 0.0))
    }

    #[test]
    fn inscribed_square_equator_is_coincident() {
        // A 4-segment polygon inscribed in the circle (square equator)
        // yields exactly 4 evenly distributed hits — the bare `len > 4`
        // count missed this, treating the boundary as entry/exit crossings.
        use std::f64::consts::FRAC_PI_2;
        let hits: Vec<_> = (0..4).map(|k| hit_at(k as f64 * FRAC_PI_2)).collect();
        assert!(hits_are_inscribed_polygon(&hits));
    }

    #[test]
    fn inscribed_hexagon_is_coincident() {
        use std::f64::consts::FRAC_PI_3;
        let hits: Vec<_> = (0..6).map(|k| hit_at(k as f64 * FRAC_PI_3)).collect();
        assert!(hits_are_inscribed_polygon(&hits));
    }

    #[test]
    fn entry_exit_pair_is_not_coincident() {
        // Two crossings (genuine entry/exit) must not be mistaken for an
        // inscribed boundary.
        let hits = vec![hit_at(0.3), hit_at(2.9)];
        assert!(!hits_are_inscribed_polygon(&hits));
    }

    #[test]
    fn clustered_hits_are_not_coincident() {
        // Four hits clustered on one side leave a dominant wrap-around gap,
        // far from the even spacing of an inscribed polygon.
        let hits = vec![hit_at(0.1), hit_at(0.2), hit_at(0.3), hit_at(0.4)];
        assert!(!hits_are_inscribed_polygon(&hits));
    }

    #[test]
    fn all_inboth_runs_finds_disjoint_windows() {
        // Open scan: two disjoint runs.
        let inb = [false, true, true, true, false, true, true, false];
        assert_eq!(all_inboth_runs(&inb, false), vec![(1, 3), (5, 6)]);
    }

    #[test]
    fn all_inboth_runs_merges_seam_wrapping_run_once() {
        // Closed: distinct samples 0..6, sample 6 duplicates sample 0.
        // Trues at [5, 0, 1] wrap the seam: ONE run starting at 5, no
        // duplicate (0, 1) prefix emission.
        let inb = [true, true, false, false, false, true, true];
        assert_eq!(all_inboth_runs(&inb, true), vec![(5, 7)]);
    }

    #[test]
    fn all_inboth_runs_wrapping_plus_interior_window() {
        // Closed: a seam-wrapping run AND an interior run must both appear,
        // each exactly once.
        let inb = [true, false, false, true, false, true, true];
        assert_eq!(all_inboth_runs(&inb, true), vec![(3, 3), (5, 6)]);
    }

    #[test]
    fn all_inboth_runs_all_true_is_the_whole_curve() {
        let inb = [true, true, true, true, true];
        assert_eq!(all_inboth_runs(&inb, true), vec![(0, 4)]);
    }

    #[test]
    fn closed_window_trim_lands_on_the_true_boundary() {
        // A square plane face and a wide second extent; a closed circle
        // section crossing the square's bottom edge (y = 0) in one window.
        // The window's transitions must bisect to the TRUE boundary, not the
        // margin-inflated one (adjacent coplanar faces' copies of a shared
        // section must chain at the boundary, not overlap by the margin).
        use brepkit_topology::edge::{Edge, EdgeCurve as EC};
        use brepkit_topology::face::{Face, FaceSurface as FS};
        use brepkit_topology::vertex::Vertex;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        const N: usize = 24;
        let mut topo = Topology::new();
        let mk = |t: &mut Topology, p: Point3| t.add_vertex(Vertex::new(p, 1e-7));
        let corners = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
            Point3::new(10.0, 10.0, 0.0),
            Point3::new(0.0, 10.0, 0.0),
        ];
        let vids: Vec<_> = corners.iter().map(|&p| mk(&mut topo, p)).collect();
        let mut oes = Vec::new();
        for i in 0..4 {
            let e = topo.add_edge(Edge::new(vids[i], vids[(i + 1) % 4], EC::Line));
            oes.push(OrientedEdge::new(e, true));
        }
        let wid = topo.add_wire(Wire::new(oes, true).unwrap());
        let face = topo.add_face(Face::new(
            wid,
            vec![],
            FS::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        let tol = Tolerance::default();
        let surface = topo.face(face).unwrap().surface().clone();
        let ext = FaceExtent::new(&topo, face, &surface, None, tol).unwrap();

        // Circular ellipse r=3 centered (5,-1,0) with u_axis pinned to +x
        // (a raw Circle3D picks its own reference axis, and closed Circles
        // route through seam adoption in production, not this path): inside
        // the square for y in [0, 2], one non-wrapping window.
        let c = brepkit_math::curves::Ellipse3D::new_with_ref(
            Point3::new(5.0, -1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            3.0,
            3.0,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap();
        let p0 = c.evaluate(0.0);
        let raw = RawCurve {
            curve: EdgeCurve::Ellipse(c.clone()),
            bbox: brepkit_math::aabb::Aabb3 {
                min: Point3::new(2.0, -4.0, 0.0),
                max: Point3::new(8.0, 2.0, 0.0),
            },
            t_range: (0.0, std::f64::consts::TAU),
            p_start: p0,
            p_end: p0,
        };
        let inb: Vec<bool> = (0..=N)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = std::f64::consts::TAU * (i as f64) / (N as f64);
                ext.contains(c.evaluate(t))
            })
            .collect();
        assert!(ext.contains(Point3::new(5.0, 0.2, 0.0)));
        assert!(
            ext.contains_strict(Point3::new(5.0, 0.2, 0.0), 0.0),
            "probe point (5,0.2) must be strictly inside the square"
        );
        let mut out = Vec::new();
        let mut junctions = JunctionRegistry::default();
        // Both extents the same square: the second face in a real pair only
        // narrows the window further, which this test doesn't need.
        emit_curve_windows(
            &topo,
            face,
            face,
            &raw,
            &ext,
            &ext,
            &inb,
            N,
            true,
            tol,
            &mut junctions,
            &mut out,
        );
        assert_eq!(out.len(), 1, "one crossing window expected");
        let w = &out[0];
        assert!(
            w.p_start.y().abs() < 1e-6 && w.p_end.y().abs() < 1e-6,
            "window ends must land ON y=0 (no margin overshoot): start_y={} end_y={}",
            w.p_start.y(),
            w.p_end.y()
        );
        assert!(w.p_start.y().abs() < 1e-9 || w.p_end.y().abs() < 1e-9);
    }

    /// A plane cutting a sphere 1e-8 inside tangency, a billion units from
    /// the origin, keeps its circle; only one within 1e-10 of touching is
    /// left out as a graze.
    #[test]
    fn a_far_sphere_cut_a_hair_inside_keeps_its_circle() {
        let center = Point3::new(1e9, 1e9, 0.0);
        let sphere = brepkit_math::surfaces::SphericalSurface::new(center, 1.0).unwrap();
        let analytic = analytic_intersection::AnalyticSurface::Sphere(&sphere);
        let normal = Vec3::new(0.5_f64.sqrt(), -(0.5_f64.sqrt()), 0.0);
        let along = normal.dot(center - Point3::new(0.0, 0.0, 0.0));
        let (a, b) = boxes(
            ([1e9 - 2.0, 1e9 - 2.0, -2.0], [1e9 + 2.0, 1e9 + 2.0, 2.0]),
            ([1e9 - 2.0, 1e9 - 2.0, -2.0], [1e9 + 2.0, 1e9 + 2.0, 2.0]),
        );
        let cut = |depth: f64| {
            plane_analytic_intersection(normal, along - (1.0 - depth), &analytic, &a, &b)
                .unwrap()
                .len()
        };
        assert_eq!(cut(1e-8), 1);
        assert_eq!(cut(1e-11), 0);
    }

    /// A ball sitting in a ring's hole touches its inner equator: a graze,
    /// with no curve to split either face by. A wider ball cuts the tube in
    /// two circles.
    #[test]
    fn a_ball_touching_a_rings_hole_grazes_it() {
        let ring = FaceSurface::Torus(
            brepkit_math::surfaces::ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 3.0, 1.0)
                .unwrap(),
        );
        let (a, b) = boxes(
            ([-4.0, -4.0, -1.0], [4.0, 4.0, 1.0]),
            ([-4.0, -4.0, -4.0], [4.0, 4.0, 4.0]),
        );
        let sections = |radius: f64| {
            let ball = FaceSurface::Sphere(
                brepkit_math::surfaces::SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), radius)
                    .unwrap(),
            );
            compute_raw_curves(&ring, &ball, &a, &b, None, None)
                .unwrap()
                .len()
        };
        assert_eq!(sections(2.0), 0);
        assert_eq!(sections(3.0), 2);
    }

    /// A ball off a ring's axis touching its outer equator grazes it too.
    #[test]
    fn a_ball_touching_a_ring_off_its_axis_grazes_it() {
        let ring = FaceSurface::Torus(
            brepkit_math::surfaces::ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 3.0, 1.0)
                .unwrap(),
        );
        let ball = FaceSurface::Sphere(
            brepkit_math::surfaces::SphericalSurface::new(Point3::new(5.0, 0.0, 0.0), 1.0).unwrap(),
        );
        let (a, b) = boxes(
            ([-4.0, -4.0, -1.0], [4.0, 4.0, 1.0]),
            ([4.0, -1.0, -1.0], [6.0, 1.0, 1.0]),
        );
        assert!(
            compute_raw_curves(&ring, &ball, &a, &b, None, None)
                .unwrap()
                .is_empty()
        );
    }

    /// A flat NURBS sheet at height 0.5 cuts a ball of radius 2 in a circle
    /// of radius √3.75, which the section follows on the ball itself, not
    /// on a faceted stand-in for it.
    #[test]
    fn a_ball_meets_a_nurbs_sheet_on_the_ball() {
        let corner = |x: f64, y: f64| Point3::new(x, y, 0.5);
        let sheet = brepkit_math::nurbs::surface::NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                vec![corner(-2.5, -2.5), corner(-2.5, 2.5)],
                vec![corner(2.5, -2.5), corner(2.5, 2.5)],
            ],
            vec![vec![1.0; 2]; 2],
        )
        .unwrap();
        let ball = FaceSurface::Sphere(
            brepkit_math::surfaces::SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 2.0).unwrap(),
        );
        let raw = analytic_nurbs_intersection(&ball, None, &sheet).unwrap();
        assert!(!raw.is_empty());
        let mut far = 0.0_f64;
        for curve in &raw {
            let EdgeCurve::NurbsCurve(c) = &curve.curve else {
                unreachable!("a marched section is a NURBS curve")
            };
            let (t0, t1) = c.domain();
            for i in 0..=400 {
                let p = c.evaluate(t0 + (t1 - t0) * f64::from(i) / 400.0);
                let on_ball = ((p - Point3::new(0.0, 0.0, 0.0)).length() - 2.0).abs();
                far = far.max(on_ball).max((p.z() - 0.5).abs());
            }
        }
        assert!(far < 1e-5, "section strays {far:.2e} off the ball");
    }
    /// A plane touching a NURBS bowl at its vertex grazes it: the touching
    /// point splits neither face.
    #[test]
    fn a_plane_touching_a_nurbs_bowl_at_a_point_grazes_it() {
        let row = |x: f64, z: [f64; 3]| {
            vec![
                Point3::new(x, -1.0, z[0]),
                Point3::new(x, 0.0, z[1]),
                Point3::new(x, 1.0, z[2]),
            ]
        };
        let bowl = brepkit_math::nurbs::surface::NurbsSurface::new(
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
        let raw = plane_nurbs_intersection(Vec3::new(0.0, 0.0, 1.0), 0.0, &bowl).unwrap();
        assert!(raw.is_empty());
    }

    /// A plane touching a NURBS trough along its floor grazes it as well:
    /// the section the surface lies on splits neither face.
    #[test]
    fn a_plane_touching_a_nurbs_trough_along_a_line_grazes_it() {
        let row = |x: f64, z: f64| vec![Point3::new(x, -1.0, z), Point3::new(x, 1.0, z)];
        let trough = brepkit_math::nurbs::surface::NurbsSurface::new(
            2,
            1,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![row(-1.0, 1.0), row(0.0, -1.0), row(1.0, 1.0)],
            vec![vec![1.0; 2]; 3],
        )
        .unwrap();
        let raw = plane_nurbs_intersection(Vec3::new(0.0, 0.0, 1.0), 0.0, &trough).unwrap();
        assert!(raw.is_empty());
    }

    /// A sheet `z = (x − a)³(x − b)` crossing `z = 0` along `x = a` with its
    /// normal along the plane's and along `x = b` 0.0008 away splits along
    /// both: the side test's probes start close enough not to reach past
    /// `x = b`.
    #[test]
    fn a_plane_crossing_a_nurbs_sheet_flat_beside_another_crossing_splits_it_twice() {
        // Round a node of the 32-sample grid, so that the grid sees both.
        let (a, b) = (15.0 / 31.0 - 0.0004, 15.0 / 31.0 + 0.0004);
        let power = [
            a * a * a * b,
            -a * a * (a + 3.0 * b),
            3.0 * a * (a + b),
            -(3.0 * a + b),
            1.0,
        ];
        // The quartic's Bernstein coefficients.
        let choose =
            |n: u32, k: u32| (0..k).fold(1.0, |c, m| c * f64::from(n - m) / f64::from(m + 1));
        let rows = (0..=4_u32)
            .map(|i| {
                let z: f64 = (0..=i)
                    .map(|k| choose(i, k) / choose(4, k) * power[k as usize])
                    .sum();
                let x = f64::from(i) / 4.0;
                vec![Point3::new(x, -1.0, z), Point3::new(x, 1.0, z)]
            })
            .collect();
        let sheet = brepkit_math::nurbs::surface::NurbsSurface::new(
            4,
            1,
            [vec![0.0; 5], vec![1.0; 5]].concat(),
            vec![0.0, 0.0, 1.0, 1.0],
            rows,
            vec![vec![1.0; 2]; 5],
        )
        .unwrap();
        let raw = plane_nurbs_intersection(Vec3::new(0.0, 0.0, 1.0), 0.0, &sheet).unwrap();
        assert_eq!(raw.len(), 2);
    }

    /// A sheet stretched a thousandfold along `x`, `z = (u − a)(u − b)` with
    /// `x = 1000u`, crosses `z = 0` along two lines 8e-7 apart in `u`, where
    /// it lies within 1e-9 of flat: no probe of the side test reaches past
    /// the other line, and the sheet splits along both.
    #[test]
    fn a_plane_crossing_a_nearly_flat_nurbs_sheet_twice_close_by_splits_it_twice() {
        // Round a node of the 32-sample grid, so that the grid sees both.
        let (a, b) = (15.0 / 31.0 - 4e-7, 15.0 / 31.0 + 4e-7);
        let heights = [a * b, 0.5f64.madd(-(a + b), a * b), 1.0 - (a + b) + a * b];
        let rows = heights
            .iter()
            .zip([0.0, 500.0, 1000.0])
            .map(|(&z, x)| vec![Point3::new(x, -1.0, z), Point3::new(x, 1.0, z)])
            .collect();
        let sheet = brepkit_math::nurbs::surface::NurbsSurface::new(
            2,
            1,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            rows,
            vec![vec![1.0; 2]; 3],
        )
        .unwrap();
        let raw = plane_nurbs_intersection(Vec3::new(0.0, 0.0, 1.0), 0.0, &sheet).unwrap();
        assert_eq!(raw.len(), 2);
    }

    /// Across a closed direction's seam, the side test's gap to another
    /// curve of the section is measured the shorter way round, passing over
    /// a curve's own copy across the seam but not a close neighbour.
    #[test]
    fn the_gap_to_another_curve_runs_round_a_closed_seam() {
        use nurbs_isect::{IntersectionCurve as IC, IntersectionPoint as IP};
        // Two lines of the section on either side of a seam at `u = 0`, at
        // `u = 0.9996` and `u = 0.0004`.
        let line = |u: f64| {
            let points: Vec<_> = [0.2, 0.5, 0.8]
                .map(|v| IP {
                    point: Point3::new(u, v, 0.0),
                    param1: (u, v),
                    param2: (0.0, 0.0),
                })
                .to_vec();
            IC {
                curve: brepkit_math::nurbs::curve::NurbsCurve::new(
                    1,
                    vec![0.0, 0.0, 1.0, 1.0],
                    vec![points[0].point, points[2].point],
                    vec![1.0, 1.0],
                )
                .unwrap(),
                points,
            }
        };
        let curves = [line(0.9996), line(0.0004)];
        let round = gap_to_others(
            &curves,
            0,
            (0.9996, 0.5),
            ((0.0, 1.0), (0.0, 1.0)),
            (true, false),
        );
        let open = gap_to_others(
            &curves,
            0,
            (0.9996, 0.5),
            ((0.0, 1.0), (0.0, 1.0)),
            (false, false),
        );
        assert!((round - 0.0008).abs() < 1e-12, "{round}");
        assert!((open - 0.9992).abs() < 1e-12, "{open}");
        // A line along the seam comes back at `u = 1` as well as `u = 0`,
        // and that copy is no neighbour; lines 8e-10 apart are, astride the
        // seam or on an open surface.
        let copy = [line(0.0), line(1.0)];
        let gap = gap_to_others(
            &copy,
            0,
            (0.0, 0.5),
            ((0.0, 1.0), (0.0, 1.0)),
            (true, false),
        );
        assert!(gap.is_infinite(), "{gap}");
        let astride = [line(4e-10), line(1.0 - 4e-10)];
        let gap = gap_to_others(
            &astride,
            0,
            (4e-10, 0.5),
            ((0.0, 1.0), (0.0, 1.0)),
            (true, false),
        );
        assert!((gap - 8e-10).abs() < 1e-15, "{gap}");
        let close = [line(0.5), line(0.5 + 8e-10)];
        let gap = gap_to_others(
            &close,
            0,
            (0.5, 0.5),
            ((0.0, 1.0), (0.0, 1.0)),
            (false, false),
        );
        assert!((gap - 8e-10).abs() < 1e-15, "{gap}");
    }

    /// A flat NURBS sheet at `z = 0` touches the NURBS bowl `z = x² + y²`
    /// only at its lowest point, which splits neither face.
    #[test]
    fn a_flat_nurbs_sheet_touching_a_nurbs_bowl_at_a_point_grazes_it() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        // `(2u − 1)²` has Bernstein coefficients 1, −1, 1.
        let fall = [1.0, -1.0, 1.0];
        let bowl = NurbsSurface::new(
            2,
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            (0..3)
                .map(|i| {
                    (0..3)
                        .map(|j| {
                            let at = |k: usize| f64::from(u8::try_from(k).unwrap()) - 1.0;
                            Point3::new(at(i), at(j), fall[i] + fall[j])
                        })
                        .collect()
                })
                .collect(),
            vec![vec![1.0; 3]; 3],
        )
        .unwrap();
        let at = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let sheet = NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                vec![at(-2.0, -2.0), at(-2.0, 2.0)],
                vec![at(2.0, -2.0), at(2.0, 2.0)],
            ],
            vec![vec![1.0; 2]; 2],
        )
        .unwrap();
        let raw = nurbs_nurbs_intersection(&sheet, &bowl).unwrap();
        assert!(raw.is_empty(), "{} curves", raw.len());
    }

    /// A plane crossing a NURBS sheet where the sheet's normal lies along
    /// its own, as `z = x³` and `z = x⁷` cross `z = 0` along `x = 0`, still
    /// splits it; across `x⁷` the sheet stays within rounding of the plane
    /// a thousandth of the way.
    #[test]
    fn a_plane_crossing_a_nurbs_sheet_where_it_lies_flat_splits_it() {
        for power in [3_u32, 7] {
            // `(2u − 1)ⁿ` has Bernstein coefficients `(−1)ⁿ⁻ᵏ`.
            let rows = (0..=power)
                .map(|k| {
                    let x = 2.0f64.madd(f64::from(k) / f64::from(power), -1.0);
                    let z = if (power - k) % 2 == 0 { 1.0 } else { -1.0 };
                    vec![Point3::new(x, -1.0, z), Point3::new(x, 1.0, z)]
                })
                .collect::<Vec<_>>();
            let order = rows.len();
            let sheet = brepkit_math::nurbs::surface::NurbsSurface::new(
                order - 1,
                1,
                [vec![0.0; order], vec![1.0; order]].concat(),
                vec![0.0, 0.0, 1.0, 1.0],
                rows,
                vec![vec![1.0; 2]; order],
            )
            .unwrap();
            let raw = plane_nurbs_intersection(Vec3::new(0.0, 0.0, 1.0), 0.0, &sheet).unwrap();
            assert_eq!(raw.len(), 1, "x^{power}");
        }
    }

    /// A plane holding one edge of a NURBS sheet that lies on its negative
    /// side meets the sheet only along that edge, which already bounds the
    /// face: no section.
    #[test]
    fn a_plane_holding_a_nurbs_faces_edge_adds_no_section() {
        let at = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let sheet = brepkit_math::nurbs::surface::NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                vec![at(-1.0, 0.0), at(-1.0, 1.0)],
                vec![at(0.0, 0.0), at(0.0, 1.0)],
            ],
            vec![vec![1.0; 2]; 2],
        )
        .unwrap();
        let raw = plane_nurbs_intersection(Vec3::new(1.0, 0.0, 0.0), 0.0, &sheet).unwrap();
        assert!(raw.is_empty());
    }

    /// The torus of radii 4 and 1.5 about the `z` axis.
    fn ring_torus() -> brepkit_math::surfaces::ToroidalSurface {
        brepkit_math::surfaces::ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 4.0, 1.5).unwrap()
    }

    /// A band of the ring torus round its axis between the latitudes at tube
    /// angles 0.05 and 2pi - 0.05, seamed along the meridian at `u = 0`
    /// through the inner equator. It leaves out 0.1 of the tube round the
    /// outer equator, less than the largest step its outline's samples take.
    fn band_short_of_the_outer_equator(topo: &mut Topology) -> FaceId {
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let torus = ring_torus();
        let z = Vec3::new(0.0, 0.0, 1.0);
        let (v0, v1) = (0.05, std::f64::consts::TAU - 0.05);
        let latitude = |v: f64| {
            Circle3D::new(
                Point3::new(0.0, 0.0, 1.5 * v.sin()),
                z,
                1.5f64.madd(v.cos(), 4.0),
            )
            .unwrap()
        };
        let (a, b) = (
            topo.add_vertex(Vertex::new(torus.evaluate(0.0, v0), 1e-7)),
            topo.add_vertex(Vertex::new(torus.evaluate(0.0, v1), 1e-7)),
        );
        let low = topo.add_edge(Edge::new(a, a, EdgeCurve::Circle(latitude(v0))));
        let high = topo.add_edge(Edge::new(b, b, EdgeCurve::Circle(latitude(v1))));
        // Counterclockwise about -y, the meridian at u = 0 runs up the tube.
        let meridian =
            Circle3D::new(Point3::new(4.0, 0.0, 0.0), Vec3::new(0.0, -1.0, 0.0), 1.5).unwrap();
        let seam = topo.add_edge(Edge::new(a, b, EdgeCurve::Circle(meridian)));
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
        topo.add_face(Face::new(wire, vec![], FaceSurface::Torus(torus)))
    }

    /// The ring torus's upper half tube clipped to `x <= 3`: the outer
    /// equator's arc through `u = pi`, the plane `x = 3`'s section over the
    /// top of the tube, and with `hole` the inner equator whole. It runs round
    /// every azimuth, and near `u = 0` its tube angles stop at the section.
    fn upper_tube_clipped_to_x_3(topo: &mut Topology, hole: bool) -> FaceId {
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let torus = ring_torus();
        let z = Vec3::new(0.0, 0.0, 1.0);
        let top = (-2.0_f64 / 3.0).acos();
        let point = |v: f64, side: f64| {
            let rho = 1.5f64.madd(v.cos(), 4.0);
            Point3::new(
                3.0,
                side * rho.madd(rho, -9.0).max(0.0).sqrt(),
                1.5 * v.sin(),
            )
        };
        let mut over: Vec<Point3> = (0..=24)
            .map(|k| {
                point(
                    top * (1.0 - (std::f64::consts::FRAC_PI_2 * f64::from(k) / 24.0).cos()),
                    -1.0,
                )
            })
            .collect();
        over.extend((0..24).rev().map(|k| {
            point(
                top * (1.0 - (std::f64::consts::FRAC_PI_2 * f64::from(k) / 24.0).cos()),
                1.0,
            )
        }));
        let (a, b) = (over[0], over[over.len() - 1]);
        let (va, vb) = (
            topo.add_vertex(Vertex::new(a, 1e-7)),
            topo.add_vertex(Vertex::new(b, 1e-7)),
        );
        let equator = Circle3D::new(Point3::new(0.0, 0.0, 0.0), z, 5.5).unwrap();
        // Counterclockwise from b to a runs round through u = pi.
        let arc = topo.add_edge(Edge::new(vb, va, EdgeCurve::Circle(equator)));
        let section = topo.add_edge(Edge::new(
            va,
            vb,
            EdgeCurve::NurbsCurve(brepkit_math::nurbs::fitting::interpolate(&over, 3).unwrap()),
        ));
        let outer = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(arc, true),
                    OrientedEdge::new(section, true),
                ],
                true,
            )
            .unwrap(),
        );
        let holes = if hole {
            let inner = Circle3D::new(Point3::new(0.0, 0.0, 0.0), z, 2.5).unwrap();
            let vi = topo.add_vertex(Vertex::new(Point3::new(2.5, 0.0, 0.0), 1e-7));
            let edge = topo.add_edge(Edge::new(vi, vi, EdgeCurve::Circle(inner)));
            vec![topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, false)], true).unwrap())]
        } else {
            vec![]
        };
        topo.add_face(Face::new(outer, holes, FaceSurface::Torus(torus)))
    }

    /// A face of the ring torus bounded by splines through `curves`' points,
    /// each spline running on from the last one's end.
    fn torus_face_by_splines(topo: &mut Topology, curves: &[Vec<Point3>]) -> FaceId {
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let starts: Vec<_> = curves
            .iter()
            .map(|c| topo.add_vertex(Vertex::new(c[0], 1e-7)))
            .collect();
        let mut edges = Vec::new();
        for (i, points) in curves.iter().enumerate() {
            let spline = brepkit_math::nurbs::fitting::interpolate(points, 3).unwrap();
            let end = starts[(i + 1) % starts.len()];
            edges.push(OrientedEdge::new(
                topo.add_edge(Edge::new(starts[i], end, EdgeCurve::NurbsCurve(spline))),
                true,
            ));
        }
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        topo.add_face(Face::new(wire, vec![], FaceSurface::Torus(ring_torus())))
    }

    /// The patch of the ring torus beyond the plane `x = 5`, round the outer
    /// equator at `u = 0`: its rim, the plane's section, in two halves from
    /// `(u, v) = (0.43, 0)` over `v > 0` to `(-0.43, 0)` and back, the way
    /// round that keeps the patch on the left, or the other way.
    fn patch_beyond_x_5(topo: &mut Topology, left: bool) -> FaceId {
        let torus = ring_torus();
        let top = (2.0_f64 / 3.0).acos();
        let at = |theta: f64| {
            let v = top * theta.sin();
            let u = (5.0 / 1.5f64.madd(v.cos(), 4.0)).min(1.0).acos();
            torus.evaluate(if theta.cos() >= 0.0 { u } else { -u }, v)
        };
        let half = |from: f64| -> Vec<Point3> {
            (0..=32)
                .map(|k| at(std::f64::consts::PI.madd(f64::from(k) / 32.0, from)))
                .collect()
        };
        let (first, second) = (half(0.0), half(std::f64::consts::PI));
        if left {
            torus_face_by_splines(topo, &[first, second])
        } else {
            let back = |c: Vec<Point3>| c.into_iter().rev().collect::<Vec<_>>();
            torus_face_by_splines(topo, &[back(second), back(first)])
        }
    }

    /// Points just inside the patch's rim, between the samples its polygon
    /// joins by chords, stay on it: the polygon's slack covers their sag.
    #[test]
    fn a_point_just_inside_a_curved_torus_rim_is_on_its_patch() {
        let torus = ring_torus();
        let mut topo = Topology::new();
        let face = patch_beyond_x_5(&mut topo, true);
        let patch = torus_patch_loops(&topo, face, false, Tolerance::new()).unwrap();
        let tight = TorusPatch {
            loops: crate::classifier::FaceLoops2d::new(&topo, face).unwrap(),
            slack: 0.0,
        };
        let mut missed = 0;
        for oe in topo
            .wire(topo.face(face).unwrap().outer_wire())
            .unwrap()
            .edges()
        {
            let edge = topo.edge(oe.edge()).unwrap();
            let (sp, ep) = (
                topo.vertex(edge.start()).unwrap().point(),
                topo.vertex(edge.end()).unwrap().point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            for k in 0..16 {
                let t = (t1 - t0).madd((f64::from(k) + 0.5) / 16.0, t0);
                let (u, v) = torus.project_point(edge.curve().evaluate_with_endpoints(t, sp, ep));
                let inward = 1e-4 / u.hypot(v);
                let p = torus.evaluate(u * (1.0 - inward), v * (1.0 - inward));
                assert!(on_torus_patch(Some(&patch), p), "({u}, {v}) moved in");
                if !on_torus_patch(Some(&tight), p) {
                    missed += 1;
                }
            }
        }
        assert!(missed > 0, "no point lies between the polygon and its rim");
    }

    /// The same patch bounded the other way round is the rest of the torus,
    /// which the polygon does not read: the face keeps its box.
    #[test]
    fn a_torus_patch_bounded_clockwise_keeps_its_box() {
        let mut topo = Topology::new();
        let face = patch_beyond_x_5(&mut topo, false);
        assert!(torus_patch_loops(&topo, face, false, Tolerance::new()).is_none());
        let left = patch_beyond_x_5(&mut topo, true);
        assert!(torus_patch_loops(&topo, left, false, Tolerance::new()).is_some());
    }

    /// The patch round the outer equator spans the short arc of the tube its
    /// rim lies on. The rest of the torus has the same rim and spans the tube.
    #[test]
    fn the_rest_of_a_torus_round_its_equator_spans_the_tube() {
        let surface = FaceSurface::Torus(ring_torus());
        let top = (2.0_f64 / 3.0).acos();
        let mut topo = Topology::new();
        let patch = patch_beyond_x_5(&mut topo, true);
        let (lo, hi) = face_v_range(&topo, patch, &surface).unwrap();
        assert!(
            (lo + top).abs() < 0.02 && (hi - top).abs() < 0.02,
            "{lo}..{hi}"
        );
        let rest = patch_beyond_x_5(&mut topo, false);
        let (lo, hi) = face_v_range(&topo, rest, &surface).unwrap();
        assert!(lo < 0.1 && hi > std::f64::consts::TAU - 0.1, "{lo}..{hi}");
    }

    /// A patch across the tube's zero whose upper side waves: its range
    /// holds every crest, also those between coarse samples of the side.
    #[test]
    fn a_waving_side_of_a_torus_patch_is_within_its_range() {
        use std::f64::consts::TAU;
        let torus = ring_torus();
        let top = |u: f64| 0.4 + 0.2 * (TAU * 8.0 * u).sin();
        let side = |from: (f64, f64), to: (f64, f64), waves: bool| -> Vec<Point3> {
            (0..=256)
                .map(|k| {
                    let s = f64::from(k) / 256.0;
                    let (u, v) = (from.0 + (to.0 - from.0) * s, from.1 + (to.1 - from.1) * s);
                    torus.evaluate(u, if waves { top(u) } else { v })
                })
                .collect()
        };
        let corners = [(0.0, -0.4), (1.0, -0.4), (1.0, top(1.0)), (0.0, top(0.0))];
        let sides: Vec<_> = (0..4)
            .map(|k| side(corners[k], corners[(k + 1) % 4], k == 2))
            .collect();
        let mut topo = Topology::new();
        let face = torus_face_by_splines(&mut topo, &sides);
        let (lo, hi) = face_v_range(&topo, face, &FaceSurface::Torus(torus)).unwrap();
        assert!(lo <= -0.4 && hi >= 0.6 && hi - lo < 1.1, "{lo}..{hi}");
    }

    /// A strip winding twice round the axis, `0.1 u <= v <= 0.1 u + 0.1` for
    /// `u` from 0 to `4 pi`, turns round neither angle, but spans two turns of
    /// `u`: the polygon does not read it, and the face keeps its box.
    #[test]
    fn a_torus_strip_spanning_two_turns_keeps_its_box() {
        let torus = ring_torus();
        let four_pi = 2.0 * std::f64::consts::TAU;
        let helix = |lift: f64, back: bool| -> Vec<Point3> {
            let mut points: Vec<Point3> = (0..=128)
                .map(|k| {
                    let u = four_pi * f64::from(k) / 128.0;
                    torus.evaluate(u, 0.1f64.madd(u, lift))
                })
                .collect();
            if back {
                points.reverse();
            }
            points
        };
        let rung = |u: f64, up: bool| -> Vec<Point3> {
            (0..=4)
                .map(|k| {
                    let s = f64::from(k) / 4.0;
                    let s = if up { s } else { 1.0 - s };
                    torus.evaluate(u, 0.1f64.madd(u, 0.1 * s))
                })
                .collect()
        };
        let mut topo = Topology::new();
        let face = torus_face_by_splines(
            &mut topo,
            &[
                helix(0.0, false),
                rung(four_pi, true),
                helix(0.1, true),
                rung(0.0, false),
            ],
        );
        assert!(torus_patch_loops(&topo, face, false, Tolerance::new()).is_none());
    }

    /// The upper tube clipped to `x <= 3` runs round the axis, and with its
    /// hole has a hole: neither is a patch its wires' polygon reads, and a
    /// point on the upper tube at `u = pi` stays on it.
    #[test]
    fn a_torus_face_round_the_axis_or_with_a_hole_keeps_its_box() {
        let torus = ring_torus();
        for hole in [false, true] {
            let mut topo = Topology::new();
            let face = upper_tube_clipped_to_x_3(&mut topo, hole);
            let loops = torus_patch_loops(&topo, face, false, Tolerance::new());
            assert!(
                on_torus_patch(loops.as_ref(), torus.evaluate(std::f64::consts::PI, 1.5)),
                "hole {hole}"
            );
        }
    }

    /// A band that leaves out 0.1 of the tube, less than its samples' largest
    /// step, keeps that sliver out of its extent: only a whole meridian in
    /// the outline says the face holds the whole tube.
    #[test]
    fn a_band_short_of_a_sliver_of_the_tube_keeps_it_out_of_its_extent() {
        let mut topo = Topology::new();
        let face = band_short_of_the_outer_equator(&mut topo);
        let surface = FaceSurface::Torus(ring_torus());
        let extent = FaceExtent::new(
            &topo,
            face,
            &surface,
            face_v_range(&topo, face, &surface),
            Tolerance::new(),
        )
        .unwrap();
        let torus = ring_torus();
        assert!(!extent.contains(torus.evaluate(0.3, 0.0)));
        assert!(extent.contains(torus.evaluate(0.3, std::f64::consts::PI)));
    }

    /// The same band read in its own angles holds the tube between its
    /// latitudes along its seam, and not the sliver round the outer equator.
    #[test]
    fn a_band_short_of_a_sliver_of_the_tube_reads_it_off_the_band() {
        let mut topo = Topology::new();
        let face = band_short_of_the_outer_equator(&mut topo);
        let torus = ring_torus();
        let region = TorusRegion::of(&topo, face).unwrap();
        assert!(!region.holds(torus.evaluate(0.3, 0.0), 1e-6));
        assert!(region.holds(torus.evaluate(0.3, std::f64::consts::PI), 1e-6));
    }

    /// A patch bounded by a plane's section is no band: read as one, by the
    /// tube angles and azimuths its outline spans, it held the outer upper
    /// tube beyond `x = 3`, which its box rejects.
    #[test]
    fn an_upper_tube_clipped_by_a_plane_reads_as_no_band() {
        let torus = ring_torus();
        for hole in [false, true] {
            let mut topo = Topology::new();
            let face = upper_tube_clipped_to_x_3(&mut topo, hole);
            let off = torus.evaluate(0.0, 0.3);
            assert!(
                TorusRegion::of(&topo, face).is_none_or(|region| !region.holds(off, 1e-6)),
                "with the hole {hole}"
            );
        }
    }

    /// The ring torus's upper tube over `0 <= u <= pi` with the part beyond
    /// the plane `x = 3` cut off: the outer equator's arc from the section to
    /// `u = pi`, the meridian there over the top, the inner equator's arc
    /// back to `u = 0`, the meridian there down to the section, and the
    /// section. Its samples leave out the tube's lower half and the half turn
    /// `y < 0`, but those two arcs do not bound it: the outer upper tube at
    /// `u = 0.3` lies beyond the section, off the face.
    #[test]
    fn a_patch_cut_by_a_plane_reads_as_no_band_where_its_angles_resolve() {
        use brepkit_math::curves::Circle3D;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let torus = ring_torus();
        let z = Vec3::new(0.0, 0.0, 1.0);
        let y = Vec3::new(0.0, 1.0, 0.0);
        let top = (-2.0_f64 / 3.0).acos();
        let section: Vec<Point3> = (0..=24)
            .map(|k| {
                let v = top * (std::f64::consts::FRAC_PI_2 * f64::from(k) / 24.0).cos();
                let rho = 1.5f64.madd(v.cos(), 4.0);
                Point3::new(3.0, rho.madd(rho, -9.0).max(0.0).sqrt(), 1.5 * v.sin())
            })
            .collect();
        let pi = std::f64::consts::PI;
        let mut topo = Topology::new();
        let mut vertex = |p: Point3| topo.add_vertex(Vertex::new(p, 1e-7));
        let (t, b) = (vertex(section[0]), vertex(section[24]));
        let (c, d, e) = (
            vertex(torus.evaluate(pi, 0.0)),
            vertex(torus.evaluate(pi, pi)),
            vertex(torus.evaluate(0.0, pi)),
        );
        let circle = |centre: Point3, normal: Vec3, radius: f64| {
            EdgeCurve::Circle(Circle3D::new(centre, normal, radius).unwrap())
        };
        let origin = Point3::new(0.0, 0.0, 0.0);
        let edges = [
            (Edge::new(b, c, circle(origin, z, 5.5)), true),
            (
                Edge::new(c, d, circle(Point3::new(-4.0, 0.0, 0.0), y, 1.5)),
                true,
            ),
            (Edge::new(e, d, circle(origin, z, 2.5)), false),
            (
                Edge::new(t, e, circle(Point3::new(4.0, 0.0, 0.0), -y, 1.5)),
                false,
            ),
            (
                Edge::new(
                    t,
                    b,
                    EdgeCurve::NurbsCurve(
                        brepkit_math::nurbs::fitting::interpolate(&section, 3).unwrap(),
                    ),
                ),
                true,
            ),
        ];
        let used: Vec<OrientedEdge> = edges
            .into_iter()
            .map(|(edge, forward)| OrientedEdge::new(topo.add_edge(edge), forward))
            .collect();
        let wire = topo.add_wire(Wire::new(used, true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Torus(torus.clone())));
        let off = torus.evaluate(0.3, 0.3);
        assert!(off.x() > 3.0);
        assert!(TorusRegion::of(&topo, face).is_none_or(|region| !region.holds(off, 1e-6)));
    }

    /// A face left in the arena by an earlier result can share an edge of an
    /// operand's face and lie on the partner's surface. It splits nothing in
    /// this boolean, so it must not stand for a same-domain neighbour.
    #[test]
    fn a_stray_face_on_the_partners_plane_is_no_neighbour() {
        use brepkit_topology::edge::{Edge, EdgeId};
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let mut topo = Topology::new();
        let p = |x: f64, y: f64, z: f64| Point3::new(x, y, z);
        let square = |topo: &mut Topology, corners: [Point3; 4], shared: Option<EdgeId>| {
            let vs: Vec<_> = corners
                .iter()
                .map(|&c| topo.add_vertex(Vertex::new(c, 1e-7)))
                .collect();
            let mut edges = Vec::new();
            for k in 0..4 {
                let e = match shared {
                    Some(edge) if k == 0 => edge,
                    _ => topo.add_edge(Edge::new(vs[k], vs[(k + 1) % 4], EdgeCurve::Line)),
                };
                edges.push(OrientedEdge::new(e, true));
            }
            let first = edges[0].edge();
            let wire = topo.add_wire(Wire::new(edges, true).unwrap());
            (wire, first)
        };
        // The operand's face, in the plane x = 0, with its edge along y.
        let (wire, rim) = square(
            &mut topo,
            [
                p(0.0, 0.0, 0.0),
                p(0.0, 1.0, 0.0),
                p(0.0, 1.0, 1.0),
                p(0.0, 0.0, 1.0),
            ],
            None,
        );
        let x = Vec3::new(1.0, 0.0, 0.0);
        let face = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane { normal: x, d: 0.0 },
        ));
        // The partner's face in z = 0, clear of the edge.
        let z = Vec3::new(0.0, 0.0, 1.0);
        let (wire, _) = square(
            &mut topo,
            [
                p(1.0, 0.0, 0.0),
                p(2.0, 0.0, 0.0),
                p(2.0, 1.0, 0.0),
                p(1.0, 1.0, 0.0),
            ],
            None,
        );
        let other = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane { normal: z, d: 0.0 },
        ));
        // A stray face in z = 0 on the operand's edge.
        let (wire, _) = square(
            &mut topo,
            [
                p(0.0, 0.0, 0.0),
                p(0.0, 1.0, 0.0),
                p(-1.0, 1.0, 0.0),
                p(-1.0, 0.0, 0.0),
            ],
            Some(rim),
        );
        let stray = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane { normal: z, d: 0.0 },
        ));
        let at = p(0.0, 0.5, 0.0);
        let tol = Tolerance::new();
        assert!(edge_beside_same_domain(
            &topo, face, other, at, 1e-6, tol, None
        ));
        let operands: std::collections::HashSet<FaceId> = [face, other].into_iter().collect();
        assert!(!edge_beside_same_domain(
            &topo,
            face,
            other,
            at,
            1e-6,
            tol,
            Some(&operands)
        ));
        let with_stray: std::collections::HashSet<FaceId> =
            [face, other, stray].into_iter().collect();
        assert!(edge_beside_same_domain(
            &topo,
            face,
            other,
            at,
            1e-6,
            tol,
            Some(&with_stray)
        ));
    }

    /// The strict gate's depth is a distance on any ball: a point 9e-5 above
    /// the rim of a radius 10 ball's cap lies clear of a depth of 1e-5, and
    /// one 5e-6 above it does not.
    #[test]
    fn a_large_balls_rim_is_kept_clear_by_a_distance() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::SphericalSurface;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};
        let tol = Tolerance::default();
        let mut topo = Topology::default();
        let rim = Circle3D::new(Point3::new(0.0, 0.0, 6.0), Vec3::new(0.0, 0.0, 1.0), 8.0).unwrap();
        let v0 = topo.add_vertex(Vertex::new(Point3::new(8.0, 0.0, 6.0), 1e-7));
        let edge = topo.add_edge(Edge::new(v0, v0, EdgeCurve::Circle(rim)));
        let surface =
            FaceSurface::Sphere(SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), 10.0).unwrap());
        let cap = |topo: &mut Topology, forward: bool| {
            let wire =
                topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, forward)], true).unwrap());
            topo.add_face(Face::new(wire, vec![], surface.clone()))
        };
        let above = |rise: f64| {
            let z = 6.0 + rise;
            let r = (100.0 - z * z).sqrt();
            Point3::new(r * 0.6, r * 0.8, z)
        };
        let mut checked = false;
        for forward in [true, false] {
            let face = cap(&mut topo, forward);
            let range = face_v_range(&topo, face, &surface);
            let extent = FaceExtent::new(&topo, face, &surface, range, tol).unwrap();
            if !extent.contains_strict(above(3.0), 0.0) {
                continue;
            }
            checked = true;
            assert!(extent.contains_strict(above(9e-5), 1e-5));
            assert!(!extent.contains_strict(above(5e-6), 1e-5));
        }
        assert!(checked, "neither cap holds the pole");
    }

    /// A section along the first half of a straight spline from the origin
    /// to `(20, 0, 0)`, its parameter span `(0, 0.5)`, and boundary edges of
    /// one face of the pair crossing the other face at points on the spline.
    /// Points at either end of the section, within `ADOPT_MAX` of an end, and
    /// on the spline past the section's end are none of its crossings. Of two
    /// crossings inside it, both off its middle by more than a twentieth of
    /// its span, the one nearer the middle is taken, and the two halves it
    /// leaves are each longer than `ADOPT_MAX`.
    #[test]
    fn a_crossing_anywhere_inside_a_section_splits_it_and_none_at_its_ends() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_topology::test_utils::make_unit_square_face;

        let mut topo = Topology::new();
        let fa = make_unit_square_face(&mut topo);
        let fb = make_unit_square_face(&mut topo);
        let wire = topo.face(fa).unwrap().outer_wire();
        let edge = topo.wire(wire).unwrap().edges()[0].edge();
        let along = |x: f64| Point3::new(x, 0.0, 0.0);
        let spline = NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![along(0.0), along(20.0)],
            vec![1.0, 1.0],
        )
        .unwrap();
        let raw = RawCurve {
            curve: EdgeCurve::NurbsCurve(spline),
            bbox: Aabb3::from_points([along(0.0), along(10.0)]),
            t_range: (0.0, 0.5),
            p_start: along(0.0),
            p_end: along(10.0),
        };
        let near_end = 0.5 * JunctionRegistry::ADOPT_MAX;
        let mut arena = GfaArena::new();
        let cross_at = |topo: &mut Topology, arena: &mut GfaArena, x: f64| {
            let v = topo.add_vertex(Vertex::new(along(x), 1e-7));
            arena.interference.ef.push(crate::ds::Interference::EF {
                edge,
                face: fb,
                new_vertex: Some(v),
                parameter: None,
                run: None,
            });
        };
        for x in [0.0, near_end, 10.0 - near_end, 10.0, 15.0] {
            cross_at(&mut topo, &mut arena, x);
        }
        assert_eq!(
            crossing_inside_section(&topo, &arena, fa, fb, &raw),
            None,
            "a point at, by or past an end of the section is taken"
        );
        for x in [2.0, 7.4] {
            cross_at(&mut topo, &mut arena, x);
        }
        let (t, p) = crossing_inside_section(&topo, &arena, fa, fb, &raw)
            .expect("a crossing inside the section");
        assert!((t - 0.37).abs() < 1e-9, "the crossing taken lies at {t}");
        assert!((p - along(7.4)).length() < 1e-12);
        assert!(
            (p - raw.p_start).length() > JunctionRegistry::ADOPT_MAX
                && (raw.p_end - p).length() > JunctionRegistry::ADOPT_MAX
                && t - raw.t_range.0 > 0.0
                && raw.t_range.1 - t > 0.0,
            "a half of the section at {t} has no length"
        );
    }

    /// A section along y = x^2 / 1000 that grazes into the corner at the
    /// origin, where a side of one face crosses a side of the other, the
    /// trim having stopped it at x = 1. Its end there runs on to the corner,
    /// but not where the section's next piece starts from it.
    #[test]
    fn a_grazing_end_runs_on_to_its_corner_unless_the_next_piece_starts_there() {
        let mut topo = Topology::new();
        let mut arena = GfaArena::new();
        let tol = Tolerance::new();
        let square = |topo: &mut Topology, corners: [(f64, f64); 4]| {
            let vs =
                corners.map(|(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 0.0), 1e-7)));
            let edges = [0, 1, 2, 3]
                .map(|k| topo.add_edge(Edge::new(vs[k], vs[(k + 1) % 4], EdgeCurve::Line)));
            let wire = topo.add_wire(
                brepkit_topology::wire::Wire::new(
                    edges
                        .iter()
                        .map(|&e| brepkit_topology::wire::OrientedEdge::new(e, true))
                        .collect(),
                    true,
                )
                .unwrap(),
            );
            let plane = FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            };
            let face = topo.add_face(brepkit_topology::face::Face::new(wire, vec![], plane));
            (face, edges[0])
        };
        let (fa, along) = square(
            &mut topo,
            [(-5.0, 0.0), (15.0, 0.0), (15.0, 9.0), (-5.0, 9.0)],
        );
        let (fb, across) = square(
            &mut topo,
            [(0.0, 5.0), (0.0, -5.0), (15.0, -5.0), (15.0, 5.0)],
        );
        let corner = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        arena.interference.ee.push(Interference::EE {
            e1: along,
            e2: across,
            new_vertex: Some(corner),
            common_pave_block: None,
        });
        let curve = brepkit_math::nurbs::curve::NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 10.0, 10.0, 10.0],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(5.0, 0.0, 0.0),
                Point3::new(10.0, 0.1, 0.0),
            ],
            vec![1.0; 3],
        )
        .unwrap();
        let piece = |t0: f64, t1: f64| {
            let (p_start, p_end) = (curve.evaluate(t0), curve.evaluate(t1));
            RawCurve {
                curve: EdgeCurve::NurbsCurve(curve.clone()),
                bbox: Aabb3::from_points([p_start, p_end]),
                t_range: (t0, t1),
                p_start,
                p_end,
            }
        };
        let (short, rest) = (piece(1.0, 10.0), piece(0.0, 1.0));
        let ends = |raws: &[&RawCurve]| -> Vec<Point3> {
            raws.iter().flat_map(|r| [r.p_start, r.p_end]).collect()
        };

        let mut alone = short.clone();
        run_on_to_grazed_junctions(&topo, &arena, (fa, fb), &mut alone, &ends(&[&short]), tol);
        assert!(
            alone.t_range.0.abs() < 1e-9,
            "stopped at {:?}",
            alone.t_range
        );
        assert!((alone.p_start - Point3::new(0.0, 0.0, 0.0)).length() < 1e-12);

        let mut cut = short.clone();
        let both = ends(&[&short, &rest]);
        run_on_to_grazed_junctions(&topo, &arena, (fa, fb), &mut cut, &both, tol);
        assert!(
            (cut.t_range.0 - 1.0).abs() < 1e-12,
            "the piece runs over the next one, to {:?}",
            cut.t_range
        );
    }

    /// A gap that dips past zero and back between two samples gets a sample
    /// at its turn; one that only reaches zero there does not.
    #[test]
    fn a_dip_between_two_samples_is_sampled_at_its_turn() {
        let dip = |least: f64| move |f: f64| (f - 0.4937).powi(2) + least;
        let found = samples_with_dips(&dip(-1e-5), 64, 1e-6);
        assert_eq!(found.len(), 66);
        assert!(found.iter().any(|f| (f - 0.4937).abs() < 1e-6));
        let other_side = |f: f64| -dip(-1e-5)(f);
        assert_eq!(samples_with_dips(&other_side, 64, 1e-6).len(), 66);
        assert_eq!(samples_with_dips(&dip(0.0), 64, 1e-6).len(), 65);
    }
}
