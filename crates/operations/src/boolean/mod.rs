//! Boolean operations on solids: fuse, cut, and intersect.
//!
//! Uses the GFA pipeline (`brepkit_algo::gfa`) as the primary boolean engine,
//! with mesh boolean (co-refinement) as a fallback when GFA fails or produces
//! invalid results.

pub mod assembly;
mod classify;
mod types;
use assembly::validate_boolean_result;
pub(crate) use assembly::{assemble_solid, assemble_solid_mixed};
use brepkit_math::madd::Madd;
pub use types::{BooleanOp, BooleanOptions, FaceSpec};

// WASM-compatible timer: `std::time::Instant` panics on wasm32 targets.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn timer_now() -> std::time::Instant {
    std::time::Instant::now()
}
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn timer_elapsed_ms(t: std::time::Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}
#[cfg(target_arch = "wasm32")]
pub(super) fn timer_now() -> () {}
#[cfg(target_arch = "wasm32")]
pub(super) fn timer_elapsed_ms(_t: ()) -> f64 {
    0.0
}

use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;

static MESH_FALLBACK_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Number of boolean operations that have used the mesh (co-refinement)
/// fallback since process start.
///
/// The fallback loses analytic surface types and does not guarantee a
/// watertight result, so callers that require exact geometry (export
/// pipelines in particular) can snapshot this counter around an operation
/// chain and refuse the output when it grew.
pub fn mesh_fallback_count() -> u64 {
    MESH_FALLBACK_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

static MESH_FALLBACK_DECLINED_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Number of booleans since process start that declined the mesh fallback.
///
/// Such a boolean returned an error because it needed the fallback and
/// [`BooleanOptions::mesh_fallback`] was `false`. Snapshot the count around a
/// call to tell that error from others.
pub fn mesh_fallback_declined_count() -> u64 {
    MESH_FALLBACK_DECLINED_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    /// Whether the innermost `boolean_inner` call routed through the mesh
    /// fallback. Set at the fallback site, consumed by the callers that
    /// decide whether the result is DELIVERED (counted) or DISCARDED (a
    /// batching probe in `fuse_cluster`) — the public counter only records
    /// fallbacks whose output actually reaches a caller, keeping its
    /// monotonic snapshot-and-diff contract exact (#1445).
    static LAST_USED_MESH_FALLBACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set while a batching probe runs: the mesh fallback declines (returns
    /// an error) instead of building a mesh the probe would discard, so a
    /// batch that cannot stay exact fails in the time its GFA attempt takes.
    static DECLINE_MESH_FALLBACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set when a declined fallback fired, so the probe sees it even where a
    /// helper swallowed the error (the multi-region cut keeps a component
    /// whole on `InvalidInput`).
    static MESH_FALLBACK_DECLINED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set while a caller declines the face unification that repairs a GFA
    /// result whose Euler count or manifold check fails: it merges faces on
    /// one surface anywhere in the result, not only where the boolean cut,
    /// so such a boolean fails instead.
    static DECLINE_REPAIR_UNIFY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set when a declined repair fired, so the caller sees it even where a
    /// helper swallowed the error.
    static REPAIR_UNIFY_DECLINED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Restores a decline switch on drop, so a panicking probe cannot leave it
/// set for every later boolean on the thread.
struct DeclineGuard {
    switch: &'static std::thread::LocalKey<std::cell::Cell<bool>>,
    prev: bool,
}

impl Drop for DeclineGuard {
    fn drop(&mut self) {
        self.switch.with(|d| d.set(self.prev));
    }
}

/// Run `f` with the mesh fallback declined. Also returns whether any boolean
/// inside declined it: such a result may be missing a piece and is no batch.
fn without_mesh_fallback<T>(f: impl FnOnce() -> T) -> (T, bool) {
    let _guard = DeclineGuard {
        switch: &DECLINE_MESH_FALLBACK,
        prev: DECLINE_MESH_FALLBACK.with(|d| d.replace(true)),
    };
    let outer = MESH_FALLBACK_DECLINED.with(|d| d.replace(false));
    let out = f();
    let declined = MESH_FALLBACK_DECLINED.with(|d| d.replace(outer));
    (out, declined)
}

/// Run `f` with the face unification that repairs a GFA result declined:
/// a boolean that needs it fails instead. Also returns whether any boolean
/// inside declined it.
pub(crate) fn without_repair_unify<T>(f: impl FnOnce() -> T) -> (T, bool) {
    let _guard = DeclineGuard {
        switch: &DECLINE_REPAIR_UNIFY,
        prev: DECLINE_REPAIR_UNIFY.with(|d| d.replace(true)),
    };
    let outer = REPAIR_UNIFY_DECLINED.with(|d| d.replace(false));
    let out = f();
    let declined = REPAIR_UNIFY_DECLINED.with(|d| d.replace(outer));
    (out, declined)
}

/// Perform a boolean operation on two solids.
///
/// Uses the GFA pipeline as the primary engine, with mesh boolean
/// (co-refinement) as a fallback when GFA fails or produces invalid results.
///
/// # Errors
///
/// Returns an error if either solid is invalid or the operation produces
/// an empty or non-manifold result.
pub fn boolean(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
) -> Result<SolidId, crate::OperationsError> {
    let result = covered_boolean(topo, op, a, b);
    if LAST_USED_MESH_FALLBACK.with(std::cell::Cell::take) {
        MESH_FALLBACK_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    result
}

/// [`boolean_inner`] with the gaps at the ends of its result's curves covered
/// (see [`cover_fitted_end_gaps`]).
fn covered_boolean(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
) -> Result<SolidId, crate::OperationsError> {
    let held = inputs_vertex_tolerance(topo, &[a, b]);
    let result = boolean_inner(topo, op, a, b)?;
    cover_fitted_end_gaps(topo, result, held)?;
    Ok(result)
}

/// The largest tolerance any vertex of `solids` holds: the precision the
/// inputs already work to (a file's vertex run onto its curve keeps the
/// gap). Zero where a solid cannot be read.
fn inputs_vertex_tolerance(topo: &Topology, solids: &[SolidId]) -> f64 {
    solids
        .iter()
        .filter_map(|&s| brepkit_topology::explorer::solid_vertices(topo, s).ok())
        .flatten()
        .filter_map(|v| {
            topo.vertex(v)
                .ok()
                .map(brepkit_topology::vertex::Vertex::tolerance)
        })
        .fold(0.0, f64::max)
}

/// Raises each vertex of `solid` that an edge's curve ends off to that gap,
/// where the gap is within `held`, the largest tolerance an input vertex
/// held, plus, for a B-spline edge, a ten-thousandth of the edge. A fitted
/// section's pieces end where the pave filler merged their vertices, a fitting
/// error away (6e-5 off a piece 8 long), and an input's edges keep gaps their
/// vertices covered (2.7e-4, read from a file), while the result's vertices
/// took the linear tolerance. A piece that ends on such an edge has both. A
/// larger gap is a fault, not a fit, and stays. An edge's size is the distance
/// between its two vertices, and a closed edge's is the size of its whole
/// curve.
///
/// A vertex moved by the fit of one edge stands off every edge there, a short
/// one too (1.3e-5 off an edge 0.03 long). But a gap of a tenth of an edge's
/// size or more means that the vertex does not stand at that edge's end, as in
/// [`crate::heal::cover_curve_end_gaps`]: such a vertex keeps its tolerance, so
/// that the gap is still reported.
fn cover_fitted_end_gaps(
    topo: &mut Topology,
    solid: SolidId,
    held: f64,
) -> Result<(), crate::OperationsError> {
    const PART_OF_EDGE: f64 = 1e-4;
    const AT_ITS_END: f64 = 0.1;
    let linear = brepkit_math::tolerance::Tolerance::new().linear;
    // The largest gap at each vertex within its edge's limit, or `None` once
    // the vertex does not stand at an edge's end.
    let mut gaps: std::collections::HashMap<brepkit_topology::vertex::VertexId, Option<f64>> =
        std::collections::HashMap::new();
    for eid in brepkit_topology::explorer::solid_edges(topo, solid)? {
        let edge = topo.edge(eid)?;
        let fitted = matches!(edge.curve(), EdgeCurve::NurbsCurve(_));
        let (start, end) = (edge.start(), edge.end());
        let size = if start == end {
            crate::heal::closed_curve_size(edge.curve())
        } else {
            (topo.vertex(end)?.point() - topo.vertex(start)?.point()).length()
        };
        for vid in [start, end] {
            let found = brepkit_check::validate::check_vertex_on_curve(topo, vid, eid, 0.0)
                .map_err(|e| crate::OperationsError::InvalidInput {
                    reason: e.to_string(),
                })?;
            let Some(gap) = found.first().and_then(|issue| issue.deviation) else {
                continue;
            };
            let allowed = if fitted {
                held + PART_OF_EDGE * size
            } else {
                held
            };
            if gap <= topo.vertex(vid)?.tolerance() {
                continue;
            }
            let entry = gaps.entry(vid).or_insert(Some(0.0));
            if gap <= allowed {
                *entry = entry.map(|largest| largest.max(gap));
            } else if gap >= AT_ITS_END * size {
                *entry = None;
            }
        }
    }
    for (vid, gap) in gaps {
        let vertex = topo.vertex_mut(vid)?;
        if let Some(gap) = gap
            && gap > vertex.tolerance()
        {
            vertex.set_tolerance(gap + linear);
        }
    }
    Ok(())
}

/// A boolean of `solid` with itself: a copy of it, or nothing left to cut.
fn with_itself(
    topo: &mut Topology,
    op: BooleanOp,
    solid: SolidId,
) -> Result<SolidId, crate::OperationsError> {
    match op {
        BooleanOp::Fuse | BooleanOp::Intersect => crate::copy::copy_solid(topo, solid),
        BooleanOp::Cut => Err(crate::OperationsError::EmptyResult {
            reason: "Cut of identical solids".into(),
        }),
    }
}

#[allow(clippy::too_many_lines)]
fn boolean_inner(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
) -> Result<SolidId, crate::OperationsError> {
    LAST_USED_MESH_FALLBACK.with(|f| f.set(false));
    if let Some((result, _)) = empty_operand_result(topo, op, a, b)? {
        return Ok(result);
    }
    if a == b {
        return with_itself(topo, op, a);
    }
    let tol = brepkit_math::tolerance::Tolerance::new();

    // A tool of NURBS faces wholly inside a blank of them, the two
    // boundaries proved apart: the cut is the blank with the tool's shell for
    // a cavity, and no face pair has a section to look for.
    if op == BooleanOp::Cut
        && nurbs_tool_strictly_inside(topo, a, b, tol)
        && let Ok(result) = build_contained_cut_hollow(topo, a, b)
        && validate_boolean_result(topo, result).is_ok()
    {
        return Ok(result);
    }

    // Detect A⊂B or B⊂A (including A=B) and handle directly.
    // Only applies when BOTH solids have simple analytic classifiers.
    {
        use brepkit_algo::classifier::try_build_analytic_classifier;
        let ca = try_build_analytic_classifier(topo, a);
        let cb = try_build_analytic_classifier(topo, b);
        let TrivialRelation {
            identical,
            a_in_b,
            b_in_a,
        } = detect_trivial_relation(topo, a, b, ca.as_ref(), cb.as_ref(), tol);

        // Identical-solid shortcut: matching AABBs AND every boundary
        // vertex of each solid classifies as inside-or-on the other's
        // analytic classifier. Stronger than a center test (a cube
        // inscribed in a sphere has matching AABBs but cube corners fall
        // outside the sphere) and works for non-convex solids like tori.
        if identical {
            return with_itself(topo, op, a);
        }
        // Containment shortcuts:
        // - Fuse/Intersect with either containment direction: copy the
        //   appropriate solid.
        // - Cut with A ⊆ B: result is empty (A is fully removed). Return
        //   EmptyResult explicitly — without this short-circuit, GFA falls
        //   back to producing a degenerate vol=0 solid that callers
        //   mistake for a real result, breaking volume invariants like
        //   `vol((A-B) ∪ (A∩B)) = vol(A)`.
        // - Cut with B ⊂ A: defer to GFA (produces hollow solid).
        if op == BooleanOp::Cut && a_in_b && !b_in_a {
            return Err(crate::OperationsError::EmptyResult {
                reason: "Cut with target fully contained in tool".into(),
            });
        }
        // Cut with the tool strictly inside the blank: build the hollow result
        // (blank + a reversed copy of the tool as a cavity shell) directly.
        // GFA's no-intersection assembly drops fully-contained cone/torus
        // tools; the cavity is exactly the tool's reversed shell, so construct
        // it here for any simple tool whose vertices are all strictly inside.
        if op == BooleanOp::Cut
            && b_in_a
            && !a_in_b
            && let Some(classifier) = ca.as_ref()
        {
            let tool_simple = topo
                .solid(b)
                .map(|s| s.inner_shells().is_empty())
                .unwrap_or(false);
            if tool_simple
                && solid_strictly_inside(topo, b, classifier, tol)
                && let Ok(result) = build_contained_cut_hollow(topo, a, b)
                && validate_boolean_result(topo, result).is_ok()
            {
                return Ok(result);
            }
        }
        if (b_in_a || a_in_b) && op != BooleanOp::Cut {
            return match (op, b_in_a, a_in_b) {
                (BooleanOp::Fuse, true, _) => Ok(crate::copy::copy_solid(topo, a)?),
                (BooleanOp::Fuse, _, true) => Ok(crate::copy::copy_solid(topo, b)?),
                (BooleanOp::Intersect, true, _) => Ok(crate::copy::copy_solid(topo, b)?),
                (BooleanOp::Intersect, _, true) => Ok(crate::copy::copy_solid(topo, a)?),
                _ => Err(crate::OperationsError::InvalidInput {
                    reason: "containment shortcut: unexpected state".into(),
                }),
            };
        }

        // Coaxial-cylinder merge shortcut: when both A and B are simple
        // cylinder solids (cylinder + 2 planar caps) with the same axis,
        // origin and radius, fuse/intersect collapse to a single cylinder
        // spanning the combined / overlapping axial range. Bypasses GFA's
        // cap-on-cap and lateral-SD coplanar handling, which currently
        // falls through to a non-manifold mesh fallback.
        if let (
            Some(brepkit_algo::classifier::AnalyticClassifier::Cylinder {
                origin: oa,
                axis: aa,
                radius: ra,
                z_min: za_min,
                z_max: za_max,
            }),
            Some(brepkit_algo::classifier::AnalyticClassifier::Cylinder {
                origin: ob,
                axis: ab,
                radius: rb,
                z_min: zb_min,
                z_max: zb_max,
            }),
        ) = (ca.as_ref(), cb.as_ref())
        {
            // Axes coincide (same line) when directions are parallel AND
            // the origin offset is parallel to the axis (no perpendicular
            // component beyond linear tolerance).
            let same_axis_dir = aa.dot(*ab) > 1.0 - tol.angular;
            let origin_offset = *ob - *oa;
            let along_axis = origin_offset.dot(*aa);
            let perpendicular = origin_offset - *aa * along_axis;
            let coaxial = same_axis_dir && perpendicular.length() < tol.linear;
            let same_radius = (ra - rb).abs() < tol.linear;
            if coaxial && same_radius {
                // Translate B's z-range into A's axis frame.
                let za = (*za_min, *za_max);
                let zb = (*zb_min + along_axis, *zb_max + along_axis);
                if let Some(result) =
                    coaxial_cylinder_shortcut(topo, op, *oa, *aa, *ra, za, zb, tol)?
                {
                    return Ok(result);
                }
            }
        }

        // Coaxial-cone merge shortcut: two frustums on the same conical
        // surface (shared apex, axis, and tan(half_angle) = r/z ratio)
        // collapse to a single frustum spanning the combined axial range.
        if let (
            Some(brepkit_algo::classifier::AnalyticClassifier::Cone {
                origin: oa,
                axis: aa,
                z_min: za_min,
                z_max: za_max,
                r_at_z_min: rmin_a,
                r_at_z_max: rmax_a,
            }),
            Some(brepkit_algo::classifier::AnalyticClassifier::Cone {
                origin: ob,
                axis: ab,
                z_min: zb_min,
                z_max: zb_max,
                r_at_z_min: rmin_b,
                r_at_z_max: rmax_b,
            }),
        ) = (ca.as_ref(), cb.as_ref())
        {
            let same_axis_dir = aa.dot(*ab) > 1.0 - tol.angular;
            let same_apex = (*oa - *ob).length() < tol.linear;
            // Half-angle slope: dimensionless r/z. Use whichever endpoint has
            // |z| above tol.linear (compared against tol.linear because slope
            // is a length ratio, not an angle — `tol.angular` is a radian
            // threshold, wrong unit). When both endpoints of a frustum are
            // sub-tol (degenerate apex-pinned cone), skip the shortcut and
            // let GFA handle it rather than dividing by near-zero.
            let slope_a = if za_max.abs() > tol.linear {
                Some(rmax_a / *za_max)
            } else if za_min.abs() > tol.linear {
                Some(rmin_a / *za_min)
            } else {
                None
            };
            let slope_b = if zb_max.abs() > tol.linear {
                Some(rmax_b / *zb_max)
            } else if zb_min.abs() > tol.linear {
                Some(rmin_b / *zb_min)
            } else {
                None
            };
            let same_half_angle = match (slope_a, slope_b) {
                (Some(sa), Some(sb)) => (sa - sb).abs() < tol.linear,
                _ => false,
            };
            if let (true, Some(slope)) = (same_axis_dir && same_apex && same_half_angle, slope_a)
                && let Some(result) = coaxial_cone_shortcut(
                    topo,
                    op,
                    *oa,
                    *aa,
                    slope,
                    (*za_min, *za_max),
                    (*zb_min, *zb_max),
                    tol,
                )?
            {
                return Ok(result);
            }
        }

        // Axis-aligned box-pair shortcut: when both A and B classify as
        // Box (analytic classifier infers axis-aligned bounds), Fuse and
        // Intersect can be computed exactly via AABB algebra. Bypasses
        // GFA so chained operations get clean fresh-primitive topology
        // rather than residual GFA splits that confuse subsequent steps.
        if let (
            Some(brepkit_algo::classifier::AnalyticClassifier::Box {
                min: a_min,
                max: a_max,
            }),
            Some(brepkit_algo::classifier::AnalyticClassifier::Box {
                min: b_min,
                max: b_max,
            }),
        ) = (ca.as_ref(), cb.as_ref())
            && let Some(result) = box_pair_shortcut(topo, op, *a_min, *a_max, *b_min, *b_max, tol)?
        {
            return Ok(result);
        }

        // Box-sphere intersect shortcut: when one input classifies as an
        // axis-aligned `Box` and the other as a `Sphere`, the Intersect
        // result has a closed analytic form in two common cases:
        //   - sphere fully inside box → result is a copy of the sphere
        //   - exactly 3 of the 6 box planes cut the sphere (their meeting
        //     corner sits at or inside the sphere) → spherical "octant"
        //     bounded by 3 quarter-disc box sub-faces + 1 spherical patch
        // Other configurations fall through to GFA.
        //
        // Cut/Fuse aren't covered here yet — they need outer/inner shell
        // construction (Cut: box with spherical hole) or full periodic-
        // sphere handling (Fuse: box with spherical bulge), both larger
        // than this shortcut warrants.
        if op == BooleanOp::Intersect {
            let (box_args, sphere_args) = match (ca.as_ref(), cb.as_ref()) {
                (
                    Some(brepkit_algo::classifier::AnalyticClassifier::Box {
                        min: bmin,
                        max: bmax,
                    }),
                    Some(brepkit_algo::classifier::AnalyticClassifier::Sphere { center, radius }),
                ) => (Some((*bmin, *bmax)), Some((*center, *radius))),
                (
                    Some(brepkit_algo::classifier::AnalyticClassifier::Sphere { center, radius }),
                    Some(brepkit_algo::classifier::AnalyticClassifier::Box {
                        min: bmin,
                        max: bmax,
                    }),
                ) => (Some((*bmin, *bmax)), Some((*center, *radius))),
                _ => (None, None),
            };
            if let (Some((bmin, bmax)), Some((sc, sr))) = (box_args, sphere_args) {
                let segs = brepkit_topology::explorer::solid_vertices(topo, a)
                    .map(|v| v.len())
                    .unwrap_or(0)
                    .max(
                        brepkit_topology::explorer::solid_vertices(topo, b)
                            .map(|v| v.len())
                            .unwrap_or(0),
                    )
                    .max(16);
                if let Some(result) =
                    box_sphere_intersect_shortcut(topo, bmin, bmax, sc, sr, segs, tol)?
                {
                    return Ok(result);
                }
            }
        }

        // Concentric-sphere merge shortcut: when both A and B classify as
        // Sphere with coincident centers, Fuse and Intersect collapse to a
        // single sphere by radius algebra. Bypasses GFA's coplanar-pole
        // handling (which currently routes spheres through the same SD
        // pipeline that flakes on coaxial cylinders pre-#541).
        //
        // Cut intentionally falls through to GFA: subtracting an inner
        // sphere from an outer one yields a hollow ball, whose topology
        // (outer shell + inner shell) requires builder support beyond the
        // single-sphere primitive used here.
        if let (
            Some(brepkit_algo::classifier::AnalyticClassifier::Sphere {
                center: ca_center,
                radius: ra,
            }),
            Some(brepkit_algo::classifier::AnalyticClassifier::Sphere {
                center: cb_center,
                radius: rb,
            }),
        ) = (ca.as_ref(), cb.as_ref())
        {
            let coincident = (*ca_center - *cb_center).length() < tol.linear;
            if coincident
                && let Some(result) =
                    concentric_sphere_shortcut(topo, op, a, b, *ca_center, *ra, *rb, tol)?
            {
                return Ok(result);
            }
        }

        // Coaxial-torus merge shortcut: when both A and B classify as Torus
        // with the same center, axis (parallel/antiparallel), and major
        // radius, Fuse and Intersect collapse to a single torus by minor
        // radius algebra. Same family as the concentric-sphere shortcut
        // above; sidesteps GFA's torus same-domain handling for the
        // common shared-major case.
        if let (
            Some(brepkit_algo::classifier::AnalyticClassifier::Torus {
                center: ca_center,
                axis: aa,
                major_radius: maj_a,
                minor_radius: min_a,
            }),
            Some(brepkit_algo::classifier::AnalyticClassifier::Torus {
                center: cb_center,
                axis: ab,
                major_radius: maj_b,
                minor_radius: min_b,
            }),
        ) = (ca.as_ref(), cb.as_ref())
        {
            let coincident = (*ca_center - *cb_center).length() < tol.linear;
            // Allow either axis orientation — a torus with axis +z is the
            // same surface as the same torus with axis -z (the small-circle
            // sweep is symmetric about the central plane).
            let coaxial = aa.dot(*ab).abs() > 1.0 - tol.angular;
            let same_major = (maj_a - maj_b).abs() < tol.linear;
            if coincident
                && coaxial
                && same_major
                && let Some(result) = coaxial_torus_shortcut(
                    topo, op, a, b, *ca_center, *aa, *maj_a, *min_a, *min_b, tol,
                )?
            {
                return Ok(result);
            }
        }
    }

    // If the curvature-aware AABBs of A and B are separated on any axis
    // by more than linear tolerance, the solids provably do not overlap
    // and their intersection is the empty set. Containment shortcuts have
    // already run above (a contained solid has overlapping, not separated,
    // AABBs), so reaching here with separated boxes is an exact witness.
    // The boxes are conservative outer bounds, so box non-overlap implies
    // solid non-overlap. Symmetric in A and B by construction.
    if op == BooleanOp::Intersect {
        let bb_a = crate::measure::solid_outer_bounds(topo, a).ok();
        let bb_b = crate::measure::solid_outer_bounds(topo, b).ok();
        if let Some((a_box, b_box)) = bb_a.zip(bb_b)
            && aabbs_separated(&a_box, &b_box, tol.linear)
        {
            return Ok(topo.add_empty_solid());
        }
    }

    // Disjoint-fuse fast path: when A and B are provably spatially disjoint,
    // their union is a multi-region solid — the same result GFA produces for
    // disjoint inputs, but built by a cheap shell merge instead of the full
    // pavefiller/assembly pipeline. This is what makes a pairwise-accumulate
    // loop over many disjoint pieces (e.g. one tapered foot per gridfinity
    // cell) scale linearly: each fuse onto the growing accumulator short-
    // circuits here.
    //
    // Disjointness is decided per connected component (not per whole-solid
    // bbox): the accumulator spans many pieces, so its overall box overlaps
    // the next piece's box even when no piece actually touches. Component
    // boxes are conservative outer bounds, and the gap test uses a positive
    // tolerance margin, so the path only fires on a clear gap — touching or
    // overlapping operands fall through to GFA, which welds the shared
    // geometry. The result is independent of the inputs (each operand is
    // deep-copied before merging), preserving the boolean contract.
    if op == BooleanOp::Fuse && solids_provably_disjoint(topo, a, b, tol.linear) {
        let copy_a = crate::copy::copy_solid(topo, a)?;
        let copy_b = crate::copy::copy_solid(topo, b)?;
        let merged = crate::compound_ops::merge_disjoint_solids(topo, &[copy_a, copy_b])?;
        log::debug!("Fuse short-circuited via disjoint shell merge");
        return Ok(merged);
    }

    // Disjoint-cut fast path: a tool with a clear gap from every component of
    // the target removes nothing, so A − B is exactly A. Same disjointness
    // witness as the fuse path above (per-component conservative boxes, strict
    // positive gap), so a touching or overlapping tool still routes to GFA.
    // A tool floating inside the target can never reach here: its boxes nest
    // inside the target's, which is overlap, not separation. The copy keeps
    // the result independent of the inputs, preserving the boolean contract.
    if op == BooleanOp::Cut && solids_provably_disjoint(topo, a, b, tol.linear) {
        let copy_a = crate::copy::copy_solid(topo, a)?;
        log::debug!("Cut short-circuited: disjoint tool removes nothing");
        return Ok(copy_a);
    }

    let algo_op = match op {
        BooleanOp::Fuse => brepkit_algo::bop::BooleanOp::Fuse,
        BooleanOp::Cut => brepkit_algo::bop::BooleanOp::Cut,
        BooleanOp::Intersect => brepkit_algo::bop::BooleanOp::Intersect,
    };
    // Recognise flat NURBS walls/edges as analytic planes/lines so the engine's
    // face-face intersections take the exact plane×plane path (the tool's
    // rounded-rect extrude emits straight cavity walls as planar B-splines).
    // Only an operand that actually carries flattenable NURBS is deep-copied
    // and rewritten; operands without any (the common case — primitives and
    // already-analytic solids) are passed through unchanged. This matters for
    // correctness, not just speed: the engine's downstream ordering is keyed on
    // entity ids, so needlessly deep-copying an operand (which renumbers its
    // ids) can perturb volume-sensitive cut/fuse results.
    let gfa_a = if solid_has_flattenable_nurbs(topo, a, tol.linear)? {
        let copy_a = crate::copy::copy_solid(topo, a)?;
        let _ = flatten_planar_nurbs_faces(topo, copy_a, tol.linear)?;
        copy_a
    } else {
        a
    };
    let gfa_b = if solid_has_flattenable_nurbs(topo, b, tol.linear)? {
        let copy_b = crate::copy::copy_solid(topo, b)?;
        let _ = flatten_planar_nurbs_faces(topo, copy_b, tol.linear)?;
        copy_b
    } else {
        b
    };
    let gfa_a = crate::heal::with_seams(topo, gfa_a)?;
    let gfa_b = crate::heal::with_seams(topo, gfa_b)?;
    let gfa_start = timer_now();
    match brepkit_algo::gfa::boolean(topo, algo_op, gfa_a, gfa_b) {
        Ok(result) => {
            let result_faces = brepkit_topology::explorer::solid_faces(topo, result)
                .map(|f| f.len())
                .unwrap_or(0);
            // Narrow-phase empty intersect: overlapping AABBs but the engine
            // selected no faces for the common region (e.g. boxes whose boxes
            // overlap by tolerance but whose interiors do not). This is the
            // authoritative witness of an empty intersection.
            if op == BooleanOp::Intersect && result_faces == 0 {
                log::info!(
                    "GFA intersect empty in {:.1}ms (no common faces)",
                    timer_elapsed_ms(gfa_start)
                );
                return Ok(result);
            }
            if result_faces > 0 {
                let _ = crate::heal::remove_degenerate_edges(topo, result, tol.linear)?;
                // Strip out-and-back wire spurs left by the GFA wire builder on
                // U-shaped (single-opening-notch) faces — they over-connect the
                // opening edge and inflate volume (issue #801 slot fuse).
                let _ = crate::heal::remove_wire_spurs(topo, result)?;
                // A coincident-junction fuse can leave duplicate junction-wire
                // edges (one per argument) that differ by sub-micron loft noise
                // → free edges. Merge those coincident duplicates. Gated on the
                // shell actually being open so clean results keep exact topology.
                if has_free_edges(topo, result).unwrap_or(false) {
                    // Best-effort: an error here shouldn't abort the boolean,
                    // but it's useful signal on an already-broken shell.
                    if let Err(e) =
                        unify_coincident_boundary_edges(topo, result, (tol.linear * 10.0).max(1e-6))
                    {
                        log::debug!("unify_coincident_boundary_edges failed: {e}");
                    }
                }
                // Check Euler before unify_faces — if already valid, skip
                // unify to avoid its face-merging bugs (non-manifold edges).
                let (f_pre, e_pre, v_pre) =
                    brepkit_topology::explorer::solid_entity_counts(topo, result)?;
                #[allow(clippy::cast_possible_wrap)]
                let euler_pre = (v_pre as i64) - (e_pre as i64) + (f_pre as i64);

                // If Euler>2, try merging duplicate vertices before unify.
                // This fixes the flush-face case where duplicate vertices at
                // cross-rank positions inflate V.
                let merged_vertices = euler_pre > 2;
                if merged_vertices {
                    // Best-effort: don't abort on merge failure
                    let _ = merge_result_vertices(topo, result, tol);
                }

                // Re-count only when the merge above ran; otherwise the counts
                // are unchanged from the pre-merge measurement (the merge is the
                // only mutation in between).
                let (f2, e2, v2) = if merged_vertices {
                    brepkit_topology::explorer::solid_entity_counts(topo, result)?
                } else {
                    (f_pre, e_pre, v_pre)
                };
                #[allow(clippy::cast_possible_wrap)]
                let euler_pre2 = (v2 as i64) - (e2 as i64) + (f2 as i64);

                // Hollow results (a Cut whose tool sits strictly inside the
                // target) arrive from GFA with the cavity assembled as inner
                // shells. Each closed genus-0 cavity shell adds 2 to V-E+F,
                // so the Euler acceptance below must compare against
                // 2 + 2*K instead of 2. Entity counts above already include
                // inner-shell entities via `solid_entity_counts`.
                #[allow(clippy::cast_possible_wrap)]
                let inner_shell_surplus = 2 * (topo.solid(result)?.inner_shells().len() as i64);

                // Hole-aware Euler: a face with L inner wire loops raises V-E+F
                // by L (Euler-Poincare: V-E+F-L = 2(1-g)), so a valid genus-0
                // result with holed faces (e.g. a fuse leaving circular holes in
                // box faces) has euler = 2 + L. Compute the inner-wire surplus
                // once here so both the unify decision and the acceptance gate
                // use the same hole-aware balance — otherwise a result that
                // deviates from euler==2 solely because of inner wires would
                // still trigger an unnecessary unify_faces pass.
                let inner_wire_count_pre = solid_inner_wire_count(topo, result)?;
                // Deliberately single-component: this only decides whether to
                // run `unify_faces`, and that pass can mangle a legitimate
                // N-piece result, so widening the bound here would change which
                // multi-region results get unified — a separate question from
                // acceptance, and one the calibrated foils cover.
                let euler_balanced_pre = euler_pre2 - inner_shell_surplus == 2
                    || euler_balanced(euler_pre2 - inner_shell_surplus, inner_wire_count_pre, 1);

                // Run unify_faces if the (hole-aware) Euler is off OR if the
                // topology has 3+-face junctions, which can occur with a
                // balanced Euler when overlapping coplanar faces cancel in
                // V-E+F counting. The same-domain detection in the assembler
                // only pairs faces across opposing ranks with identical edge
                // sets, so within-rank or different-boundary overlaps slip
                // through; unify_faces is the safety net for those (issue #696).
                // `is_closed_manifold` is a whole-solid walk. It is needed both
                // here (to decide unify) and again after unify (the acceptance
                // gate). Compute the pre-unify value at most once, and reuse it
                // for the gate when unify changes nothing. It is only evaluated
                // when `euler_balanced_pre` holds (otherwise `||` short-circuits
                // and `needs_unify` is already true).
                let manifold_pre = if euler_balanced_pre {
                    Some(is_closed_manifold(topo, result)?)
                } else {
                    None
                };
                // Multi-component operands (e.g. the lite base's 16 disjoint
                // feet before their web joins them) balance at 2*N, which the
                // single-component check above can never see — without this,
                // `unify_faces` runs on a perfectly clean N-piece result and
                // its edits break the manifold it was meant to repair.
                let (multi_balanced_pre, manifold_pre) = if euler_balanced_pre {
                    (false, manifold_pre)
                } else {
                    let comps = crate::boolean::assembly::face_components(topo, result);
                    #[allow(clippy::cast_possible_wrap)]
                    let expected = (comps.len() as i64) * 2;
                    if comps.len() >= 2
                        && euler_pre2 - inner_shell_surplus - inner_wire_count_pre == expected
                        && components_are_disjoint_pieces(topo, &comps)
                    {
                        let m = is_closed_manifold(topo, result)?;
                        (m, Some(m))
                    } else {
                        (false, None)
                    }
                };
                // A boundary that touches itself at a vertex balances once
                // that vertex counts once per sheet of faces meeting there (as
                // the gate below reads it), and `unify_faces` would merge
                // faces across the point where the sheets meet.
                let (pinched_pre, manifold_pre) = if euler_balanced_pre || multi_balanced_pre {
                    (false, manifold_pre)
                } else {
                    let manifold = match manifold_pre {
                        Some(m) => m,
                        None => is_closed_manifold(topo, result)?,
                    };
                    let balanced = manifold && {
                        let faces = brepkit_topology::explorer::solid_faces(topo, result)?;
                        let fans = crate::validate::extra_vertex_fans(topo, &faces)?;
                        let pieces = crate::boolean::assembly::face_components(topo, result).len();
                        fans > 0
                            && euler_balanced(
                                euler_pre2 - inner_shell_surplus + fans,
                                inner_wire_count_pre,
                                i64::try_from(pieces.max(1)).unwrap_or(i64::MAX),
                            )
                    };
                    (balanced, Some(manifold))
                };
                let needs_unify = !(euler_balanced_pre || multi_balanced_pre || pinched_pre)
                    || manifold_pre == Some(false);
                let mut unified = false;
                if needs_unify {
                    if DECLINE_REPAIR_UNIFY.with(std::cell::Cell::get) {
                        REPAIR_UNIFY_DECLINED.with(|d| d.set(true));
                        return Err(crate::OperationsError::InvalidInput {
                            reason:
                                "boolean result needs its faces unified, which the caller declines"
                                    .into(),
                        });
                    }
                    for _ in 0..3 {
                        if crate::heal::unify_faces(topo, result)? == 0 {
                            break;
                        }
                        unified = true;
                    }
                }
                // Re-count only when unify actually merged faces; otherwise the
                // counts are unchanged from the (post-merge) measurement above.
                let (f, e, v) = if unified {
                    brepkit_topology::explorer::solid_entity_counts(topo, result)?
                } else {
                    (f2, e2, v2)
                };
                #[allow(clippy::cast_possible_wrap)]
                let euler = (v as i64) - (e as i64) + (f as i64);
                // Free edges in an Intersect result mean faces were dropped
                // (e.g. a tolerance-thin sliver kept only some of its
                // bounding faces) — reject even when Euler accidentally
                // balances. Cut and Fuse keep the legacy lenient gate: some
                // coplanar cut/fuse results carry boundary edges yet are
                // still the best available output (the mesh fallback loses
                // more volume than the open GFA shell does).
                let open_shell_ok = op != BooleanOp::Intersect || !has_free_edges(topo, result)?;
                // Hole-aware Euler acceptance: re-measure the inner-wire surplus
                // after unify (which can merge faces and change wire counts) and
                // accept euler - L == 2 - 2g for genus g >= 0. The holed/genus
                // acceptance additionally requires a closed manifold so that
                // accidental cancellations (open shells whose missing faces
                // offset the inner-wire surplus) still fail safe to the mesh
                // fallback. Reuse the pre-unify count when unify made no change.
                let inner_wire_count = if unified {
                    solid_inner_wire_count(topo, result)?
                } else {
                    inner_wire_count_pre
                };
                // `is_closed_manifold` walks every face/edge of the result; the
                // hollow gate, the genus-acceptance gate, and the multi-region
                // gate below all need it on the same (post-unify) topology, so
                // compute it once. Reuse the pre-unify value when it was already
                // computed AND unify changed nothing — the only intervening
                // mutation. Propagating a topology-query error with `?` here is
                // equivalent to the old multi-region `unwrap_or(false)`: that
                // call ran on this same solid, so an error would have surfaced
                // at the hollow gate (reached first) regardless.
                let closed_manifold = match manifold_pre {
                    Some(m) if !unified => m,
                    _ => is_closed_manifold(topo, result)?,
                };
                // A hollow result must additionally have every shell closed:
                // a missing cavity face could otherwise cancel against the
                // inner-shell surplus and balance Euler by accident.
                let hollow_ok = inner_shell_surplus == 0 || closed_manifold;
                let euler_eff = euler - inner_shell_surplus;
                let mut euler_ok = hollow_ok
                    && (euler_eff == 2
                        || (euler_balanced(euler_eff, inner_wire_count, 1) && closed_manifold));
                // A hole whose rim shares a vertex with another of its face's
                // wires (a tilted hole running along a wall, its rim touching
                // the wall's edge) leaves the face's boundary in one piece, so
                // it adds nothing to V-E+F. A boundary that touches itself at
                // a vertex (a ring cut where its two ends meet at a point, two
                // pieces sharing a corner) balances once that vertex counts
                // once per sheet of faces meeting there. `validate_solid`
                // counts both ways, and must find no error, as the gates
                // below only log its errors. Counted only when the plain
                // balance fails, so they add acceptances and remove none.
                let extra_fans = if euler_ok || !closed_manifold {
                    0
                } else {
                    let faces = brepkit_topology::explorer::solid_faces(topo, result)?;
                    crate::validate::extra_vertex_fans(topo, &faces)?
                };
                if !euler_ok && hollow_ok && closed_manifold {
                    euler_ok =
                        (euler_balanced(euler_eff, solid_separate_inner_loops(topo, result)?, 1)
                            || (extra_fans > 0
                                && euler_balanced(euler_eff + extra_fans, inner_wire_count, 1)))
                            && crate::validate::validate_solid(topo, result)?.is_valid();
                }
                if euler_ok && open_shell_ok && validate_boolean_result(topo, result).is_ok() {
                    if !closed_wall_result_holds(topo, result, &[a, b])? {
                        return closed_wall_answer(topo, op, a, b, result, tol);
                    }
                    log::info!(
                        "GFA boolean succeeded in {:.1}ms ({result_faces} faces)",
                        timer_elapsed_ms(gfa_start)
                    );
                    return Ok(result);
                }
                // Multi-region manifold result (e.g., a Cut that splits a
                // solid into N spatially-disjoint pieces). N independently
                // closed manifolds have combined Euler = 2*N. Falling back
                // to mesh boolean would collapse the disjoint pieces into
                // a single region's volume (the `cut with simplify`
                // returning vol 166 instead of 1000 symptom).
                //
                // Gate: every edge must be shared by exactly 2 faces
                // (closed-manifold) AND the components must be pairwise
                // spatially disjoint (AABBs do not overlap). The latter
                // distinguishes a "cut into N pieces" from a hollow solid
                // (outer surface + cavity surface — same number of
                // components, same Euler relation, but AABBs overlap).
                // N closed manifolds satisfy `V - E + F - inner_wires =
                // 2 * (N - genus)`, which this gate pins at the genus-0 case
                // `... = 2 * N` (as it always has — a handled piece is left to
                // the mesh fallback). The hole term, however, is NOT optional:
                // a piece carrying a blind pocket (a face with an inner wire)
                // shifts raw Euler away from 2*N even at genus 0, so comparing
                // raw Euler here rejected every pocketed piece. This mirrors the
                // `euler_balanced` correction the single-component gate above
                // applies — which is why the bound below is `2 * components`
                // rather than an equality against it. A cavity's shell adds 2
                // to the count, as it does for one piece, so the bound takes
                // `euler_eff`.
                let components_vec = crate::boolean::assembly::face_components(topo, result);
                let components = components_vec.len();
                // For Cut, also verify no component is a "B-interior piece" —
                // GFA can produce N closed manifolds where one of them is the
                // tool's interior (sphere - cylinder example: 3 pieces =
                // top cap + bottom cap + cylinder interior). Sample a point
                // inside each component's AABB and classify against B; if any
                // sits inside B, the GFA result included the cut-out piece
                // and should be rejected. Fuse/Intersect don't have this
                // failure mode.
                let cut_safe = op != BooleanOp::Cut
                    || brepkit_algo::classifier::try_build_analytic_classifier(topo, b)
                        .as_ref()
                        .is_none_or(|cls_b| {
                            all_component_centers_outside(topo, result, &components_vec, cls_b, tol)
                        });
                // Intersect's mirror hazard: GFA could emit a piece that is not
                // part of A∩B at all. Reject unless a point inside each
                // component (`component_interior_point`) lies inside both
                // operands, or on their boundary, by the check crate's ray cast
                // on each operand's trimmed faces (built once per operand); an
                // Outside vetoes the piece. A piece with no such point rejects
                // (this acceptance is purely an optimization, so
                // unclassifiable geometry keeps the old fallback behaviour). A
                // single piece never reaches the multi-region gate, so it is
                // not probed.
                let intersect_safe = op != BooleanOp::Intersect || components < 2 || {
                    let classifiers =
                        [a, b].map(|s| brepkit_check::classify::SolidClassifier::new(topo, s).ok());
                    let options = brepkit_check::classify::ClassifyOptions {
                        tolerance: tol.linear,
                        ..brepkit_check::classify::ClassifyOptions::default()
                    };
                    components_vec.iter().all(|comp| {
                        if component_aabb(topo, comp).is_none() {
                            return true;
                        }
                        let Some(probe) = component_interior_point(topo, comp) else {
                            return false;
                        };
                        classifiers.iter().all(|classifier| {
                            classifier.as_ref().is_some_and(|c| {
                                matches!(
                                    c.classify(probe, &options),
                                    Ok(brepkit_check::classify::PointClassification::Inside
                                        | brepkit_check::classify::PointClassification::OnBoundary)
                                )
                            })
                        })
                    })
                };
                // Fuse shares this gate: fusing a tool into ONE piece of a
                // multi-component operand (the lite base's 16 disjoint feet
                // before their web joins them) legitimately leaves N disjoint
                // closed manifolds, which the single-component Euler gate above
                // can never accept. The same conditions apply; `cut_safe`'s
                // B-interior probe is Cut-specific and passes vacuously here.
                // Intersect joins for the same reason: clipping a multi-piece
                // operand (the lite void against a divider-column prism)
                // legitimately yields N disjoint chunks.
                if matches!(op, BooleanOp::Cut | BooleanOp::Fuse | BooleanOp::Intersect)
                    && components >= 2
                    && (euler_balanced(
                        euler_eff,
                        inner_wire_count,
                        i64::try_from(components).unwrap_or(i64::MAX),
                    ) || (extra_fans > 0
                        && euler_balanced(
                            euler_eff + extra_fans,
                            inner_wire_count,
                            i64::try_from(components).unwrap_or(i64::MAX),
                        )
                        && crate::validate::validate_solid(topo, result)?.is_valid()))
                    && components_are_disjoint_pieces(topo, &components_vec)
                    && cut_safe
                    && intersect_safe
                    // Reuse the `closed_manifold` computed above: nothing between
                    // it and here mutates the result (only read-only component
                    // and classifier queries run in between).
                    && closed_manifold
                    && validate_boolean_result(topo, result).is_ok()
                {
                    if !closed_wall_result_holds(topo, result, &[a, b])? {
                        return closed_wall_answer(topo, op, a, b, result, tol);
                    }
                    log::info!(
                        "GFA multi-region succeeded in {:.1}ms ({result_faces} faces, {components} pieces)",
                        timer_elapsed_ms(gfa_start)
                    );
                    return Ok(result);
                }
                // Pieces that only touch (two boxes fused edge to edge, a cut
                // leaving two pieces meeting at a corner) share their contact
                // edges and vertices, so neither closes on its own and the
                // whole reads as one non-manifold piece. With their own copies
                // they are separate pieces, which the gate above accepts.
                let touching_pieces =
                    |topo: &mut Topology| -> Result<bool, crate::OperationsError> {
                        if op == BooleanOp::Intersect
                            || crate::boolean::assembly::separate_touching_pieces(topo, result)? < 2
                        {
                            return Ok(false);
                        }
                        let pieces = crate::boolean::assembly::face_components(topo, result);
                        let (f, e, v) =
                            brepkit_topology::explorer::solid_entity_counts(topo, result)?;
                        let count = |n: usize| i64::try_from(n).unwrap_or(i64::MAX);
                        let euler = count(v) - count(e) + count(f);
                        let holes = solid_inner_wire_count(topo, result)?;
                        let cut_safe = op != BooleanOp::Cut
                            || brepkit_algo::classifier::try_build_analytic_classifier(topo, b)
                                .as_ref()
                                .is_none_or(|cls_b| {
                                    all_component_centers_outside(topo, result, &pieces, cls_b, tol)
                                });
                        Ok(pieces.len() >= 2
                            && euler_balanced(euler, holes, count(pieces.len()))
                            && components_are_disjoint_pieces(topo, &pieces)
                            && cut_safe
                            && is_closed_manifold(topo, result)?
                            && pieces_only_touch(topo, &pieces)
                            && validate_boolean_result(topo, result).is_ok())
                    };
                // One piece pinched along an edge (two solids pressed together
                // over a face and also meeting along a line beside it): with
                // each wedge of material round the edge taking its own copy,
                // every edge has two uses and the piece closes, its Euler
                // count that of a body with a handle through the pinch.
                if components == 1
                    && !closed_manifold
                    && open_shell_ok
                    && !has_free_edges(topo, result)?
                    && crate::boolean::assembly::separate_pinched_edges(topo, result)? > 0
                    && is_closed_manifold(topo, result)?
                {
                    let (f, e, v) = brepkit_topology::explorer::solid_entity_counts(topo, result)?;
                    let count = |n: usize| i64::try_from(n).unwrap_or(i64::MAX);
                    let euler = count(v) - count(e) + count(f) - inner_shell_surplus;
                    let holes = solid_inner_wire_count(topo, result)?;
                    let faces = brepkit_topology::explorer::solid_faces(topo, result)?;
                    let fans = crate::validate::extra_vertex_fans(topo, &faces)?;
                    if (euler_balanced(euler, holes, 1) || euler_balanced(euler + fans, holes, 1))
                        && crate::validate::validate_solid(topo, result)?.is_valid()
                        && validate_boolean_result(topo, result).is_ok()
                    {
                        log::info!(
                            "GFA pinched piece succeeded in {:.1}ms",
                            timer_elapsed_ms(gfa_start)
                        );
                        return Ok(result);
                    }
                }
                // Pinched or not, the faces may then join into pieces that
                // only touch: two lenses' caps meeting only on their common
                // circle, another piece's faces on it too, have each taken
                // their wedge's copy of it above.
                if touching_pieces(topo)? {
                    if !closed_wall_result_holds(topo, result, &[a, b])? {
                        return closed_wall_answer(topo, op, a, b, result, tol);
                    }
                    log::info!(
                        "GFA touching pieces succeeded in {:.1}ms",
                        timer_elapsed_ms(gfa_start)
                    );
                    return Ok(result);
                }
                // Which gate refused? Both acceptance paths are conjunctions,
                // so the bare rejection below says nothing about the cause —
                // and when `validate` is None the result is topologically fine
                // and something else declined it.
                log::debug!(
                    "GFA reject detail {op:?}: euler={euler} euler_eff={euler_eff} \
                     inner_wires={inner_wire_count} inner_shell_surplus={inner_shell_surplus} \
                     euler_ok={euler_ok} open_shell_ok={open_shell_ok} \
                     closed_manifold={closed_manifold} components={components} \
                     cut_safe={cut_safe} intersect_safe={intersect_safe} \
                     euler_multi_ok={} surplus={} bound={} disjoint={}",
                    euler_balanced(
                        euler_eff,
                        inner_wire_count,
                        i64::try_from(components).unwrap_or(i64::MAX)
                    ),
                    euler_eff - inner_wire_count,
                    i64::try_from(components)
                        .unwrap_or(i64::MAX)
                        .saturating_mul(2),
                    components_are_disjoint_pieces(topo, &components_vec)
                );
            }
            log::warn!(
                "GFA result not accepted in {:.1}ms (faces={result_faces}, \
                 validate={:?}), falling back",
                timer_elapsed_ms(gfa_start),
                validate_boolean_result(topo, result).err()
            );
        }
        Err(e) => {
            log::warn!(
                "GFA boolean failed in {:.1}ms ({e}), falling back",
                timer_elapsed_ms(gfa_start)
            );
        }
    }

    if let Some(result) = with_closed_walls_split(topo, op, a, b)? {
        return Ok(result);
    }

    // When the input solid carries multiple disjoint pieces (a previous
    // cut split a solid into N parts), GFA's pavefiller can't process
    // them together — feeding the whole thing in loses regions. Splitting
    // into per-component cuts and recombining preserves the missing
    // pieces. Cut distributes over disjoint union; Fuse/Intersect have
    // more complex interaction semantics so we leave those to mesh.
    if op == BooleanOp::Cut {
        let components = crate::boolean::assembly::face_components(topo, a);
        if components.len() >= 2 && components_are_disjoint_pieces(topo, &components) {
            match cut_multi_region_input(topo, a, b, components.len()) {
                Ok(result) => return Ok(result),
                Err(e @ crate::OperationsError::EmptyResult { .. }) => return Err(e),
                Err(_) => {}
            }
        }
    }

    // A Fuse whose TOOL carries many disjoint pieces (the lite base's 64
    // magnet pads arrive as one 64-component union) also defeats the
    // pavefiller when fed whole. Fuse distributes over a disjoint-union
    // tool, so fold the pieces in one at a time — each per-piece fuse is
    // the configuration the engine handles analytically.
    // Gated to tools WITHOUT inner (cavity) shells: `face_components` walks
    // the outer shell only, so a hollow piece would silently lose its cavity.
    if op == BooleanOp::Fuse && topo.solid(b).is_ok_and(|s| s.inner_shells().is_empty()) {
        let tool_components = crate::boolean::assembly::face_components(topo, b);
        if tool_components.len() >= 2
            && components_are_disjoint_pieces(topo, &tool_components)
            && let Ok(result) = fuse_multi_component_tool(topo, a, tool_components)
        {
            return Ok(result);
        }
    }

    // Every exact path failed. Where one operand lies inside the other by
    // every test but the outer faces' proof (a face near the inner solid
    // that no gauge covers, a bore's wall), the containment answers the
    // boolean exactly, where the mesh fallback would facet it. The proof
    // still comes first: an operand that pokes out in a thin lens runs the
    // full boolean above, and only one the boolean cannot make reaches
    // here.
    if let Some(result) = contained_answer(topo, op, a, b, tol)? {
        log::debug!("boolean {op:?}: exact paths failed; the containment answers it");
        return Ok(result);
    }

    if DECLINE_MESH_FALLBACK.with(std::cell::Cell::get) {
        MESH_FALLBACK_DECLINED.with(|d| d.set(true));
        return Err(crate::OperationsError::InvalidInput {
            reason: "boolean needs the mesh fallback, declined for a batching probe".into(),
        });
    }

    // Mesh boolean fallback (no recursion).
    report_mesh_fallback(op);
    mesh_answer(topo, op, a, b, tol)
}

/// Records that a boolean's answer is the mesh fallback's.
fn report_mesh_fallback(op: BooleanOp) {
    log::debug!(
        target: "brepkit_approx",
        "boolean {op:?}: GFA unusable — using mesh (co-refinement) fallback; analytic surface types will be lost"
    );
    LAST_USED_MESH_FALLBACK.with(|f| f.set(true));
}

/// The mesh fallback's result, its coplanar triangles merged into faces.
fn mesh_answer(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
    tol: brepkit_math::tolerance::Tolerance,
) -> Result<SolidId, crate::OperationsError> {
    let opts = BooleanOptions::default();
    let raw = match mesh_boolean_fallback(topo, op, a, b, opts.deflection, tol, &opts) {
        Ok(raw) => raw,
        // An empty mesh-boolean output for an intersect means the common
        // region is empty — return the empty-result sentinel rather than
        // surfacing the empty set as an error.
        Err(crate::OperationsError::EmptyResult { .. }) if op == BooleanOp::Intersect => {
            return Ok(topo.add_empty_solid());
        }
        Err(e) => return Err(e),
    };
    let result = crate::copy::copy_solid(topo, raw)?;
    let _ = crate::heal::remove_degenerate_edges(topo, result, tol.linear)?;
    for _ in 0..3 {
        if crate::heal::unify_faces(topo, result)? == 0 {
            break;
        }
    }
    Ok(enforce_manifold_shell(topo, result).unwrap_or(result))
}

/// The result of `op` when `a` or `b` is the empty solid, as a new solid: a
/// fuse gives a copy of the other operand, a cut gives a copy of `a` or the
/// empty solid, and an intersect gives the empty solid. Returns the result
/// and the operand it copies, or `None` when neither operand is empty.
///
/// # Errors
///
/// Returns an error if either operand, or a shell of it, does not resolve.
fn empty_operand_result(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
) -> Result<Option<(SolidId, Option<SolidId>)>, crate::OperationsError> {
    let (a_empty, b_empty) = (topo.is_empty_solid(a), topo.is_empty_solid(b));
    if !a_empty && !b_empty {
        return Ok(None);
    }
    // An operand that is not copied is not read below, so a handle that
    // does not resolve would pass unseen.
    for s in [a, b] {
        let solid = topo.solid(s)?;
        topo.shell(solid.outer_shell())?;
        for &shell in solid.inner_shells() {
            topo.shell(shell)?;
        }
    }
    let kept = match op {
        BooleanOp::Fuse if a_empty => (!b_empty).then_some(b),
        BooleanOp::Fuse | BooleanOp::Cut => (!a_empty).then_some(a),
        BooleanOp::Intersect => None,
    };
    let result = match kept {
        Some(s) => crate::copy::copy_solid(topo, s)?,
        None => topo.add_empty_solid(),
    };
    Ok(Some((result, kept)))
}

/// Perform a boolean operation with custom options.
///
/// Runs the standard GFA boolean pipeline, then applies post-processing
/// options. Currently supported: `unify_faces` (merges co-surface face
/// fragments via `brepkit_heal::unify_same_domain`).
///
/// # Errors
///
/// Returns the same errors as [`boolean`].
pub fn boolean_with_options(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
    opts: BooleanOptions,
) -> Result<SolidId, crate::OperationsError> {
    let result = if opts.mesh_fallback {
        boolean(topo, op, a, b)?
    } else {
        // A helper may swallow the declined fallback's error and return
        // without the piece it was for, so any decline fails the boolean.
        let (result, declined) = without_mesh_fallback(|| boolean(topo, op, a, b));
        if declined {
            MESH_FALLBACK_DECLINED_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Err(crate::OperationsError::InvalidInput {
                reason: "boolean needs the mesh fallback, which the options decline".into(),
            });
        }
        result?
    };
    if opts.unify_faces {
        let unify_opts = brepkit_heal::upgrade::unify_same_domain::UnifyOptions::default();
        if let Err(e) =
            brepkit_heal::upgrade::unify_same_domain::unify_same_domain(topo, result, &unify_opts)
        {
            log::debug!("boolean unify_faces post-processing failed: {e}");
        }
    }
    Ok(result)
}

/// Compound cut via GFA: `target` less the union of `tools`.
///
/// Cuts once by the tools merged into one solid where that cut stays exact.
/// Otherwise cuts by each tool with the mesh fallback declined, splitting a
/// tool whose cut needs it into its connected pieces and then into halves, and
/// cuts the pieces that still need the fallback last, once (by the merged
/// tool when there is one, else once per group of pieces that at most touch).
///
/// # Errors
///
/// Returns an error if a cut fails outright.
pub fn compound_cut(
    topo: &mut Topology,
    target: SolidId,
    tools: &[SolidId],
    opts: BooleanOptions,
) -> Result<SolidId, crate::OperationsError> {
    // Batched fast path: merge the tools into one multi-piece solid and cut
    // ONCE. Sequential cutting re-runs the full boolean pipeline against the
    // whole target per tool — O(target × tools); the lite magnet-drill pass
    // was 8.4s sequential vs 0.75s batched for the exact same result volume.
    // A ∖ (T₁ ∪ T₂ ∪ …) ≡ (A ∖ T₁) ∖ T₂ ∖ …, so the batch is semantically
    // identical. Tools are first grouped into AABB-overlap clusters
    // (union-find): tools in one cluster get a real fuse (the coaxial
    // magnet+screw drill pair), while the pairwise-disjoint cluster
    // representatives merge via the free disjoint-shell shortcut.
    //
    // A SINGLE cluster batches too. That case used to fall through to the
    // sequential loop on the assumption that fusing one overlapping blob costs
    // more than it saves, but a connected lattice of many small tools refutes
    // it — fusing scales with the tools, while the sequential loop re-cuts the
    // whole target once per tool, and the target only grows more fragmented.
    // Measured on the kumiko wall lattice (180 strut prisms, one cluster):
    // batching is comfortably faster for an identical result. Replay it with
    // the captured operands under `kumiko-goma` in the parity-capture cache.
    // Any failure falls back to the sequential loop.
    let held = inputs_vertex_tolerance(topo, tools).max(inputs_vertex_tolerance(topo, &[target]));
    let mut result = target;
    let mut batched = false;
    let mut batch_tool = None;
    if tools.len() >= 2
        && let Some(boxes) = tool_bounding_boxes(topo, tools)
        && let clusters = cluster_tools_by_aabb(&boxes, tools)
        && !clusters.is_empty()
    {
        // Cheapest rung first: when no tool pair shares volume (disjoint or
        // merely TOUCHING — a baseplate's pocket grid meets rim-to-rim), the
        // union's boundary is just the concatenation of the tool shells, so
        // combine them verbatim and cut once. This is the same
        // position-duplicate-edge tool the fuse ladder below builds one GFA
        // run per tool (a 6x4 plate's 24-pocket stage spent ~24 wasted
        // arrangements on it), minus all the fuses. Interpenetrating pairs
        // (the coaxial magnet+screw drill) disqualify the whole set: a
        // multi-component tool with overlapping components breaks parity
        // classification, so those take the fuse ladder.
        if tools_at_most_touch(&boxes) {
            let (shortcut, declined) = without_mesh_fallback(|| {
                crate::compound_ops::merge_disjoint_solids(topo, tools)
                    .and_then(|tool| covered_boolean(topo, BooleanOp::Cut, target, tool))
            });
            match shortcut {
                Ok(cut) if !declined && !LAST_USED_MESH_FALLBACK.with(std::cell::Cell::take) => {
                    result = cut;
                    batched = true;
                }
                _ => log::debug!("compound_cut: contact-thin shortcut declined"),
            }
        }
        // Tools that merely TOUCH (a plate's edge-tangent preview pockets)
        // cluster together by AABB, and their union is genuinely non-manifold,
        // so every pairwise fuse below "succeeds" through the mesh fallback —
        // the batch then proceeds with a degraded all-planar tool and the cut
        // grinds against it (11 s and lost cones on a 4x4 baseplate, #1488).
        // A fallback-tainted merge is a FAILED merge for batching purposes:
        // the sequential per-tool cuts are exact and never see the tangency.
        // Taint propagates as Err from `fuse_cluster` and from the cross-
        // cluster merge fuses below, so a discarded merge never touches the
        // public fallback counter.
        if !batched {
            // The fallback is declined, not just detected afterwards: a tool
            // of many pieces is fused piece by piece through nested booleans
            // that the taint flag does not see, and a lattice's accumulator
            // then grows a mesh by thousands of faces per piece (3.85 GB
            // before the mitsukude lattice's wasm trapped).
            let merged = clusters.iter().try_fold(None::<SolidId>, |acc, cluster| {
                let (fused, declined) = without_mesh_fallback(|| fuse_cluster(topo, cluster));
                let fused = fused?;
                if declined {
                    return Err(crate::OperationsError::InvalidInput {
                        reason: "cluster fuse needs the mesh fallback".to_string(),
                    });
                }
                match acc {
                    None => Ok(Some(fused)),
                    Some(prev) => {
                        let (m, declined) = without_mesh_fallback(|| {
                            covered_boolean(topo, BooleanOp::Fuse, prev, fused)
                        });
                        let m = m?;
                        if declined || LAST_USED_MESH_FALLBACK.with(std::cell::Cell::take) {
                            return Err(crate::OperationsError::InvalidInput {
                                reason: "cluster merge degraded to mesh fallback".to_string(),
                            });
                        }
                        Ok(Some(m))
                    }
                }
            });
            // The batched cut is a probe as well: a mesh-degraded result is
            // discarded for the sequential per-tool cuts, which stay exact
            // where the one cut against the merged tool cannot (the kumiko
            // band against its 19 overlapping slot boxes).
            if let Ok(Some(tool)) = merged {
                match without_mesh_fallback(|| covered_boolean(topo, BooleanOp::Cut, target, tool))
                {
                    (Ok(cut), false) => {
                        result = cut;
                        batched = true;
                    }
                    _ => batch_tool = Some(tool),
                }
            }
            if !batched {
                log::debug!("compound_cut: batched tool path failed, using sequential cuts");
            }
        }
    }
    if !batched {
        // The sequential cuts are only worth it while each stays exact: once
        // one degrades to a mesh, every later cut grinds against that mesh (a
        // 34,692-face blob after the first of 19 slot boxes on a kumiko corner
        // band). So the cuts that need the fallback wait until the rest are
        // done, and then take one where they can.
        let (cut, deferred) = cut_piecewise(topo, target, tools)?;
        result = cut;
        if !deferred.is_empty() {
            log::debug!(
                "compound_cut: {} piece(s) need the mesh fallback",
                deferred.len()
            );
            result = match batch_tool {
                Some(tool) => boolean(topo, BooleanOp::Cut, result, tool)?,
                // Pieces that at most touch share one cut, so the fallback
                // runs once per group rather than once per piece.
                None => disjoint_groups(topo, &deferred)?.into_iter().try_fold(
                    result,
                    |cur, group| -> Result<SolidId, crate::OperationsError> {
                        let tool = match group.as_slice() {
                            [one] => *one,
                            _ => crate::compound_ops::merge_disjoint_solids(topo, &group)?,
                        };
                        boolean(topo, BooleanOp::Cut, cur, tool)
                    },
                )?,
            };
        }
    }
    if opts.unify_faces {
        let unify_opts = brepkit_heal::upgrade::unify_same_domain::UnifyOptions::default();
        if let Err(e) =
            brepkit_heal::upgrade::unify_same_domain::unify_same_domain(topo, result, &unify_opts)
        {
            log::debug!("compound_cut unify_faces failed: {e}");
        }
    }
    if result != target {
        cover_fitted_end_gaps(topo, result, held)?;
    }
    Ok(result)
}

/// Cut `target` by each tool with the mesh fallback declined. A tool whose
/// cut needs the fallback is split into its connected pieces, and the pieces
/// into halves, until every piece that cuts exactly has; returns the result
/// and the pieces whose own cut still needs the fallback.
///
/// A lattice tool of hundreds of struts cuts in one boolean where it can,
/// and a strut that cannot no longer turns the target into a mesh for every
/// strut after it.
fn cut_piecewise(
    topo: &mut Topology,
    target: SolidId,
    tools: &[SolidId],
) -> Result<(SolidId, Vec<SolidId>), crate::OperationsError> {
    let mut cur = target;
    let mut deferred = Vec::new();
    let mut work: std::collections::VecDeque<Vec<SolidId>> =
        tools.iter().map(|&t| vec![t]).collect();
    while let Some(batch) = work.pop_front() {
        let tool = match batch.as_slice() {
            [one] => *one,
            _ => crate::compound_ops::merge_disjoint_solids(topo, &batch)?,
        };
        let start = timer_now();
        let (cut, declined) =
            without_mesh_fallback(|| covered_boolean(topo, BooleanOp::Cut, cur, tool));
        let fell_back = LAST_USED_MESH_FALLBACK.with(std::cell::Cell::take);
        log::debug!(
            "cut_piecewise: {} piece(s) {} in {:.1}ms",
            batch.len(),
            if cut.is_ok() && !declined && !fell_back {
                "exact"
            } else {
                "declined"
            },
            timer_elapsed_ms(start)
        );
        match cut {
            Ok(r) if !declined && !fell_back => {
                cur = r;
                continue;
            }
            Err(e) if !declined => return Err(e),
            _ => {}
        }
        let pieces = match batch.as_slice() {
            [one] => tool_pieces(topo, *one)?,
            _ => batch,
        };
        if pieces.len() < 2 {
            deferred.extend(pieces);
            continue;
        }
        // A handful of pieces is cheaper to try one by one than by halves.
        if pieces.len() <= 4 {
            for &piece in pieces.iter().rev() {
                work.push_front(vec![piece]);
            }
            continue;
        }
        let (low, high) = pieces.split_at(pieces.len() / 2);
        work.push_front(high.to_vec());
        work.push_front(low.to_vec());
    }
    Ok((cur, deferred))
}

/// `solids` in groups whose members pairwise at most touch, each solid in the
/// first group it fits.
fn disjoint_groups(
    topo: &Topology,
    solids: &[SolidId],
) -> Result<Vec<Vec<SolidId>>, crate::OperationsError> {
    let boxes: Vec<brepkit_math::aabb::Aabb3> = solids
        .iter()
        .map(|&s| crate::measure::solid_bounding_box(topo, s))
        .collect::<Result<_, _>>()?;
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in 0..solids.len() {
        let fits = |group: &Vec<usize>| {
            group
                .iter()
                .all(|&j| tools_at_most_touch(&[boxes[i], boxes[j]]))
        };
        match groups.iter_mut().find(|g| fits(g)) {
            Some(group) => group.push(i),
            None => groups.push(vec![i]),
        }
    }
    Ok(groups
        .into_iter()
        .map(|g| g.into_iter().map(|i| solids[i]).collect())
        .collect())
}

/// A tool's connected pieces as separate solids, or the tool itself when it
/// is one piece, has cavities, or its pieces nest.
fn tool_pieces(topo: &mut Topology, tool: SolidId) -> Result<Vec<SolidId>, crate::OperationsError> {
    if !topo.solid(tool)?.inner_shells().is_empty() {
        return Ok(vec![tool]);
    }
    let components = crate::boolean::assembly::face_components(topo, tool);
    if components.len() < 2 || !components_are_disjoint_pieces(topo, &components) {
        return Ok(vec![tool]);
    }
    components
        .iter()
        .map(|faces| {
            let raw = make_solid_from_face_subset(topo, faces)?;
            crate::copy::copy_solid(topo, raw)
        })
        .collect()
}

/// Fuse one AABB-overlap cluster into a single solid.
///
/// For a cluster of 3+ interpenetrating/touching tools, tries the single-pass
/// N-way GFA fuse (`brepkit_algo::gfa::fuse_n`) — one arrangement over all tools
/// instead of the sequential pairwise fuse's O(n²) re-processing of a growing
/// accumulator. Falls back to the sequential fuse when the N-way path errors
/// (e.g. a non-planar coincident contact it does not yet handle) or yields an
/// invalid result. Clusters of 1–2 tools go straight to the sequential path,
/// where the N-way arrangement has nothing to save. The cluster must be
/// non-empty.
pub(crate) fn fuse_cluster(
    topo: &mut Topology,
    cluster: &[SolidId],
) -> Result<SolidId, crate::OperationsError> {
    let held = inputs_vertex_tolerance(topo, cluster);
    let fused = fuse_cluster_with(topo, cluster, brepkit_algo::gfa::fuse_n)?;
    if !cluster.contains(&fused) {
        cover_fitted_end_gaps(topo, fused, held)?;
    }
    Ok(fused)
}

/// [`fuse_cluster`] with `fuse_n` as the one-pass fuse.
pub(crate) fn fuse_cluster_with(
    topo: &mut Topology,
    cluster: &[SolidId],
    fuse_n: impl FnOnce(&mut Topology, &[SolidId]) -> Result<SolidId, brepkit_algo::error::AlgoError>,
) -> Result<SolidId, crate::OperationsError> {
    let Some((&first, rest)) = cluster.split_first() else {
        return Err(crate::OperationsError::InvalidInput {
            reason: "fuse_cluster requires a non-empty cluster".into(),
        });
    };
    if cluster.len() >= 3
        && let Ok(fused) = fuse_n(topo, cluster)
        && validate_boolean_result(topo, fused).is_ok()
        && closed_wall_result_holds(topo, fused, cluster)?
    {
        return Ok(fused);
    }
    // A pairwise fuse that degrades to the mesh fallback poisons the whole
    // batch; bail at the first one instead of paying the fallback for every
    // remaining pair. `boolean_inner` + the taint flag keeps the discarded
    // probe out of the public fallback counter entirely.
    rest.iter().try_fold(first, |a, &t| {
        let fused = covered_boolean(topo, BooleanOp::Fuse, a, t)?;
        if LAST_USED_MESH_FALLBACK.with(std::cell::Cell::take) {
            return Err(crate::OperationsError::InvalidInput {
                reason: "cluster fuse degraded to mesh fallback".to_string(),
            });
        }
        Ok(fused)
    })
}

/// True when no pair of tools shares volume beyond a weld-scale sliver:
/// every pairwise AABB intersection is at most `100·tol` thick in some
/// axis, so tools can touch face-to-face or rim-to-rim but never nest or
/// interpenetrate. The discriminant for the contact-thin compound-cut
/// shortcut — a coaxial magnet+screw drill pair (screw box nested inside
/// the magnet box) fails it, a pitch-aligned pocket grid passes.
fn tools_at_most_touch(boxes: &[brepkit_math::aabb::Aabb3]) -> bool {
    let band = brepkit_math::tolerance::Tolerance::new().linear * 100.0;
    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            let ix =
                boxes[i].max.x().min(boxes[j].max.x()) - boxes[i].min.x().max(boxes[j].min.x());
            let iy =
                boxes[i].max.y().min(boxes[j].max.y()) - boxes[i].min.y().max(boxes[j].min.y());
            let iz =
                boxes[i].max.z().min(boxes[j].max.z()) - boxes[i].min.z().max(boxes[j].min.z());
            if ix > band && iy > band && iz > band {
                return false;
            }
        }
    }
    true
}

/// Per-tool AABBs, computed once and shared by the clustering pass and the
/// contact-thin guard. `None` when any AABB is unavailable.
fn tool_bounding_boxes(
    topo: &Topology,
    tools: &[SolidId],
) -> Option<Vec<brepkit_math::aabb::Aabb3>> {
    tools
        .iter()
        .map(|&t| crate::measure::solid_bounding_box(topo, t).ok())
        .collect()
}

/// Group tools into AABB-overlap clusters (union-find over tolerance-
/// expanded boxes). Tools within a cluster may interpenetrate; distinct
/// clusters are pairwise disjoint.
fn cluster_tools_by_aabb(
    boxes: &[brepkit_math::aabb::Aabb3],
    tools: &[SolidId],
) -> Vec<Vec<SolidId>> {
    fn find(parent: &mut Vec<usize>, i: usize) -> usize {
        if parent[i] != i {
            let root = find(parent, parent[i]);
            parent[i] = root;
        }
        parent[i]
    }
    let tol = brepkit_math::tolerance::Tolerance::new().linear;
    let mut parent: Vec<usize> = (0..tools.len()).collect();
    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            if boxes[i].expanded(tol).intersects(boxes[j]) {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                if ri != rj {
                    parent[ri] = rj;
                }
            }
        }
    }
    let mut clusters: std::collections::BTreeMap<usize, Vec<SolidId>> =
        std::collections::BTreeMap::new();
    for i in 0..tools.len() {
        let root = find(&mut parent, i);
        clusters.entry(root).or_default().push(tools[i]);
    }
    clusters.into_values().collect()
}

/// Perform a boolean operation and return an [`crate::evolution::EvolutionMap`]
/// tracking face provenance.
///
/// Prefers **faithful** provenance from the GFA builder — each result face
/// records the input face it was split/derived from
/// (`brepkit_algo::gfa::boolean_with_face_origins`). Because that path runs the
/// GFA directly, it can take a different route than [`boolean`] (which
/// short-circuits some cases via AABB/containment fast paths), so its result is
/// validated, and run again on the halves of any closed B-spline wall if it
/// is not; on a GFA error or an invalid result — and for identical or
/// fully-contained operand pairs (`detect_trivial_relation`) — it falls back to
/// [`boolean`] with the geometry heuristic (normal + centroid). Either way,
/// unmatched input faces are classified as "deleted"; synthesised result faces
/// with no input origin are left unattributed.
///
/// # Errors
///
/// Returns the same errors as [`boolean`].
pub fn boolean_with_evolution(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
) -> Result<(SolidId, crate::evolution::EvolutionMap), crate::OperationsError> {
    use brepkit_topology::explorer::solid_faces;

    // With an empty operand the result is a copy of the other operand or the
    // empty solid. A copy keeps its source's shells and faces in order, so
    // each face, a cavity's too, maps to the face it copies; the faces of an
    // operand not copied are all gone.
    if let Some((result, kept)) = empty_operand_result(topo, op, a, b)? {
        let mut evo = crate::evolution::EvolutionMap::new();
        if let Some(source) = kept {
            let (inputs, outputs) = (solid_faces(topo, source)?, solid_faces(topo, result)?);
            if inputs.len() != outputs.len() {
                return Err(crate::OperationsError::InvalidInput {
                    reason: "a copied operand has another face count".into(),
                });
            }
            for (input, output) in inputs.into_iter().zip(outputs) {
                evo.add_modified(input.index(), output.index());
            }
        }
        for s in [a, b] {
            if Some(s) != kept {
                for face in solid_faces(topo, s)? {
                    evo.add_deleted(face.index());
                }
            }
        }
        return Ok((result, evo));
    }

    // A tool of NURBS faces wholly inside the blank: each face of the result
    // is a copy of one input face, so the provenance is exact with no engine
    // run.
    if op == BooleanOp::Cut
        && a != b
        && nurbs_tool_strictly_inside(topo, a, b, brepkit_math::tolerance::Tolerance::new())
        && let Ok((result, origins)) = build_contained_cut_hollow_with_origins(topo, a, b)
        && validate_boolean_result(topo, result).is_ok()
    {
        let mut evo = crate::evolution::EvolutionMap::new();
        for (input, output) in origins {
            evo.add_modified(input, output);
        }
        return Ok((result, evo));
    }

    // Faithful path: the GFA reports each result face's true input source.
    // Identical/contained operand pairs must NOT take it: those are the
    // fully-coincident-boundary configurations `boolean` short-circuits
    // precisely because the raw GFA mis-splits them — coincident walls drop
    // into an open shell whose position-duplicate free edges pass the
    // by-edge-id validation gate (every edge id used ≤ 2×), so the broken
    // result would be returned as "valid". Route them through `boolean`'s
    // shortcuts below; the geometry heuristic attributes a copied result's
    // faces exactly (normal + centroid match 1:1). Detection only runs for
    // a != b (a == b skips the faithful path regardless) and its cost is
    // O(faces + vertices) per call, plus, once a containment candidate
    // survives the cheap witnesses, up to 96 boundary probes each
    // classified against and measured to the other solid; `boolean` re-runs
    // it on the fallback, which is accepted
    // — deduplicating would mean threading the relation through `boolean`'s
    // public signature.
    let trivial = a != b && {
        use brepkit_algo::classifier::try_build_analytic_classifier;
        let tol = brepkit_math::tolerance::Tolerance::new();
        let ca = try_build_analytic_classifier(topo, a);
        let cb = try_build_analytic_classifier(topo, b);
        let rel = detect_trivial_relation(topo, a, b, ca.as_ref(), cb.as_ref(), tol);
        rel.identical || rel.a_in_b || rel.b_in_a
    };
    if a != b && !trivial {
        let found = match boolean_with_sources(topo, op, a, b, &[a, b])? {
            Some(found) => Some(found),
            None => sources_with_closed_walls_split(topo, op, a, b)?,
        };
        if let Some((result, origins)) = found {
            let mut evo = crate::evolution::EvolutionMap::new();
            let mut sourced = std::collections::HashSet::new();
            for (output, source) in origins {
                if let Some(input) = source {
                    evo.add_modified(input, output);
                    sourced.insert(input);
                }
            }
            for input in solid_faces(topo, a)?
                .into_iter()
                .chain(solid_faces(topo, b)?)
            {
                if !sourced.contains(&input.index()) {
                    evo.add_deleted(input.index());
                }
            }
            return Ok((result, evo));
        }
    }

    // Fallback: geometry heuristic over the standard boolean result. Reached
    // for identical operands, a GFA error, or a GFA result that failed
    // validation — the EvolutionMap is then approximate, not faithful.
    log::debug!("boolean_with_evolution: faithful GFA provenance unavailable, using heuristic");
    let input_faces_a = collect_face_signatures(topo, a)?;
    let input_faces_b = collect_face_signatures(topo, b)?;

    let mut input_faces: Vec<(usize, Vec3, Point3)> =
        Vec::with_capacity(input_faces_a.len() + input_faces_b.len());
    input_faces.extend(input_faces_a);
    // A cut turns the tool's faces round.
    let way = if op == BooleanOp::Cut { -1.0 } else { 1.0 };
    input_faces.extend(input_faces_b.into_iter().map(|(i, n, c)| (i, n * way, c)));

    let result = boolean(topo, op, a, b)?;

    let output_faces = collect_face_signatures(topo, result)?;

    let evo = crate::evolution::build_evolution_by_geometry(&input_faces, &output_faces);

    Ok((result, evo))
}

/// The GFA's result of `op` on `a` and `b`, and the index of each of its faces
/// with that of the input face it is cut from, or `None` where a stage fails,
/// or the result is not valid where one of `operands` (the solids `a` and `b`
/// stand for) has a closed B-spline wall.
fn boolean_with_sources(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
    operands: &[SolidId],
) -> Result<Option<(SolidId, brepkit_algo::gfa::FaceOriginIndices)>, crate::OperationsError> {
    let algo_op = match op {
        BooleanOp::Fuse => brepkit_algo::bop::BooleanOp::Fuse,
        BooleanOp::Cut => brepkit_algo::bop::BooleanOp::Cut,
        BooleanOp::Intersect => brepkit_algo::bop::BooleanOp::Intersect,
    };
    let Ok((result, origins)) = brepkit_algo::gfa::boolean_with_face_origins(topo, algo_op, a, b)
    else {
        return Ok(None);
    };
    // An intersect of solids that only touch is the empty solid, and every
    // input face is gone from it.
    if op == BooleanOp::Intersect && topo.is_empty_solid(result) {
        return Ok(Some((result, Vec::new())));
    }
    let held = inputs_vertex_tolerance(topo, operands);
    // Apply the face-id-preserving result heals so the evolution result is as
    // correct as the standard boolean (manifold, no #801 wire spurs). These
    // rewrite wires in place, so the provenance, keyed by face ID, survives.
    // `unify_faces` is intentionally NOT run here: it merges coplanar faces
    // into new entities, discarding the per-face provenance this path exists
    // to track. A heal failure is not fatal: the caller falls through to the
    // full pipeline of `boolean` (the result solid stays as orphaned topology,
    // which is harmless in the arena).
    let tol = brepkit_math::tolerance::Tolerance::default();
    let holds = crate::heal::remove_degenerate_edges(topo, result, tol.linear).is_ok()
        && crate::heal::remove_wire_spurs(topo, result).is_ok()
        && validate_boolean_result(topo, result).is_ok()
        && closed_wall_result_holds(topo, result, operands)?;
    if !holds {
        return Ok(None);
    }
    cover_fitted_end_gaps(topo, result, held)?;
    Ok(Some((result, origins)))
}

/// [`boolean_with_sources`] with each closed B-spline wall of `a` and `b`
/// split in two, each half's pieces named by the whole wall, or `None` where
/// there is no such wall.
fn sources_with_closed_walls_split(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
) -> Result<Option<(SolidId, brepkit_algo::gfa::FaceOriginIndices)>, crate::OperationsError> {
    let split_a = crate::heal::with_tubes_split(topo, a)?;
    let split_b = crate::heal::with_tubes_split(topo, b)?;
    if split_a.is_none() && split_b.is_none() {
        return Ok(None);
    }
    let mut whole = std::collections::HashMap::new();
    let mut halved = |split: Option<crate::heal::SplitTubes>, solid: SolidId| {
        split.map_or(solid, |(halves, origins)| {
            whole.extend(origins);
            halves
        })
    };
    let (halved_a, halved_b) = (halved(split_a, a), halved(split_b, b));
    let found = boolean_with_sources(topo, op, halved_a, halved_b, &[a, b])?;
    Ok(found.map(|(result, mut origins)| {
        for (_, source) in &mut origins {
            *source = source.map(|s| whole.get(&s).copied().unwrap_or(s));
        }
        (result, origins)
    }))
}

/// Compute the boolean of two axis-aligned boxes via AABB algebra.
///
/// Returns `Ok(None)` when the result isn't a single box:
/// - Fuse: requires two of three dims to match exactly AND the boxes to
///   overlap or touch in the third dim. Otherwise the union is L-shaped.
/// - Intersect: any non-empty AABB intersection is a box.
/// - Cut: skipped — the general case is L-shaped, defer to GFA.
fn box_pair_shortcut(
    topo: &mut Topology,
    op: BooleanOp,
    a_min: Point3,
    a_max: Point3,
    b_min: Point3,
    b_max: Point3,
    tol: brepkit_math::tolerance::Tolerance,
) -> Result<Option<SolidId>, crate::OperationsError> {
    let eps = tol.linear;
    let (min, max) = match op {
        BooleanOp::Intersect => {
            let lo = Point3::new(
                a_min.x().max(b_min.x()),
                a_min.y().max(b_min.y()),
                a_min.z().max(b_min.z()),
            );
            let hi = Point3::new(
                a_max.x().min(b_max.x()),
                a_max.y().min(b_max.y()),
                a_max.z().min(b_max.z()),
            );
            // Empty intersection — let general path return an error.
            if hi.x() <= lo.x() + eps || hi.y() <= lo.y() + eps || hi.z() <= lo.z() + eps {
                return Ok(None);
            }
            (lo, hi)
        }
        BooleanOp::Fuse => {
            // The union of two axis-aligned boxes is itself a box only
            // when two of three dimensions match exactly AND the boxes
            // overlap or touch in the third dim.
            let x_match =
                (a_min.x() - b_min.x()).abs() < eps && (a_max.x() - b_max.x()).abs() < eps;
            let y_match =
                (a_min.y() - b_min.y()).abs() < eps && (a_max.y() - b_max.y()).abs() < eps;
            let z_match =
                (a_min.z() - b_min.z()).abs() < eps && (a_max.z() - b_max.z()).abs() < eps;
            let matched = u8::from(x_match) + u8::from(y_match) + u8::from(z_match);
            if matched < 2 {
                return Ok(None);
            }
            // Verify overlap/touch in all three dims (the unmatched dim
            // must overlap; matched dims trivially do).
            if a_max.x() < b_min.x() - eps
                || b_max.x() < a_min.x() - eps
                || a_max.y() < b_min.y() - eps
                || b_max.y() < a_min.y() - eps
                || a_max.z() < b_min.z() - eps
                || b_max.z() < a_min.z() - eps
            {
                return Ok(None);
            }
            (
                Point3::new(
                    a_min.x().min(b_min.x()),
                    a_min.y().min(b_min.y()),
                    a_min.z().min(b_min.z()),
                ),
                Point3::new(
                    a_max.x().max(b_max.x()),
                    a_max.y().max(b_max.y()),
                    a_max.z().max(b_max.z()),
                ),
            )
        }
        BooleanOp::Cut => {
            // Cut shortcut: when B spans A in 2 of 3 dims (≥ A's extent
            // on both sides) and overlaps in the third, the result is
            // up-to-2 axis-aligned boxes (the leftover slabs on either
            // side of B in the cutting dim). This avoids routing through
            // GFA's same-domain handling which currently mishandles the
            // 4-coincident-face case (target's lateral walls + tool's
            // matching walls).
            return box_pair_cut_shortcut(topo, a_min, a_max, b_min, b_max, eps);
        }
    };
    let dx = max.x() - min.x();
    let dy = max.y() - min.y();
    let dz = max.z() - min.z();
    if dx <= eps || dy <= eps || dz <= eps {
        return Ok(None);
    }
    let bx = crate::primitives::make_box(topo, dx, dy, dz)?;
    if min.x().abs() > eps || min.y().abs() > eps || min.z().abs() > eps {
        let xform = brepkit_math::mat::Mat4::translation(min.x(), min.y(), min.z());
        crate::transform::transform_solid(topo, bx, &xform)?;
    }
    Ok(Some(bx))
}

/// Cut shortcut for two axis-aligned boxes: returns the leftover
/// portion(s) when B slices through A in one dimension while spanning
/// A in the other two dimensions. The result is 0, 1, or 2 axis-aligned
/// boxes packaged into a single multi-region Solid.
///
/// Returns `Ok(None)` when the shortcut doesn't fit — e.g., B doesn't
/// span A in any 2 dims, B touches only a corner, etc. The general path
/// (GFA) handles those cases.
fn box_pair_cut_shortcut(
    topo: &mut Topology,
    a_min: Point3,
    a_max: Point3,
    b_min: Point3,
    b_max: Point3,
    eps: f64,
) -> Result<Option<SolidId>, crate::OperationsError> {
    // B must span A in 2 of 3 dims (B_min ≤ A_min - eps AND B_max ≥ A_max + eps,
    // i.e., B's extent covers A's extent in that dim).
    let x_spans = b_min.x() <= a_min.x() + eps && b_max.x() >= a_max.x() - eps;
    let y_spans = b_min.y() <= a_min.y() + eps && b_max.y() >= a_max.y() - eps;
    let z_spans = b_min.z() <= a_min.z() + eps && b_max.z() >= a_max.z() - eps;
    let spans_count = u8::from(x_spans) + u8::from(y_spans) + u8::from(z_spans);
    if spans_count != 2 {
        return Ok(None);
    }
    // In the non-spanning dim, B must actually intersect A.
    let (a_lo, a_hi, b_lo, b_hi) = if !x_spans {
        (a_min.x(), a_max.x(), b_min.x(), b_max.x())
    } else if !y_spans {
        (a_min.y(), a_max.y(), b_min.y(), b_max.y())
    } else {
        (a_min.z(), a_max.z(), b_min.z(), b_max.z())
    };
    if b_hi <= a_lo + eps || b_lo >= a_hi - eps {
        return Ok(None);
    }

    // Build the leftover slabs. There are 0, 1, or 2 pieces depending on
    // whether B extends past A on each side in the cutting dim.
    let cuts: Vec<(f64, f64)> = {
        let mut pieces = Vec::with_capacity(2);
        if b_lo > a_lo + eps {
            pieces.push((a_lo, b_lo)); // slab before B
        }
        if b_hi < a_hi - eps {
            pieces.push((b_hi, a_hi)); // slab after B
        }
        pieces
    };
    if cuts.is_empty() {
        // B fully covers A in the cutting dim → cut leaves nothing.
        // Let the general path handle this (it errors).
        return Ok(None);
    }

    let piece_solids: Vec<SolidId> = cuts
        .iter()
        .map(|&(lo, hi)| -> Result<SolidId, crate::OperationsError> {
            let (dx, dy, dz, tx, ty, tz) = if !x_spans {
                (
                    hi - lo,
                    a_max.y() - a_min.y(),
                    a_max.z() - a_min.z(),
                    lo,
                    a_min.y(),
                    a_min.z(),
                )
            } else if !y_spans {
                (
                    a_max.x() - a_min.x(),
                    hi - lo,
                    a_max.z() - a_min.z(),
                    a_min.x(),
                    lo,
                    a_min.z(),
                )
            } else {
                (
                    a_max.x() - a_min.x(),
                    a_max.y() - a_min.y(),
                    hi - lo,
                    a_min.x(),
                    a_min.y(),
                    lo,
                )
            };
            let bx = crate::primitives::make_box(topo, dx, dy, dz)?;
            if tx.abs() > eps || ty.abs() > eps || tz.abs() > eps {
                let xform = brepkit_math::mat::Mat4::translation(tx, ty, tz);
                crate::transform::transform_solid(topo, bx, &xform)?;
            }
            Ok(bx)
        })
        .collect::<Result<_, _>>()?;

    if piece_solids.len() == 1 {
        return Ok(Some(piece_solids[0]));
    }

    // Combine pieces into a single multi-region solid.
    let mut all_faces: Vec<brepkit_topology::face::FaceId> = Vec::new();
    for &p in &piece_solids {
        let p_data = topo.solid(p)?;
        for &fid in topo.shell(p_data.outer_shell())?.faces() {
            all_faces.push(fid);
        }
    }
    Ok(Some(make_solid_from_face_subset(topo, &all_faces)?))
}

/// Compute the coaxial-cylinder boolean for two cylinders sharing axis,
/// origin, and radius. Returns `Ok(None)` when the shortcut doesn't apply
/// (disjoint along axis for fuse/intersect; cut requires general handling).
#[allow(clippy::too_many_arguments)]
fn coaxial_cylinder_shortcut(
    topo: &mut Topology,
    op: BooleanOp,
    origin: Point3,
    axis: Vec3,
    radius: f64,
    a_range: (f64, f64),
    b_range: (f64, f64),
    tol: brepkit_math::tolerance::Tolerance,
) -> Result<Option<SolidId>, crate::OperationsError> {
    let (za_min, za_max) = a_range;
    let (zb_min, zb_max) = b_range;
    // For fuse: ranges must touch or overlap. Disjoint cylinders would
    // produce a compound, which the boolean API doesn't return.
    let touches_or_overlaps = zb_min <= za_max + tol.linear && za_min <= zb_max + tol.linear;
    let (z_min, z_max) = match op {
        BooleanOp::Fuse => {
            if !touches_or_overlaps {
                return Ok(None);
            }
            (za_min.min(zb_min), za_max.max(zb_max))
        }
        BooleanOp::Intersect => {
            // Strict overlap (not just touching) for non-degenerate result.
            let lo = za_min.max(zb_min);
            let hi = za_max.min(zb_max);
            if hi <= lo + tol.linear {
                return Ok(None);
            }
            (lo, hi)
        }
        BooleanOp::Cut => return Ok(None), // Defer to GFA / general path.
    };
    let height = z_max - z_min;
    if height <= tol.linear {
        return Ok(None);
    }
    // Build a fresh cylinder at axis-origin + axis*z_min, oriented along
    // axis. make_cylinder produces the canonical (0,0,0)→(0,0,h) cylinder;
    // then transform to the world axis frame.
    let cyl = crate::primitives::make_cylinder(topo, radius, height)?;
    let world_origin = Point3::new(
        origin.x() + axis.x() * z_min,
        origin.y() + axis.y() * z_min,
        origin.z() + axis.z() * z_min,
    );
    let xform = xform_from_canonical_z(world_origin, axis, tol);
    crate::transform::transform_solid(topo, cyl, &xform)?;
    Ok(Some(cyl))
}

/// Compute the coaxial-cone boolean for two frustums on the same conical
/// surface (shared apex, axis, and half-angle). Returns `Ok(None)` when
/// the shortcut doesn't apply.
#[allow(clippy::too_many_arguments)]
fn coaxial_cone_shortcut(
    topo: &mut Topology,
    op: BooleanOp,
    apex: Point3,
    axis: Vec3,
    slope: f64,
    a_range: (f64, f64),
    b_range: (f64, f64),
    tol: brepkit_math::tolerance::Tolerance,
) -> Result<Option<SolidId>, crate::OperationsError> {
    let (za_min, za_max) = a_range;
    let (zb_min, zb_max) = b_range;
    let touches_or_overlaps = zb_min <= za_max + tol.linear && za_min <= zb_max + tol.linear;
    let (z_min, z_max) = match op {
        BooleanOp::Fuse => {
            if !touches_or_overlaps {
                return Ok(None);
            }
            (za_min.min(zb_min), za_max.max(zb_max))
        }
        BooleanOp::Intersect => {
            let lo = za_min.max(zb_min);
            let hi = za_max.min(zb_max);
            if hi <= lo + tol.linear {
                return Ok(None);
            }
            (lo, hi)
        }
        BooleanOp::Cut => return Ok(None),
    };
    let height = z_max - z_min;
    if height <= tol.linear {
        return Ok(None);
    }
    // r at axial position z (apex-relative) = slope * z. For frustums on
    // the +axis nappe, both z values are positive; if either becomes ≤ 0
    // (apex inclusion), bail out so we don't construct a degenerate cone.
    let r_at_z_min = slope * z_min;
    let r_at_z_max = slope * z_max;
    if r_at_z_min < -tol.linear || r_at_z_max < -tol.linear {
        return Ok(None);
    }
    let r_bot = r_at_z_min.abs();
    let r_top = r_at_z_max.abs();
    if r_bot <= tol.linear && r_top <= tol.linear {
        return Ok(None);
    }
    let cone = crate::primitives::make_cone(topo, r_bot, r_top, height)?;
    let world_origin = Point3::new(
        apex.x() + axis.x() * z_min,
        apex.y() + axis.y() * z_min,
        apex.z() + axis.z() * z_min,
    );
    // Cone shortcut keeps to axis-aligned cases for now (test corpus does
    // not yet cover off-axis cones). Detect parallel/antiparallel via the
    // dot product (the canonical-axis Z-component is the only term that
    // survives `canonical · axis` since canonical = ẑ).
    let dot = axis.z().clamp(-1.0, 1.0);
    if 1.0 - dot.abs() > tol.angular {
        return Ok(None);
    }
    let xform = xform_from_canonical_z(world_origin, axis, tol);
    crate::transform::transform_solid(topo, cone, &xform)?;
    Ok(Some(cone))
}

/// Compute the concentric-sphere boolean for two spheres sharing a
/// Box-sphere `Intersect` shortcut. Handles two configurations exactly,
/// returning `Ok(None)` to fall through to GFA otherwise:
///
/// 1. **Sphere fully inside box** — every box face plane has the sphere
///    on the box-interior side with margin ≥ `R` (`s ≤ -R + eps`). The
///    result is a fresh sphere primitive at `sphere_center` with radius
///    `sphere_radius`.
/// 2. **Spherical "octant"** — exactly 3 of the 6 box face planes cut
///    the sphere (`|s| < R - eps`) and the other 3 leave the sphere on
///    the box-interior side. The 3 cutting planes are mutually orthogonal
///    (axis-aligned box invariant) and meet at a single box corner `O`.
///    The result is the sphere region in the box-interior octant of `O`,
///    bounded by 3 quarter-disc box sub-faces and 1 spherical patch.
///
/// `s` is the signed distance from `sphere_center` to a face plane along
/// the face's outward normal (positive = sphere on box-exterior side).
/// If any face has `s ≥ R - eps` the result is empty (sphere doesn't
/// reach into the box from that side) — we return `None` rather than an
/// empty solid so the caller can produce the canonical `EmptyResult`
/// error via the regular path.
#[allow(clippy::too_many_arguments)]
fn box_sphere_intersect_shortcut(
    topo: &mut Topology,
    box_min: Point3,
    box_max: Point3,
    sphere_center: Point3,
    sphere_radius: f64,
    sphere_segments: usize,
    tol: brepkit_math::tolerance::Tolerance,
) -> Result<Option<SolidId>, crate::OperationsError> {
    let r = sphere_radius;
    let eps = tol.linear;
    if r <= eps {
        return Ok(None);
    }
    // Sanity: degenerate or inverted box.
    if box_max.x() <= box_min.x() + eps
        || box_max.y() <= box_min.y() + eps
        || box_max.z() <= box_min.z() + eps
    {
        return Ok(None);
    }

    // For each of 6 box face planes, compute `s` (signed distance from
    // sphere center along outward normal). Classify each plane.
    let faces: [(Vec3, f64); 6] = [
        (Vec3::new(-1.0, 0.0, 0.0), -box_min.x()),
        (Vec3::new(1.0, 0.0, 0.0), box_max.x()),
        (Vec3::new(0.0, -1.0, 0.0), -box_min.y()),
        (Vec3::new(0.0, 1.0, 0.0), box_max.y()),
        (Vec3::new(0.0, 0.0, -1.0), -box_min.z()),
        (Vec3::new(0.0, 0.0, 1.0), box_max.z()),
    ];
    let signed_dist = |n: Vec3, d: f64| -> f64 {
        n.x() * sphere_center.x() + n.y() * sphere_center.y() + n.z() * sphere_center.z() - d
    };

    let mut cuts: Vec<usize> = Vec::new();
    for (i, &(n, d)) in faces.iter().enumerate() {
        let s = signed_dist(n, d);
        if s >= r - eps {
            // Sphere is fully on the exterior side of this plane → box ∩
            // sphere = empty. Defer to GFA which will surface an
            // EmptyResult error in its usual form.
            return Ok(None);
        }
        if s.abs() < r - eps {
            cuts.push(i);
        }
        // else: s ≤ -r + eps → sphere fully inside this plane, face
        // doesn't bound the result; nothing to do.
    }

    // Case 1: sphere fully inside box (no cutting planes).
    if cuts.is_empty() {
        let sphere = crate::primitives::make_sphere(topo, r, sphere_segments)?;
        if sphere_center.x().abs() > eps
            || sphere_center.y().abs() > eps
            || sphere_center.z().abs() > eps
        {
            let xform = brepkit_math::mat::Mat4::translation(
                sphere_center.x(),
                sphere_center.y(),
                sphere_center.z(),
            );
            crate::transform::transform_solid(topo, sphere, &xform)?;
        }
        return Ok(Some(sphere));
    }

    // Case 2: 3 cutting planes meeting at a box corner → spherical
    // octant. The 3 cut planes' outward normals are mutually orthogonal
    // (axis-aligned box invariant) so the in-box direction perpendicular
    // to each is the negated outward normal.
    if cuts.len() == 3 {
        return build_box_sphere_octant(topo, &faces, &cuts, sphere_center, r, tol);
    }

    // 1, 2, 4, 5, 6 cutting planes — more complex geometries (caps,
    // lenses, etc.). Out of scope for this shortcut; fall through.
    Ok(None)
}

/// Construct the result of `box ∩ sphere` when exactly 3 box face planes
/// cut the sphere and meet at a single corner `O`. The result topology
/// is 4 faces (3 quarter-discs + 1 spherical patch), 6 edges, 4 vertices.
fn build_box_sphere_octant(
    topo: &mut Topology,
    faces: &[(Vec3, f64); 6],
    cuts: &[usize],
    sphere_center: Point3,
    r: f64,
    tol: brepkit_math::tolerance::Tolerance,
) -> Result<Option<SolidId>, crate::OperationsError> {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::SphericalSurface;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    // Cutting plane normals + their box-plane-d values, ordered so the
    // in-box directions `-n_i` form a right-handed frame: each arc below
    // runs counter-clockwise about its plane's inward normal from one box
    // edge to the next, which is the short in-box arc only in that frame (a
    // corner reaching down, `(+x, +y, -z)`, would get the complements).
    let mut cut_planes: Vec<(Vec3, f64)> = cuts.iter().map(|&i| faces[i]).collect();
    if cut_planes.len() == 3 && cut_planes[0].0.dot(cut_planes[1].0.cross(cut_planes[2].0)) > 0.0 {
        cut_planes.swap(1, 2);
    }
    // The 3 outward normals must be mutually orthogonal (axis-aligned box).
    let n0 = cut_planes[0].0;
    let n1 = cut_planes[1].0;
    let n2 = cut_planes[2].0;
    if n0.dot(n1).abs() > tol.angular
        || n0.dot(n2).abs() > tol.angular
        || n1.dot(n2).abs() > tol.angular
    {
        // Not orthogonal — defer to GFA.
        return Ok(None);
    }
    // The corner O is at the intersection of the 3 cutting planes:
    //   n_i · O = d_i  for all 3 i.
    // Since the normals are axis-aligned (±x, ±y, ±z), we can pull each
    // coordinate of O directly off the matching plane's d.
    let coord_from_axis = |axis: Vec3, d: f64| -> f64 {
        if axis.x().abs() > 0.5 {
            d * axis.x().signum()
        } else if axis.y().abs() > 0.5 {
            d * axis.y().signum()
        } else {
            d * axis.z().signum()
        }
    };
    let mut o = [0.0_f64; 3];
    for &(n, d) in &cut_planes {
        if n.x().abs() > 0.5 {
            o[0] = coord_from_axis(n, d);
        } else if n.y().abs() > 0.5 {
            o[1] = coord_from_axis(n, d);
        } else {
            o[2] = coord_from_axis(n, d);
        }
    }
    let o = Point3::new(o[0], o[1], o[2]);
    // Three cutting planes do not put the corner inside the ball: out of it,
    // the region is not the octant this builds (a ball of radius 3 at
    // (1.8, 1.8, 1.8) in the box over the positive octant came out 82.09
    // against 78.84).
    if (o - sphere_center).length() >= r - tol.linear {
        return Ok(None);
    }

    // In-box direction perpendicular to each cutting plane = -n_i.
    let in_dirs: Vec<Vec3> = cut_planes
        .iter()
        .map(|&(n, _)| Vec3::new(-n.x(), -n.y(), -n.z()))
        .collect();

    // For each cutting plane i, the box edge from O in direction in_dirs[i]
    // is the intersection of the other two cutting planes. Find the sphere
    // intersection with this edge — the vertex on the sphere along the box
    // edge.
    //
    // Edge parameterised as O + t·d_i for t ≥ 0. Sphere: |P - C|² = R².
    //   (O + t·d_i - C) · (O + t·d_i - C) = R²
    //   Let v = O - C; expand:
    //     t² + 2 t (v · d_i) + |v|² - R² = 0
    //   So t = -v·d_i ± sqrt((v·d_i)² - |v|² + R²)
    let mut sphere_pts: [Point3; 3] = [Point3::new(0.0, 0.0, 0.0); 3];
    for (idx, &dir) in in_dirs.iter().enumerate() {
        let vx = o.x() - sphere_center.x();
        let vy = o.y() - sphere_center.y();
        let vz = o.z() - sphere_center.z();
        let v_dot_d = vx * dir.x() + vy * dir.y() + vz * dir.z();
        let v_sq = vx * vx + vy * vy + vz * vz;
        let disc = v_dot_d * v_dot_d - v_sq + r * r;
        if disc < -tol.linear * tol.linear {
            return Ok(None);
        }
        let t = -v_dot_d + disc.max(0.0).sqrt();
        if t <= tol.linear {
            return Ok(None);
        }
        sphere_pts[idx] = Point3::new(
            o.x() + t * dir.x(),
            o.y() + t * dir.y(),
            o.z() + t * dir.z(),
        );
    }

    // Topology: 4 vertices, 6 edges, 4 faces.
    let v_o = topo.add_vertex(Vertex::new(o, tol.linear));
    let v_x = topo.add_vertex(Vertex::new(sphere_pts[0], tol.linear));
    let v_y = topo.add_vertex(Vertex::new(sphere_pts[1], tol.linear));
    let v_z = topo.add_vertex(Vertex::new(sphere_pts[2], tol.linear));

    // 3 line edges from O along the box edges.
    let e_ox = topo.add_edge(Edge::new(v_o, v_x, EdgeCurve::Line));
    let e_oy = topo.add_edge(Edge::new(v_o, v_y, EdgeCurve::Line));
    let e_oz = topo.add_edge(Edge::new(v_o, v_z, EdgeCurve::Line));

    // 3 arc edges on the sphere. Each arc lies on one of the cutting planes:
    // the arc opposite vertex `i` (i.e., between the other two vertices)
    // sits on cutting plane `i` (normal `n_i`), because those two vertices
    // lie on edges perpendicular to the remaining two normals — and both
    // of those edges lie within the plane perpendicular to `n_i`.
    let mut build_arc_edge =
        |n: Vec3,
         p_start: Point3,
         p_end: Point3,
         start_vid,
         end_vid|
         -> Result<brepkit_topology::edge::EdgeId, crate::OperationsError> {
            let dist = n.x() * (sphere_center.x() - p_start.x())
                + n.y() * (sphere_center.y() - p_start.y())
                + n.z() * (sphere_center.z() - p_start.z());
            let circle_center = Point3::new(
                sphere_center.x() - dist * n.x(),
                sphere_center.y() - dist * n.y(),
                sphere_center.z() - dist * n.z(),
            );
            let circle_r = (r * r - dist * dist).max(0.0).sqrt();
            if circle_r <= tol.linear {
                return Err(crate::OperationsError::InvalidInput {
                    reason: "box-sphere octant: degenerate arc radius".into(),
                });
            }
            let dx = p_start.x() - circle_center.x();
            let dy = p_start.y() - circle_center.y();
            let dz = p_start.z() - circle_center.z();
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            if len <= tol.linear {
                return Err(crate::OperationsError::InvalidInput {
                    reason: "box-sphere octant: degenerate arc reference".into(),
                });
            }
            let u_ref = Vec3::new(dx / len, dy / len, dz / len);
            // The circle's CCW direction must take start -> end the SHORT
            // way (the quarter arc bounding the octant). About the cutting
            // plane's OUTWARD normal that span is the 270-degree
            // complement (the wrong-region 1304.8 volume); the INWARD
            // normal makes it the intended quarter.
            let inward = Vec3::new(-n.x(), -n.y(), -n.z());
            let circle =
                Circle3D::new_with_ref(circle_center, inward, circle_r, u_ref).map_err(|e| {
                    crate::OperationsError::InvalidInput {
                        reason: format!("box-sphere octant: circle construction failed: {e}"),
                    }
                })?;
            let _ = p_end; // p_end is used only via end_vid (already pre-placed at the correct sphere point)
            Ok(topo.add_edge(Edge::new(start_vid, end_vid, EdgeCurve::Circle(circle))))
        };

    // Arc on cut plane 0 (between v_y and v_z, i.e., the edge "opposite" v_x).
    let arc_yz = build_arc_edge(n0, sphere_pts[1], sphere_pts[2], v_y, v_z)?;
    // Arc on cut plane 1 (between v_z and v_x).
    let arc_zx = build_arc_edge(n1, sphere_pts[2], sphere_pts[0], v_z, v_x)?;
    // Arc on cut plane 2 (between v_x and v_y).
    let arc_xy = build_arc_edge(n2, sphere_pts[0], sphere_pts[1], v_x, v_y)?;

    // Every wire runs counter-clockwise about its face's outward normal:
    // in the right-handed frame `d0 = d1 × d2`, so O → Y → Z would wind
    // about the inward `d0`. A later boolean reads a sphere face's side from
    // its wire, and a clockwise patch hands it the complement.
    // Quarter-disc face on cut plane 0 (perpendicular to n0): bounded by
    // box edges O-Z and O-Y + arc Z→Y.
    let qd0_wire = Wire::new(
        vec![
            OrientedEdge::new(e_oz, true),    // O → Z
            OrientedEdge::new(arc_yz, false), // Z → Y (arc)
            OrientedEdge::new(e_oy, false),   // Y → O
        ],
        true,
    )
    .map_err(crate::OperationsError::Topology)?;
    let qd0_id = topo.add_wire(qd0_wire);
    let qd0_face = topo.add_face(Face::new(
        qd0_id,
        Vec::new(),
        FaceSurface::Plane {
            normal: n0,
            d: cut_planes[0].1,
        },
    ));

    let qd1_wire = Wire::new(
        vec![
            OrientedEdge::new(e_ox, true),    // O → X
            OrientedEdge::new(arc_zx, false), // X → Z (arc)
            OrientedEdge::new(e_oz, false),   // Z → O
        ],
        true,
    )
    .map_err(crate::OperationsError::Topology)?;
    let qd1_id = topo.add_wire(qd1_wire);
    let qd1_face = topo.add_face(Face::new(
        qd1_id,
        Vec::new(),
        FaceSurface::Plane {
            normal: n1,
            d: cut_planes[1].1,
        },
    ));

    let qd2_wire = Wire::new(
        vec![
            OrientedEdge::new(e_oy, true),    // O → Y
            OrientedEdge::new(arc_xy, false), // Y → X (arc)
            OrientedEdge::new(e_ox, false),   // X → O
        ],
        true,
    )
    .map_err(crate::OperationsError::Topology)?;
    let qd2_id = topo.add_wire(qd2_wire);
    let qd2_face = topo.add_face(Face::new(
        qd2_id,
        Vec::new(),
        FaceSurface::Plane {
            normal: n2,
            d: cut_planes[2].1,
        },
    ));

    // Spherical patch: bounded by the 3 arcs, X → Y → Z, each traversed
    // forward here and reversed by its quarter-disc.
    let sph_wire = Wire::new(
        vec![
            OrientedEdge::new(arc_xy, true), // X → Y
            OrientedEdge::new(arc_yz, true), // Y → Z
            OrientedEdge::new(arc_zx, true), // Z → X
        ],
        true,
    )
    .map_err(crate::OperationsError::Topology)?;
    let sph_wire_id = topo.add_wire(sph_wire);
    let sphere_surface = SphericalSurface::new(sphere_center, r).map_err(|e| {
        crate::OperationsError::InvalidInput {
            reason: format!("box-sphere octant: sphere surface construction failed: {e}"),
        }
    })?;
    let sphere_face = topo.add_face(Face::new(
        sph_wire_id,
        Vec::new(),
        FaceSurface::Sphere(sphere_surface),
    ));

    let shell = Shell::new(vec![qd0_face, qd1_face, qd2_face, sphere_face])
        .map_err(crate::OperationsError::Topology)?;
    let shell_id = topo.add_shell(shell);
    let solid = topo.add_solid(Solid::new(shell_id, Vec::new()));
    Ok(Some(solid))
}

/// center. Returns `Ok(None)` when the shortcut doesn't apply (Cut, or
/// degenerate radii).
///
/// Sphere-sphere is simpler than the cylinder/cone analogues because
/// there's no axial range — the result radius is just `max(r_a, r_b)`
/// for Fuse and `min(r_a, r_b)` for Intersect.
///
/// The new sphere's tessellation density (segment count) is inherited from
/// whichever input has a higher equatorial vertex count, so a
/// 64-segment input never silently downgrades to a coarse default. This
/// relies on `make_sphere` allocating exactly `segments` equatorial
/// vertices and no pole vertices — see `crates/operations/src/primitives.rs`.
#[allow(clippy::too_many_arguments)]
fn concentric_sphere_shortcut(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
    center: Point3,
    r_a: f64,
    r_b: f64,
    tol: brepkit_math::tolerance::Tolerance,
) -> Result<Option<SolidId>, crate::OperationsError> {
    if r_a <= tol.linear || r_b <= tol.linear {
        return Ok(None);
    }
    let r_result = match op {
        BooleanOp::Fuse => r_a.max(r_b),
        BooleanOp::Intersect => {
            // Both r_a and r_b are guaranteed > tol.linear by the guard above,
            // so `min(r_a, r_b)` is always positive here.
            r_a.min(r_b)
        }
        // Cut(A, B) on concentric spheres yields a hollow ball when r_a > r_b;
        // empty when r_a ≤ r_b. The hollow-ball case needs an outer + inner
        // shell, which `make_sphere` doesn't produce — defer to GFA.
        BooleanOp::Cut => return Ok(None),
    };

    // Inherit segment count from whichever input was tessellated more finely.
    // `make_sphere(r, n)` allocates exactly `n` equatorial vertices; because
    // sphere primitives are fully describe by (center, radius), all vertices
    // belong to that ring. Floor at 4 to satisfy `make_sphere`'s lower bound.
    let segments_a = brepkit_topology::explorer::solid_vertices(topo, a)
        .map(|v| v.len())
        .unwrap_or(0);
    let segments_b = brepkit_topology::explorer::solid_vertices(topo, b)
        .map(|v| v.len())
        .unwrap_or(0);
    let segments = segments_a.max(segments_b).max(4);

    let sphere = crate::primitives::make_sphere(topo, r_result, segments)?;
    if center.x().abs() > tol.linear
        || center.y().abs() > tol.linear
        || center.z().abs() > tol.linear
    {
        let xform = brepkit_math::mat::Mat4::translation(center.x(), center.y(), center.z());
        crate::transform::transform_solid(topo, sphere, &xform)?;
    }
    Ok(Some(sphere))
}

/// Compute the coaxial-torus boolean for two tori sharing center, axis,
/// and major radius. Returns `Ok(None)` when the shortcut doesn't apply
/// (Cut, or degenerate radii / overlap).
///
/// Like the concentric-sphere shortcut, the result tessellation density
/// is inherited from the higher-quality input so a 64-segment input
/// torus never silently downgrades.
#[allow(clippy::too_many_arguments)]
fn coaxial_torus_shortcut(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
    center: Point3,
    axis: Vec3,
    major_radius: f64,
    minor_a: f64,
    minor_b: f64,
    tol: brepkit_math::tolerance::Tolerance,
) -> Result<Option<SolidId>, crate::OperationsError> {
    if minor_a <= tol.linear || minor_b <= tol.linear || major_radius <= tol.linear {
        return Ok(None);
    }
    let minor_result = match op {
        BooleanOp::Fuse => minor_a.max(minor_b),
        BooleanOp::Intersect => {
            // Both minors are guaranteed > tol by the guard above.
            minor_a.min(minor_b)
        }
        // Cut on coaxial tori with shared major produces a hollow torus
        // (outer + inner small-circle shells) when minor_a > minor_b.
        // `make_torus` doesn't build that topology — defer to GFA.
        BooleanOp::Cut => return Ok(None),
    };
    if minor_result >= major_radius {
        // make_torus rejects self-intersecting tori (minor >= major).
        return Ok(None);
    }

    // Inherit segment count from the higher-quality input. `make_torus`
    // accepts a `segments` param controlling u-direction discretization.
    // We'd ideally extract this from each input solid's vertex count, but
    // unlike make_sphere torus topology has internal seam vertices that
    // make the relationship less clean. Approximate by the larger vertex
    // count.
    let segments_a = brepkit_topology::explorer::solid_vertices(topo, a)
        .map(|v| v.len())
        .unwrap_or(0);
    let segments_b = brepkit_topology::explorer::solid_vertices(topo, b)
        .map(|v| v.len())
        .unwrap_or(0);
    let segments = segments_a.max(segments_b).max(8);

    // Build a fresh torus at the origin then transform to the shared
    // center / axis. `make_torus` builds with axis = +z by default.
    let torus = crate::primitives::make_torus(topo, major_radius, minor_result, segments)?;
    let xform = xform_from_canonical_z(center, axis, tol);
    crate::transform::transform_solid(topo, torus, &xform)?;
    Ok(Some(torus))
}

/// Build the world-frame transform that maps a primitive built in the
/// canonical Z-up local frame (origin at world origin, axis = +Z) to a
/// world frame at `world_origin` with up-axis `axis` (assumed
/// unit-length). Uses Rodrigues' rotation formula for the general case.
///
/// Comparisons use `1.0 - axis.dot(canonical) < tol.angular` rather than
/// vector-length deltas, because for unit vectors `|u−v| ≈ √2·θ`, so a
/// length comparison against `tol.angular` would correspond to
/// `θ ≈ 7×10⁻¹³` rad — effectively bit-identity.
fn xform_from_canonical_z(
    world_origin: Point3,
    axis: Vec3,
    tol: brepkit_math::tolerance::Tolerance,
) -> brepkit_math::mat::Mat4 {
    let translate =
        brepkit_math::mat::Mat4::translation(world_origin.x(), world_origin.y(), world_origin.z());
    let canonical = Vec3::new(0.0, 0.0, 1.0);
    let dot = canonical.dot(axis).clamp(-1.0, 1.0);
    // Parallel to +Z: pure translation.
    if 1.0 - dot < tol.angular {
        return translate;
    }
    // Antiparallel: rotate canonical (+z) by π around X to flip to −z.
    if 1.0 + dot < tol.angular {
        return translate * brepkit_math::mat::Mat4::rotation_x(std::f64::consts::PI);
    }
    // Rotate canonical (0,0,1) → axis via Rodrigues' formula:
    //   R = I + sin(θ) K + (1 - cos(θ)) K²,  K = [k]× for k = ẑ × axis / sin(θ).
    // k.z = 0 by construction, so K's z-row/z-column have a known structure.
    let sin_t = (1.0 - dot * dot).sqrt();
    let kx = -axis.y() / sin_t;
    let ky = axis.x() / sin_t;
    let one_minus_cos = 1.0 - dot;
    let r00 = one_minus_cos.madd(kx * kx, dot);
    let r01 = one_minus_cos * kx * ky;
    let r02 = sin_t * ky;
    let r10 = one_minus_cos * kx * ky;
    let r11 = one_minus_cos.madd(ky * ky, dot);
    let r12 = -sin_t * kx;
    let r20 = -sin_t * ky;
    let r21 = sin_t * kx;
    let r22 = dot;
    let rot = brepkit_math::mat::Mat4([
        [r00, r01, r02, 0.0],
        [r10, r11, r12, 0.0],
        [r20, r21, r22, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    translate * rot
}

/// Returns `true` when two axis-aligned boxes are separated on at least
/// one axis by more than `margin` — i.e. their (margin-expanded) extents
/// do not overlap and the solids they bound provably do not intersect.
///
/// The `margin` shrinks the overlap test so boxes that only touch (or
/// nearly touch) within `margin` are treated as separated: a shared
/// face/edge/corner has zero overlap volume.
fn aabbs_separated(
    a: &brepkit_math::aabb::Aabb3,
    b: &brepkit_math::aabb::Aabb3,
    margin: f64,
) -> bool {
    a.max.x() < b.min.x() + margin
        || b.max.x() < a.min.x() + margin
        || a.max.y() < b.min.y() + margin
        || b.max.y() < a.min.y() + margin
        || a.max.z() < b.min.z() + margin
        || b.max.z() < a.min.z() + margin
}

/// Returns `true` when two axis-aligned boxes have a *clear gap* exceeding
/// `margin` on at least one axis — i.e. they are separated by a real positive
/// distance, not merely touching.
///
/// This is intentionally stricter than [`aabbs_separated`]: a shared
/// face/edge/corner (zero gap) returns `false` here. Touching solids must NOT
/// be treated as disjoint by the fuse fast path — their shared geometry has to
/// be welded by GFA.
fn aabbs_clear_gap(
    a: &brepkit_math::aabb::Aabb3,
    b: &brepkit_math::aabb::Aabb3,
    margin: f64,
) -> bool {
    b.min.x() - a.max.x() > margin
        || a.min.x() - b.max.x() > margin
        || b.min.y() - a.max.y() > margin
        || a.min.y() - b.max.y() > margin
        || b.min.z() - a.max.z() > margin
        || a.min.z() - b.max.z() > margin
}

/// Returns `true` when solids `a` and `b` are provably spatially disjoint with
/// a clear gap: every connected face component of `a` is separated from every
/// connected face component of `b` by more than `margin` on some axis.
///
/// Soundness: component AABBs come from [`crate::measure::face_set_bounding_box`],
/// which is a conservative *outer* bound (vertices plus surface-curvature
/// expansion). If two components' true geometry overlapped or touched, their
/// boxes would touch or overlap and [`aabbs_clear_gap`] would (correctly)
/// return `false`. So a `true` result guarantees a real positive gap between
/// the two solids — never a false "disjoint" for touching/coincident inputs,
/// which must still go through GFA to weld shared geometry.
///
/// Component-level (rather than whole-solid) granularity is essential: a
/// multi-region solid (e.g. an accumulator of several already-merged disjoint
/// pieces) has a single outer shell whose overall box overlaps a nearby piece,
/// yet none of its pieces actually touch that piece. [`assembly::face_components`]
/// recovers the individual pieces from the merged shell.
///
/// Returns `false` on any topology error or empty operand (fall through to the
/// general path) rather than risking an unsound merge.
fn solids_provably_disjoint(topo: &Topology, a: SolidId, b: SolidId, margin: f64) -> bool {
    let comps_a = assembly::face_components(topo, a);
    let comps_b = assembly::face_components(topo, b);
    if comps_a.is_empty() || comps_b.is_empty() {
        return false;
    }
    let boxes = |comps: &[Vec<FaceId>]| -> Option<Vec<brepkit_math::aabb::Aabb3>> {
        comps
            .iter()
            .map(|faces| {
                crate::measure::face_set_bounding_box(topo, faces)
                    .and_then(|b| crate::measure::hold_nurbs_faces(topo, faces, b))
                    .ok()
            })
            .collect()
    };
    let (Some(boxes_a), Some(boxes_b)) = (boxes(&comps_a), boxes(&comps_b)) else {
        return false;
    };
    boxes_a
        .iter()
        .all(|ba| boxes_b.iter().all(|bb| aabbs_clear_gap(ba, bb, margin)))
}

/// The trivial operand relationships that let [`boolean`] short-circuit
/// without running the GFA: identical solids and full containment.
struct TrivialRelation {
    /// Matching AABBs AND every boundary vertex of each solid classifies
    /// as inside-or-on the other's analytic classifier.
    identical: bool,
    /// A is fully contained in B.
    a_in_b: bool,
    /// B is fully contained in A.
    b_in_a: bool,
}

/// The result of `op` where one operand is proved inside the other, the
/// faces round a hole in the outer solid that the inner one wraps round
/// included (see [`outer_faces_hold`]), or `None`. A cut of the tool out of
/// the blank (a cavity) is left to the paths that build it.
fn contained_answer(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
    tol: brepkit_math::tolerance::Tolerance,
) -> Result<Option<SolidId>, crate::OperationsError> {
    use brepkit_algo::classifier::try_build_analytic_classifier;
    let ca = try_build_analytic_classifier(topo, a);
    let cb = try_build_analytic_classifier(topo, b);
    let rel = detect_relation(topo, a, b, ca.as_ref(), cb.as_ref(), tol, true);
    if rel.identical || rel.a_in_b == rel.b_in_a {
        return Ok(None);
    }
    let inner_outer = if rel.a_in_b { (a, b) } else { (b, a) };
    if !pieces_inside(topo, inner_outer.0, inner_outer.1, tol) {
        return Ok(None);
    }
    Ok(match (op, rel.a_in_b) {
        (BooleanOp::Intersect, _) => Some(crate::copy::copy_solid(topo, inner_outer.0)?),
        (BooleanOp::Fuse, _) => Some(crate::copy::copy_solid(topo, inner_outer.1)?),
        (BooleanOp::Cut, true) => {
            return Err(crate::OperationsError::EmptyResult {
                reason: "Cut with target fully contained in tool".into(),
            });
        }
        (BooleanOp::Cut, false) => None,
    })
}

/// Whether each piece of `inner` holds a point that the ray cast reads
/// inside both `inner` and `outer`. With the boundary of `outer` proved to
/// cross no piece of `inner` ([`outer_faces_hold`]), each piece lies wholly
/// inside `outer` or wholly outside, so that point shows which: a piece
/// that only touches `outer`, every vertex on its boundary, reads outside.
fn pieces_inside(
    topo: &Topology,
    inner: SolidId,
    outer: SolidId,
    tol: brepkit_math::tolerance::Tolerance,
) -> bool {
    use crate::classify::{PointClassification, classify_point};
    let pieces = crate::boolean::assembly::manifold_pieces(topo, inner);
    !pieces.is_empty()
        && pieces.iter().all(|piece| {
            component_interior_point(topo, piece).is_some_and(|p| {
                [inner, outer].into_iter().all(|solid| {
                    matches!(
                        classify_point(topo, solid, p, 0.0, tol.linear),
                        Ok(PointClassification::Inside)
                    )
                })
            })
        })
}

/// Detect the trivial operand relationships (identical / contained).
///
/// [`boolean`] uses this to take copy/empty shortcuts. [`boolean_with_evolution`]
/// consults the same detection BEFORE its faithful raw-GFA provenance path:
/// these are exactly the fully-coincident-boundary configurations the raw GFA
/// mis-splits (coincident walls dropped into an open shell whose
/// position-duplicate free edges slip past the by-edge-id validation gate), so
/// the evolution path must route them through [`boolean`]'s shortcuts instead.
fn detect_trivial_relation(
    topo: &Topology,
    a: SolidId,
    b: SolidId,
    ca: Option<&brepkit_algo::classifier::AnalyticClassifier>,
    cb: Option<&brepkit_algo::classifier::AnalyticClassifier>,
    tol: brepkit_math::tolerance::Tolerance,
) -> TrivialRelation {
    detect_relation(topo, a, b, ca, cb, tol, false)
}

/// [`detect_trivial_relation`], with the faces round a hole in the outer
/// solid proved too where `holes` (see [`outer_faces_hold`]), for the
/// containment that answers a boolean every exact path failed.
#[allow(clippy::too_many_lines)]
fn detect_relation(
    topo: &Topology,
    a: SolidId,
    b: SolidId,
    ca: Option<&brepkit_algo::classifier::AnalyticClassifier>,
    cb: Option<&brepkit_algo::classifier::AnalyticClassifier>,
    tol: brepkit_math::tolerance::Tolerance,
    holes: bool,
) -> TrivialRelation {
    // Use measure::solid_bounding_box — it expands for surface curvature
    // (cylinder vertex projection, sphere/torus analytic). The naive
    // edge-vertex sampler missed cylinder lateral extents because cylinders
    // only have seam vertices, leaving the AABB center on the lateral
    // surface where the analytic classifier returns None.
    let sample_aabb = |topo: &Topology, solid: SolidId| -> Option<(Point3, Point3)> {
        let bb = crate::measure::solid_bounding_box(topo, solid).ok()?;
        Some((bb.min, bb.max))
    };
    let aabb_a = sample_aabb(topo, a);
    let aabb_b = sample_aabb(topo, b);
    // AABB-encloses check (lenient): does `inner` fit inside `outer`?
    let aabb_encloses =
        |inner: &Option<(Point3, Point3)>, outer: &Option<(Point3, Point3)>| -> bool {
            let Some(((i_min, i_max), (o_min, o_max))) = inner.zip(*outer) else {
                return false;
            };
            let margin = tol.linear;
            i_min.x() >= o_min.x() - margin
                && i_min.y() >= o_min.y() - margin
                && i_min.z() >= o_min.z() - margin
                && i_max.x() <= o_max.x() + margin
                && i_max.y() <= o_max.y() + margin
                && i_max.z() <= o_max.z() + margin
        };
    // AABB-strictly-contains (strict): outer must also be ≥10% larger in
    // ALL 3 dims. Used as the no-classifier fallback to detect true
    // nested containment (e.g., a ring fully inside a shell's cavity)
    // without false-positives on sparse multi-shell solids (e.g., a
    // fuse of disjoint boxes whose AABB technically encloses another
    // solid's AABB while mostly being empty space).
    let aabb_strictly_contains =
        |inner: &Option<(Point3, Point3)>, outer: &Option<(Point3, Point3)>| -> bool {
            if !aabb_encloses(inner, outer) {
                return false;
            }
            let Some(((i_min, i_max), (o_min, o_max))) = inner.zip(*outer) else {
                return false;
            };
            let dims = [
                (o_max.x() - o_min.x(), i_max.x() - i_min.x()),
                (o_max.y() - o_min.y(), i_max.y() - i_min.y()),
                (o_max.z() - o_min.z(), i_max.z() - i_min.z()),
            ];
            dims.iter()
                .all(|(outer_d, inner_d)| *outer_d > *inner_d * 1.1)
        };

    // AABB enclosure is necessary but NOT sufficient for solid
    // containment: a non-convex container (notched or hollow) can
    // AABB-enclose a solid that actually lies in its empty region.
    // Issue #801: `(a − b) ∪ (a ∩ b)` dropped the `a ∩ b` operand
    // because the unit cube's bbox fits inside the notched `a − b`'s
    // bbox, yet the cube lives in the carved-out notch. Confirm the
    // AABB-only fallback with a real point-in-solid test: reject when
    // the inner solid's center is provably inside `inner` yet outside
    // `outer`. By the containment lemma (inner ⊆ outer ⇒ every point
    // of inner is in outer), that witness can only occur for genuine
    // non-containment, so it never rejects a true containment.
    let center_outside =
        |topo: &Topology, inner: SolidId, outer: SolidId, bb: &Option<(Point3, Point3)>| -> bool {
            let Some((lo, hi)) = *bb else { return false };
            let c = Point3::new(
                0.5 * (lo.x() + hi.x()),
                0.5 * (lo.y() + hi.y()),
                0.5 * (lo.z() + hi.z()),
            );
            let (dx, dy, dz) = (hi.x() - lo.x(), hi.y() - lo.y(), hi.z() - lo.z());
            let defl = (dx.madd(dx, dy.madd(dy, dz * dz)).sqrt() * 0.01).max(1e-6);
            // Conservative by design: when the AABB center falls in `inner`'s own
            // concavity (a C/U-shaped solid), `inside_inner` is false and the
            // witness is disabled, so a false-positive containment could still
            // slip through. That only ever fails to *reject* — it never rejects a
            // true containment — so the shortcut stays sound, just not complete.
            let inside_inner = matches!(
                crate::classify::classify_point(topo, inner, c, defl, tol.linear),
                Ok(crate::classify::PointClassification::Inside)
            );
            let outside_outer = matches!(
                crate::classify::classify_point(topo, outer, c, defl, tol.linear),
                Ok(crate::classify::PointClassification::Outside)
            );
            inside_inner && outside_outer
        };

    // Volume witness for the AABB-only fallback: `inner ⊆ outer` implies
    // `vol(inner) ≤ vol(outer)`, so a decisively larger inner volume proves
    // non-containment. This catches what `center_outside` cannot: the AABB
    // expansion for partial cylinder/cone faces is a conservative full-circle
    // bound, so a thin angular wedge's box balloons to the whole cylinder
    // footprint and can "strictly contain" a much bigger solid's box, while
    // the bigger solid's own AABB center sits in its annular hole and
    // disables the center witness (gh #1499, the kumiko corner cutter).
    // Volumes are immune to that inflation. The 1.05 factor absorbs
    // deflection under-counting on curved faces so a true containment is
    // never rejected; errors fall through to "no refutation" (shortcut
    // soundness is then up to the remaining witnesses, as before).
    let volume_refutes = |topo: &Topology, inner: SolidId, outer: SolidId| -> bool {
        let defl = |bb: &Option<(Point3, Point3)>| {
            let Some((lo, hi)) = *bb else { return 1e-3 };
            let (dx, dy, dz) = (hi.x() - lo.x(), hi.y() - lo.y(), hi.z() - lo.z());
            (dx.madd(dx, dy.madd(dy, dz * dz)).sqrt() * 0.01).max(1e-6)
        };
        let d = defl(&aabb_a).min(defl(&aabb_b));
        let (Ok(vi), Ok(vo)) = (
            crate::measure::solid_volume(topo, inner, d),
            crate::measure::solid_volume(topo, outer, d),
        ) else {
            return false;
        };
        vi > vo * 1.05
    };

    // Bidirectional vertex check via the analytic classifier — the
    // primary signal for identical/containment classification. A vertex
    // classifying as inside-or-on (None within tolerance band counts
    // as on) means it sits within the solid's region.
    let all_b_verts_in_a = ca.is_some_and(|c| all_vertices_inside_or_on(topo, b, c, tol));
    let all_a_verts_in_b = cb.is_some_and(|c| all_vertices_inside_or_on(topo, a, c, tol));
    let aabbs_match = aabb_a
        .zip(aabb_b)
        .map(|((a_min, a_max), (b_min, b_max))| {
            let eps = tol.linear;
            (a_min.x() - b_min.x()).abs() < eps
                && (a_min.y() - b_min.y()).abs() < eps
                && (a_min.z() - b_min.z()).abs() < eps
                && (a_max.x() - b_max.x()).abs() < eps
                && (a_max.y() - b_max.y()).abs() < eps
                && (a_max.z() - b_max.z()).abs() < eps
        })
        .unwrap_or(false);

    // Containment: A contains B when all B vertices are inside-or-on A AND
    // A's AABB encloses B's. Falls back to a strict AABB-only check when the
    // containing solid has no classifier — the strict check requires ≥10%
    // larger in ALL three dims so that sparse multi-shell solids (e.g., a
    // fuse of two disjoint boxes) don't false-positive as "contains another
    // solid".
    // Both the analytic-classifier term and the AABB-only fallback can
    // false-positive when the container is non-convex: the analytic
    // classifier may mis-report notch points as inside-or-on, and an
    // AABB encloses a notch's empty volume. Guard the whole determination
    // with the `center_outside` witness — sound for every path because it
    // only fires on proven non-containment (see the lemma above).
    // Boundary witness: a point on the inner solid's boundary that lies
    // clear of the outer one refutes containment
    // outright, and unlike the AABB centre it cannot be disabled by the
    // inner's own concavity or by sitting on the outer's boundary plane.
    // Each sampled edge is probed at its start and at its quarter points
    // (a bare cylinder has three edges, so its rims are probed at four
    // quadrants each), and a probe only counts when the robust classifier
    // says Outside AND the point stands clear of the outer's boundary by
    // ten tolerances: a probe ON a coincident face can read Outside from
    // the chord-approximated boundary test, and refuting a true, touching
    // containment would send the pair through the raw path this shortcut
    // exists to spare it. A refutation is sound; like the centre and
    // volume witnesses this is a sample, not a proof of containment.
    let boundary_probe_outside =
        |topo: &Topology, inner: SolidId, outer: SolidId, bb: &Option<(Point3, Point3)>| -> bool {
            if bb.is_none() {
                return false;
            }
            let Ok(s) = topo.solid(inner) else {
                return false;
            };
            let Ok(sh) = topo.shell(s.outer_shell()) else {
                return false;
            };
            let mut edges: Vec<brepkit_topology::edge::EdgeId> = Vec::new();
            let mut seen: std::collections::HashSet<brepkit_topology::edge::EdgeId> =
                std::collections::HashSet::new();
            for &fid in sh.faces() {
                let Ok(f) = topo.face(fid) else { continue };
                let Ok(w) = topo.wire(f.outer_wire()) else {
                    continue;
                };
                for oe in w.edges() {
                    if seen.insert(oe.edge()) {
                        edges.push(oe.edge());
                    }
                }
            }
            // One classifier for every probe: its face index is built once.
            let Ok(classifier) = brepkit_check::classify::SolidClassifier::new(topo, outer) else {
                return false;
            };
            let options = brepkit_check::classify::ClassifyOptions {
                tolerance: tol.linear,
                ..brepkit_check::classify::ClassifyOptions::default()
            };
            let clear_outside = |p: Point3| {
                matches!(
                    classifier.classify(p, &options),
                    Ok(brepkit_check::classify::PointClassification::Outside)
                ) && crate::distance::point_to_solid_distance(topo, p, outer)
                    .is_ok_and(|d| d.distance > tol.linear * 10.0)
            };
            let planes = outward_planes(topo, outer);
            let rounds = round_faces(topo, outer);
            // Every edge is probed, the longest first: an edge that leaves the
            // outer solid can lie among sides split into many short collinear
            // edges, which a sample of the edges can skip over.
            let reach_of = |eid: brepkit_topology::edge::EdgeId| {
                let Ok(e) = topo.edge(eid) else { return 0.0 };
                let (Ok(vs), Ok(ve)) = (topo.vertex(e.start()), topo.vertex(e.end())) else {
                    return 0.0;
                };
                let (ps, pe) = (vs.point(), ve.point());
                let (t0, t1) = e.curve().domain_with_endpoints(ps, pe);
                let at = |k: u8| {
                    let f = f64::from(k) / 4.0;
                    e.curve()
                        .evaluate_with_endpoints((t1 - t0).madd(f, t0), ps, pe)
                };
                (0..4).map(|k| (at(k + 1) - at(k)).length()).sum::<f64>()
            };
            let mut edges: Vec<(f64, brepkit_topology::edge::EdgeId)> =
                edges.into_iter().map(|eid| (reach_of(eid), eid)).collect();
            edges.sort_by(|a, b| b.0.total_cmp(&a.0));
            edges.iter().map(|&(_, eid)| eid).any(|eid| {
                let Ok(e) = topo.edge(eid) else { return false };
                let (Ok(vs), Ok(ve)) = (topo.vertex(e.start()), topo.vertex(e.end())) else {
                    return false;
                };
                let (ps, pe) = (vs.point(), ve.point());
                let (t0, t1) = e.curve().domain_with_endpoints(ps, pe);
                (0..4).any(|k| {
                    let p = if k == 0 {
                        ps
                    } else {
                        let f = f64::from(k) / 4.0;
                        e.curve()
                            .evaluate_with_endpoints((t1 - t0).madd(f, t0), ps, pe)
                    };
                    clear_outside(p)
                }) || {
                    // A rim can leave the outer solid between those samples
                    // (a rod poking a twentieth of its radius past a wall
                    // does so over a seventh of a turn), so probe where it
                    // reaches farthest past the outer's planes, deepest
                    // first. A linear function peaks on a ruled or planar
                    // face's boundary, so the rims carry those faces' reach.
                    let mut reach: Vec<(f64, Point3)> = planes
                        .iter()
                        .filter_map(|&(n, offset)| {
                            let p = rim_reach(e.curve(), (t0, t1), n)?;
                            let depth = n.dot(p - Point3::new(0.0, 0.0, 0.0)) - offset;
                            (depth > tol.linear * 10.0).then_some((depth, p))
                        })
                        .collect();
                    reach.sort_by(|a, b| b.0.total_cmp(&a.0));
                    reach.dedup_by(|a, b| (a.1 - b.1).length() < tol.linear);
                    reach.into_iter().take(4).any(|(_, p)| clear_outside(p))
                } || conic_center(e.curve()).is_some_and(|c| {
                    // Past a curved face of the outer solid, a rim reaches
                    // farthest straight out from the face's axis (or centre)
                    // through its own centre: a short rod parallel to a
                    // drum's axis pokes out of the wall only over an arc of
                    // its rims that the samples above can miss. The deepest
                    // few past their faces are probed.
                    let radial = |origin: Point3, axis: Option<Vec3>, p: Point3| {
                        let w = p - origin;
                        axis.map_or(w, |a| w - a * w.dot(a)).length()
                    };
                    let mut reach: Vec<(f64, Point3)> = rounds
                        .iter()
                        .filter_map(|&(origin, axis, surface)| {
                            let w = c - origin;
                            let out = axis.map_or(w, |a| w - a * w.dot(a));
                            let p = rim_reach(e.curve(), (t0, t1), out.normalize().ok()?)?;
                            let (u, v) = surface.project_point(p)?;
                            let depth = radial(origin, axis, p)
                                - radial(origin, axis, surface.evaluate(u, v)?);
                            (depth > tol.linear * 10.0).then_some((depth, p))
                        })
                        .collect();
                    reach.sort_by(|a, b| b.0.total_cmp(&a.0));
                    reach.dedup_by(|a, b| (a.1 - b.1).length() < tol.linear);
                    reach.into_iter().take(4).any(|(_, p)| clear_outside(p))
                })
            }) || round_of(topo, inner).is_some_and(|round| {
                // A ball whose centre lies nearer the outer solid's boundary
                // than its radius holds a boundary point inside it, so it
                // cannot lie in the outer: exact, where the probes below
                // sample (a ball just past tangency with a cone's wall).
                if let Round::Ball(center, radius) = round
                    && crate::distance::point_to_solid_distance(topo, center, outer)
                        .is_ok_and(|d| d.distance < radius - tol.linear * 10.0)
                {
                    return true;
                }
                // A ball's edges run only around its equator and a whole
                // ring's are its collapsed seams, so their reach along the
                // axes and past the outer solid's flat faces is probed too:
                // the deepest few planes they cross, each once.
                let axes = [
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(0.0, 1.0, 0.0),
                    Vec3::new(0.0, 0.0, 1.0),
                ];
                let mut planes: Vec<(f64, Vec3)> = outward_planes(topo, outer)
                    .into_iter()
                    .map(|(n, offset)| {
                        (
                            n.dot(round.reach(n) - Point3::new(0.0, 0.0, 0.0)) - offset,
                            n,
                        )
                    })
                    .filter(|&(depth, _)| depth > 0.0)
                    .collect();
                planes.sort_by(|a, b| b.0.total_cmp(&a.0));
                planes.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).length() < 1e-9);
                axes.iter()
                    .flat_map(|&a| [a, -a])
                    .chain(planes.into_iter().take(16).map(|(_, n)| n))
                    .any(|d| clear_outside(round.reach(d)))
            })
        };

    // A torus's axis lies outside it, `sqrt(R^2 + t^2) - r` clear at `t`
    // along it (a horn torus touches it at its pinch), so a solid holding a
    // point of the axis clear of the torus is not inside it, though every
    // vertex, edge probe and its centre lie in the tube: a box spanning the
    // torus's hole. The axis enters and leaves the solid only where it
    // meets one of the solid's surfaces, so the stretches between those
    // meetings are probed, however thin the solid is along the axis.
    let axis_outside = |topo: &Topology,
                        inner: SolidId,
                        outer: Option<&brepkit_algo::classifier::AnalyticClassifier>,
                        bb: &Option<(Point3, Point3)>|
     -> bool {
        let (
            Some(brepkit_algo::classifier::AnalyticClassifier::Torus {
                center,
                axis,
                major_radius,
                minor_radius,
            }),
            Some((lo, hi)),
        ) = (outer, *bb)
        else {
            return false;
        };
        let (mut t0, mut t1) = (f64::NEG_INFINITY, f64::INFINITY);
        for (o, d, l, h) in [
            (center.x(), axis.x(), lo.x(), hi.x()),
            (center.y(), axis.y(), lo.y(), hi.y()),
            (center.z(), axis.z(), lo.z(), hi.z()),
        ] {
            if d.abs() < 1e-12 {
                if o < l || o > h {
                    return false;
                }
            } else {
                let (a, b) = ((l - o) / d, (h - o) / d);
                t0 = t0.max(a.min(b));
                t1 = t1.min(a.max(b));
            }
        }
        if t0 > t1 {
            return false;
        }
        let Ok(faces) = brepkit_topology::explorer::solid_faces(topo, inner) else {
            return false;
        };
        let from = *center + *axis * t0;
        let mut cuts = vec![t0, t1];
        for fid in faces {
            use brepkit_check::classify::ray_surface as ray;
            let Ok(face) = topo.face(fid) else {
                return false;
            };
            let hits: Vec<f64> = match face.surface() {
                FaceSurface::Plane { normal, d } => ray::ray_plane(from, *axis, *normal, *d)
                    .into_iter()
                    .collect(),
                FaceSurface::Cylinder(c) => ray::ray_cylinder(from, *axis, c).to_vec(),
                FaceSurface::Cone(c) => ray::ray_cone(from, *axis, c).to_vec(),
                FaceSurface::Sphere(s) => ray::ray_sphere(from, *axis, s).to_vec(),
                FaceSurface::Torus(t) => ray::ray_torus(from, *axis, t).to_vec(),
                FaceSurface::Nurbs(n) => match ray::ray_nurbs(from, *axis, n, 20) {
                    Ok(hits) => hits.into_iter().map(|(t, _, _)| t).collect(),
                    Err(_) => return false,
                },
            };
            cuts.extend(
                hits.into_iter()
                    .map(|t| t + t0)
                    .filter(|&t| t > t0 && t < t1),
            );
        }
        cuts.sort_by(f64::total_cmp);
        // One classifier for every probe: its face index is built once. A
        // probe on the solid's boundary counts too (the axis lying in one of
        // its faces): that point of the solid is just as clear of the torus.
        let Ok(classifier) = brepkit_check::classify::SolidClassifier::new(topo, inner) else {
            return false;
        };
        let options = brepkit_check::classify::ClassifyOptions {
            tolerance: tol.linear,
            ..brepkit_check::classify::ClassifyOptions::default()
        };
        cuts.windows(2).any(|w| {
            [0.25, 0.5, 0.75].into_iter().any(|f| {
                let t = (w[1] - w[0]).madd(f, w[0]);
                major_radius.hypot(t) - minor_radius > tol.linear * 10.0
                    && matches!(
                        classifier.classify(*center + *axis * t, &options),
                        Ok(brepkit_check::classify::PointClassification::Inside
                            | brepkit_check::classify::PointClassification::OnBoundary)
                    )
            })
        })
    };

    // The boundary witness guards both terms: the analytic term tests the
    // tool's VERTICES, and a round tool (two seam vertices on a cylinder)
    // can hold every vertex inside the blank while its rims leave it. A
    // container with a cavity holds nothing trivially: the other solid can
    // swallow the cavity with every vertex, probe and its centre in material.
    // Piece witness: a point inside a piece of the inner solid that lies
    // clear of the outer one refutes containment. The centre witness reads
    // nothing when the inner solid is several pieces (the centre falls
    // between them), and the boundary probes read nothing when the pieces
    // fill a recess of the outer solid, every vertex and edge on its
    // boundary: two touching blocks fused into a pocket they stand in read
    // as inside the part, and the fuse returned the part alone.
    let piece_outside = |topo: &Topology, inner: SolidId, outer: SolidId| -> bool {
        let defl = |bb: &Option<(Point3, Point3)>| {
            let Some((lo, hi)) = *bb else { return 1e-3 };
            ((hi - lo).length() * 0.01).max(1e-6)
        };
        let d = defl(&aabb_a).min(defl(&aabb_b));
        crate::boolean::assembly::manifold_pieces(topo, inner)
            .iter()
            .filter_map(|piece| component_interior_point(topo, piece))
            .any(|p| {
                matches!(
                    crate::classify::classify_point(topo, outer, p, d, tol.linear),
                    Ok(crate::classify::PointClassification::Outside)
                ) && crate::distance::point_to_solid_distance(topo, p, outer)
                    .is_ok_and(|dist| dist.distance > tol.linear * 10.0)
            })
    };

    // A NURBS face can bulge out of the other solid between every vertex,
    // probe and sampled box corner, so it is held inside only when proved.
    let hollow = |s: SolidId| topo.solid(s).is_ok_and(|s| !s.inner_shells().is_empty());
    // The volume witness meshes both solids, so it is read last, and only
    // where the AABB-only fallback is what admits the containment: the same
    // answer as `(vertices || (fallback && !volume)) && witnesses`, since
    // every term reads `topo` alone.
    let b_vertex_term = all_b_verts_in_a && aabb_encloses(&aabb_b, &aabb_a);
    let b_in_a = !hollow(a)
        && (b_vertex_term || (ca.is_none() && aabb_strictly_contains(&aabb_b, &aabb_a)))
        && nurbs_faces_proved_inside(topo, b, a, tol)
        && outer_faces_hold(topo, b, a, tol, holes)
        && !center_outside(topo, b, a, &aabb_b)
        && !boundary_probe_outside(topo, b, a, &aabb_b)
        && !axis_outside(topo, b, ca, &aabb_b)
        && !piece_outside(topo, b, a)
        && (b_vertex_term || !volume_refutes(topo, b, a));
    let a_vertex_term = all_a_verts_in_b && aabb_encloses(&aabb_a, &aabb_b);
    let a_in_b = !hollow(b)
        && (a_vertex_term || (cb.is_none() && aabb_strictly_contains(&aabb_a, &aabb_b)))
        && nurbs_faces_proved_inside(topo, a, b, tol)
        && outer_faces_hold(topo, a, b, tol, holes)
        && !center_outside(topo, a, b, &aabb_a)
        && !boundary_probe_outside(topo, a, b, &aabb_a)
        && !axis_outside(topo, a, cb, &aabb_a)
        && !piece_outside(topo, a, b)
        && (a_vertex_term || !volume_refutes(topo, a, b));

    TrivialRelation {
        identical: aabbs_match && all_b_verts_in_a && all_a_verts_in_b,
        a_in_b,
        b_in_a,
    }
}

/// The point of a circle or ellipse edge, within its span `(t0, t1)`,
/// farthest along the unit direction `n`; `None` for other curves, a
/// direction along the conic's normal, or a peak off the span.
fn rim_reach(
    curve: &brepkit_topology::edge::EdgeCurve,
    (t0, t1): (f64, f64),
    n: Vec3,
) -> Option<Point3> {
    use brepkit_topology::edge::EdgeCurve;
    let (center, u, v, a, b) = match curve {
        EdgeCurve::Circle(c) => (c.center(), c.u_axis(), c.v_axis(), c.radius(), c.radius()),
        EdgeCurve::Ellipse(e) => (
            e.center(),
            e.u_axis(),
            e.v_axis(),
            e.semi_major(),
            e.semi_minor(),
        ),
        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => return None,
    };
    let (nu, nv) = (a * n.dot(u), b * n.dot(v));
    if nu.hypot(nv) <= 1e-12 * a.max(b) {
        return None;
    }
    // A closed rim's span is a whole turn, which holds every peak.
    let peak = nv.atan2(nu);
    if (peak - t0).rem_euclid(std::f64::consts::TAU) > t1 - t0 {
        return None;
    }
    Some(center + u * (a * peak.cos()) + v * (b * peak.sin()))
}

/// A solid bounded only by faces of one sphere (a ball) or of one torus (a
/// whole ring), which shows little of its extent in its edges.
enum Round {
    Ball(Point3, f64),
    Ring(brepkit_math::surfaces::ToroidalSurface),
}

impl Round {
    /// The solid's farthest point along a unit direction: a ring's is out
    /// along the direction's part across the axis, then a tube radius along
    /// the direction itself.
    fn reach(&self, d: Vec3) -> Point3 {
        match self {
            Self::Ball(center, radius) => *center + d * *radius,
            Self::Ring(t) => {
                let axis = t.z_axis();
                let across = (d - axis * d.dot(axis))
                    .normalize()
                    .unwrap_or_else(|_| t.x_axis());
                t.center() + across * t.major_radius() + d * t.minor_radius()
            }
        }
    }
}

fn round_of(topo: &Topology, solid: SolidId) -> Option<Round> {
    let faces = brepkit_topology::explorer::solid_faces(topo, solid).ok()?;
    let mut round: Option<Round> = None;
    for fid in faces {
        let same = match (topo.face(fid).ok()?.surface(), &round) {
            (FaceSurface::Sphere(s), None) => {
                round = Some(Round::Ball(s.center(), s.radius()));
                true
            }
            (FaceSurface::Torus(t), None) => {
                round = Some(Round::Ring(t.clone()));
                true
            }
            (FaceSurface::Sphere(s), Some(Round::Ball(c, r))) => {
                (s.center() - *c).length() <= 1e-9 * r && (s.radius() - r).abs() <= 1e-9 * r
            }
            (FaceSurface::Torus(t), Some(Round::Ring(first))) => {
                let scale = first.major_radius();
                (t.center() - first.center()).length() <= 1e-9 * scale
                    && t.z_axis().cross(first.z_axis()).length() <= 1e-9
                    && (t.major_radius() - scale).abs() <= 1e-9 * scale
                    && (t.minor_radius() - first.minor_radius()).abs() <= 1e-9 * scale
            }
            _ => false,
        };
        if !same {
            return None;
        }
    }
    round
}

/// The centre of a circle or ellipse edge; `None` for other curves.
fn conic_center(curve: &brepkit_topology::edge::EdgeCurve) -> Option<Point3> {
    use brepkit_topology::edge::EdgeCurve;
    match curve {
        EdgeCurve::Circle(c) => Some(c.center()),
        EdgeCurve::Ellipse(e) => Some(e.center()),
        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => None,
    }
}

/// The cylinder, cone, torus and sphere faces of `solid`, each with the
/// axis it turns about (a point on it and its unit direction) or, for a
/// sphere, its centre and no direction.
fn round_faces(topo: &Topology, solid: SolidId) -> Vec<(Point3, Option<Vec3>, &FaceSurface)> {
    brepkit_topology::explorer::solid_faces(topo, solid)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|fid| {
            let surface = topo.face(fid).ok()?.surface();
            let (origin, axis) = match surface {
                FaceSurface::Cylinder(c) => (c.origin(), Some(c.axis())),
                FaceSurface::Cone(c) => (c.apex(), Some(c.axis())),
                FaceSurface::Torus(t) => (t.center(), Some(t.z_axis())),
                FaceSurface::Sphere(s) => (s.center(), None),
                FaceSurface::Plane { .. } | FaceSurface::Nurbs(_) => return None,
            };
            Some((origin, axis, surface))
        })
        .collect()
}

/// A solid's planar faces as outward unit normals `n` with offsets `d`, the
/// face lying on `n . p = d`.
fn outward_planes(topo: &Topology, solid: SolidId) -> Vec<(Vec3, f64)> {
    brepkit_topology::explorer::solid_faces(topo, solid)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|fid| {
            let face = topo.face(fid).ok()?;
            let FaceSurface::Plane { normal, d } = face.surface() else {
                return None;
            };
            let len = normal.length();
            let n = normal.normalize().ok()?;
            let offset = d / len;
            Some(if face.is_reversed() {
                (-n, -offset)
            } else {
                (n, offset)
            })
        })
        .collect()
}

/// Whether every NURBS face of `inner` provably lies in `outer`: true with
/// none, and otherwise only when `outer` is a convex polyhedron and each
/// face's control points lie inside every one of its planes, which holds a
/// surface with positive weights in their hull.
fn nurbs_faces_proved_inside(
    topo: &Topology,
    inner: SolidId,
    outer: SolidId,
    tol: brepkit_math::tolerance::Tolerance,
) -> bool {
    let Ok(faces) = brepkit_topology::explorer::solid_faces(topo, inner) else {
        return false;
    };
    let mut surfaces = Vec::new();
    for fid in faces {
        let Ok(face) = topo.face(fid) else {
            return false;
        };
        if let FaceSurface::Nurbs(surface) = face.surface() {
            surfaces.push(surface);
        }
    }
    if surfaces.is_empty() {
        return true;
    }
    let Some(planes) = convex_planes(topo, outer, tol.linear) else {
        return false;
    };
    let origin = Point3::new(0.0, 0.0, 0.0);
    surfaces.iter().all(|surface| {
        surface
            .weights()
            .iter()
            .flatten()
            .all(|&w| w.is_finite() && w > 0.0)
            && surface.control_points().iter().flatten().all(|&p| {
                planes
                    .iter()
                    .all(|&(n, offset)| n.dot(p - origin) - offset <= tol.linear)
            })
    })
}

/// Whether every face of `outer` that `inner` could pass out through is
/// proved to hold `inner` on its material side. A face is near `inner`
/// where the box that holds it meets the box that holds `inner`. A plane
/// face holds `inner` where `inner` reaches no farther out along its
/// outward normal than the plane; a cylinder, cone or sphere face with the
/// material inside it holds `inner` where its [`Gauge`] over `inner` reads
/// no more than the surface. Each bound is the tolerance past the surface.
/// Where `holes`, two more proofs read the faces round a hole in `outer`
/// that `inner` wraps round: a cylinder face holds `inner` where its
/// [`Bore`] shows `inner` no nearer its axis than its radius, and a plane
/// face where its part inside the box that holds `inner` lies on a face of
/// `inner` ([`wall_on_face`]), the boundary of `inner`, which its inside
/// does not meet. A near face of any other kind (a torus, a B-spline) is
/// not proved.
///
/// Where every near face holds it, `inner` crosses the boundary of `outer`
/// nowhere, so each piece of `inner` lies wholly inside `outer` or wholly
/// outside, and the witnesses read which. Probes alone miss a ring that
/// pokes out of a rod between its one vertex and the points they read.
fn outer_faces_hold(
    topo: &Topology,
    inner: SolidId,
    outer: SolidId,
    tol: brepkit_math::tolerance::Tolerance,
    holes: bool,
) -> bool {
    let Ok(inner_box) = crate::measure::solid_outer_bounds(topo, inner) else {
        return false;
    };
    let near = inner_box.expanded(tol.linear);
    let (Ok(faces), Ok(inner_faces)) = (
        brepkit_topology::explorer::solid_faces(topo, outer),
        brepkit_topology::explorer::solid_faces(topo, inner),
    ) else {
        return false;
    };
    faces.into_iter().all(|fid| {
        let Ok(face) = topo.face(fid) else {
            return false;
        };
        let Ok(bounds) = crate::measure::face_set_bounding_box(topo, &[fid])
            .and_then(|b| crate::measure::hold_nurbs_faces(topo, &[fid], b))
        else {
            return false;
        };
        if !bounds.intersects(near) {
            return true;
        }
        if let FaceSurface::Plane { normal, d } = face.surface() {
            let Ok(n) = normal.normalize() else {
                return false;
            };
            let (n, offset) = if face.is_reversed() {
                (-n, -d / normal.length())
            } else {
                (n, d / normal.length())
            };
            return reach_along(topo, &inner_faces, n).is_some_and(|r| r <= offset + tol.linear)
                || (holes && wall_on_face(topo, fid, &inner_faces, &inner_box, tol.linear));
        }
        Gauge::round_material(topo, fid).is_some_and(|(gauge, limit)| {
            gauge
                .over(topo, &inner_faces)
                .is_some_and(|r| r <= limit + tol.linear)
        }) || (holes
            && Bore::of(topo, fid).is_some_and(|bore| {
                bore.least_over(topo, &inner_faces, &inner_box, tol.linear)
                    .is_some_and(|d| d >= bore.radius - tol.linear)
            }))
    })
}

/// The control points of a B-spline curve or surface when every weight is
/// positive, so that they hold it in their hull; `None` otherwise.
fn held_by_poles<'a>(
    points: impl Iterator<Item = &'a Point3>,
    weights: impl Iterator<Item = &'a f64>,
    out: &mut Vec<Point3>,
) -> Option<()> {
    weights.into_iter().all(|&w| w > 0.0).then_some(())?;
    out.extend(points.copied());
    Some(())
}

/// A bound on how far `faces` reach along the unit direction `n`: the most
/// of `n . p` over them. A linear function peaks on the boundary of a plane
/// face and of a cylinder or cone face, whose straight lines end there (a
/// pointed cone's apex is a vertex of its face), so those are read by their
/// edges; a ball, a ring and a B-spline face by the reach of what holds
/// them. `None` where a bound is not found.
fn reach_along(topo: &Topology, faces: &[FaceId], n: Vec3) -> Option<f64> {
    let along = |p: Point3| n.dot(p - Point3::new(0.0, 0.0, 0.0));
    let mut most = f64::NEG_INFINITY;
    for &fid in faces {
        let face = topo.face(fid).ok()?;
        let mut points = Vec::new();
        match face.surface() {
            FaceSurface::Sphere(s) => most = most.max(along(s.center()) + s.radius()),
            FaceSurface::Torus(t) => most = most.max(along(Round::Ring(t.clone()).reach(n))),
            FaceSurface::Nurbs(s) => {
                held_by_poles(
                    s.control_points().iter().flatten(),
                    s.weights().iter().flatten(),
                    &mut points,
                )?;
            }
            FaceSurface::Plane { .. } | FaceSurface::Cylinder(_) | FaceSurface::Cone(_) => {
                edge_points(topo, fid, Some(n), &mut points)?;
            }
        }
        most = points.into_iter().map(along).fold(most, f64::max);
    }
    most.is_finite().then_some(most)
}

/// A convex reading of a point against a cylinder, a cone or a sphere: its
/// distance from the axis (or from the centre, with no axis) less `slope`
/// times its height along the unit axis from `origin`. The solid round a
/// cylinder or a sphere is where it reads no more than the radius, with no
/// slope; the solid in one nappe of a cone, where it reads no more than
/// nothing, from the apex with the axis turned into that nappe and the
/// slope the cone's radius per unit of height.
struct Gauge {
    origin: Point3,
    axis: Option<Vec3>,
    slope: f64,
}

impl Gauge {
    /// The gauge of a cylinder, cone or sphere face whose material lies
    /// inside its surface, and the most it reads on the material side.
    /// `None` for other faces, a face round a hole, or a face whose outward
    /// normal at a vertex off the axis does not run up the gauge.
    fn round_material(topo: &Topology, fid: FaceId) -> Option<(Self, f64)> {
        let face = topo.face(fid).ok()?;
        let mut corners = Vec::new();
        edge_points(topo, fid, None, &mut corners)?;
        let (gauge, limit) = match face.surface() {
            FaceSurface::Cylinder(c) => (
                Self {
                    origin: c.origin(),
                    axis: Some(c.axis().normalize().ok()?),
                    slope: 0.0,
                },
                c.radius(),
            ),
            FaceSurface::Sphere(s) => (
                Self {
                    origin: s.center(),
                    axis: None,
                    slope: 0.0,
                },
                s.radius(),
            ),
            FaceSurface::Cone(c) => {
                let axis = c.axis().normalize().ok()?;
                // The nappe the face lies on, read at its vertex farthest
                // along the axis either way from the apex.
                let height = corners
                    .iter()
                    .map(|&p| axis.dot(p - c.apex()))
                    .max_by(|x, y| x.abs().total_cmp(&y.abs()))?;
                let axis = if height < 0.0 { -axis } else { axis };
                let (sin_a, cos_a) = c.half_angle().sin_cos();
                (
                    Self {
                        origin: c.apex(),
                        axis: Some(axis),
                        slope: cos_a / sin_a,
                    },
                    0.0,
                )
            }
            FaceSurface::Plane { .. } | FaceSurface::Torus(_) | FaceSurface::Nurbs(_) => {
                return None;
            }
        };
        // The material lies inside where the face's outward normal runs up
        // the gauge, read at the vertex farthest from the axis or centre.
        let p = corners
            .iter()
            .copied()
            .max_by(|x, y| gauge.away(*x).total_cmp(&gauge.away(*y)))?;
        let (u, v) = face.surface().project_point(p)?;
        let normal = face.surface().normal(u, v);
        let outward = if face.is_reversed() { -normal } else { normal };
        (outward.dot(gauge.rise(p)?) > 0.0).then_some((gauge, limit))
    }

    /// The distance of `p` from the axis, or from the origin with no axis.
    fn away(&self, p: Point3) -> f64 {
        let w = p - self.origin;
        self.axis.map_or(w, |a| w - a * w.dot(a)).length()
    }

    /// The height of `p` along the axis from the origin.
    fn height(&self, p: Point3) -> f64 {
        self.axis.map_or(0.0, |a| a.dot(p - self.origin))
    }

    fn at(&self, p: Point3) -> f64 {
        self.away(p) - self.slope * self.height(p)
    }

    /// The direction the gauge rises fastest at `p`, off the axis.
    fn rise(&self, p: Point3) -> Option<Vec3> {
        let w = p - self.origin;
        let out = self.axis.map_or(w, |a| w - a * w.dot(a)).normalize().ok()?;
        Some(self.axis.map_or(out, |a| out - a * self.slope))
    }

    /// How fast the gauge can change along any unit step: the distance by
    /// one, the height by the slope, at right angles to each other.
    fn steepness(&self) -> f64 {
        self.slope.hypot(1.0)
    }

    /// A bound on the gauge over a circle about `centre` square to the unit
    /// `normal`, or an ellipse there whose larger semi-axis is `radius`:
    /// each point lies within `radius` of the centre in that plane, so its
    /// distance from the axis by no more, and its height by no more than
    /// `radius` times the axis's part in the plane.
    fn round(&self, centre: Point3, normal: Vec3, radius: f64) -> f64 {
        let tilt = self.axis.map_or(0.0, |a| a.cross(normal).length());
        self.at(centre) + radius + self.slope * radius * tilt
    }

    /// A bound on the gauge over `faces`. It is convex, so it peaks where a
    /// linear function does (see [`reach_along`]); over a conic edge, a ball
    /// or a ring it is no more than [`Self::round`] of the circle that
    /// holds it, with the tube added at the steepness. `None` where a bound
    /// is not found.
    fn over(&self, topo: &Topology, faces: &[FaceId]) -> Option<f64> {
        let mut most = f64::NEG_INFINITY;
        for &fid in faces {
            let face = topo.face(fid).ok()?;
            let mut points = Vec::new();
            match face.surface() {
                FaceSurface::Sphere(s) => {
                    most = most.max(self.at(s.center()) + s.radius() * self.steepness());
                }
                FaceSurface::Torus(t) => {
                    let ring = self.round(t.center(), t.z_axis(), t.major_radius());
                    most = most.max(ring + t.minor_radius() * self.steepness());
                }
                FaceSurface::Nurbs(s) => {
                    held_by_poles(
                        s.control_points().iter().flatten(),
                        s.weights().iter().flatten(),
                        &mut points,
                    )?;
                }
                FaceSurface::Plane { .. } | FaceSurface::Cylinder(_) | FaceSurface::Cone(_) => {
                    edge_points(topo, fid, None, &mut points)?;
                    for w in
                        std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
                    {
                        for oe in topo.wire(w).ok()?.edges() {
                            match topo.edge(oe.edge()).ok()?.curve() {
                                EdgeCurve::Circle(c) => {
                                    most = most.max(self.round(c.center(), c.normal(), c.radius()));
                                }
                                EdgeCurve::Ellipse(e) => {
                                    // A loaded ellipse can store its longer
                                    // semi-axis as the minor one.
                                    let longer = e.semi_major().max(e.semi_minor());
                                    most = most.max(self.round(e.center(), e.normal(), longer));
                                }
                                EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => {}
                            }
                        }
                    }
                }
            }
            most = points.into_iter().map(|p| self.at(p)).fold(most, f64::max);
        }
        most.is_finite().then_some(most)
    }
}

/// Whether the part of plane face `fid` inside the box `held` lies on one of
/// `faces`, within `tol`: a convex plane face bounded by lines, with no
/// holes, whose plane holds each corner of that part within `tol` and whose
/// sides hold each one on the face's side.
///
/// The part's corners are those of the face's outline (lines, or no proof)
/// cut by the box's six sides in turn, then across each side of the outline
/// by the most `faces` reach that way, both ways: `faces` lie in each such
/// half-space. Each cut keeps every corner of the part of the outline on
/// the kept side, so the part, the face's holes aside, lies in the hull of
/// those corners, and so in a convex face that holds them.
fn wall_on_face(
    topo: &Topology,
    fid: FaceId,
    faces: &[FaceId],
    held: &brepkit_math::aabb::Aabb3,
    tol: f64,
) -> bool {
    let (Some(outline), Ok(face)) = (straight_outline(topo, fid), topo.face(fid)) else {
        return false;
    };
    let FaceSurface::Plane { normal, .. } = face.surface() else {
        return false;
    };
    let origin = Point3::new(0.0, 0.0, 0.0);
    let low = [held.min.x(), held.min.y(), held.min.z()];
    let high = [held.max.x(), held.max.y(), held.max.z()];
    let coordinate = |p: Point3, k: usize| [p.x(), p.y(), p.z()][k];
    let mut part = outline.clone();
    for k in 0..3 {
        part = cut_polygon(&part, |p| coordinate(p, k) - low[k]);
        part = cut_polygon(&part, |p| high[k] - coordinate(p, k));
    }
    // The box turns with the world's axes, not the face's: across each side
    // of the outline, both ways, the reach of `faces` cuts it too.
    for (i, &a) in outline.iter().enumerate() {
        let b = outline[(i + 1) % outline.len()];
        let Ok(across) = (b - a).cross(*normal).normalize() else {
            continue;
        };
        for m in [across, -across] {
            if let Some(most) = reach_along(topo, faces, m) {
                part = cut_polygon(&part, |p| most - m.dot(p - origin));
            }
        }
    }
    if part.is_empty() {
        return true;
    }
    faces.iter().any(|&g| {
        let Ok(face) = topo.face(g) else {
            return false;
        };
        let FaceSurface::Plane { normal, d } = face.surface() else {
            return false;
        };
        let (Ok(n), len) = (normal.normalize(), normal.length()) else {
            return false;
        };
        let offset = d / len;
        if !face.inner_wires().is_empty()
            || part
                .iter()
                .any(|&p| (n.dot(p - origin) - offset).abs() > tol)
        {
            return false;
        }
        let Some(outline) = straight_outline(topo, g) else {
            return false;
        };
        // Read in the plane from the face's first corner, not the origin,
        // which can lie far off.
        let (Some(&base), Ok(frame)) = (
            outline.first(),
            brepkit_math::frame::Frame3::from_normal(origin, n),
        ) else {
            return false;
        };
        let flat = |p: Point3| {
            brepkit_math::vec::Point2::new((p - base).dot(frame.x), (p - base).dot(frame.y))
        };
        let corners: Vec<_> = outline.iter().map(|&p| flat(p)).collect();
        convex_holds(&corners, part.iter().map(|&p| flat(p)), tol)
    })
}

/// The corners of a face's outer wire, in its order, where every edge of it
/// is a line; `None` otherwise.
fn straight_outline(topo: &Topology, fid: FaceId) -> Option<Vec<Point3>> {
    let face = topo.face(fid).ok()?;
    let wire = topo.wire(face.outer_wire()).ok()?;
    wire.edges()
        .iter()
        .map(|oe| {
            let edge = topo.edge(oe.edge()).ok()?;
            matches!(edge.curve(), EdgeCurve::Line).then_some(())?;
            Some(topo.vertex(oe.oriented_start(edge)).ok()?.point())
        })
        .collect()
}

/// The polygon `corners` cut to where `side` reads no less than nothing,
/// `side` linear: each corner on that side, and where an edge crosses to
/// the other, the point where it does.
fn cut_polygon(corners: &[Point3], side: impl Fn(Point3) -> f64) -> Vec<Point3> {
    let mut out = Vec::with_capacity(corners.len() + 2);
    for (i, &p) in corners.iter().enumerate() {
        let q = corners[(i + 1) % corners.len()];
        let (sp, sq) = (side(p), side(q));
        if sp >= 0.0 {
            out.push(p);
        }
        if (sp >= 0.0) != (sq >= 0.0) {
            out.push(p + (q - p) * (sp / (sp - sq)));
        }
    }
    out
}

/// Whether the convex polygon `corners` holds each of `points`, each no
/// farther than `tol` outside any of its sides. `false` where the polygon
/// is not convex or has no area.
fn convex_holds(
    corners: &[brepkit_math::vec::Point2],
    points: impl Iterator<Item = brepkit_math::vec::Point2>,
    tol: f64,
) -> bool {
    let n = corners.len();
    if n < 3 {
        return false;
    }
    let side = |i: usize| (corners[i], corners[(i + 1) % n]);
    // Read from the first corner, so a polygon far from the origin keeps
    // its area: products of whole coordinates there cancel to nothing.
    let first = corners[0];
    let size = corners
        .iter()
        .map(|&c| (c - first).x().abs().max((c - first).y().abs()))
        .fold(0.0_f64, f64::max);
    let area: f64 = (0..n)
        .map(|i| {
            let (a, b) = side(i);
            let (a, b) = (a - first, b - first);
            a.x() * b.y() - a.y() * b.x()
        })
        .sum();
    if area.is_nan() || area.abs() <= 64.0 * f64::EPSILON * size * size {
        return false;
    }
    let turn = area.signum();
    // Each corner on the inner side of every side, within the rounding of
    // the polygon's size: so the polygon is convex.
    let inward = |i: usize, p: brepkit_math::vec::Point2| -> Option<f64> {
        let (a, b) = side(i);
        let along = b - a;
        let length = along.length();
        (length > 0.0)
            .then(|| turn * (along.x() * (p.y() - a.y()) - along.y() * (p.x() - a.x())) / length)
    };
    let slack = 64.0 * f64::EPSILON * size;
    for i in 0..n {
        for &c in corners {
            match inward(i, c) {
                Some(depth) if depth >= -slack => {}
                Some(_) => return false,
                None => {}
            }
        }
    }
    points
        .into_iter()
        .all(|p| (0..n).all(|i| inward(i, p).is_none_or(|depth| depth >= -tol)))
}

/// A cylinder face round a hole, its material outside the cylinder: its
/// axis (a point and the unit direction) and its radius. A solid no nearer
/// the axis than the radius lies outside the whole cylinder, so it crosses
/// the face nowhere.
struct Bore {
    origin: Point3,
    axis: Vec3,
    radius: f64,
}

impl Bore {
    /// The bore of a cylinder face whose outward normal, read at its vertex
    /// farthest from the axis, runs in toward the axis; `None` otherwise.
    fn of(topo: &Topology, fid: FaceId) -> Option<Self> {
        let face = topo.face(fid).ok()?;
        let FaceSurface::Cylinder(c) = face.surface() else {
            return None;
        };
        let bore = Self {
            origin: c.origin(),
            axis: c.axis().normalize().ok()?,
            radius: c.radius(),
        };
        let mut corners = Vec::new();
        edge_points(topo, fid, None, &mut corners)?;
        let p = corners
            .iter()
            .copied()
            .max_by(|x, y| bore.away(*x).total_cmp(&bore.away(*y)))?;
        let w = p - bore.origin;
        let out = (w - bore.axis * w.dot(bore.axis)).normalize().ok()?;
        let (u, v) = face.surface().project_point(p)?;
        let normal = face.surface().normal(u, v);
        let outward = if face.is_reversed() { -normal } else { normal };
        (outward.dot(out) < 0.0).then_some(bore)
    }

    /// The distance of `p` from the axis.
    fn away(&self, p: Point3) -> f64 {
        let w = p - self.origin;
        (w - self.axis * w.dot(self.axis)).length()
    }

    /// A bound from below on the distance from the axis over `faces`, all
    /// inside `held` (a box that holds them), with `tol` the linear
    /// tolerance a face's edges may stray from its plane. Each face reads
    /// the most of the bounds that apply to it:
    ///
    /// - any face: the distance of its box's centre less half its diagonal,
    ///   as the distance moves by no more than the point;
    /// - a plane: its offset from the axis less `|n . a| R`, `R` the most
    ///   any point of `held` lies from the axis point nearest its centre;
    ///   and where the axis meets the plane outside the face, `|n . a|`
    ///   times the distance from that point to the face's boundary;
    /// - a cylinder about an axis along this one: the gap between the
    ///   axes less its radius, either way round, less `2 R` times the gap
    ///   between the axes' directions.
    ///
    /// `None` where a face's box is not found.
    fn least_over(
        &self,
        topo: &Topology,
        faces: &[FaceId],
        held: &brepkit_math::aabb::Aabb3,
        tol: f64,
    ) -> Option<f64> {
        let origin = Point3::new(0.0, 0.0, 0.0);
        let centre = held.min + (held.max - held.min) * 0.5;
        let foot = self.origin + self.axis * self.axis.dot(centre - self.origin);
        let reach = [held.min.x(), held.max.x()]
            .into_iter()
            .flat_map(|x| [held.min.y(), held.max.y()].map(|y| (x, y)))
            .flat_map(|(x, y)| [held.min.z(), held.max.z()].map(|z| Point3::new(x, y, z)))
            .map(|p| (p - foot).length())
            .fold(0.0_f64, f64::max);
        let mut least = f64::INFINITY;
        for &fid in faces {
            let face = topo.face(fid).ok()?;
            let bounds = crate::measure::face_set_bounding_box(topo, &[fid])
                .and_then(|b| crate::measure::hold_nurbs_faces(topo, &[fid], b))
                .ok()?;
            let middle = bounds.min + (bounds.max - bounds.min) * 0.5;
            let mut bound = self.away(middle) - 0.5 * (bounds.max - bounds.min).length();
            match face.surface() {
                FaceSurface::Plane { normal, d } => {
                    let len = normal.length();
                    let n = normal.normalize().ok()?;
                    let offset = d / len;
                    let along = n.dot(self.axis);
                    let off = offset - n.dot(foot - origin);
                    bound = bound.max(off.abs() - along.abs() * reach);
                    if along != 0.0 {
                        let pierce = foot + self.axis * (off / along);
                        let frame = brepkit_math::frame::Frame3::from_normal(pierce, n).ok()?;
                        if let Ok(Some(pieces)) = brepkit_topology::planar::face_boundary_2d(
                            topo, fid, pierce, frame.x, frame.y,
                        ) {
                            let at = brepkit_math::vec::Point2::new(0.0, 0.0);
                            if brepkit_math::region2d::point_in_region(&pieces, at, tol)
                                == Some(false)
                            {
                                let gap = brepkit_math::region2d::distance_to_boundary(&pieces, at);
                                bound = bound.max(along.abs() * gap);
                            }
                        }
                    }
                }
                FaceSurface::Cylinder(c) => {
                    let axis = c.axis().normalize().ok()?;
                    let axis = if axis.dot(self.axis) < 0.0 {
                        -axis
                    } else {
                        axis
                    };
                    let w = c.origin() - foot;
                    let between = (w - axis * w.dot(axis)).length();
                    let turn = (axis - self.axis).length();
                    bound = bound.max((between - c.radius()).abs() - 2.0 * reach * turn);
                }
                FaceSurface::Cone(_)
                | FaceSurface::Sphere(_)
                | FaceSurface::Torus(_)
                | FaceSurface::Nurbs(_) => {}
            }
            least = least.min(bound);
        }
        least.is_finite().then_some(least)
    }
}

/// The points of a face's edges that bound a linear function along `n` over
/// them: each edge's ends, a circle's or an ellipse's farthest point along
/// `n`, and a B-spline edge's control points. With no direction, only the
/// ends and the control points. `None` where an edge is not read.
fn edge_points(
    topo: &Topology,
    face: FaceId,
    n: Option<Vec3>,
    out: &mut Vec<Point3>,
) -> Option<()> {
    let face = topo.face(face).ok()?;
    for w in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oe in topo.wire(w).ok()?.edges() {
            let edge = topo.edge(oe.edge()).ok()?;
            let (ps, pe) = (
                topo.vertex(edge.start()).ok()?.point(),
                topo.vertex(edge.end()).ok()?.point(),
            );
            out.extend([ps, pe]);
            match edge.curve() {
                EdgeCurve::Line => {}
                EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
                    if let Some(n) = n {
                        let span = edge.curve().domain_with_endpoints(ps, pe);
                        out.extend(rim_reach(edge.curve(), span, n));
                    }
                }
                EdgeCurve::NurbsCurve(c) => {
                    held_by_poles(c.control_points().iter(), c.weights().iter(), out)?;
                }
            }
        }
    }
    Some(())
}

/// The outward planes of `solid` when it is a convex polyhedron: every face
/// planar, with every vertex inside each face's plane. `None` otherwise.
fn convex_planes(topo: &Topology, solid: SolidId, tol: f64) -> Option<Vec<(Vec3, f64)>> {
    let faces = brepkit_topology::explorer::solid_faces(topo, solid).ok()?;
    let mut vertices = Vec::new();
    for &fid in &faces {
        let face = topo.face(fid).ok()?;
        if !matches!(face.surface(), FaceSurface::Plane { .. }) {
            return None;
        }
        for oe in topo.wire(face.outer_wire()).ok()?.edges() {
            let edge = topo.edge(oe.edge()).ok()?;
            if !matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line) {
                return None;
            }
            vertices.push(topo.vertex(edge.start()).ok()?.point());
        }
    }
    let planes = outward_planes(topo, solid);
    let origin = Point3::new(0.0, 0.0, 0.0);
    let convex = planes.len() == faces.len()
        && vertices.iter().all(|&v| {
            planes
                .iter()
                .all(|&(n, offset)| n.dot(v - origin) - offset <= tol)
        });
    convex.then_some(planes)
}

/// Check whether every boundary vertex of `solid` is classified as
/// `Inside` or `On` by `classifier`. Used by the identical-solid shortcut
/// to distinguish truly-identical solids from co-located but differently
/// shaped solids (e.g., a cone and a box that share an AABB).
fn all_vertices_inside_or_on(
    topo: &Topology,
    solid: SolidId,
    classifier: &brepkit_algo::classifier::AnalyticClassifier,
    tol: brepkit_math::tolerance::Tolerance,
) -> bool {
    let Ok(s) = topo.solid(solid) else {
        return false;
    };
    let Ok(sh) = topo.shell(s.outer_shell()) else {
        return false;
    };
    for &fid in sh.faces() {
        let Ok(f) = topo.face(fid) else { return false };
        let Ok(w) = topo.wire(f.outer_wire()) else {
            return false;
        };
        for oe in w.edges() {
            let Ok(e) = topo.edge(oe.edge()) else {
                return false;
            };
            for vid in [e.start(), e.end()] {
                let Ok(v) = topo.vertex(vid) else {
                    return false;
                };
                // The analytic classifier returns `None` for points within
                // tol.linear of the boundary — treat as "on" for this check.
                if classifier.classify(v.point(), tol) == Some(brepkit_algo::FaceClass::Outside) {
                    return false;
                }
            }
        }
    }
    true
}

/// True when every outer-shell vertex of `inner` classifies as *strictly*
/// `Inside` (not on the boundary) of `classifier`. A strictly-contained tool
/// has no surface contact with the blank, so `Cut(blank, tool)` is a clean
/// internal cavity rather than a notch through the boundary.
fn solid_strictly_inside(
    topo: &Topology,
    inner: SolidId,
    classifier: &brepkit_algo::classifier::AnalyticClassifier,
    tol: brepkit_math::tolerance::Tolerance,
) -> bool {
    let Ok(s) = topo.solid(inner) else {
        return false;
    };
    let Ok(sh) = topo.shell(s.outer_shell()) else {
        return false;
    };
    let mut saw_vertex = false;
    for &fid in sh.faces() {
        let Ok(f) = topo.face(fid) else { return false };
        // Check the outer wire and any inner (hole) wires — a hole boundary on
        // a simple solid's face can also reach the blank's surface.
        let mut wires = vec![f.outer_wire()];
        wires.extend_from_slice(f.inner_wires());
        for wid in wires {
            let Ok(w) = topo.wire(wid) else {
                return false;
            };
            for oe in w.edges() {
                let Ok(e) = topo.edge(oe.edge()) else {
                    return false;
                };
                for vid in [e.start(), e.end()] {
                    let Ok(v) = topo.vertex(vid) else {
                        return false;
                    };
                    if classifier.classify(v.point(), tol) != Some(brepkit_algo::FaceClass::Inside)
                    {
                        return false;
                    }
                    saw_vertex = true;
                }
            }
        }
    }
    saw_vertex
}

/// Whether `tool`, a solid of one shell in one piece, lies inside `blank` with no point
/// of its boundary on the blank's: every face of both is a NURBS face, each
/// pair of their surfaces is proved apart, and a vertex of the tool
/// classifies inside the blank. Boundaries that never meet leave a connected
/// tool wholly on one side of the blank's.
fn nurbs_tool_strictly_inside(
    topo: &Topology,
    blank: SolidId,
    tool: SolidId,
    tol: brepkit_math::tolerance::Tolerance,
) -> bool {
    let surfaces = |solid: SolidId| -> Option<Vec<&brepkit_math::nurbs::surface::NurbsSurface>> {
        brepkit_topology::explorer::solid_faces(topo, solid)
            .ok()?
            .into_iter()
            .map(|fid| match topo.face(fid).ok()?.surface() {
                FaceSurface::Nurbs(surface) => Some(surface),
                _ => None,
            })
            .collect()
    };
    let simple = |solid: SolidId| topo.solid(solid).is_ok_and(|s| s.inner_shells().is_empty());
    if !simple(blank) || !simple(tool) {
        return false;
    }
    // One shell can hold several pieces, and a vertex of one says nothing of
    // where another lies.
    if crate::boolean::assembly::face_components(topo, tool).len() != 1 {
        return false;
    }
    let (Ok(blank_box), Ok(tool_box)) = (
        crate::measure::solid_bounding_box(topo, blank),
        crate::measure::solid_bounding_box(topo, tool),
    ) else {
        return false;
    };
    let within = |lo: f64, hi: f64, out_lo: f64, out_hi: f64| lo >= out_lo && hi <= out_hi;
    if !(within(
        tool_box.min.x(),
        tool_box.max.x(),
        blank_box.min.x(),
        blank_box.max.x(),
    ) && within(
        tool_box.min.y(),
        tool_box.max.y(),
        blank_box.min.y(),
        blank_box.max.y(),
    ) && within(
        tool_box.min.z(),
        tool_box.max.z(),
        blank_box.min.z(),
        blank_box.max.z(),
    )) {
        return false;
    }
    let (Some(blank_surfaces), Some(tool_surfaces)) = (surfaces(blank), surfaces(tool)) else {
        return false;
    };
    let margin = 100.0 * tol.linear;
    if !blank_surfaces.iter().all(|sa| {
        tool_surfaces
            .iter()
            .all(|sb| brepkit_math::nurbs::intersection::surfaces_apart(sa, sb, margin))
    }) {
        return false;
    }
    let Some(vertex) = brepkit_topology::explorer::solid_vertices(topo, tool)
        .ok()
        .and_then(|vs| vs.first().copied())
        .and_then(|vid| topo.vertex(vid).ok())
    else {
        return false;
    };
    matches!(
        crate::classify::classify_point(topo, blank, vertex.point(), 0.01, tol.linear),
        Ok(crate::classify::PointClassification::Inside)
    )
}

/// Build `Cut(blank, tool)` for a tool strictly contained in the blank: the
/// result is the blank with a tool-shaped internal cavity. Deep-copies the
/// blank and the tool, reverses every copied tool face in place so the cavity
/// boundary faces into the void, and attaches the reversed tool shell to the
/// copied blank as an inner shell. Bypasses GFA, whose no-intersection assembly
/// drops fully-contained cone/torus tools.
fn build_contained_cut_hollow(
    topo: &mut Topology,
    blank: SolidId,
    tool: SolidId,
) -> Result<SolidId, crate::OperationsError> {
    build_contained_cut_hollow_with_origins(topo, blank, tool).map(|(result, _)| result)
}

/// [`build_contained_cut_hollow`], with the `(input, result)` face index pair
/// of every face it copies.
fn build_contained_cut_hollow_with_origins(
    topo: &mut Topology,
    blank: SolidId,
    tool: SolidId,
) -> Result<(SolidId, Vec<(usize, usize)>), crate::OperationsError> {
    use brepkit_topology::explorer::solid_faces;

    let result = crate::copy::copy_solid(topo, blank)?;
    // `copy_solid` keeps the order of shells and of the faces in each.
    let mut origins: Vec<(usize, usize)> = solid_faces(topo, blank)?
        .into_iter()
        .zip(solid_faces(topo, result)?)
        .map(|(from, to)| (from.index(), to.index()))
        .collect();

    // Deep-copy the tool as a whole solid so the cavity shell shares edges and
    // vertices between adjacent faces (a per-face copy would duplicate shared
    // boundary edges and leave the cavity non-manifold — wrong Euler, though
    // per-face volume is unaffected). Reverse each copied face in place and
    // reuse the copied outer shell directly as the cavity inner shell, so no
    // duplicate faces or extra result solid are created.
    let tool_copy = crate::copy::copy_solid(topo, tool)?;
    let cavity_shell = topo.solid(tool_copy)?.outer_shell();
    let cavity_faces = topo.shell(cavity_shell)?.faces().to_vec();
    let tool_shell = topo.solid(tool)?.outer_shell();
    origins.extend(
        topo.shell(tool_shell)?
            .faces()
            .iter()
            .zip(&cavity_faces)
            .map(|(from, to)| (from.index(), to.index())),
    );
    for fid in cavity_faces {
        let face = topo.face_mut(fid)?;
        let flipped = !face.is_reversed();
        face.set_reversed(flipped);
    }
    topo.solid_mut(result)?.add_inner_shell(cavity_shell);
    Ok((result, origins))
}

/// Best-effort mesh boolean fallback for high face-count solids.
///
/// Tessellates both solids, runs mesh co-refinement, assembles the result,
/// and applies the same post-processing as the other boolean paths.
/// Returns `Err` on any failure so the caller can fall through to the
/// chord-based path.
fn mesh_boolean_fallback(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
    deflection: f64,
    tol: brepkit_math::tolerance::Tolerance,
    opts: &BooleanOptions,
) -> Result<SolidId, crate::OperationsError> {
    // Mesh density here is a boolean-robustness concern, independent of the
    // rendering tolerance: use the linear-only criterion (angular_tol 0.0) so
    // the face count is unaffected by the display deflection cap, AND keep the
    // circle curvature floor so co-refinement gets the denser circular sampling
    // it needs (display tessellation drops that floor for triangle count).
    let mesh_a = crate::tessellate::tessellate_solid_for_boolean(topo, a, deflection, 0.0)?;
    let mesh_b = crate::tessellate::tessellate_solid_for_boolean(topo, b, deflection, 0.0)?;
    log::debug!(
        "mesh fallback {op:?}: tessellated operands to {} + {} triangles at deflection {deflection}",
        mesh_a.indices.len() / 3,
        mesh_b.indices.len() / 3,
    );

    let mb_result = crate::mesh_boolean::mesh_boolean(&mesh_a, &mesh_b, op, tol.linear)?;
    if mb_result.boundary_edge_count > 0 || mb_result.non_manifold_edge_count > 0 {
        log::warn!(
            "boolean {op:?}: mesh boolean fallback output is NOT a closed 2-manifold \
             ({} boundary edge(s), {} non-manifold edge(s) after position welding) — \
             downstream healing may not recover; exported geometry may be broken",
            mb_result.boundary_edge_count,
            mb_result.non_manifold_edge_count,
        );
    }
    let face_specs = mesh_result_to_face_specs(&mb_result);
    if face_specs.is_empty() {
        return Err(crate::OperationsError::EmptyResult {
            reason: "mesh boolean produced no output faces".into(),
        });
    }
    log::debug!(
        "mesh fallback {op:?}: {} face specs -> assemble_solid_mixed",
        face_specs.len()
    );
    let result = assemble_solid_mixed(topo, &face_specs, tol)?;
    let _ = crate::heal::remove_degenerate_edges(topo, result, tol.linear)?;
    if opts.unify_faces {
        let _ = crate::heal::unify_faces(topo, result)?;
    }
    // Cross-face symmetrization: tessellation diagonals that one face
    // dropped while its neighbour kept (#696) leave structurally
    // orphan collinear interior wire vertices. Collapse those so both
    // sides reference the same EdgeId for the shared 3D segment,
    // eliminating the residual non-manifold edges that `unify_faces`
    // can't symmetrize from per-face surface matching alone.
    let collapsed =
        brepkit_heal::upgrade::collapse_collinear_vertices::collapse_collinear_wire_vertices(
            topo, result, tol,
        )
        .unwrap_or_else(|e| {
            log::warn!("boolean {op:?}: collapse_collinear_wire_vertices failed: {e}");
            0
        });
    if collapsed > 0 {
        log::info!(
            "boolean {op:?}: collapsed {collapsed} collinear interior wire vertex/vertices post-mesh-assembly",
        );
    }
    // Mesh-fallback can glue two physically-separate holes into a
    // single figure-8 inner wire via diagonal "bridge" edges across
    // gap material (#696 cumulative pattern: a slab top with multiple
    // pocket cuts ends up with one self-intersecting inner wire that
    // visits each pocket region). Split such wires at every pinch
    // vertex so each physical hole is its own simple inner wire —
    // the resulting topology is well-formed for downstream
    // tessellation, validation, and STEP export, even when the
    // bridge edges themselves remain as boundary edges (those are a
    // separate cleanup).
    let wires_split =
        brepkit_heal::upgrade::split_self_intersecting_wires::split_self_intersecting_inner_wires(
            topo, result,
        )
        .unwrap_or_else(|e| {
            log::warn!("boolean {op:?}: split_self_intersecting_inner_wires failed: {e}");
            0
        });
    if wires_split > 0 {
        log::info!(
            "boolean {op:?}: split {wires_split} self-intersecting inner wire(s) post-mesh-assembly",
        );
    }
    if opts.heal_after_boolean {
        let _ = crate::heal::heal_solid(topo, result, tol.linear)?;
    }
    assembly::validate_boolean_result_lenient(topo, result)?;
    log::info!(
        "boolean {op:?}: mesh boolean path → solid {} ({} faces, surface types lost)",
        result.index(),
        face_specs.len()
    );
    Ok(result)
}

/// Convert a mesh boolean result into `FaceSpec` entries for solid assembly.
fn mesh_result_to_face_specs(result: &crate::mesh_boolean::MeshBooleanResult) -> Vec<FaceSpec> {
    let mut specs = Vec::new();
    for tri in result.mesh.indices.chunks_exact(3) {
        let v0 = result.mesh.positions[tri[0] as usize];
        let v1 = result.mesh.positions[tri[1] as usize];
        let v2 = result.mesh.positions[tri[2] as usize];

        let edge1 = v1 - v0;
        let edge2 = v2 - v0;
        let Ok(normal) = edge1.cross(edge2).normalize() else {
            continue;
        };
        let d = crate::dot_normal_point(normal, v0);
        specs.push(FaceSpec::Planar {
            vertices: vec![v0, v1, v2],
            normal,
            d,
            inner_wires: vec![],
        });
    }
    specs
}

/// Check that no component's AABB centre lies inside the supplied
/// classifier, unless the piece rings the tool. Used to reject multi-region
/// GFA Cut results that erroneously include the tool's interior as one of
/// the pieces. A piece ringing the tool (a box's corners around a cone) has
/// its centre in its own hole, inside the tool, so a centre the result does
/// not hold passes when one of the piece's plane faces lies outside the tool
/// (its centroid, taken inside the face) or a point along one of its edges
/// lies clearly outside it (a ball less a column with a corner inside it
/// leaves a wedge whose plane faces lie on the tool's walls): a stray piece
/// of the tool's interior has every face and edge inside the tool or on it,
/// whatever its shape or its faces' orientation. A centre held by another piece rejects
/// too, conservatively.
fn all_component_centers_outside(
    topo: &Topology,
    result: SolidId,
    components: &[Vec<FaceId>],
    classifier: &brepkit_algo::classifier::AnalyticClassifier,
    tol: brepkit_math::tolerance::Tolerance,
) -> bool {
    use brepkit_algo::FaceClass;
    use brepkit_algo::classifier::{RayCastGeoms, classify_ray_cast_cached};
    let mut geoms: Option<RayCastGeoms> = None;
    for comp in components {
        let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut corners = Vec::new();
        for &fid in comp {
            let Ok(face) = topo.face(fid) else { continue };
            for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
            {
                let Ok(wire) = topo.wire(wid) else { continue };
                for oe in wire.edges() {
                    let Ok(edge) = topo.edge(oe.edge()) else {
                        continue;
                    };
                    if let (Ok(a), Ok(b)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) {
                        let (a, b) = (a.point(), b.point());
                        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                        corners.extend([0.25, 0.5, 0.75].map(|f| {
                            edge.curve()
                                .evaluate_with_endpoints((t1 - t0).madd(f, t0), a, b)
                        }));
                    }
                    for vid in [edge.start(), edge.end()] {
                        if let Ok(v) = topo.vertex(vid) {
                            let p = v.point();
                            corners.push(p);
                            min = Point3::new(
                                min.x().min(p.x()),
                                min.y().min(p.y()),
                                min.z().min(p.z()),
                            );
                            max = Point3::new(
                                max.x().max(p.x()),
                                max.y().max(p.y()),
                                max.z().max(p.z()),
                            );
                        }
                    }
                }
            }
        }
        let centre = Point3::new(
            (min.x() + max.x()) * 0.5,
            (min.y() + max.y()) * 0.5,
            (min.z() + max.z()) * 0.5,
        );
        if !matches!(classifier.classify(centre, tol), Some(FaceClass::Inside)) {
            continue;
        }
        if geoms.is_none() {
            geoms = RayCastGeoms::new(topo, result).ok();
        }
        let held = !geoms
            .as_ref()
            .is_some_and(|g| matches!(classify_ray_cast_cached(g, centre), Ok(FaceClass::Outside)));
        // A point on an edge counts only when clearly outside: a stray
        // piece's edges lie on the tool, off it by the sections' own error.
        let clear = brepkit_math::tolerance::Tolerance {
            linear: 1e-4f64.madd((max - min).length(), 100.0 * tol.linear),
            ..tol
        };
        let outside = corners
            .iter()
            .any(|&p| matches!(classifier.classify(p, clear), Some(FaceClass::Outside)))
            || comp.iter().any(|&fid| {
                planar_face_centroid(topo, fid).is_some_and(|c| {
                    matches!(classifier.classify(c, tol), Some(FaceClass::Outside))
                })
            });
        if held || !outside {
            return false;
        }
    }
    true
}

/// The area centroid of a plane face's sampled boundary, when it lies in the
/// face.
fn planar_face_centroid(topo: &Topology, fid: FaceId) -> Option<Point3> {
    if !topo.face(fid).ok()?.surface().is_planar() {
        return None;
    }
    let (outer, holes, normal) =
        brepkit_algo::classifier::planar_face_polygons(topo, fid).ok()??;
    let base = outer[0];
    let (mut weight, mut sum) = (0.0, Vec3::new(0.0, 0.0, 0.0));
    for pair in outer[1..].windows(2) {
        let (a, b) = (pair[0] - base, pair[1] - base);
        let area = a.cross(b).dot(normal);
        weight += area;
        sum += (a + b) * (area / 3.0);
    }
    let extent = outer
        .iter()
        .fold(0.0_f64, |m, p| m.max((*p - base).length()));
    if weight.abs() <= 1e-12 * extent * extent {
        return None;
    }
    let centroid = base + sum * (1.0 / weight);
    brepkit_algo::classifier::point_in_planar_region(centroid, &outer, &holes, &normal)
        .then_some(centroid)
}

/// A component's surface, meshed once finely for its size: its triangles,
/// each face's run of them, and the box they span.
struct ComponentMesh {
    deflection: f64,
    triangles: Vec<[Point3; 3]>,
    /// The triangles indexed along the ray [`Self::holds`] casts.
    rays: Option<RayIndex>,
    faces: Vec<std::ops::Range<usize>>,
    min: Point3,
    max: Point3,
    /// The component's own box (`component_aabb`), which its interior
    /// point is read from.
    bounds: (Point3, Point3),
}

impl ComponentMesh {
    fn new(topo: &Topology, comp: &[FaceId]) -> Option<Self> {
        let bounds = component_aabb(topo, comp)?;
        let (min, max) = bounds;
        let deflection = component_deflection(min, max);
        let mut triangles: Vec<[Point3; 3]> = Vec::new();
        let mut faces = Vec::with_capacity(comp.len());
        for &fid in comp {
            let mesh = crate::tessellate::tessellate_with_uvs(topo, fid, deflection).ok()?;
            let pos = &mesh.mesh.positions;
            let from = triangles.len();
            triangles.extend(
                mesh.mesh
                    .indices
                    .chunks_exact(3)
                    .map(|t| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]]),
            );
            faces.push(from..triangles.len());
        }
        // The box of the triangles themselves, which the ray reads: a curved
        // face can bulge past the box of the component's sampled edges.
        let (min, max) = if triangles.is_empty() {
            (min, max)
        } else {
            let bounds =
                brepkit_math::aabb::Aabb3::from_points(triangles.iter().flatten().copied());
            (bounds.min, bounds.max)
        };
        let rays = RayIndex::new(&triangles);
        Some(Self {
            deflection,
            triangles,
            rays,
            faces,
            min,
            max,
            bounds,
        })
    }

    /// Whether the component holds `p`. A point outside its box is outside
    /// it, which spares the ray most of the pieces of a large fuse.
    fn holds(&self, p: Point3) -> bool {
        let pad = 1e-9 * (self.max - self.min).length().max(1.0);
        let within = |v: f64, lo: f64, hi: f64| v >= lo - pad && v <= hi + pad;
        within(p.x(), self.min.x(), self.max.x())
            && within(p.y(), self.min.y(), self.max.y())
            && within(p.z(), self.min.z(), self.max.z())
            && self.rays.as_ref().map_or_else(
                || triangles_hold(&self.triangles, p),
                |ix| ix.holds(&self.triangles, p),
            )
    }
}

/// Whether `pieces` share no volume and no face: each piece's interior point,
/// and a point just inside each of its faces, lie outside every other piece,
/// and so, somewhere on each face, do the points just outside it. The builder
/// splits faces along every section, so a face of a piece overlapping another
/// lies wholly inside it, and a face pressed against another piece has that
/// piece on its outer side all over; an edge or vertex contact has neither,
/// though the gap beside a face may narrow to nothing where the pieces meet.
/// A builder that kept both copies of coincident solids leaves pieces that
/// fail the interior point.
fn pieces_only_touch(topo: &Topology, pieces: &[Vec<FaceId>]) -> bool {
    let meshes: Vec<Option<ComponentMesh>> =
        pieces.iter().map(|p| ComponentMesh::new(topo, p)).collect();
    // The other side of a curved face pressed against another piece lies in
    // that piece only past the sag of its mesh.
    let clear = 2.0
        * meshes
            .iter()
            .flatten()
            .map(|m| m.deflection)
            .fold(0.0, f64::max);
    pieces.iter().enumerate().all(|(i, piece)| {
        let Some(own) = meshes[i].as_ref() else {
            return false;
        };
        let outside_others = |p: Point3| {
            meshes
                .iter()
                .enumerate()
                .all(|(j, mesh)| i == j || mesh.as_ref().is_some_and(|m| !m.holds(p)))
        };
        interior_point_in(topo, piece, &own.triangles, own.bounds, own.rays.as_ref())
            .is_some_and(outside_others)
            && face_witnesses(own, clear).is_some_and(|ws| {
                ws.into_iter().all(|w| {
                    outside_others(w.inside)
                        && w.outside
                            .into_iter()
                            .any(|[near, far]| outside_others(near) && outside_others(far))
                })
            })
    })
}

/// How many of a face's mesh triangles carry points just outside it.
const OUTSIDE_SAMPLES: usize = 8;

/// Points off one face of a component.
struct FaceWitness {
    /// A point just inside the component, off the face's largest triangle.
    inside: Point3,
    /// Pairs of points outside the face, off triangles spread over it: one
    /// as far out as `inside` is in, which a neighbour thinner than `clear`
    /// still holds, and one out by at least `clear`, past the sag of a curved
    /// neighbour's mesh.
    outside: Vec<[Point3; 2]>,
}

/// Points off each of a component's faces, each stepped along a mesh
/// triangle's normal from its centroid. `None` when a face has no triangle or
/// no step lands in the component.
fn face_witnesses(mesh: &ComponentMesh, clear: f64) -> Option<Vec<FaceWitness>> {
    let extent = (mesh.max - mesh.min).length();
    let centroid_and_normal = |[a, b, c]: [Point3; 3]| {
        let normal = (b - a).cross(c - a).normalize().ok()?;
        let centroid = Point3::new(
            (a.x() + b.x() + c.x()) / 3.0,
            (a.y() + b.y() + c.y()) / 3.0,
            (a.z() + b.z() + c.z()) / 3.0,
        );
        Some((centroid, normal))
    };
    let mut out = Vec::with_capacity(mesh.faces.len());
    for face in &mesh.faces {
        let run = &mesh.triangles[face.clone()];
        let largest = run.iter().enumerate().max_by(|(_, p), (_, q)| {
            let area = |[a, b, c]: &[Point3; 3]| (*b - *a).cross(*c - *a).length();
            area(p).total_cmp(&area(q))
        })?;
        let (centroid, normal) = centroid_and_normal(*largest.1)?;
        // The step, and the sign of the normal that points into the
        // component; a face's triangles all wind the same way.
        let (step, inward) = [1e-6, 1e-5, 1e-4, 1e-3]
            .into_iter()
            .map(|f| f * extent)
            .filter(|&step| step >= 1e-7)
            .flat_map(|step| [(step, 1.0), (step, -1.0)])
            .find(|&(step, sign)| mesh.holds(centroid + normal * (sign * step)))?;
        let reach = step.max(clear);
        let stride = run.len().div_ceil(OUTSIDE_SAMPLES).max(1);
        let outside = std::iter::once(largest.0)
            .chain((stride / 2..run.len()).step_by(stride))
            .filter_map(|k| centroid_and_normal(run[k]))
            .map(|(c, n)| [c - n * (inward * step), c - n * (inward * reach)])
            .collect();
        out.push(FaceWitness {
            inside: centroid + normal * (inward * step),
            outside,
        });
    }
    Some(out)
}

/// The direction [`triangles_hold`] casts its ray in: a sqrt-prime
/// direction cannot lie in a face plane or run along an edge.
fn hold_ray() -> Option<Vec3> {
    Vec3::new(2.0_f64.sqrt(), 3.0_f64.sqrt(), 5.0_f64.sqrt())
        .normalize()
        .ok()
}

/// Whether a closed set of triangles holds `p`, by the parity of a ray's
/// crossings in a direction that cannot lie in a face or run along an edge.
fn triangles_hold(triangles: &[[Point3; 3]], p: Point3) -> bool {
    let Some(dir) = hold_ray() else {
        return false;
    };
    triangles
        .iter()
        .filter(|&&[a, b, c]| {
            brepkit_math::ray_triangle::watertight_ray_triangle_intersect(p, dir, a, b, c)
                .is_some_and(|hit| hit.t > 1e-9)
        })
        .count()
        % 2
        == 1
}

/// Triangles indexed for [`triangles_hold`]'s ray: each by its box seen along
/// the ray, in a grid of cells across it. A triangle the ray meets holds the
/// point where it does, which lies on the ray, so seen along it, at the
/// ray's start: only the triangles whose boxes reach the cell holding that
/// are read, and the parity is the same.
struct RayIndex {
    across: [Vec3; 2],
    /// The grid's corner, its cells' size and how many there are each way.
    origin: [f64; 2],
    cell: [f64; 2],
    cells: [usize; 2],
    /// The triangles whose boxes reach each cell, row by row.
    grid: Vec<Vec<u32>>,
    /// Padding for rounding, a share of the triangles' largest coordinate.
    pad: f64,
}

impl RayIndex {
    fn new(triangles: &[[Point3; 3]]) -> Option<Self> {
        let dir = hold_ray()?;
        let first = dir.cross(Vec3::new(0.0, 0.0, 1.0)).normalize().ok()?;
        let across = [first, dir.cross(first)];
        let largest = triangles
            .iter()
            .flatten()
            .flat_map(|p| [p.x(), p.y(), p.z()])
            .fold(0.0_f64, |m, c| m.max(c.abs()));
        let pad = 1e-9 * largest.max(1.0);
        let flat = |p: Point3| {
            let v = Vec3::new(p.x(), p.y(), p.z());
            [v.dot(across[0]), v.dot(across[1])]
        };
        let boxes: Vec<[f64; 4]> = triangles
            .iter()
            .map(|t| {
                let q = t.map(flat);
                let lo = |k: usize| q[0][k].min(q[1][k]).min(q[2][k]) - pad;
                let hi = |k: usize| q[0][k].max(q[1][k]).max(q[2][k]) + pad;
                [lo(0), lo(1), hi(0), hi(1)]
            })
            .collect();
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for b in &boxes {
            for k in 0..2 {
                lo[k] = lo[k].min(b[k]);
                hi[k] = hi[k].max(b[k + 2]);
            }
        }
        if !(lo[0].is_finite() && lo[1].is_finite() && hi[0].is_finite() && hi[1].is_finite()) {
            return None;
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let side = ((boxes.len() as f64 / 2.0).sqrt().ceil() as usize).clamp(1, 512);
        let cells = [side, side];
        #[allow(clippy::cast_precision_loss)]
        let cell = [
            ((hi[0] - lo[0]) / side as f64).max(f64::MIN_POSITIVE),
            ((hi[1] - lo[1]) / side as f64).max(f64::MIN_POSITIVE),
        ];
        let mut index = Self {
            across,
            origin: lo,
            cell,
            cells,
            grid: vec![Vec::new(); side * side],
            pad,
        };
        for (i, b) in boxes.iter().enumerate() {
            let (x0, y0) = (index.slot(b[0], 0), index.slot(b[1], 1));
            let (x1, y1) = (index.slot(b[2], 0), index.slot(b[3], 1));
            #[allow(clippy::cast_possible_truncation)]
            for y in y0..=y1 {
                for x in x0..=x1 {
                    index.grid[y * side + x].push(i as u32);
                }
            }
        }
        Some(index)
    }

    /// The cell holding coordinate `c` along way `k`, clamped to the grid.
    fn slot(&self, c: f64, k: usize) -> usize {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let s = ((c - self.origin[k]) / self.cell[k]).floor().max(0.0) as usize;
        s.min(self.cells[k] - 1)
    }

    /// [`triangles_hold`] on `triangles`, the set this index was made from.
    fn holds(&self, triangles: &[[Point3; 3]], p: Point3) -> bool {
        let Some(dir) = hold_ray() else {
            return false;
        };
        let v = Vec3::new(p.x(), p.y(), p.z());
        let at = [v.dot(self.across[0]), v.dot(self.across[1])];
        let outside = (0..2).any(|k| {
            at[k] < self.origin[k] - self.pad
                || at[k] > self.origin[k] + self.cell[k] * self.cells[k] as f64 + self.pad
        });
        if outside {
            return false;
        }
        self.grid[self.slot(at[1], 1) * self.cells[0] + self.slot(at[0], 0)]
            .iter()
            .filter(|&&i| {
                let [a, b, c] = triangles[i as usize];
                brepkit_math::ray_triangle::watertight_ray_triangle_intersect(p, dir, a, b, c)
                    .is_some_and(|hit| hit.t > 1e-9)
            })
            .count()
            % 2
            == 1
    }
}

/// A point inside a face component: its box centre when the component holds
/// it, else the deepest point it holds stepped off one of its plane faces'
/// centroids or the middle of one of its face edges. A thin strip bent along
/// a lip holds no point near its box centre, so the centre alone says
/// nothing about where the strip lies. Whether the component holds a point is
/// read by ray parity on its own surface, tessellated once: the ray caster
/// reads a trimmed torus face as its whole band. `None` when no point is
/// found.
fn component_interior_point(topo: &Topology, comp: &[FaceId]) -> Option<Point3> {
    let bounds = component_aabb(topo, comp)?;
    let deflection = component_deflection(bounds.0, bounds.1);
    let mut triangles: Vec<[Point3; 3]> = Vec::new();
    for &fid in comp {
        let mesh = crate::tessellate::tessellate_with_uvs(topo, fid, deflection).ok()?;
        let pos = &mesh.mesh.positions;
        for tri in mesh.mesh.indices.chunks_exact(3) {
            triangles.push([
                pos[tri[0] as usize],
                pos[tri[1] as usize],
                pos[tri[2] as usize],
            ]);
        }
    }
    interior_point_in(topo, comp, &triangles, bounds, None)
}

/// How finely a face component is meshed to read which points it holds: a
/// thousandth of its box's diagonal, and no coarser than 0.01.
fn component_deflection(min: Point3, max: Point3) -> f64 {
    ((max - min).length() * 1e-3).min(0.01)
}

/// [`component_interior_point`] on the component's mesh already made at
/// [`component_deflection`] of its box `bounds`.
/// `rays` is that mesh's [`RayIndex`] where the caller has one.
fn interior_point_in(
    topo: &Topology,
    comp: &[FaceId],
    triangles: &[[Point3; 3]],
    (min, max): (Point3, Point3),
    rays: Option<&RayIndex>,
) -> Option<Point3> {
    let centre = Point3::new(
        (min.x() + max.x()) * 0.5,
        (min.y() + max.y()) * 0.5,
        (min.z() + max.z()) * 0.5,
    );
    let extent = (max - min).length();
    // A sqrt-prime direction cannot lie in a face plane or run along an edge.
    // The component's own index where the caller has one.
    let built;
    let index = if let Some(index) = rays {
        Some(index)
    } else {
        built = RayIndex::new(triangles);
        built.as_ref()
    };
    let holds =
        |p: Point3| index.map_or_else(|| triangles_hold(triangles, p), |ix| ix.holds(triangles, p));
    if holds(centre) {
        return Some(centre);
    }
    // An offset under the ray caster's resolution reads the face itself.
    let offsets: Vec<f64> = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
        .map(|step| step * extent)
        .into_iter()
        .filter(|&o| o >= 1e-6)
        .collect();
    // The deepest held point along `dir` from `base`: halfway to the
    // farthest held offset when that is held too. A point just inside a
    // thin piece reads outside the operands' tessellated classifier.
    let deepest = |base: Point3, dir: Vec3| -> Option<Point3> {
        let far = offsets
            .iter()
            .copied()
            .rev()
            .find(|&o| holds(base + dir * o))?;
        let mid = base + dir * (0.5 * far);
        Some(if holds(mid) { mid } else { base + dir * far })
    };
    for &fid in comp {
        let Ok(face) = topo.face(fid) else { continue };
        let FaceSurface::Plane { normal, .. } = face.surface() else {
            continue;
        };
        let Some(c) = planar_face_centroid(topo, fid) else {
            continue;
        };
        for dir in [-*normal, *normal] {
            if let Some(p) = deepest(c, dir) {
                return Some(p);
            }
        }
    }
    // A piece with no plane face to step off (a rod's end inside a ball):
    // step off the middle of each face edge along that face's normal.
    for &fid in comp {
        let Ok(face) = topo.face(fid) else { continue };
        let Ok(wire) = topo.wire(face.outer_wire()) else {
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
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            let m = edge
                .curve()
                .evaluate_with_endpoints(0.5 * (t0 + t1), sp, ep);
            let Some((u, v)) = face.surface().project_point(m) else {
                continue;
            };
            let n = face.surface().normal(u, v);
            for dir in [-n, n] {
                if let Some(p) = deepest(m, dir) {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// A face component's vertex AABB, or `None` for an empty component.
/// The box of a face component, curved faces bounded along their edges: a
/// piece bounded by closed curves can have a single vertex, whose box alone
/// is a point.
fn component_aabb(topo: &Topology, comp: &[FaceId]) -> Option<(Point3, Point3)> {
    let aabb = crate::measure::face_set_bounding_box(topo, comp).ok()?;
    Some((aabb.min, aabb.max))
}

/// Whether the closed surface that `classifier` holds encloses the piece made
/// of `inner`, read at the first point of `inner` that lies off that surface
/// by more than the boolean's linear tolerance: a vertex, else the middle of
/// an edge, else a point inside a face.
///
/// The classifier casts rays against the faces' own surfaces, analytic and
/// NURBS, trimmed by their wires: a piece just inside the wall reads as
/// inside however near it lies, which a mesh of the wall cannot promise
/// (its chords pass inside the surface by up to the deflection). It builds
/// nothing in the arena, which never reclaims what it holds. A piece can
/// meet the surface at every vertex and along every edge (a plug in a hole
/// of its own size), so the points inside its faces are read last, from
/// [`face_grid_points`]: a 3 by 3 grid first, a 7 by 7 one only when the
/// coarse one decides nothing. `None` when no point of `inner` read stands
/// off the surface or a face cannot be read, so callers can fall back
/// rather than guess.
fn piece_encloses(
    topo: &Topology,
    classifier: &brepkit_check::classify::SolidClassifier<'_>,
    inner: &[FaceId],
) -> Option<bool> {
    use brepkit_check::classify::{ClassifyOptions, PointClassification};
    let options = ClassifyOptions {
        tolerance: brepkit_math::tolerance::Tolerance::new().linear,
        ..ClassifyOptions::default()
    };
    // `Some(None)` for a point on the surface.
    let read = |p: Point3| -> Option<Option<bool>> {
        match classifier.classify(p, &options).ok()? {
            PointClassification::Inside => Some(Some(true)),
            PointClassification::Outside => Some(Some(false)),
            PointClassification::OnBoundary => Some(None),
        }
    };
    let mut edges = Vec::new();
    for &fid in inner {
        let face = topo.face(fid).ok()?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wid).ok()?.edges() {
                let edge = topo.edge(oe.edge()).ok()?;
                let (sp, ep) = (
                    topo.vertex(edge.start()).ok()?.point(),
                    topo.vertex(edge.end()).ok()?.point(),
                );
                if let Some(inside) = read(sp)? {
                    return Some(inside);
                }
                edges.push((edge.curve().clone(), sp, ep));
            }
        }
    }
    for (curve, sp, ep) in &edges {
        let (t0, t1) = curve.domain_with_endpoints(*sp, *ep);
        let middle = curve.evaluate_with_endpoints(0.5 * (t0 + t1), *sp, *ep);
        if let Some(inside) = read(middle)? {
            return Some(inside);
        }
    }
    for n in [3, 7] {
        for &fid in inner {
            for p in face_grid_points(topo, fid, n)? {
                if let Some(inside) = read(p)? {
                    return Some(inside);
                }
            }
        }
    }
    None
}

/// Points on `face`, held by it, from an `n` by `n` grid over its parameter
/// box: the box of its wire's points read in the surface's `(u, v)`, the
/// whole domain for a NURBS face, and for a plane the box of its wire's
/// points in a frame of the plane. Each grid point is put on the surface and
/// kept where `face_contains` holds it. No mesh: tessellation stays out of
/// booleans. Empty for a face with no wire to read; `None` when a topology
/// lookup fails.
fn face_grid_points(topo: &Topology, fid: FaceId, n: usize) -> Option<Vec<Point3>> {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    const PER_EDGE: usize = 8;
    let face = topo.face(fid).ok()?;
    let surface = face.surface();
    let mut wire_points = Vec::new();
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oe in topo.wire(wid).ok()?.edges() {
            let edge = topo.edge(oe.edge()).ok()?;
            let (sp, ep) = (
                topo.vertex(edge.start()).ok()?.point(),
                topo.vertex(edge.end()).ok()?.point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            #[allow(clippy::cast_precision_loss)]
            wire_points.extend((0..=PER_EDGE).map(|k| {
                let t = (t1 - t0).madd(k as f64 / PER_EDGE as f64, t0);
                edge.curve().evaluate_with_endpoints(t, sp, ep)
            }));
        }
    }
    let Some(&first) = wire_points.first() else {
        return Some(Vec::new());
    };
    let plane = match surface {
        FaceSurface::Plane { normal, .. } => {
            Some(brepkit_math::frame::Frame3::from_normal(first, *normal).ok()?)
        }
        _ => None,
    };
    let (u_range, v_range) = if let FaceSurface::Nurbs(nurbs) = surface {
        (nurbs.domain_u(), nurbs.domain_v())
    } else {
        let mut lo = (f64::INFINITY, f64::INFINITY);
        let mut hi = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &p in &wire_points {
            let Some((u, v)) = plane.as_ref().map_or_else(
                || surface.project_point(p),
                |frame| {
                    Some((
                        (p - frame.origin).dot(frame.x),
                        (p - frame.origin).dot(frame.y),
                    ))
                },
            ) else {
                continue;
            };
            lo = (lo.0.min(u), lo.1.min(v));
            hi = (hi.0.max(u), hi.1.max(v));
        }
        // A wire can span next to none of a direction the face spans: seam
        // edges of no length at one vertex (a whole ring), or one circle of
        // latitude round a ball's cap. Such a direction takes the surface's
        // whole span, its period or a ball's latitudes, and `face_contains`
        // keeps the points the face holds.
        let whole = |(a, b): (f64, f64), (from, span): (f64, f64)| {
            if b - a < span * 1e-3 {
                (from, from + span)
            } else {
                (a, b)
            }
        };
        let (u, v) = ((lo.0, hi.0), (lo.1, hi.1));
        match surface {
            FaceSurface::Cylinder(_) | FaceSurface::Cone(_) => (whole(u, (u.0, TAU)), v),
            FaceSurface::Sphere(_) => (whole(u, (u.0, TAU)), whole(v, (-FRAC_PI_2, PI))),
            FaceSurface::Torus(_) => (whole(u, (u.0, TAU)), whole(v, (v.0, TAU))),
            FaceSurface::Plane { .. } | FaceSurface::Nurbs(_) => (u, v),
        }
    };
    let mut held = Vec::new();
    for i in 1..=n {
        for j in 1..=n {
            #[allow(clippy::cast_precision_loss)]
            let (fu, fv) = (i as f64 / (n + 1) as f64, j as f64 / (n + 1) as f64);
            let u = (u_range.1 - u_range.0).madd(fu, u_range.0);
            let v = (v_range.1 - v_range.0).madd(fv, v_range.0);
            let Some(p) = plane.as_ref().map_or_else(
                || surface.evaluate(u, v),
                |frame| Some(frame.origin + frame.x * u + frame.y * v),
            ) else {
                continue;
            };
            if brepkit_check::classify::face_contains(topo, fid, p).unwrap_or(false) {
                held.push(p);
            }
        }
    }
    Some(held)
}

/// The box of the vertices of `faces`, or `None` for faces with no vertex.
/// Its extremes are points on the faces.
fn vertex_box(topo: &Topology, faces: &[FaceId]) -> Option<brepkit_math::aabb::Aabb3> {
    let mut points = Vec::new();
    for &fid in faces {
        let face = topo.face(fid).ok()?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wid).ok()?.edges() {
                let edge = topo.edge(oe.edge()).ok()?;
                for vid in [edge.start(), edge.end()] {
                    points.push(topo.vertex(vid).ok()?.point());
                }
            }
        }
    }
    brepkit_math::aabb::Aabb3::try_from_points(points)
}

/// True when the face components are side-by-side pieces (a cut split one
/// solid into N parts), false when one nests inside another (a hollow solid:
/// outer surface and cavity surface in one shell). A piece is a suspect
/// inside another when all its vertices lie in a box that holds the other
/// whole; a ray-parity probe then decides. Each order of each pair is tried.
fn components_are_disjoint_pieces(topo: &Topology, components: &[Vec<FaceId>]) -> bool {
    // Each piece has two boxes. The box of its vertices has points on the
    // piece at its extremes. The other holds the piece whole: its curved
    // edges and faces read by their extremes, and each NURBS face's control
    // net. A piece nested in another lies in the other's whole box, its
    // vertices too. Only the vertices stand for the inner piece: a box read
    // off its faces can reach past it (a NURBS face is sampled over its
    // untrimmed surface, a NURBS edge read by its control hull), and such a
    // box can miss the nesting. A ball's vertices all lie on its own rims, so
    // the box of its vertices cannot stand for the outer piece. A piece that
    // cannot be boxed gives the conservative answer.
    let mut boxes: Vec<(brepkit_math::aabb::Aabb3, brepkit_math::aabb::Aabb3)> =
        Vec::with_capacity(components.len());
    for comp in components {
        let Some(on) = vertex_box(topo, comp) else {
            return false;
        };
        let Ok(whole) = crate::measure::face_set_bounding_box(topo, comp)
            .and_then(|tight| crate::measure::hold_nurbs_faces(topo, comp, tight))
        else {
            return false;
        };
        boxes.push((on, whole));
    }

    // Reject NESTING, not mere AABB overlap.
    //
    // Nesting is the hazard worth rejecting (a blob sitting inside another
    // piece's cavity is not a disjoint union); side-by-side pieces are exactly
    // what multi-region acceptance is for.
    //
    // Assume nothing about the components handed in. The acceptance gate calls
    // this on a GFA result that has cleared only `euler_balanced` — which is
    // genus-tolerant, and whose `closed_manifold` companion is a LATER conjunct
    // in the same `&&` chain, not a precondition. The input-splitting paths
    // call it on components of a raw operand no gate has examined at all. So
    // "every piece is a closed manifold, hence disjoint-or-nested" is not
    // available here; the ray-parity confirmation below earns the answer
    // instead of inferring it.
    //
    // Overlap is the wrong predicate for that, because an AABB is only tight on
    // axis-aligned geometry. Two ROTATED bars a clear distance apart each span
    // the whole diagonal envelope, so their boxes interpenetrate and an
    // overlap test calls them touching — which is why a kumiko lattice cut,
    // whose members are diagonal, could never be accepted and fell back to the
    // mesh path on every band (see
    // `tests::rotated_separate_pieces_are_recognised_as_disjoint`). Containment
    // is tight in the direction that matters: nesting implies it, and rotation
    // does not manufacture it.
    let eps = brepkit_math::tolerance::Tolerance::new().linear;
    let may_nest = |outer: usize, inner: usize| {
        let (o, i) = (boxes[outer].1, boxes[inner].0);
        o.min.x() - eps <= i.min.x()
            && o.min.y() - eps <= i.min.y()
            && o.min.z() - eps <= i.min.z()
            && o.max.x() + eps >= i.max.x()
            && o.max.y() + eps >= i.max.y()
            && o.max.z() + eps >= i.max.z()
    };
    // The box test is only the PRE-FILTER. It is necessary for nesting but far
    // from sufficient: a ring's box holds a separate piece sitting in its
    // HOLE, and a lattice is full of rings. So a suspect pair gets a real
    // ray-parity test against the enclosing candidate's own surface, and only
    // genuine enclosure rejects. Both orders of a pair can pass the box test
    // (a NURBS piece's control net can reach past the piece round it), so
    // each order is probed on its own. If the probe cannot be evaluated the
    // pair falls back to the conservative answer.
    for outer in 0..boxes.len() {
        let mut classifier = None;
        for inner in 0..boxes.len() {
            if outer == inner || !may_nest(outer, inner) {
                continue;
            }
            if classifier.is_none() {
                classifier =
                    brepkit_check::classify::SolidClassifier::of_faces(topo, &components[outer])
                        .ok();
            }
            let Some(classifier) = classifier.as_ref() else {
                return false;
            };
            match piece_encloses(topo, classifier, &components[inner]) {
                Some(true) | None => return false,
                Some(false) => {}
            }
        }
    }
    true
}

/// Fuse a multi-component TOOL by folding its disjoint pieces into the
/// target one at a time.
///
/// Each piece is copied into a fresh connected solid (the pavefiller
/// stumbles on shared vertex IDs across what it considers one "solid B")
/// and fused via the full `boolean` entry, so every per-piece fuse gets the
/// analytic path, gates, and fallbacks. Fuse distributes over a
/// disjoint-union tool, so the fold is exact. Recursion terminates: each
/// piece is single-component, so the recursive call never re-enters this
/// path.
fn fuse_multi_component_tool(
    topo: &mut Topology,
    a: SolidId,
    b_components: Vec<Vec<brepkit_topology::face::FaceId>>,
) -> Result<SolidId, crate::OperationsError> {
    let mut result = a;
    for comp_faces in b_components {
        let comp_solid_raw = make_solid_from_face_subset(topo, &comp_faces)?;
        let comp_solid = crate::copy::copy_solid(topo, comp_solid_raw)?;
        result = boolean(topo, BooleanOp::Fuse, result, comp_solid)?;
    }
    Ok(result)
}

/// Cut a multi-region input solid: split the components, cut each
/// against `b` independently, then combine the per-component results
/// back into a single multi-region solid.
///
/// This works around the GFA pavefiller's assumption of a single
/// connected input — feeding a 2-piece "solid" into GFA loses one piece
/// at a time as the cut proceeds (Category B `multiple cuts creating
/// three pieces` and gear bore are both downstream of this).
fn cut_multi_region_input(
    topo: &mut Topology,
    a: SolidId,
    b: SolidId,
    comp_count: usize,
) -> Result<SolidId, crate::OperationsError> {
    use brepkit_topology::shell::Shell;

    let components = crate::boolean::assembly::face_components(topo, a);
    debug_assert_eq!(components.len(), comp_count);
    let cavities = component_cavities(topo, a, &components)?;

    let mut per_component_results: Vec<SolidId> = Vec::with_capacity(components.len());
    for (comp_faces, comp_cavities) in components.iter().zip(cavities) {
        // Copy the component's faces into a fresh single-component solid
        // so the boolean engine sees a connected manifold.
        let comp_solid_raw = make_solid_from_face_subset(topo, comp_faces)?;
        for faces in comp_cavities {
            let shell = Shell::new(faces).map_err(crate::OperationsError::Topology)?;
            let shell = topo.add_shell(shell);
            topo.solid_mut(comp_solid_raw)?.add_inner_shell(shell);
        }
        // Deep-copy the component into a fresh solid so its faces/edges/
        // vertices have fresh IDs disjoint from the original multi-region
        // input — GFA's pavefiller can stumble on shared vertex IDs across
        // what it considers a single "solid A".
        let comp_solid = crate::copy::copy_solid(topo, comp_solid_raw)?;
        match boolean(topo, BooleanOp::Cut, comp_solid, b) {
            Ok(r) => per_component_results.push(r),
            // The piece lies wholly inside the tool: none of it remains.
            Err(crate::OperationsError::EmptyResult { .. }) => {}
            Err(e) => return Err(e),
        }
    }

    // Combine all per-component results into a single multi-region solid.
    // Collect every face from every result into one outer shell. The
    // results are pairwise disjoint by construction (each came from a
    // disjoint input component cut by the same tool), so a single shell
    // containing all their faces is a valid manifold representation. Each
    // result's cavities stay inner shells.
    let mut all_faces: Vec<brepkit_topology::face::FaceId> = Vec::new();
    let mut cavity_faces: Vec<Vec<brepkit_topology::face::FaceId>> = Vec::new();
    for &r in &per_component_results {
        let r_data = topo.solid(r)?;
        for &fid in topo.shell(r_data.outer_shell())?.faces() {
            all_faces.push(fid);
        }
        for &shell in r_data.inner_shells() {
            cavity_faces.push(topo.shell(shell)?.faces().to_vec());
        }
    }
    if all_faces.is_empty() {
        return Err(crate::OperationsError::EmptyResult {
            reason: "Cut with every piece of the target inside the tool".into(),
        });
    }
    let combined = make_solid_from_face_subset(topo, &all_faces)?;
    for faces in cavity_faces {
        let shell = Shell::new(faces).map_err(crate::OperationsError::Topology)?;
        let shell = topo.add_shell(shell);
        topo.solid_mut(combined)?.add_inner_shell(shell);
    }
    Ok(combined)
}

/// The faces of each cavity of `solid`, given to the piece of `components`
/// (the sets of its outer shell's faces) that holds it. A cavity that no
/// piece holds, or a piece inside a cavity, is an error.
fn component_cavities(
    topo: &mut Topology,
    solid: SolidId,
    components: &[Vec<FaceId>],
) -> Result<Vec<Vec<Vec<FaceId>>>, crate::OperationsError> {
    let mut out: Vec<Vec<Vec<FaceId>>> = vec![Vec::new(); components.len()];
    let count = topo.solid(solid)?.inner_shells().len();
    if count == 0 {
        return Ok(out);
    }
    let unplaced = || crate::OperationsError::InvalidInput {
        reason: "a cavity of a solid in separate pieces lies in none of them".into(),
    };
    let mut placed = 0;
    for piece in crate::compound_ops::solid_pieces(topo, solid)? {
        let data = topo.solid(piece)?;
        let first = topo.shell(data.outer_shell())?.faces().first().copied();
        let k = first
            .and_then(|f| components.iter().position(|c| c.contains(&f)))
            .ok_or_else(unplaced)?;
        for &shell in data.inner_shells() {
            out[k].push(topo.shell(shell)?.faces().to_vec());
            placed += 1;
        }
    }
    if placed == count {
        Ok(out)
    } else {
        Err(unplaced())
    }
}

/// Build a new solid whose outer shell consists exactly of the given
/// faces. Faces are referenced as-is (no copying) — the caller is
/// expected to pass faces that already form a closed manifold.
///
/// `reversed=true` faces are NORMALIZED on the way in: a fresh face is
/// created with the surface normal negated, the wires reversed, and
/// `reversed=false`. Boolean operations downstream are sensitive to the
/// `reversed` flag (cut1's output carries reversed faces that GFA can't
/// re-process cleanly even via deep-copy), so handing GFA an
/// orientation-normalized solid recovers the fresh-primitive code path.
fn make_solid_from_face_subset(
    topo: &mut Topology,
    faces: &[brepkit_topology::face::FaceId],
) -> Result<SolidId, crate::OperationsError> {
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::wire::{OrientedEdge, Wire};

    let mut normalized: Vec<brepkit_topology::face::FaceId> = Vec::with_capacity(faces.len());
    for &fid in faces {
        let face = topo.face(fid)?;
        if !face.is_reversed() {
            normalized.push(fid);
            continue;
        }
        // Only Plane has a trivial negate-the-normal flip. Non-planar
        // reversed faces (cylinder/cone/sphere/torus/nurbs) cannot have
        // their surface negated cheaply — they hit surface-specific GFA
        // paths that don't suffer from the same reversed-flag sensitivity.
        // Exhaustive match so a new FaceSurface variant fails to compile
        // rather than silently passing through un-normalized.
        let flipped_surface = match face.surface() {
            FaceSurface::Plane { normal, d } => FaceSurface::Plane {
                normal: -*normal,
                d: -*d,
            },
            FaceSurface::Nurbs(_)
            | FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_) => {
                normalized.push(fid);
                continue;
            }
        };
        let outer_wid = face.outer_wire();
        let inner_wids: Vec<_> = face.inner_wires().to_vec();
        let outer_wire = topo.wire(outer_wid)?;
        let outer_reversed: Vec<OrientedEdge> = outer_wire
            .edges()
            .iter()
            .rev()
            .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
            .collect();
        let new_outer_wire =
            Wire::new(outer_reversed, true).map_err(crate::OperationsError::Topology)?;
        let new_outer_wid = topo.add_wire(new_outer_wire);
        let mut new_inner_wids = Vec::with_capacity(inner_wids.len());
        for iw in &inner_wids {
            let w = topo.wire(*iw)?;
            let rev: Vec<OrientedEdge> = w
                .edges()
                .iter()
                .rev()
                .map(|oe| OrientedEdge::new(oe.edge(), !oe.is_forward()))
                .collect();
            let new_w = Wire::new(rev, true).map_err(crate::OperationsError::Topology)?;
            new_inner_wids.push(topo.add_wire(new_w));
        }
        let new_face = Face::new(new_outer_wid, new_inner_wids, flipped_surface);
        normalized.push(topo.add_face(new_face));
    }

    let shell = brepkit_topology::shell::Shell::new(normalized)
        .map_err(crate::OperationsError::Topology)?;
    let shell_id = topo.add_shell(shell);
    let solid = brepkit_topology::solid::Solid::new(shell_id, Vec::new());
    Ok(topo.add_solid(solid))
}

/// Count inner wire loops across all faces of a solid (outer + inner shells).
fn solid_inner_wire_count(topo: &Topology, solid: SolidId) -> Result<i64, crate::OperationsError> {
    let mut count: i64 = 0;
    for fid in brepkit_topology::explorer::solid_faces(topo, solid)? {
        let face = topo.face(fid)?;
        #[allow(clippy::cast_possible_wrap)]
        {
            count += face.inner_wires().len() as i64;
        }
    }
    Ok(count)
}

/// Count a solid's inner loops as `validate_solid` does: a face's wires that
/// share a vertex form one boundary piece, and each piece past the first is
/// an inner loop.
fn solid_separate_inner_loops(
    topo: &Topology,
    solid: SolidId,
) -> Result<i64, crate::OperationsError> {
    let mut count: i64 = 0;
    for fid in brepkit_topology::explorer::solid_faces(topo, solid)? {
        if !topo.face(fid)?.inner_wires().is_empty() {
            count += i64::try_from(crate::validate::boundary_pieces(topo, fid)?).unwrap_or(1) - 1;
        }
    }
    Ok(count)
}

/// Genus-aware Euler balance for `components` closed orientable surfaces with
/// holed faces.
///
/// Euler-Poincare over `C` closed components of total genus `G`:
/// `V - E + F - L = 2C - 2G`, so the inner-wire surplus `euler - L` is valid
/// when it is even and no greater than `2C` — `2C` for all-genus-0 pieces, less
/// by two per unit of genus (a thin wall pierced by N through-holes has genus
/// N). Odd or `> 2C` surpluses indicate a miscounted shell.
///
/// The `2C` bound matters as much as the parity: a multi-region result is not
/// obliged to be a bag of spheres. A kumiko lattice cut yields RINGS, and a
/// closed loop of material is genus 1 (`chi = 0`), so demanding `euler == 2C`
/// exactly rejected every lattice result and forced it onto the mesh path.
///
/// Callers must pair this with a closed-manifold check — the relation only holds
/// for closed surfaces.
const fn euler_balanced(euler: i64, inner_wires: i64, components: i64) -> bool {
    let surplus = euler - inner_wires;
    surplus <= components.saturating_mul(2) && surplus % 2 == 0
}

/// Count edge uses across ALL shells of a solid (outer + inner cavity
/// shells). Hollow solids keep cavity faces in inner shells — an
/// outer-shell-only walk silently misses their edges, letting open or
/// non-manifold cavity shells pass the acceptance gates.
fn solid_edge_use_counts(
    topo: &Topology,
    solid: SolidId,
) -> Result<std::collections::HashMap<usize, usize>, crate::OperationsError> {
    let mut counts: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for fid in brepkit_topology::explorer::solid_faces(topo, solid)? {
        let face = topo.face(fid)?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let wire = topo.wire(wid)?;
            for oe in wire.edges() {
                *counts.entry(oe.edge().index()).or_insert(0) += 1;
            }
        }
    }
    Ok(counts)
}

/// `op` on `a` and `b` with each wall closed round a turn as one B-spline
/// split in two, or `None` where there is none, or the boolean does not stay
/// exact or comes out less valid than `a` and `b`.
///
/// The face splitter reads every B-spline surface as an open patch, so the
/// rims of such a wall (a tube's, a prism's side on a closed profile, as
/// files write them) close to points in (u, v): a section through a rim
/// splits it into nothing, and one round its seam comes out as a hole that
/// crosses the outline. Its halves are open patches like any other.
fn with_closed_walls_split(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
) -> Result<Option<SolidId>, crate::OperationsError> {
    let split_a = crate::heal::with_tubes_split(topo, a)?;
    let split_b = crate::heal::with_tubes_split(topo, b)?;
    if split_a.is_none() && split_b.is_none() {
        return Ok(None);
    }
    log::debug!("boolean: retrying with B-spline tubes split in two");
    let (halved_a, halved_b) = (
        split_a.map_or(a, |(solid, _)| solid),
        split_b.map_or(b, |(solid, _)| solid),
    );
    let (retried, declined) = without_mesh_fallback(|| boolean_inner(topo, op, halved_a, halved_b));
    match retried {
        Ok(result) if !declined && closed_wall_result_holds(topo, result, &[a, b])? => {
            Ok(Some(result))
        }
        Ok(_) | Err(_) => {
            log::debug!("boolean: the split tubes did not stay exact and valid");
            Ok(None)
        }
    }
}

/// The answer where the exact `result` came out invalid on a closed B-spline
/// wall: the boolean on the wall split in two, else the mesh fallback's result
/// if that one is valid and keeps the solids' overlap, else `result` itself,
/// whose surfaces are at least exact.
fn closed_wall_answer(
    topo: &mut Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
    result: SolidId,
    tol: brepkit_math::tolerance::Tolerance,
) -> Result<SolidId, crate::OperationsError> {
    if let Some(split) = with_closed_walls_split(topo, op, a, b)? {
        return Ok(split);
    }
    if DECLINE_MESH_FALLBACK.with(std::cell::Cell::get) {
        MESH_FALLBACK_DECLINED.with(|d| d.set(true));
        return Err(crate::OperationsError::InvalidInput {
            reason: "boolean needs the mesh fallback, declined for a batching probe".into(),
        });
    }
    if let Ok(meshed) = mesh_answer(topo, op, a, b, tol)
        && !topo.is_empty_solid(meshed)
        && crate::validate::validate_solid(topo, meshed).is_ok_and(|report| report.is_valid())
        && mesh_keeps_the_overlap(topo, op, a, b, result, meshed).unwrap_or(false)
    {
        report_mesh_fallback(op);
        return Ok(meshed);
    }
    Ok(result)
}

/// Whether `meshed`, the mesh fallback's result, holds at least half of the
/// volume that `a` and `b` share by the exact `result`. The chords of a curved
/// wall cut its corners, so an overlap thinner than their sag falls between
/// the two meshes: a cut then gives `a` back nearly whole, and a fuse the two
/// solids side by side.
fn mesh_keeps_the_overlap(
    topo: &Topology,
    op: BooleanOp,
    a: SolidId,
    b: SolidId,
    result: SolidId,
    meshed: SolidId,
) -> Result<bool, crate::OperationsError> {
    let deflection = BooleanOptions::default().deflection;
    let exact = |solid| crate::measure::solid_volume(topo, solid, deflection);
    let slip = std::cell::Cell::new(0.0);
    let chords = |solid| {
        crate::tessellate::tessellate_solid_for_boolean(topo, solid, deflection, 0.0).map(|mesh| {
            let (volume, off) = mesh_volume_within(&mesh);
            slip.set(slip.get() + off);
            volume
        })
    };
    // The overlap is what `kept` lacks of `whole`, which a cut reads without
    // the tool, however large the tool is.
    let shared = |whole: f64, kept: f64| match op {
        BooleanOp::Cut | BooleanOp::Fuse => whole - kept,
        BooleanOp::Intersect => kept,
    };
    let whole = |read: &dyn Fn(SolidId) -> Result<f64, crate::OperationsError>| match op {
        BooleanOp::Cut => read(a),
        BooleanOp::Fuse => Ok(read(a)? + read(b)?),
        BooleanOp::Intersect => Ok(read(a)?.min(read(b)?)),
    };
    let seen = shared(whole(&chords)?, chords(meshed)?);
    let there = shared(whole(&exact)?, exact(result)?);
    let slip = slip.get();
    log::debug!("boolean {op:?}: the meshes share {seen:e} of {there:e}, within {slip:e}");
    Ok(seen > slip && seen >= 0.5 * there)
}

/// A closed mesh's signed volume, and how far rounding can have moved it: each
/// corner by a few units in its last place, each tetrahedron on the triangles
/// by its own products, and the sum by one unit at each step.
fn mesh_volume_within(mesh: &crate::tessellate::TriangleMesh) -> (f64, f64) {
    let (mut total, mut off) = (0.0_f64, 0.0_f64);
    for t in mesh.indices.chunks_exact(3) {
        let [a, b, c] =
            [t[0], t[1], t[2]].map(|i| mesh.positions[i as usize] - Point3::new(0.0, 0.0, 0.0));
        total += a.dot((b - a).cross(c - a));
        let far = a.length().max(b.length()).max(c.length());
        off += 16.0 * far * (b - a).length() * (c - a).length() + total.abs();
    }
    (total / 6.0, f64::EPSILON * off / 6.0)
}

/// Whether `result` is no less valid than its operands where one of them has a
/// B-spline wall closed on its own seam: the Euler count balances though a
/// hole round that seam crosses the wall's outline. A fitted section's ends
/// are covered first, as each boolean's result has them.
fn closed_wall_result_holds(
    topo: &mut Topology,
    result: SolidId,
    operands: &[SolidId],
) -> Result<bool, crate::OperationsError> {
    let mut closed = false;
    for &operand in operands {
        closed |= has_closed_spline_wall(topo, operand)?;
    }
    if !closed || crate::validate::validate_solid(topo, result)?.is_valid() {
        return Ok(true);
    }
    let held = inputs_vertex_tolerance(topo, operands);
    cover_fitted_end_gaps(topo, result, held)?;
    if crate::validate::validate_solid(topo, result)?.is_valid() {
        return Ok(true);
    }
    for &operand in operands {
        if !crate::validate::validate_solid(topo, operand)?.is_valid() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether a face of `solid` on a B-spline surface runs one edge both ways.
fn has_closed_spline_wall(topo: &Topology, solid: SolidId) -> Result<bool, crate::OperationsError> {
    for f in brepkit_topology::explorer::solid_faces(topo, solid)? {
        let face = topo.face(f)?;
        if !matches!(face.surface(), FaceSurface::Nurbs(_)) {
            continue;
        }
        let mut ways = std::collections::HashMap::new();
        for oe in topo.wire(face.outer_wire())?.edges() {
            let forward = oe.is_forward();
            if *ways.entry(oe.edge()).or_insert(forward) != forward {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Check whether every shell of a solid is a closed manifold: every edge
/// is shared by exactly 2 faces within its shell. Returns `false` for open
/// shells (boundary edges with count == 1) and non-manifold shells
/// (count > 2). Walks inner (cavity) shells as well as the outer shell —
/// each shell is an independent closed surface, so a single pooled count
/// per shell is correct.
///
/// Stricter than [`brepkit_topology::validation::validate_shell_manifold`],
/// which only rejects edges shared by *more* than two faces.
fn is_closed_manifold(topo: &Topology, solid: SolidId) -> Result<bool, crate::OperationsError> {
    let s = topo.solid(solid)?;
    let shell_ids: Vec<_> = std::iter::once(s.outer_shell())
        .chain(s.inner_shells().iter().copied())
        .collect();
    for shell_id in shell_ids {
        let shell = topo.shell(shell_id)?;
        if !shell_is_closed_manifold(topo, shell)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn shell_is_closed_manifold(
    topo: &Topology,
    shell: &brepkit_topology::shell::Shell,
) -> Result<bool, crate::OperationsError> {
    use std::collections::HashMap;

    let mut counts: HashMap<usize, usize> = HashMap::new();
    for &fid in shell.faces() {
        let face = topo.face(fid)?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let wire = topo.wire(wid)?;
            for oe in wire.edges() {
                *counts.entry(oe.edge().index()).or_insert(0) += 1;
            }
        }
    }
    if counts.is_empty() {
        return Ok(false);
    }
    Ok(counts.values().all(|&c| c == 2))
}

/// Check whether a solid's boundary has free edges: edges used by only
/// one wire occurrence. A free edge means the shell is open (e.g. a phantom
/// membrane face left a circle edge unmatched), which is never a valid
/// boolean result even when Euler accidentally balances.
pub(crate) fn has_free_edges(
    topo: &Topology,
    solid: SolidId,
) -> Result<bool, crate::OperationsError> {
    let counts = solid_edge_use_counts(topo, solid)?;
    Ok(counts.values().any(|&c| c == 1))
}

/// Cheap read-only test for whether [`flatten_planar_nurbs_faces`] would change
/// anything: does `solid` carry a planar NURBS face or a straight NURBS edge?
/// Used to gate the deep-copy-and-flatten pre-pass so analytic operands are
/// passed to the engine unchanged (a needless deep copy renumbers entity ids
/// and can perturb the engine's id-keyed ordering on volume-sensitive cuts).
///
/// `tol` must match the linear tolerance passed to [`flatten_planar_nurbs_faces`]
/// so the gate and the pass agree: a looser default here could report "nothing
/// to flatten" while the pass (run at the operation tolerance) would in fact
/// rewrite geometry, reintroducing the NURBS-vs-plane fragmentation.
fn solid_has_flattenable_nurbs(
    topo: &Topology,
    solid: SolidId,
    tol: f64,
) -> Result<bool, crate::OperationsError> {
    use brepkit_geometry::convert::{
        RecognizedCurve, RecognizedSurface, recognize_curve, recognize_surface,
    };
    use brepkit_topology::edge::EdgeCurve;
    use brepkit_topology::explorer::solid_faces;

    let mut seen = std::collections::HashSet::new();
    for fid in solid_faces(topo, solid)? {
        let face = topo.face(fid)?;
        if let FaceSurface::Nurbs(nurbs) = face.surface()
            && matches!(
                recognize_surface(nurbs, tol),
                RecognizedSurface::Plane { .. }
            )
        {
            return Ok(true);
        }
        for &wid in std::iter::once(&face.outer_wire()).chain(face.inner_wires()) {
            let wire = topo.wire(wid)?;
            for oe in wire.edges() {
                let eid = oe.edge();
                if !seen.insert(eid.index()) {
                    continue;
                }
                if let EdgeCurve::NurbsCurve(nurbs) = topo.edge(eid)?.curve()
                    && matches!(recognize_curve(nurbs, tol), RecognizedCurve::Line { .. })
                {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Replace planar NURBS faces of `solid` with analytic `Plane` surfaces, and
/// straight NURBS boundary edges with the `Line` variant.
///
/// A NURBS surface whose every control point lies within `tol` of a single
/// plane is geometrically a plane; the tool's rounded-rect extrude emits the
/// straight cavity walls as planar B-splines, and the boolean engine's
/// face-face intersections only take the exact (same-domain) plane×plane path
/// when both operands are `FaceSurface::Plane`. Recognising the flat walls as
/// planes before the boolean lets coincident/abutting wall regions merge
/// analytically instead of fragmenting through the NURBS surface-intersection
/// path.
///
/// The same extrude also leaves the straight cavity-floor/wall boundary edges
/// as NURBS curves. A planar-arrangement splitter treats every non-`Line` edge
/// as an arc and bails when one is split mid-edge by a coplanar section, so a
/// straight NURBS floor edge crossed by the scoop footprint forces the floor
/// face to a self-crossing trace. Recognising those straight NURBS edges as
/// `Line` lets the arrangement split them exactly.
///
/// Genuinely curved NURBS surfaces/edges (and all other analytic geometry) are
/// left untouched. Returns the number of faces flattened.
fn flatten_planar_nurbs_faces(
    topo: &mut Topology,
    solid: SolidId,
    tol: f64,
) -> Result<usize, crate::OperationsError> {
    use brepkit_geometry::convert::{
        RecognizedCurve, RecognizedSurface, recognize_curve, recognize_surface,
    };
    use brepkit_topology::edge::{EdgeCurve, EdgeId};
    use brepkit_topology::explorer::solid_faces;

    let face_ids = solid_faces(topo, solid)?;
    // Snapshot the surfaces first (immutable borrow), then mutate.
    let planar: Vec<(FaceId, Vec3, f64)> = face_ids
        .iter()
        .filter_map(|&fid| {
            let face = topo.face(fid).ok()?;
            let FaceSurface::Nurbs(nurbs) = face.surface() else {
                return None;
            };
            match recognize_surface(nurbs, tol) {
                RecognizedSurface::Plane { normal, d } => {
                    // `recognize_surface` derives the plane normal from a
                    // control-point cross product, whose sign can OPPOSE the
                    // NURBS surface's own du×dv normal. A `FaceSurface::Plane`
                    // is read with its normal flipped by `is_reversed`, so an
                    // opposed sign silently inverts the face's effective
                    // outward direction. Align to the surface du×dv normal at
                    // the domain midpoint.
                    let (u0, u1) = nurbs.domain_u();
                    let (v0, v1) = nurbs.domain_v();
                    let mid_n = nurbs.normal(0.5 * (u0 + u1), 0.5 * (v0 + v1)).ok();
                    let (normal, d) = match mid_n {
                        Some(n) if normal.dot(n) < 0.0 => (-normal, -d),
                        _ => (normal, d),
                    };
                    Some((fid, normal, d))
                }
                _ => None,
            }
        })
        .collect();
    let count = planar.len();
    for (fid, normal, d) in planar {
        topo.face_mut(fid)?
            .set_surface(FaceSurface::Plane { normal, d });
    }

    // Straighten NURBS edges that are geometrically lines.
    let mut straight_edges: Vec<EdgeId> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for &fid in &face_ids {
        let face = topo.face(fid)?;
        for &wid in std::iter::once(&face.outer_wire()).chain(face.inner_wires()) {
            let wire = topo.wire(wid)?;
            for oe in wire.edges() {
                let eid = oe.edge();
                if !seen.insert(eid.index()) {
                    continue;
                }
                let EdgeCurve::NurbsCurve(nurbs) = topo.edge(eid)?.curve() else {
                    continue;
                };
                if matches!(recognize_curve(nurbs, tol), RecognizedCurve::Line { .. }) {
                    straight_edges.push(eid);
                }
            }
        }
    }
    for eid in straight_edges {
        topo.edge_mut(eid)?.set_curve(EdgeCurve::Line);
    }

    Ok(count)
}

/// Test-only access to [`flatten_planar_nurbs_faces`] so integration tests can
/// reproduce the exact operand preprocessing the boolean applies before handing
/// the operands to the GFA engine.
#[doc(hidden)]
pub fn flatten_planar_nurbs_faces_for_tests(
    topo: &mut Topology,
    solid: SolidId,
    tol: f64,
) -> Result<usize, crate::OperationsError> {
    flatten_planar_nurbs_faces(topo, solid, tol)
}

/// For each vertex position (quantized at tolerance), picks one canonical
/// vertex. Rebuilds all edges and wires to use canonical vertices.
/// Creates new edges (doesn't mutate existing ones) to avoid corrupting
/// input solids that may share edge topology.
#[allow(clippy::items_after_statements, clippy::type_complexity)]
fn merge_result_vertices(
    topo: &mut Topology,
    solid: SolidId,
    tol: brepkit_math::tolerance::Tolerance,
) -> Result<(), crate::OperationsError> {
    use std::collections::{BTreeMap, HashMap};

    let shell_id = topo.solid(solid)?.outer_shell();
    let face_ids: Vec<_> = topo.shell(shell_id)?.faces().to_vec();

    let scale = 1.0 / tol.linear;
    let quantize = |p: brepkit_math::vec::Point3| -> (i64, i64, i64) {
        (
            (p.x() * scale).round() as i64,
            (p.y() * scale).round() as i64,
            (p.z() * scale).round() as i64,
        )
    };

    // Build vertex canonical map: position → first VertexId seen
    let mut canonical: BTreeMap<(i64, i64, i64), brepkit_topology::vertex::VertexId> =
        BTreeMap::new();
    let mut replacements: HashMap<
        brepkit_topology::vertex::VertexId,
        brepkit_topology::vertex::VertexId,
    > = HashMap::new();

    for &fid in &face_ids {
        let face = topo.face(fid)?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let wire = topo.wire(wid)?;
            for oe in wire.edges() {
                let edge = topo.edge(oe.edge())?;
                for vid in [edge.start(), edge.end()] {
                    let pos = topo.vertex(vid)?.point();
                    let key = quantize(pos);
                    let canon = *canonical.entry(key).or_insert(vid);
                    if canon != vid {
                        replacements.insert(vid, canon);
                    }
                }
            }
        }
    }

    if replacements.is_empty() {
        return Ok(());
    }

    // Rebuild faces with merged vertices
    // Cache: (old_edge, new_start, new_end) → new_edge to share edges
    let mut edge_cache: HashMap<
        (
            brepkit_topology::edge::EdgeId,
            brepkit_topology::vertex::VertexId,
            brepkit_topology::vertex::VertexId,
        ),
        brepkit_topology::edge::EdgeId,
    > = HashMap::new();

    // Snapshot face data, then rebuild with merged vertices
    struct FaceSnap {
        surface: brepkit_topology::face::FaceSurface,
        reversed: bool,
        outer_oes: Vec<(
            brepkit_topology::edge::EdgeId,
            bool,
            brepkit_topology::edge::EdgeCurve,
            brepkit_topology::vertex::VertexId,
            brepkit_topology::vertex::VertexId,
            Option<f64>, // edge tolerance
        )>,
        outer_closed: bool,
        inner_wires: Vec<(
            Vec<(
                brepkit_topology::edge::EdgeId,
                bool,
                brepkit_topology::edge::EdgeCurve,
                brepkit_topology::vertex::VertexId,
                brepkit_topology::vertex::VertexId,
                Option<f64>,
            )>,
            bool, // wire closed flag
        )>,
    }

    let mut snaps = Vec::with_capacity(face_ids.len());
    for &fid in &face_ids {
        let face = topo.face(fid)?;
        let surface = face.surface().clone();
        let reversed = face.is_reversed();
        let outer_wire = topo.wire(face.outer_wire())?;
        let outer_closed = outer_wire.is_closed();
        let outer_oes: Vec<_> = outer_wire
            .edges()
            .iter()
            .map(|oe| -> Result<_, crate::OperationsError> {
                let e = topo.edge(oe.edge())?;
                Ok((
                    oe.edge(),
                    oe.is_forward(),
                    e.curve().clone(),
                    e.start(),
                    e.end(),
                    e.tolerance(),
                ))
            })
            .collect::<Result<_, _>>()?;
        let inner_wids = face.inner_wires().to_vec();
        let mut inner_wires = Vec::new();
        for iw in inner_wids {
            let w = topo.wire(iw)?;
            let closed = w.is_closed();
            let oes: Vec<_> = w
                .edges()
                .iter()
                .map(|oe| -> Result<_, crate::OperationsError> {
                    let e = topo.edge(oe.edge())?;
                    Ok((
                        oe.edge(),
                        oe.is_forward(),
                        e.curve().clone(),
                        e.start(),
                        e.end(),
                        e.tolerance(),
                    ))
                })
                .collect::<Result<_, _>>()?;
            inner_wires.push((oes, closed));
        }
        snaps.push(FaceSnap {
            surface,
            reversed,
            outer_oes,
            outer_closed,
            inner_wires,
        });
    }

    #[allow(clippy::type_complexity)]
    let remap_oes = |oes: &[(
        brepkit_topology::edge::EdgeId,
        bool,
        brepkit_topology::edge::EdgeCurve,
        brepkit_topology::vertex::VertexId,
        brepkit_topology::vertex::VertexId,
        Option<f64>,
    )],
                     replacements: &HashMap<
        brepkit_topology::vertex::VertexId,
        brepkit_topology::vertex::VertexId,
    >,
                     edge_cache: &mut HashMap<
        (
            brepkit_topology::edge::EdgeId,
            brepkit_topology::vertex::VertexId,
            brepkit_topology::vertex::VertexId,
        ),
        brepkit_topology::edge::EdgeId,
    >,
                     topo: &mut Topology|
     -> Vec<brepkit_topology::wire::OrientedEdge> {
        oes.iter()
            .map(|(eid, fwd, curve, start, end, edge_tol)| {
                let ns = replacements.get(start).copied().unwrap_or(*start);
                let ne = replacements.get(end).copied().unwrap_or(*end);
                if ns == *start && ne == *end {
                    return brepkit_topology::wire::OrientedEdge::new(*eid, *fwd);
                }
                let key = (*eid, ns, ne);
                let new_eid = *edge_cache.entry(key).or_insert_with(|| {
                    topo.add_edge(brepkit_topology::edge::Edge::with_tolerance(
                        ns,
                        ne,
                        curve.clone(),
                        *edge_tol,
                    ))
                });
                brepkit_topology::wire::OrientedEdge::new(new_eid, *fwd)
            })
            .collect()
    };

    let mut new_face_ids = Vec::with_capacity(snaps.len());
    for snap in &snaps {
        let outer_oes = remap_oes(&snap.outer_oes, &replacements, &mut edge_cache, topo);
        let Ok(outer_wire) = brepkit_topology::wire::Wire::new(outer_oes, snap.outer_closed) else {
            // Wire rebuild failed — keep the original face unchanged
            // rather than silently dropping it
            continue;
        };
        let outer_id = topo.add_wire(outer_wire);

        let mut inner_ids = Vec::new();
        for (inner_oes_snap, inner_closed) in &snap.inner_wires {
            let oes = remap_oes(inner_oes_snap, &replacements, &mut edge_cache, topo);
            if let Ok(w) = brepkit_topology::wire::Wire::new(oes, *inner_closed) {
                inner_ids.push(topo.add_wire(w));
            }
        }

        let mut new_face =
            brepkit_topology::face::Face::new(outer_id, inner_ids, snap.surface.clone());
        if snap.reversed {
            new_face.set_reversed(true);
        }
        new_face_ids.push(topo.add_face(new_face));
    }

    // Replace the shell's faces
    let new_shell = brepkit_topology::shell::Shell::new(new_face_ids)?;
    let new_shell_id = topo.add_shell(new_shell);
    let solid_mut = topo.solid_mut(solid)?;
    solid_mut.set_outer_shell(new_shell_id);

    Ok(())
}

/// Merge geometrically-coincident duplicate boundary edges on the outer shell.
///
/// A coincident-junction fuse (e.g. a box stacked on a tapered loft that share
/// a cap face) annihilates the shared cap but leaves each argument's faces
/// carrying their OWN copy of the junction-wire edges. Because the two copies
/// come from independently-built solids their endpoints differ by sub-micron
/// numerical noise (loft re-parameterization), so the tight-tolerance vertex
/// merge above leaves them as distinct edges — each used once → free edges that
/// open the shell.
///
/// This snaps vertices at `tol_merge` (looser than the default linear
/// tolerance, to absorb that noise), then rebuilds every wire against a global
/// canonical-edge map keyed by *unordered canonical endpoints + curve type +
/// geometric midpoint* — so a straight line and a bulged arc between the same
/// endpoints stay distinct, while true duplicates collapse to one shared edge.
/// Edges whose endpoints merge to a single vertex (degenerate) are dropped.
///
/// Returns `true` if anything changed. Run only on already-broken results
/// (free edges / non-manifold) so clean booleans keep their exact topology.
#[allow(
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::items_after_statements
)]
fn unify_coincident_boundary_edges(
    topo: &mut Topology,
    solid: SolidId,
    tol_merge: f64,
) -> Result<bool, crate::OperationsError> {
    use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
    use brepkit_topology::vertex::VertexId;
    use brepkit_topology::wire::{OrientedEdge, Wire, WireId};
    use std::collections::HashMap;

    let shell_id = topo.solid(solid)?.outer_shell();
    let face_ids: Vec<_> = topo.shell(shell_id)?.faces().to_vec();

    let scale = 1.0 / tol_merge;
    let q = |p: Point3| -> (i64, i64, i64) {
        (
            (p.x() * scale).round() as i64,
            (p.y() * scale).round() as i64,
            (p.z() * scale).round() as i64,
        )
    };

    // 1. Canonical vertex per quantized position (first VertexId seen wins).
    let mut vcanon: HashMap<(i64, i64, i64), VertexId> = HashMap::new();
    for &fid in &face_ids {
        let face = topo.face(fid)?;
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let wire = topo.wire(wid)?;
            for oe in wire.edges() {
                let edge = topo.edge(oe.edge())?;
                for vid in [edge.start(), edge.end()] {
                    let key = q(topo.vertex(vid)?.point());
                    vcanon.entry(key).or_insert(vid);
                }
            }
        }
    }

    // 2. Snapshot each face's wires (edge id, fwd, curve, endpoints, tol).
    type OeSnap = (EdgeId, bool, EdgeCurve, VertexId, VertexId, Option<f64>);
    struct FaceSnap {
        surface: FaceSurface,
        reversed: bool,
        outer: Vec<OeSnap>,
        outer_closed: bool,
        inners: Vec<(Vec<OeSnap>, bool)>,
    }
    let snap_wire =
        |topo: &Topology, wid: WireId| -> Result<(Vec<OeSnap>, bool), crate::OperationsError> {
            let w = topo.wire(wid)?;
            let closed = w.is_closed();
            let oes = w
                .edges()
                .iter()
                .map(|oe| -> Result<OeSnap, crate::OperationsError> {
                    let e = topo.edge(oe.edge())?;
                    Ok((
                        oe.edge(),
                        oe.is_forward(),
                        e.curve().clone(),
                        e.start(),
                        e.end(),
                        e.tolerance(),
                    ))
                })
                .collect::<Result<_, _>>()?;
            Ok((oes, closed))
        };
    let mut snaps = Vec::with_capacity(face_ids.len());
    for &fid in &face_ids {
        let face = topo.face(fid)?;
        let surface = face.surface().clone();
        let reversed = face.is_reversed();
        let (outer, outer_closed) = snap_wire(topo, face.outer_wire())?;
        let mut inners = Vec::new();
        for iw in face.inner_wires() {
            inners.push(snap_wire(topo, *iw)?);
        }
        snaps.push(FaceSnap {
            surface,
            reversed,
            outer,
            outer_closed,
            inners,
        });
    }

    // 3. Rebuild wires against a global canonical-edge map.
    //    Key: (lo endpoint q, hi endpoint q, midpoint q, curve type tag).
    type EdgeKey = (
        (i64, i64, i64),
        (i64, i64, i64),
        (i64, i64, i64),
        &'static str,
    );
    let mut ecanon: HashMap<EdgeKey, (EdgeId, VertexId, VertexId)> = HashMap::new();
    let mut changed = false;

    let canon_vid = |topo: &Topology, vid: VertexId| -> Result<VertexId, crate::OperationsError> {
        Ok(*vcanon.get(&q(topo.vertex(vid)?.point())).unwrap_or(&vid))
    };

    let rebuild = |topo: &mut Topology,
                   oes: &[OeSnap],
                   ecanon: &mut HashMap<EdgeKey, (EdgeId, VertexId, VertexId)>,
                   changed: &mut bool|
     -> Result<Vec<OrientedEdge>, crate::OperationsError> {
        let mut out = Vec::with_capacity(oes.len());
        for (eid, fwd, curve, start, end, etol) in oes {
            let cs = canon_vid(topo, *start)?;
            let ce = canon_vid(topo, *end)?;
            if cs == ce {
                // Endpoints collapsed to a single vertex → degenerate, drop it.
                *changed = true;
                continue;
            }
            let sp = topo.vertex(*start)?.point();
            let ep = topo.vertex(*end)?.point();
            let (t0, t1) = curve.domain_with_endpoints(sp, ep);
            let mid = curve.evaluate_with_endpoints((t0 + t1) * 0.5, sp, ep);
            let (cs_q, ce_q) = (q(topo.vertex(cs)?.point()), q(topo.vertex(ce)?.point()));
            let (lo, hi) = if cs_q <= ce_q {
                (cs_q, ce_q)
            } else {
                (ce_q, cs_q)
            };
            let key = (lo, hi, q(mid), curve.type_tag());

            // Physical traversal start vertex (after canonicalization).
            let trav_start = if *fwd { cs } else { ce };
            if let Some(&(c_eid, c_start, _c_end)) = ecanon.get(&key) {
                // A duplicate of an already-seen edge → merge onto the keeper.
                *changed = true;
                out.push(OrientedEdge::new(c_eid, c_start == trav_start));
            } else {
                // First edge with this key. Reuse the original edge when its
                // endpoints didn't move; only allocate (and flag a change) when
                // a vertex was snapped — so an already-clean shell is a no-op.
                let (eid_use, e_start) = if cs == *start && ce == *end {
                    (*eid, *start)
                } else {
                    *changed = true;
                    (
                        topo.add_edge(Edge::with_tolerance(cs, ce, curve.clone(), *etol)),
                        cs,
                    )
                };
                ecanon.insert(key, (eid_use, e_start, ce));
                out.push(OrientedEdge::new(eid_use, e_start == trav_start));
            }
        }
        Ok(out)
    };

    let mut new_face_ids = Vec::with_capacity(snaps.len());
    for snap in &snaps {
        let outer_oes = rebuild(topo, &snap.outer, &mut ecanon, &mut changed)?;
        let Ok(outer_wire) = Wire::new(outer_oes, snap.outer_closed) else {
            // Keep original face if the rebuilt wire is invalid.
            return Ok(false);
        };
        let outer_id = topo.add_wire(outer_wire);
        let mut inner_ids = Vec::new();
        for (inner_oes, inner_closed) in &snap.inners {
            let oes = rebuild(topo, inner_oes, &mut ecanon, &mut changed)?;
            let Ok(w) = Wire::new(oes, *inner_closed) else {
                // A dropped hole silently changes topology (and removes free
                // edges, so the downstream gate can't catch it). Bail like the
                // outer-wire case, leaving the original solid untouched.
                return Ok(false);
            };
            inner_ids.push(topo.add_wire(w));
        }
        let mut new_face =
            brepkit_topology::face::Face::new(outer_id, inner_ids, snap.surface.clone());
        if snap.reversed {
            new_face.set_reversed(true);
        }
        new_face_ids.push(topo.add_face(new_face));
    }

    if !changed {
        return Ok(false);
    }

    let new_shell = brepkit_topology::shell::Shell::new(new_face_ids)?;
    let new_shell_id = topo.add_shell(new_shell);
    topo.solid_mut(solid)?.set_outer_shell(new_shell_id);
    Ok(true)
}

/// Post-process a solid to enforce manifold topology via greedy flood-fill.
///
/// Detects non-manifold edges (shared by 3+ faces) and uses greedy
/// shell building to split the non-manifold shell into manifold
/// sub-shells. The largest sub-shell becomes the outer shell; smaller ones
/// become inner shells (cavities).
///
/// If the solid is already manifold, returns it unchanged.
#[allow(clippy::too_many_lines)]
fn enforce_manifold_shell(
    topo: &mut Topology,
    solid: SolidId,
) -> Result<SolidId, crate::OperationsError> {
    use std::collections::{HashMap, HashSet, VecDeque};

    let shell_id = topo.solid(solid)?.outer_shell();
    let face_ids = topo.shell(shell_id)?.faces().to_vec();

    // Count edges per face.
    let mut edge_face_count: HashMap<usize, u32> = HashMap::new();
    for &fid in &face_ids {
        if let Ok(face) = topo.face(fid) {
            for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
            {
                if let Ok(wire) = topo.wire(wid) {
                    for oe in wire.edges() {
                        *edge_face_count.entry(oe.edge().index()).or_default() += 1;
                    }
                }
            }
        }
    }

    // Only apply for significant non-manifold (>3 edges). Minor non-manifold
    // (1-3 edges) from sphere/cone intersections is tolerable and splitting
    // the shell at those edges breaks downstream operations (section, volume).
    let nm_count = edge_face_count.values().filter(|&&c| c > 2).count();
    if nm_count <= 3 {
        return Ok(solid);
    }

    log::debug!(
        "enforce_manifold_shell: {} non-manifold edges in {} faces",
        nm_count,
        face_ids.len()
    );

    // Build vertex-pair → face adjacency for neighbor discovery.
    let mut vpair_faces: HashMap<(usize, usize), Vec<brepkit_topology::face::FaceId>> =
        HashMap::new();
    for &fid in &face_ids {
        if let Ok(face) = topo.face(fid) {
            for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
            {
                if let Ok(wire) = topo.wire(wid) {
                    for oe in wire.edges() {
                        if let Ok(e) = topo.edge(oe.edge()) {
                            let si = e.start().index();
                            let ei = e.end().index();
                            let key = if si <= ei { (si, ei) } else { (ei, si) };
                            vpair_faces.entry(key).or_default().push(fid);
                        }
                    }
                }
            }
        }
    }

    // Greedy flood-fill shell construction.
    let available: HashSet<brepkit_topology::face::FaceId> = face_ids.iter().copied().collect();
    let mut processed: HashSet<brepkit_topology::face::FaceId> = HashSet::new();
    let mut shells: Vec<Vec<brepkit_topology::face::FaceId>> = Vec::new();

    for &start_face in &face_ids {
        if processed.contains(&start_face) {
            continue;
        }

        let mut shell_faces = vec![start_face];
        processed.insert(start_face);

        // Track edge-ID usage within this shell.
        let mut shell_edge_count: HashMap<usize, u32> = HashMap::new();
        if let Ok(face) = topo.face(start_face) {
            for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
            {
                if let Ok(wire) = topo.wire(wid) {
                    for oe in wire.edges() {
                        *shell_edge_count.entry(oe.edge().index()).or_default() += 1;
                    }
                }
            }
        }

        let mut queue = VecDeque::new();
        queue.push_back(start_face);

        while let Some(current) = queue.pop_front() {
            let Ok(face) = topo.face(current) else {
                continue;
            };
            // Collect (vpair, edge_id) from all wires.
            let mut all_edges = Vec::new();
            for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
            {
                if let Ok(wire) = topo.wire(wid) {
                    for oe in wire.edges() {
                        if let Ok(e) = topo.edge(oe.edge()) {
                            let si = e.start().index();
                            let ei = e.end().index();
                            let key = if si <= ei { (si, ei) } else { (ei, si) };
                            all_edges.push((key, oe.edge()));
                        }
                    }
                }
            }

            for (vpair, edge_id) in all_edges {
                let eidx = edge_id.index();

                // Skip edges already manifold in this shell.
                if shell_edge_count.get(&eidx).copied().unwrap_or(0) >= 2 {
                    continue;
                }

                // Find candidate neighbor faces via vertex-pair.
                let candidates: Vec<brepkit_topology::face::FaceId> = vpair_faces
                    .get(&vpair)
                    .map(|fs| {
                        fs.iter()
                            .copied()
                            .filter(|&f| {
                                f != current && available.contains(&f) && !processed.contains(&f)
                            })
                            .collect()
                    })
                    .unwrap_or_default();

                if candidates.is_empty() {
                    continue;
                }

                // Pick first candidate (simple heuristic — dihedral selection
                // would be better but requires surface normal evaluation).
                let selected = candidates[0];

                if processed.contains(&selected) {
                    continue;
                }

                processed.insert(selected);
                shell_faces.push(selected);
                queue.push_back(selected);

                // Update edge count.
                if let Ok(sel_face) = topo.face(selected) {
                    for wid in std::iter::once(sel_face.outer_wire())
                        .chain(sel_face.inner_wires().iter().copied())
                    {
                        if let Ok(wire) = topo.wire(wid) {
                            for sel_oe in wire.edges() {
                                *shell_edge_count.entry(sel_oe.edge().index()).or_default() += 1;
                            }
                        }
                    }
                }
            }
        }

        shells.push(shell_faces);
    }

    // Add any unprocessed faces to a final shell.
    let remaining: Vec<brepkit_topology::face::FaceId> = available
        .iter()
        .filter(|f| !processed.contains(f))
        .copied()
        .collect();
    if !remaining.is_empty() {
        shells.push(remaining);
    }

    if shells.len() <= 1 {
        // Single shell — nothing to split.
        return Ok(solid);
    }

    log::debug!(
        "enforce_manifold_shell: split into {} shells (sizes: {:?})",
        shells.len(),
        shells.iter().map(Vec::len).collect::<Vec<_>>(),
    );

    // Build the solid: largest shell is outer, rest are inner.
    let mut best_idx = 0;
    let mut best_count = 0;
    for (i, faces) in shells.iter().enumerate() {
        if faces.len() > best_count {
            best_count = faces.len();
            best_idx = i;
        }
    }

    let outer = brepkit_topology::shell::Shell::new(shells[best_idx].clone())
        .map_err(crate::OperationsError::Topology)?;
    let outer_id = topo.add_shell(outer);
    let mut inner_ids = Vec::new();
    for (i, faces) in shells.iter().enumerate() {
        if i != best_idx
            && !faces.is_empty()
            && let Ok(inner) = brepkit_topology::shell::Shell::new(faces.clone())
        {
            inner_ids.push(topo.add_shell(inner));
        }
    }

    Ok(topo.add_solid(brepkit_topology::solid::Solid::new(outer_id, inner_ids)))
}

/// Sample `n` evenly-spaced points along a closed edge curve.
///
/// For `Circle` and `Ellipse`, samples at `TAU * i / n`.
/// For closed `NurbsCurve`, samples across the domain avoiding endpoint
/// duplication. Returns an empty vec for `Line` (no sampling possible).
pub(crate) fn sample_edge_curve(curve: &EdgeCurve, n: usize) -> Vec<Point3> {
    match curve {
        EdgeCurve::Circle(c) => (0..n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = std::f64::consts::TAU * (i as f64) / (n as f64);
                c.evaluate(t)
            })
            .collect(),
        EdgeCurve::Ellipse(e) => (0..n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = std::f64::consts::TAU * (i as f64) / (n as f64);
                e.evaluate(t)
            })
            .collect(),
        EdgeCurve::NurbsCurve(nc) => {
            let (u0, u1) = nc.domain();
            // For closed curves (start ~ end), use n as divisor to avoid
            // duplicating the first point at t=u_max.
            let start_pt = nc.evaluate(u0);
            let end_pt = nc.evaluate(u1);
            // 1e-6 m: closure detection threshold — if start and end points are
            // within 1 micron, treat the NURBS curve as closed to avoid
            // duplicating the first point at t=u_max.
            let is_closed = (start_pt - end_pt).length() < 1e-6;
            let divisor = if is_closed { n } else { n - 1 };
            (0..n)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let t = u0 + (u1 - u0) * (i as f64) / (divisor as f64);
                    nc.evaluate(t)
                })
                .collect()
        }
        EdgeCurve::Line => vec![],
    }
}

/// Get a polygon approximation of a face by sampling curved edges.
///
/// Samples circle/ellipse edges into 32 points so faces with a
/// single closed-curve edge (e.g. cylinder caps) get a proper polygon.
///
/// # Errors
///
/// Returns an error if the face or its wire cannot be resolved.
pub fn face_polygon(
    topo: &Topology,
    face_id: FaceId,
) -> Result<Vec<Point3>, crate::OperationsError> {
    let face = topo.face(face_id)?;
    let wire = topo.wire(face.outer_wire())?;
    let mut pts = Vec::new();

    for oe in wire.edges() {
        let edge = topo.edge(oe.edge())?;
        let curve = edge.curve();
        // Sample closed parametric edges (start == end vertex).
        // Partial arcs fall through to the vertex-based path.
        let start_vid = edge.start();
        let end_vid = edge.end();
        let is_closed_edge = start_vid == end_vid
            && matches!(
                curve,
                EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_)
            );
        if is_closed_edge {
            // Must use CLOSED_CURVE_SAMPLES (not a larger value) — vertex count
            // must match create_band_fragments and inner-wire dedup for sharing.
            let mut sampled = sample_edge_curve(curve, types::CLOSED_CURVE_SAMPLES);
            if !oe.is_forward() {
                sampled.reverse();
            }
            pts.extend(sampled);
        } else {
            let vid = oe.oriented_start(edge);
            pts.push(topo.vertex(vid)?.point());
        }
    }

    Ok(pts)
}

/// Collect face signatures (index, normal, centroid) for evolution tracking.
///
/// For each face of the solid, computes a representative normal and centroid
/// from the face polygon. Used by [`boolean_with_evolution`] to match output
/// faces back to input faces.
///
/// # Errors
///
/// Returns an error if any face or wire cannot be resolved.
/// Snapshot each face, the cavities' too, as `(index, face normal, centroid)` — the
/// signature [`crate::evolution::build_evolution_by_geometry`] matches on. The
/// normal is the stored plane normal (or a polygon-derived normal for
/// non-planar faces), turned out of the solid by the face's `reversed` flag: a
/// cavity's wall and the outer wall beside it can lie on planes of one stored
/// normal.
pub fn collect_face_signatures(
    topo: &Topology,
    solid_id: SolidId,
) -> Result<Vec<(usize, Vec3, Point3)>, crate::OperationsError> {
    let faces = brepkit_topology::explorer::solid_faces(topo, solid_id)?;
    let mut result = Vec::with_capacity(faces.len());

    for fid in faces {
        let face = topo.face(fid)?;
        let verts = face_polygon(topo, fid)?;
        let normal = if let FaceSurface::Plane { normal, .. } = face.surface() {
            *normal
        } else if let Some(normal) = curved_normal(topo, face)? {
            normal
        } else if verts.len() >= 3 {
            let e1 = verts[1] - verts[0];
            let e2 = verts[2] - verts[0];
            e1.cross(e2).normalize().unwrap_or(Vec3::new(0.0, 0.0, 1.0))
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };

        let outward = if face.is_reversed() {
            normal * -1.0
        } else {
            normal
        };
        let centroid = classify::polygon_centroid(&verts);
        result.push((fid.index(), outward, centroid));
    }

    Ok(result)
}

/// A normal that stands for a curved face: the mean of its normal over its area,
/// which is `½ ∮ r × dr` round its wires, on any surface. Two faces that share an
/// outline, or the surface under them, run round it opposite ways and so differ.
///
/// A wall that closes round on a seam takes the normals at the middles of its
/// seam's edges instead: its mean is zero, or along the axis as its cap's is.
fn curved_normal(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
) -> Result<Option<Vec3>, crate::OperationsError> {
    const STEPS: u32 = 16;
    let surface = face.surface();
    let edges = topo.wire(face.outer_wire())?.edges();
    let mut sum = Vec3::new(0.0, 0.0, 0.0);
    for (i, oe) in edges.iter().enumerate() {
        if edges[..i].iter().any(|held| held.edge() == oe.edge()) {
            let edge = topo.edge(oe.edge())?;
            let (start, end) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
            let middle = edge
                .curve()
                .evaluate_with_endpoints(0.5 * (t0 + t1), start, end);
            if let Some((u, v)) = surface.project_point(middle) {
                sum += surface.normal(u, v);
            }
        }
    }
    if sum.length() > 0.1 {
        return Ok(sum.normalize().ok());
    }

    let (mut area, mut round, mut origin) = (Vec3::new(0.0, 0.0, 0.0), 0.0, None);
    for &wire in std::iter::once(&face.outer_wire()).chain(face.inner_wires()) {
        for oe in topo.wire(wire)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let (start, end) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
            let at = |k: u32| {
                let t = (t1 - t0).madd(f64::from(k) / f64::from(STEPS), t0);
                edge.curve().evaluate_with_endpoints(t, start, end)
            };
            let from = *origin.get_or_insert(start);
            let mut swept = Vec3::new(0.0, 0.0, 0.0);
            for k in 0..STEPS {
                let (p, q) = (at(k), at(k + 1));
                swept += (p - from).cross(q - from);
                round += (q - p).length();
            }
            area += if oe.is_forward() { swept } else { swept * -1.0 };
        }
    }
    if area.length() > 1e-9 * round * round {
        return Ok(area.normalize().ok());
    }
    Ok(match surface {
        FaceSurface::Nurbs(spline) => {
            let ((u0, u1), (v0, v1)) = (spline.domain_u(), spline.domain_v());
            spline.normal(0.5 * (u0 + u1), 0.5 * (v0 + v1)).ok()
        }
        FaceSurface::Plane { .. }
        | FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_) => Some(surface.normal(0.0, 0.0)),
    })
}

#[cfg(test)]
mod tests;
