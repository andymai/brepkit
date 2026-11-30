//! Deterministic work counters for complexity-regression guards.
//!
//! These count the *inner work* of the boolean hot paths that issue #987 found
//! to be O(N²) — so a test can assert the work grows sub-quadratically with
//! input size. Counting work (not wall-clock) makes the guard deterministic: a
//! reintroduced per-item full scan turns a linear count into a quadratic one,
//! which trips the bound with no timing flakiness.
//!
//! Five hot paths were fixed in #990; each has a counter here:
//!
//! | Counter | Hot path | Bounded shape with the fix in |
//! |---|---|---|
//! | `pave_vertex_probes` | PaveFiller endpoint→vertex snap | spatial hash → near-constant per query |
//! | `sd_poly_clips` | `detect_same_domain` polygon clip | bbox gate → ~0 clips |
//! | `ray_geom_builds` | classify sub-faces | ray-cast geometry built once per solid, not per sub-face |
//! | `face_split_probes` | face-splitter section/loop scans | grid index → near-constant candidates per query |
//! | `local_vertex_inserts` | `build_topology_face` vertex pool | layered lookup → only genuinely-new vertices materialized |
//!
//! The counters are gated behind the `perf-counters` feature. With the feature
//! off (every normal and release build) the `bump_*` calls are empty `#[inline]`
//! functions that compile to nothing, so the instrumented hot loops pay zero
//! cost. The scaling guard enables the feature only for its own test build.

#[cfg(feature = "perf-counters")]
use core::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "perf-counters")]
static PAVE_VERTEX_PROBES: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-counters")]
static SD_POLY_CLIPS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-counters")]
static RAY_GEOM_BUILDS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-counters")]
static FACE_SPLIT_PROBES: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-counters")]
static LOCAL_VERTEX_INSERTS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-counters")]
static SECTION_FIT_POINTS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-counters")]
static UNPROVED_PCURVES: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "perf-counters")]
thread_local! {
    // Kept per thread: the outline is drawn on the thread that runs the
    // boolean, so a test reads its own count while others run beside it.
    static OUTLINE_SAMPLES: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

/// Count one pave-vertex distance comparison (per candidate examined while
/// snapping an intersection endpoint to a coincident vertex). Crate-internal:
/// only `reset`/`snapshot` cross the crate boundary (for the scaling guard).
#[inline]
pub(crate) fn bump_pave_vertex_probe() {
    #[cfg(feature = "perf-counters")]
    PAVE_VERTEX_PROBES.fetch_add(1, Ordering::Relaxed);
}

/// Count one same-domain polygon-intersection clip (the expensive narrow-phase
/// in `planar_faces_overlap`). Crate-internal, like `bump_pave_vertex_probe`.
#[inline]
pub(crate) fn bump_sd_poly_clip() {
    #[cfg(feature = "perf-counters")]
    SD_POLY_CLIPS.fetch_add(1, Ordering::Relaxed);
}

/// Count one ray-cast geometry collection for a solid (`collect_face_geoms`).
/// This is the O(faces) build the classify loop now does *once* per argument
/// solid; rebuilding it per sub-face was the quadratic. A regression that
/// classifies via the per-call (uncached) path inside the sub-face loop bumps
/// this once per sub-face, so the count grows with the result's face count.
#[inline]
pub(crate) fn bump_ray_geom_build() {
    #[cfg(feature = "perf-counters")]
    RAY_GEOM_BUILDS.fetch_add(1, Ordering::Relaxed);
}

/// Count one unit of face-splitter candidate work — either an endpoint examined
/// by a per-section / per-loop grid query (the "is there a point near this edge"
/// scan), or a chord pair that survives the arrangement's bbox broad-phase and
/// runs the real crossing / T-junction test. Each broad-phase keeps its work
/// near-constant per query/edge; reverting either makes it O(sections²).
/// Crate-internal.
#[inline]
pub(crate) fn bump_face_split_probe() {
    #[cfg(feature = "perf-counters")]
    FACE_SPLIT_PROBES.fetch_add(1, Ordering::Relaxed);
}

/// Count one vertex materialized into a sub-face's local vertex map during
/// `build_topology_face`. The layered lookup resolves existing vertices by
/// reference from the shared seed/rank pools, so only genuinely-new vertices
/// land here — O(new vertices), linear in the result. Re-seeding the per-sub-face
/// map from the shared pools (the former clone) re-materializes pool-sized state
/// per sub-face → O(pool · sub-faces), quadratic. Crate-internal.
#[inline]
pub(crate) fn bump_local_vertex_insert() {
    #[cfg(feature = "perf-counters")]
    LOCAL_VERTEX_INSERTS.fetch_add(1, Ordering::Relaxed);
}

/// Count the points of each clipped run in the FF phase's sampled
/// plane-analytic path, whether a cone's exact conic arc or the NURBS
/// interpolation then builds the section. The sampled chain spans the
/// unbounded section conic; `clip_chain_to_pair_boxes` keeps only the runs
/// that can reach the face pair's AABB overlap, so a tangent graze keeps a
/// handful of points. Reverting the clip feeds the full ~512-point chain to
/// the dense O(n^3) solve per grazing pair: the baseplate fuse regression
/// (#1488). Crate-internal.
#[inline]
#[allow(clippy::used_underscore_binding)]
pub(crate) fn bump_section_fit_points(_n: u64) {
    #[cfg(feature = "perf-counters")]
    SECTION_FIT_POINTS.fetch_add(_n, Ordering::Relaxed);
}

/// Count one pcurve built with no proof that its image lies within the
/// tolerance of its edge: a fit through samples, a straight pcurve on a
/// B-spline surface, or an ellipse on a wall checked at samples.
/// Crate-internal.
#[inline]
pub(crate) fn bump_unproved_pcurve() {
    #[cfg(feature = "perf-counters")]
    UNPROVED_PCURVES.fetch_add(1, Ordering::Relaxed);
}

/// Count `n` curve points sampled to draw a cylinder's or cone's outline
/// before its sections are clipped to it, on this thread. Crate-internal.
#[inline]
#[allow(clippy::used_underscore_binding)]
pub(crate) fn bump_outline_samples(_n: u64) {
    #[cfg(feature = "perf-counters")]
    OUTLINE_SAMPLES.with(|count| count.set(count.get() + _n));
}

/// A snapshot of every work counter since the last [`reset`]. Only available
/// with `perf-counters`.
#[cfg(feature = "perf-counters")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PerfSnapshot {
    /// Pave-vertex coincidence-lookup candidate comparisons.
    pub pave_vertex_probes: u64,
    /// Same-domain polygon-intersection clips (the expensive narrow-phase).
    pub sd_poly_clips: u64,
    /// Ray-cast geometry collections (`collect_face_geoms` calls).
    pub ray_geom_builds: u64,
    /// Face-splitter candidate work: grid-query endpoints examined plus
    /// arrangement chord pairs that survive the bbox broad-phase.
    pub face_split_probes: u64,
    /// Sub-face-local vertex materializations in `build_topology_face`.
    pub local_vertex_inserts: u64,
    /// Points fed to section-curve NURBS interpolation in the FF phase.
    pub section_fit_points: u64,
    /// Pcurves built with no proof that their image lies within the
    /// tolerance of their edge.
    pub unproved_pcurves: u64,
    /// Curve points sampled on this thread to draw cylinders' and cones'
    /// outlines for the clip of their sections. Unlike the other counters,
    /// this one is per thread, and [`reset`] clears only this thread's.
    pub outline_samples: u64,
}

/// Reset all counters to zero. Only available with `perf-counters`.
#[cfg(feature = "perf-counters")]
pub fn reset() {
    PAVE_VERTEX_PROBES.store(0, Ordering::Relaxed);
    SD_POLY_CLIPS.store(0, Ordering::Relaxed);
    RAY_GEOM_BUILDS.store(0, Ordering::Relaxed);
    FACE_SPLIT_PROBES.store(0, Ordering::Relaxed);
    LOCAL_VERTEX_INSERTS.store(0, Ordering::Relaxed);
    SECTION_FIT_POINTS.store(0, Ordering::Relaxed);
    UNPROVED_PCURVES.store(0, Ordering::Relaxed);
    OUTLINE_SAMPLES.with(|count| count.set(0));
}

/// Every work counter since the last [`reset`]. Only available with
/// `perf-counters`.
#[cfg(feature = "perf-counters")]
#[must_use]
pub fn snapshot() -> PerfSnapshot {
    PerfSnapshot {
        pave_vertex_probes: PAVE_VERTEX_PROBES.load(Ordering::Relaxed),
        sd_poly_clips: SD_POLY_CLIPS.load(Ordering::Relaxed),
        ray_geom_builds: RAY_GEOM_BUILDS.load(Ordering::Relaxed),
        face_split_probes: FACE_SPLIT_PROBES.load(Ordering::Relaxed),
        local_vertex_inserts: LOCAL_VERTEX_INSERTS.load(Ordering::Relaxed),
        section_fit_points: SECTION_FIT_POINTS.load(Ordering::Relaxed),
        unproved_pcurves: UNPROVED_PCURVES.load(Ordering::Relaxed),
        outline_samples: OUTLINE_SAMPLES.with(core::cell::Cell::get),
    }
}

/// Wall-clock stage timing for the GFA pipeline: wraps a stage expression and,
/// when the `BK_GFA_TIME` env var is set, logs `GFA_TIME <label> <ms>` at
/// debug level. Native only — wasm32 has no monotonic clock (`Instant::now`
/// traps and poisons the kernel), so the wasm expansion is the bare body.
/// Whether `BK_GFA_TIME` is set, read once — the stages run per arrangement,
/// so the disabled path must not re-read the environment every call.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn gfa_time_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BK_GFA_TIME").is_ok())
}

#[cfg(not(target_arch = "wasm32"))]
macro_rules! gfa_time {
    ($label:expr, $body:expr) => {{
        if crate::perf::gfa_time_enabled() {
            let __t = std::time::Instant::now();
            let __r = $body;
            log::debug!(
                "GFA_TIME {:<20} {:8.1}ms",
                $label,
                __t.elapsed().as_secs_f64() * 1e3
            );
            __r
        } else {
            $body
        }
    }};
}
#[cfg(target_arch = "wasm32")]
macro_rules! gfa_time {
    ($label:expr, $body:expr) => {{ $body }};
}
pub(crate) use gfa_time;
