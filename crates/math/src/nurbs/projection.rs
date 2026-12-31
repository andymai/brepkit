//! Point projection onto NURBS curves and surfaces.
//!
//! Finds the closest point on a curve or surface to a given point in space.
//! Used for Boolean classification, snapping, distance queries, and
//! tessellation refinement.
//!
//! Algorithms follow NURBS Book A6.1–A6.6: subdivision for initial guess
//! followed by Newton–Raphson refinement.

use crate::MathError;
use crate::madd::Madd;
use crate::nurbs::curve::NurbsCurve;
use crate::nurbs::surface::NurbsSurface;
use crate::vec::{Point3, Vec3};

mod nearest;

/// Maximum Newton iterations before declaring convergence failure.
const MAX_ITERATIONS: usize = 50;

/// Halvings of a damped descent step before it counts as no step: enough to
/// shrink any step on a model of sane scale below its tolerance, and a bound
/// where no step can meet the tolerance at all.
const MAX_HALVINGS: usize = 64;

/// Number of grid subdivisions per direction for surface coarse search.
const SURFACE_GRID_SIZE: usize = 8;

// ---------------------------------------------------------------------------
// Public result types
// ---------------------------------------------------------------------------

/// Result of projecting a point onto a curve.
#[derive(Debug, Clone, Copy)]
pub struct CurveProjection {
    /// Parameter value at the closest point.
    pub parameter: f64,
    /// The closest point on the curve.
    pub point: Point3,
    /// Distance from the input point to the closest point.
    pub distance: f64,
}

/// Result of projecting a point onto a surface.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceProjection {
    /// Parameter value u at the closest point.
    pub u: f64,
    /// Parameter value v at the closest point.
    pub v: f64,
    /// The closest point on the surface.
    pub point: Point3,
    /// Distance from the input point to the closest point.
    pub distance: f64,
}

// ---------------------------------------------------------------------------
// Curve projection
// ---------------------------------------------------------------------------

/// Find the closest point on a NURBS curve to the given point.
///
/// Samples each Bezier segment (knot span) for initial guesses, then
/// Newton–Raphson refinement (NURBS Book A6.1 + A6.3–A6.4).
///
/// # Errors
///
/// None for a curve that constructed: the `Result` stays in the public
/// signature, which callers across the workspace match on.
#[allow(clippy::unnecessary_wraps)]
pub fn project_point_to_curve(
    curve: &NurbsCurve,
    point: Point3,
    tolerance: f64,
) -> Result<CurveProjection, MathError> {
    let u_min = curve.knots()[curve.degree()];

    let candidates = curve_coarse_search(curve, point);

    // Run Newton from each candidate and keep the globally closest result.
    let mut best_u = u_min;
    let mut best_pt = curve.evaluate(u_min);
    let mut best_dist = (best_pt - point).length();

    for (u_guess, lo, hi) in candidates {
        let (u_refined, pt_refined) = curve_newton_refine(curve, point, u_guess, lo, hi, tolerance);
        let dist = (pt_refined - point).length();
        if dist < best_dist {
            best_dist = dist;
            best_u = u_refined;
            best_pt = pt_refined;
        }
    }

    Ok(CurveProjection {
        parameter: best_u,
        point: best_pt,
        distance: best_dist,
    })
}

/// Coarse search: sample each knot span (each of the curve's Bezier
/// segments) to find multiple candidate parameter values for Newton
/// refinement. The spans are sampled on the curve itself: decomposing it
/// into segments first costs knot insertions, on every projection, for the
/// same points.
///
/// Returns the candidates with the span each came from, as
/// `(u, span_start, span_end)`. Newton runs inside its seed's span, where
/// the curve is one polynomial piece: at a corner (a knot of multiplicity
/// `p`) the other piece's derivatives would carry it away from the corner.
/// So the seeds are the closest sample of each of the closest spans (a
/// short span's crowded samples take one seed, not all of them, and a knot
/// ends one span and starts the next, so it can seed both) and the closest
/// local minima of the sampled distance along the curve (several basins in
/// one span). An interior span ends one step below its knot, since the
/// curve is read there by the next piece.
#[allow(clippy::cast_precision_loss)]
fn curve_coarse_search(curve: &NurbsCurve, point: Point3) -> Vec<(f64, f64, f64)> {
    type Span = (f64, f64, Vec<(f64, f64)>);
    const SEEDS: usize = 5;
    let knots = curve.knots();
    let p = curve.degree();
    let (lo, hi) = (knots[p], knots[knots.len() - p - 1]);

    // Each span's (start, end) and its (parameter, distance_sq) samples, in
    // order along the curve.
    let n_samples = (p + 1).max(5) * 2;
    // A span's piece lies in the box of its p + 1 control points (the convex
    // hull property, which holds while their weights are positive), so its
    // distance from that box bounds every point of it from below; a span
    // with a weight of zero or less can leave its box, and is never pruned.
    // Spans are sampled nearest box first, and a span whose box lies beyond
    // the closest sample so far cannot hold the closest point: on a fitted
    // curve of many spans, a point on or near it samples a few spans, not
    // all of them.
    let cps = curve.control_points();
    let box_dist_sq = |k: usize| -> f64 {
        let Some(first) = k.checked_sub(p) else {
            return 0.0;
        };
        let Some(pts) = cps.get(first..=k) else {
            return 0.0;
        };
        if curve
            .weights()
            .get(first..=k)
            .is_none_or(|ws| ws.iter().any(|&w| w <= 0.0))
        {
            return 0.0;
        }
        let axis = |f: fn(Point3) -> f64, q: f64| {
            let (mn, mx) = pts
                .iter()
                .map(|c| f(*c))
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                    (a.min(v), b.max(v))
                });
            (mn - q).max(0.0).max(q - mx)
        };
        let (dx, dy, dz) = (
            axis(Point3::x, point.x()),
            axis(Point3::y, point.y()),
            axis(Point3::z, point.z()),
        );
        dx.madd(dx, dy.madd(dy, dz * dz))
    };
    let mut order: Vec<(usize, f64)> = knots
        .windows(2)
        .enumerate()
        .filter(|(_, w)| w[1] > w[0] && w[0] >= lo && w[1] <= hi)
        .map(|(k, _)| (k, box_dist_sq(k)))
        .collect();
    order.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut best = f64::INFINITY;
    let mut sampled: Vec<(usize, Span)> = Vec::new();
    for (k, lower) in order {
        if lower > best {
            break;
        }
        let (u_start, u_end) = (knots[k], knots[k + 1]);
        let top = if u_end < hi { u_end.next_down() } else { u_end };
        let samples: Vec<(f64, f64)> = curve
            .span_samples(k, || {
                (0..=n_samples)
                    .map(|i| {
                        let t = i as f64 / n_samples as f64;
                        let u = t.madd(u_end - u_start, u_start).min(top);
                        (u, curve.evaluate(u))
                    })
                    .collect()
            })
            .iter()
            .map(|&(u, at)| (u, (at - point).length_squared()))
            .collect();
        best = samples.iter().map(|s| s.1).fold(best, f64::min);
        sampled.push((k, (u_start, top, samples)));
    }
    // Back in order along the curve, for the minima's neighbours below; a
    // span whose neighbour was not sampled reads its end as a minimum there.
    sampled.sort_by_key(|s| s.0);
    let adjacent = touching(knots, &sampled.iter().map(|s| s.0).collect::<Vec<_>>());
    let spans: Vec<Span> = sampled.into_iter().map(|s| s.1).collect();

    let closest = |samples: &[(f64, f64)]| {
        samples
            .iter()
            .copied()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0.0, f64::INFINITY))
    };
    let mut nearest: Vec<(f64, f64, f64, f64)> = spans
        .iter()
        .map(|(u_start, top, samples)| {
            let (u, d) = closest(samples);
            (d, u, *u_start, *top)
        })
        .collect();
    nearest.sort_by(|a, b| a.0.total_cmp(&b.0));
    nearest.truncate(SEEDS);

    // A sample's neighbours along the curve; a span's end sample is the
    // next span's start, so it looks past it. A run of equal minima counts
    // once.
    let mut minima: Vec<(f64, f64, f64, f64)> = Vec::new();
    for (s, (u_start, top, samples)) in spans.iter().enumerate() {
        let last = samples.len() - 1;
        let mut in_run = false;
        for (i, &(u, d)) in samples.iter().enumerate() {
            let prev = if i > 0 {
                Some(samples[i - 1].1)
            } else {
                s.checked_sub(1).filter(|_| adjacent[s]).map(|r| {
                    let before = &spans[r].2;
                    before[before.len() - 2].1
                })
            };
            let next = if i < last {
                Some(samples[i + 1].1)
            } else {
                spans
                    .get(s + 1)
                    .filter(|_| adjacent.get(s + 1).copied().unwrap_or(false))
                    .map(|after| after.2[1].1)
            };
            let minimum = prev.is_none_or(|q| d <= q) && next.is_none_or(|q| d <= q);
            if minimum && !in_run {
                minima.push((d, u, *u_start, *top));
            }
            in_run = minimum;
        }
    }
    minima.sort_by(|a, b| a.0.total_cmp(&b.0));
    minima.truncate(SEEDS);

    let mut seeds: Vec<(f64, f64, f64)> = Vec::new();
    for (_, u, u_start, top) in nearest.into_iter().chain(minima) {
        if !seeds
            .iter()
            .any(|s| s.0.to_bits() == u.to_bits() && s.1.to_bits() == u_start.to_bits())
        {
            seeds.push((u, u_start, top));
        }
    }
    seeds
}

/// Whether each of the knot windows `spans` (indices, in order along the
/// curve) starts where the one before it ends. A window of repeated knots
/// between two spans is empty and the two still touch; a span left out
/// between them parts them.
fn touching(knots: &[f64], spans: &[usize]) -> Vec<bool> {
    spans
        .iter()
        .enumerate()
        .map(|(i, &k)| i > 0 && knots[spans[i - 1] + 1].total_cmp(&knots[k]).is_eq())
        .collect()
}

/// Newton–Raphson refinement for curve point projection.
///
/// Finds parameter u in `[u_min, u_max]` that minimizes ||C(u) - P||
/// starting from `u_init`, and returns the closest point it evaluated.
/// Each step starts from the closest iterate so far, and a step that lands
/// farther is halved back toward it (a backtracking line search): a plain
/// Newton step can overshoot the minimum, clamp to the interval's end and
/// cycle there.
#[allow(clippy::suspicious_operation_groupings)]
fn curve_newton_refine(
    curve: &NurbsCurve,
    point: Point3,
    u_init: f64,
    u_min: f64,
    u_max: f64,
    tolerance: f64,
) -> (f64, Point3) {
    let tol_sq = tolerance * tolerance;
    let mut u = u_init;
    let mut best: Option<(f64, Point3, f64)> = None;

    for _ in 0..MAX_ITERATIONS {
        let ders = curve.derivatives(u, 2);
        let c_pt = Point3::new(ders[0].x(), ders[0].y(), ders[0].z());
        let c_prime = ders[1]; // C'(u)
        let c_double_prime = ders[2]; // C''(u)
        let diff = c_pt - point; // C(u) - P

        let dist_sq = diff.length_squared();

        if let Some((best_u, _, best_dist_sq)) = best
            && dist_sq >= best_dist_sq
        {
            if (u - best_u).abs() < tolerance * (1.0 + best_u.abs()) {
                break;
            }
            u = 0.5 * (u + best_u);
            continue;
        }
        best = Some((u, c_pt, dist_sq));

        // Convergence check 1: point coincidence.
        if dist_sq < tol_sq {
            break;
        }

        // f(u) = C'(u) · (C(u) - P)
        let f_val = c_prime.dot(diff);

        // Convergence check 2: zero cosine (perpendicularity).
        // cos²(angle) = (C'·diff)² / (|C'|² · |diff|²) < tol²
        let c_prime_len_sq = c_prime.length_squared();
        if c_prime_len_sq > 1e-30 && dist_sq > tol_sq {
            let cos_sq = (f_val * f_val) / (c_prime_len_sq * dist_sq);
            if cos_sq < tol_sq {
                break;
            }
        }

        // f'(u) = C''(u) · (C(u) - P) + |C'(u)|². Where it is not positive
        // the Newton step climbs toward a farthest point, and the
        // Gauss-Newton step (|C'(u)|² alone) descends instead.
        let mut f_prime = c_double_prime.dot(diff) + c_prime_len_sq;
        if f_prime <= 0.0 {
            f_prime = c_prime_len_sq;
        }

        // Guard against zero denominator.
        if f_prime.abs() < 1e-30 {
            break;
        }

        let delta_u = f_val / f_prime;
        let u_new = (u - delta_u).clamp(u_min, u_max);

        // Guard NaN.
        if u_new.is_nan() {
            break;
        }

        // Convergence check 3: parameter step negligible.
        if (u_new - u).abs() < tolerance * (1.0 + u.abs()) {
            let pt = curve.evaluate(u_new);
            let d_sq = (pt - point).length_squared();
            if d_sq < dist_sq {
                best = Some((u_new, pt, d_sq));
            }
            break;
        }

        u = u_new;
    }

    best.map_or_else(|| (u_init, curve.evaluate(u_init)), |b| (b.0, b.1))
}

// ---------------------------------------------------------------------------
// Surface projection
// ---------------------------------------------------------------------------

/// Find the closest point on a NURBS surface to the given point.
///
/// Uses grid evaluation for initial guess, then 2D Newton–Raphson
/// refinement (NURBS Book A6.2 + A6.5–A6.6). A result farther than
/// `tolerance` is then proved nearest, or a nearer point found, on the
/// surface's knot-span patches in Bezier form: no point of the surface is
/// nearer than the result by more than `tolerance`, or than a share of
/// `1e-12` of the largest coordinate of the point and the control points,
/// below which rounding decides. A surface with a weight that is not
/// positive gets the Newton result.
///
/// # Errors
///
/// Returns [`MathError::ConvergenceFailure`] if Newton iteration does not
/// converge within the maximum number of iterations and the surface has a
/// weight that is not positive, and where the proof does not settle within
/// 512 halvings: two nearest points closer than its slack can need more,
/// and so can a knot span whose weights differ by a factor of more than
/// `1e100`.
pub fn project_point_to_surface(
    surface: &NurbsSurface,
    point: Point3,
    tolerance: f64,
) -> Result<SurfaceProjection, MathError> {
    let (found, settled) = nearest_found(surface, point, tolerance)?;
    if settled {
        Ok(found)
    } else {
        Err(MathError::ConvergenceFailure {
            iterations: nearest::MOST_HALVINGS,
        })
    }
}

/// The nearest point to `point` that [`project_point_to_surface`] finds, and
/// whether it is proved so. Where a surface folds over, and stands still
/// along one direction at the fold's end, the proof may not settle there,
/// though the point found is as near as makes no matter.
pub(crate) fn nearest_found(
    surface: &NurbsSurface,
    point: Point3,
    tolerance: f64,
) -> Result<(SurfaceProjection, bool), MathError> {
    let seeded = project_from_coarse_grid(surface, point, tolerance);
    if tolerance.is_nan()
        || tolerance <= 0.0
        || ![point.x(), point.y(), point.z()]
            .iter()
            .all(|c| c.is_finite())
        || seeded.as_ref().is_ok_and(|p| p.distance <= tolerance)
    {
        return seeded.map(|found| (found, true));
    }
    let Some(index) = surface.span_index() else {
        return seeded.map(|found| (found, true));
    };
    let start = match seeded {
        Ok(found) if found.distance.is_finite() => found,
        _ => {
            let (u_min, u_max) = surface.domain_u();
            let (v_min, v_max) = surface.domain_v();
            surface_descend(
                surface,
                point,
                surface_coarse_search(surface, point).0,
                [u_min, u_max, v_min, v_max],
                (surface.is_periodic_u(), surface.is_periodic_v()),
                tolerance,
            )
        }
    };
    if !start.distance.is_finite() {
        return Err(MathError::ConvergenceFailure {
            iterations: MAX_ITERATIONS,
        });
    }
    Ok(nearest::nearest(surface, index, point, tolerance, start))
}

/// A distance from `point` to `surface` that no point of the surface is
/// nearer than.
///
/// It is the distance [`project_point_to_surface`] finds, less the slack of
/// its proof. `None` where the projection is not proved: the surface has no
/// index of its spans, or the point is not finite.
///
/// # Errors
///
/// As [`project_point_to_surface`].
pub fn distance_to_surface_at_least(
    surface: &NurbsSurface,
    point: Point3,
    tolerance: f64,
) -> Result<Option<f64>, MathError> {
    if surface.span_index().is_none()
        || tolerance.is_nan()
        || tolerance <= 0.0
        || ![point.x(), point.y(), point.z()]
            .iter()
            .all(|c| c.is_finite())
    {
        return Ok(None);
    }
    let found = project_point_to_surface(surface, point, tolerance)?;
    if found.distance <= tolerance {
        return Ok(Some(0.0));
    }
    Ok(Some(
        (found.distance - nearest::slack(surface, point, tolerance)).max(0.0),
    ))
}

/// Find the point of a NURBS surface nearest a point known to lie on it or
/// close beside it: [`project_point_to_surface`], which proves its result
/// nearest wherever the point is.
///
/// # Errors
///
/// As [`project_point_to_surface`].
#[deprecated(note = "use project_point_to_surface, which proves its result nearest")]
pub fn project_point_near_surface(
    surface: &NurbsSurface,
    point: Point3,
    tolerance: f64,
) -> Result<SurfaceProjection, MathError> {
    project_point_to_surface(surface, point, tolerance)
}

/// Project `point` onto `surface` by Newton from `(u, v)`, for a point
/// known to lie near the surface there.
///
/// # Errors
///
/// Returns an error if Newton does not converge.
pub fn project_point_to_surface_from(
    surface: &NurbsSurface,
    point: Point3,
    (u, v): (f64, f64),
    tolerance: f64,
) -> Result<SurfaceProjection, MathError> {
    let (u_min, u_max) = surface.domain_u();
    let (v_min, v_max) = surface.domain_v();
    let wraps = surface.is_periodic_u() || surface.is_periodic_v();
    let (u, v, pt) = surface_newton_refine(
        surface, point, u, v, u_min, u_max, v_min, v_max, tolerance, wraps,
    )?;
    Ok(SurfaceProjection {
        u,
        v,
        point: pt,
        distance: (pt - point).length(),
    })
}

fn project_from_coarse_grid(
    surface: &NurbsSurface,
    point: Point3,
    tolerance: f64,
) -> Result<SurfaceProjection, MathError> {
    let knots_u = surface.knots_u();
    let knots_v = surface.knots_v();
    let pu = surface.degree_u();
    let pv = surface.degree_v();
    let u_min = knots_u[pu];
    let u_max = knots_u[knots_u.len() - pu - 1];
    let v_min = knots_v[pv];
    let v_max = knots_v[knots_v.len() - pv - 1];

    // Wrapping lets Newton cross a closed direction's seam from a seed on
    // the far copy of it; where the seam has a kink it can bounce across
    // without converging, so a failed wrapped solve retries clamped.
    let wraps = surface.is_periodic_u() || surface.is_periodic_v();
    let refine = |(u_guess, v_guess): (f64, f64)| {
        let (u, v, pt) = surface_newton_refine(
            surface, point, u_guess, v_guess, u_min, u_max, v_min, v_max, tolerance, wraps,
        )
        .or_else(|err| {
            if wraps {
                surface_newton_refine(
                    surface, point, u_guess, v_guess, u_min, u_max, v_min, v_max, tolerance, false,
                )
            } else {
                Err(err)
            }
        })?;
        Ok(SurfaceProjection {
            u,
            v,
            point: pt,
            distance: (pt - point).length(),
        })
    };
    let (seed, beside_pole) = surface_coarse_search(surface, point);
    let found = refine(seed);
    match (found, beside_pole.map(refine)) {
        (Ok(a), Some(Ok(b))) => Ok(if b.distance < a.distance { b } else { a }),
        (Err(_), Some(Ok(b))) => Ok(b),
        (found, _) => found,
    }
}

/// Coarse search: evaluate surface on a uniform grid and find the closest
/// grid point.
///
/// Every grid point on a pole's row (or column) is the same point, so which
/// of them comes nearest is down to rounding, and from a pole Newton cannot
/// turn toward the point (the partial along the pole's row vanishes there).
/// When the nearest point lies on such a row, the nearest point of the row
/// beside it gives a second seed, for whichever refines nearer.
#[allow(clippy::cast_precision_loss)]
fn surface_coarse_search(
    surface: &NurbsSurface,
    point: Point3,
) -> ((f64, f64), Option<(f64, f64)>) {
    let n = SURFACE_GRID_SIZE;
    let CoarseGrid {
        us,
        vs,
        grid,
        extent,
    } = surface.coarse_grid();
    let extent = *extent;
    let dist_sq = |i: usize, j: usize| (grid[i][j] - point).length_squared();

    let (mut best_i, mut best_j) = (0, 0);
    for i in 0..=n {
        for j in 0..=n {
            if dist_sq(i, j) < dist_sq(best_i, best_j) {
                (best_i, best_j) = (i, j);
            }
        }
    }

    let one_point = |pts: &mut dyn Iterator<Item = Point3>| {
        let mut pts = pts.peekable();
        let first = pts.peek().copied();
        first.is_some_and(|f| pts.all(|p| (p - f).length() <= 1e-9 * extent))
    };
    let beside = |k: usize| match k {
        0 => Some(1),
        k if k == n => n.checked_sub(1),
        _ => None,
    };
    let beside_pole = if one_point(&mut grid[best_i].iter().copied())
        && let Some(inner) = beside(best_i)
        && let Some(j) = (0..=n).min_by(|&a, &b| dist_sq(inner, a).total_cmp(&dist_sq(inner, b)))
    {
        Some((us[best_i], vs[j]))
    } else if one_point(&mut grid.iter().map(|row| row[best_j]))
        && let Some(inner) = beside(best_j)
        && let Some(i) = (0..=n).min_by(|&a, &b| dist_sq(a, inner).total_cmp(&dist_sq(b, inner)))
    {
        Some((us[i], vs[best_j]))
    } else {
        None
    };

    ((us[best_i], vs[best_j]), beside_pole)
}

/// A surface's points at `SURFACE_GRID_SIZE` even steps of each parameter,
/// which every projection onto it seeds from, and how far they spread from
/// the first. A surface is never changed once made, so it keeps its grid.
#[derive(Debug)]
pub(crate) struct CoarseGrid {
    us: Vec<f64>,
    vs: Vec<f64>,
    grid: Vec<Vec<Point3>>,
    extent: f64,
}

impl CoarseGrid {
    pub(crate) fn new(surface: &NurbsSurface) -> Self {
        let knots_u = surface.knots_u();
        let knots_v = surface.knots_v();
        let pu = surface.degree_u();
        let pv = surface.degree_v();
        let u_min = knots_u[pu];
        let u_max = knots_u[knots_u.len() - pu - 1];
        let v_min = knots_v[pv];
        let v_max = knots_v[knots_v.len() - pv - 1];

        let n = SURFACE_GRID_SIZE;
        let us: Vec<f64> = (0..=n)
            .map(|i| (i as f64 / n as f64).madd(u_max - u_min, u_min))
            .collect();
        let vs: Vec<f64> = (0..=n)
            .map(|j| (j as f64 / n as f64).madd(v_max - v_min, v_min))
            .collect();
        let grid: Vec<Vec<Point3>> = us
            .iter()
            .map(|&u| vs.iter().map(|&v| surface.evaluate(u, v)).collect())
            .collect();
        let extent = grid
            .iter()
            .flatten()
            .fold(0.0_f64, |m, p| m.max((*p - grid[0][0]).length()));
        Self {
            us,
            vs,
            grid,
            extent,
        }
    }
}

/// 2D Newton–Raphson refinement for surface point projection.
///
/// Solves the 2×2 system at each step to find the (u, v) that minimizes
/// ||S(u,v) - P||.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
#[allow(clippy::suspicious_operation_groupings)]
fn surface_newton_refine(
    surface: &NurbsSurface,
    point: Point3,
    u_init: f64,
    v_init: f64,
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
    tolerance: f64,
    wrap_closed: bool,
) -> Result<(f64, f64, Point3), MathError> {
    let mut u = u_init;
    let mut v = v_init;
    let (closed_u, closed_v) = (
        wrap_closed && surface.is_periodic_u(),
        wrap_closed && surface.is_periodic_v(),
    );

    for _ in 0..MAX_ITERATIONS {
        let (s, deriv_u, deriv_v) = surface.first_derivatives(u, v); // S, ∂S/∂u, ∂S/∂v
        let s_pt = Point3::new(s.x(), s.y(), s.z());
        let r = s_pt - point; // S(u,v) - P

        // Convergence check 1: point coincidence.
        let dist = r.length();
        if dist < tolerance {
            return Ok((u, v, s_pt));
        }

        // Convergence check 2: zero cosine in both directions.
        let du_len = deriv_u.length();
        let dv_len = deriv_v.length();
        let dot_du_r = deriv_u.dot(r);
        let dot_dv_r = deriv_v.dot(r);
        if du_len > 0.0 && dv_len > 0.0 {
            let cos_u = dot_du_r.abs() / (du_len * dist);
            let cos_v = dot_dv_r.abs() / (dv_len * dist);
            if cos_u < tolerance && cos_v < tolerance {
                return Ok((u, v, s_pt));
            }
        }

        let Some((delta_u, delta_v)) = gauss_newton_step(deriv_u, deriv_v, dot_du_r, dot_dv_r)
        else {
            return Ok((u, v, s_pt));
        };

        let (u_new, step_u) = advance_param(u, delta_u, u_min, u_max, closed_u);
        let (v_new, step_v) = advance_param(v, delta_v, v_min, v_max, closed_v);

        // Convergence check 3: parameter step negligible.
        let step = (deriv_u * step_u + deriv_v * step_v).length();
        if step < tolerance {
            // Where a partial vanishes along a whole iso-line (the curves
            // across it stand still there), the distance has a critical
            // point that is not its least: no Newton step leaves it, though
            // a short step off the line comes nearer, and Newton carries on
            // from there. Elsewhere a negligible step is the answer, a
            // clamped one included.
            if dist > tolerance
                && du_len.min(dv_len) <= 1e-9 * du_len.max(dv_len)
                && let Some((u_near, v_near)) = nearer_beside(
                    surface,
                    point,
                    (u, v),
                    [u_min, u_max, v_min, v_max],
                    (closed_u, closed_v),
                )
            {
                u = u_near;
                v = v_near;
                continue;
            }
            let pt = surface.evaluate(u_new, v_new);
            return Ok((u_new, v_new, pt));
        }

        u = u_new;
        v = v_new;
    }

    Err(MathError::ConvergenceFailure {
        iterations: MAX_ITERATIONS,
    })
}

/// The nearest to `point` of the parameters a thousandth of the domain along
/// u or v from `(u, v)`, if it is nearer than `(u, v)` itself. A step the
/// domain's end clamps to nothing is no candidate, and every distance is
/// read by one evaluator, so rounding alone never counts as coming nearer.
fn nearer_beside(
    surface: &NurbsSurface,
    point: Point3,
    (u, v): (f64, f64),
    [u_min, u_max, v_min, v_max]: [f64; 4],
    (closed_u, closed_v): (bool, bool),
) -> Option<(f64, f64)> {
    let here = (surface.evaluate(u, v) - point).length();
    let (h_u, h_v) = (1e-3 * (u_max - u_min), 1e-3 * (v_max - v_min));
    let along_u = |h: f64| {
        let (next, step) = advance_param(u, h, u_min, u_max, closed_u);
        ((next, v), step)
    };
    let along_v = |h: f64| {
        let (next, step) = advance_param(v, h, v_min, v_max, closed_v);
        ((u, next), step)
    };
    [along_u(h_u), along_u(-h_u), along_v(h_v), along_v(-h_v)]
        .into_iter()
        .filter(|&(_, step)| step != 0.0)
        .map(|((a, b), _)| ((a, b), (surface.evaluate(a, b) - point).length()))
        .filter(|&(_, d)| d < here)
        .min_by(|x, y| x.1.total_cmp(&y.1))
        .map(|(uv, _)| uv)
}

/// Along a closed direction the step wraps across the seam instead of
/// stopping at the domain end: a seed on the far copy of the seam (the
/// coarse grid samples both ends) must still reach a point just short of
/// it. Returns the new parameter and the step taken to it.
fn advance_param(x: f64, delta: f64, lo: f64, hi: f64, closed: bool) -> (f64, f64) {
    if closed && hi > lo {
        (lo + (x + delta - lo).rem_euclid(hi - lo), delta)
    } else {
        let next = (x + delta).clamp(lo, hi);
        (next, next - x)
    }
}

/// The Gauss–Newton step toward the foot of the normal, from the partials
/// and their dot products with `S - P`, or `None` where both partials
/// vanish and there is no step to take.
#[allow(clippy::similar_names)]
fn gauss_newton_step(
    deriv_u: Vec3,
    deriv_v: Vec3,
    dot_du_r: f64,
    dot_dv_r: f64,
) -> Option<(f64, f64)> {
    // J = [S_u · S_u,  S_u · S_v]
    //     [S_v · S_u,  S_v · S_v]
    let j00 = deriv_u.dot(deriv_u);
    let j01 = deriv_u.dot(deriv_v);
    let j11 = deriv_v.dot(deriv_v);
    let rhs0 = -dot_du_r;
    let rhs1 = -dot_dv_r;

    // Use a relative threshold so the singularity test stays meaningful
    // near surface poles / cone apex where both derivatives shrink to zero.
    let det = j00.madd(j11, -(j01 * j01));
    if det.abs() < (j00 + j11).max(1e-30) * 1e-12 {
        // Near-singular: Tikhonov (Levenberg–Marquardt) regularisation
        // biases the step toward zero rather than blowing up near poles
        // and apices.
        let lambda = (j00 + j11).max(1e-10) * 1e-4;
        let j00r = j00 + lambda;
        let j11r = j11 + lambda;
        let det_r = j00r.madd(j11r, -(j01 * j01));
        if det_r.abs() < 1e-30 {
            if j00 > j11 {
                Some((rhs0 / j00.max(1e-30), 0.0))
            } else if j11 > 1e-30 {
                Some((0.0, rhs1 / j11.max(1e-30)))
            } else {
                None
            }
        } else {
            Some((
                rhs0.madd(j11r, -(rhs1 * j01)) / det_r,
                j00r.madd(rhs1, -(j01 * rhs0)) / det_r,
            ))
        }
    } else {
        Some((
            rhs0.madd(j11, -(rhs1 * j01)) / det,
            j00.madd(rhs1, -(j01 * rhs0)) / det,
        ))
    }
}

/// Gauss–Newton from `seed`, halving any step that does not bring the
/// point nearer: it settles where the undamped iteration can circle a
/// valley, and never ends farther than it began.
#[allow(clippy::similar_names)]
fn surface_descend(
    surface: &NurbsSurface,
    point: Point3,
    seed: (f64, f64),
    [u_min, u_max, v_min, v_max]: [f64; 4],
    (closed_u, closed_v): (bool, bool),
    tolerance: f64,
) -> SurfaceProjection {
    let (mut u, mut v) = seed;
    let mut at = surface.evaluate(u, v);
    let mut dist = (at - point).length();
    for _ in 0..MAX_ITERATIONS {
        if dist < tolerance {
            break;
        }
        let (_, deriv_u, deriv_v) = surface.first_derivatives(u, v);
        let r = at - point;
        let (dot_du_r, dot_dv_r) = (deriv_u.dot(r), deriv_v.dot(r));
        let (du_len, dv_len) = (deriv_u.length(), deriv_v.length());
        if du_len > 0.0
            && dv_len > 0.0
            && dot_du_r.abs() < tolerance * du_len * dist
            && dot_dv_r.abs() < tolerance * dv_len * dist
        {
            break;
        }
        let Some((delta_u, delta_v)) = gauss_newton_step(deriv_u, deriv_v, dot_du_r, dot_dv_r)
        else {
            break;
        };
        let mut moved = false;
        let mut scale = 1.0;
        for _ in 0..MAX_HALVINGS {
            let (u_new, step_u) = advance_param(u, scale * delta_u, u_min, u_max, closed_u);
            let (v_new, step_v) = advance_param(v, scale * delta_v, v_min, v_max, closed_v);
            if (deriv_u * step_u + deriv_v * step_v).length() < tolerance {
                break;
            }
            let next = surface.evaluate(u_new, v_new);
            let d = (next - point).length();
            if d < dist {
                (u, v, at, dist) = (u_new, v_new, next, d);
                moved = true;
                break;
            }
            scale *= 0.5;
        }
        if !moved {
            break;
        }
    }
    SurfaceProjection {
        u,
        v,
        point: at,
        distance: dist,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::vec::Vec3;

    const TOL: f64 = 1e-8;

    /// A strip ruled along u over a plane cubic that runs out, back and out
    /// again while it rises. Near each end the curve runs fast, so the seed
    /// grid steps over the valley of a point there, and the nearest grid
    /// point is on the middle of the curve.
    fn strip_that_bends_back(length: f64) -> NurbsSurface {
        strip_of(length, 2.0, 1)
    }

    /// The strip, `rise` high, in `spans` equal knot spans along its length.
    fn strip_of(length: f64, rise: f64, spans: usize) -> NurbsSurface {
        let (xs, zs) = ([0.0, 12.65, -6.65, 6.0], [0.0, 0.0, rise, rise]);
        #[allow(clippy::cast_precision_loss)]
        let at = |i: usize| i as f64 / spans as f64;
        let net: Vec<Vec<Point3>> = (0..=spans)
            .map(|i| {
                (0..4)
                    .map(|k| Point3::new(xs[k], length * at(i), zs[k]))
                    .collect()
            })
            .collect();
        let mut knots_u = vec![0.0];
        knots_u.extend((0..=spans).map(at));
        knots_u.push(1.0);
        NurbsSurface::new(
            1,
            3,
            knots_u,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            net,
            vec![vec![1.0; 4]; spans + 1],
        )
        .expect("a strip")
    }

    /// A strip 0.02 high runs back under itself that near, so a point 0.001
    /// off one part of it is not far from the next part. The nearest point
    /// is then no farther than the best of a dense set of samples.
    #[test]
    fn a_point_beside_a_strip_that_runs_close_under_itself_gets_its_nearest_point() {
        let strip = strip_of(10.0, 0.02, 1);
        let samples: Vec<Point3> = (0..=40_000)
            .map(|k| strip.evaluate(0.5, f64::from(k) / 40_000.0))
            .collect();
        for k in 1..100 {
            let v = f64::from(k) / 100.0;
            let foot = strip.evaluate(0.5, v);
            let normal = strip.normal(0.5, v).expect("a normal");
            for side in [1.0, -1.0] {
                let point = foot + normal * (side * 1e-3);
                let sampled = samples
                    .iter()
                    .map(|s| (*s - point).length())
                    .fold(f64::INFINITY, f64::min);
                let found = project_point_to_surface(&strip, point, 1e-9).expect("a projection");
                assert!(
                    found.distance <= sampled + 1e-9,
                    "v = {v}, side {side}: {} away, a sample is {sampled} away",
                    found.distance
                );
            }
        }
    }

    /// The patches a proof starts from do not use up its halvings: a strip
    /// in 2,048 spans still gets its parts halved.
    #[test]
    fn a_point_on_a_strip_of_many_spans_projects_to_itself() {
        let strip = strip_of(10.0, 2.0, 2048);
        for k in 0..=50 {
            let v = f64::from(k) / 50.0;
            let point = strip.evaluate(0.4003, v);
            let found = project_point_to_surface(&strip, point, 1e-9).expect("a projection");
            assert!(found.distance < 1e-7, "v = {v}: {} away", found.distance);
        }
    }

    /// Also for a strip 20,000 long: the size of the surface along its
    /// rulings says nothing about how near its bends come.
    #[test]
    fn a_point_on_a_strip_that_bends_back_projects_to_itself() {
        for length in [10.0, 20_000.0] {
            let strip = strip_that_bends_back(length);
            let mut strayed = 0;
            for u in [0.0, 0.3, 1.0] {
                for k in 0..=200 {
                    let v = f64::from(k) / 200.0;
                    let point = strip.evaluate(u, v);
                    let seeded = project_from_coarse_grid(&strip, point, 1e-9);
                    if seeded.is_ok_and(|s| s.distance > 1e-3) {
                        strayed += 1;
                    }
                    let found =
                        project_point_to_surface(&strip, point, 1e-9).expect("a projection");
                    assert!(
                        found.distance < 1e-7,
                        "length {length}, v = {v}: {} away",
                        found.distance
                    );
                    assert!(
                        (found.u - u).abs() < 1e-6 && (found.v - v).abs() < 1e-6,
                        "length {length}, v = {v}: found ({}, {})",
                        found.u,
                        found.v
                    );
                }
            }
            // Newton from the seed grid is what strays here; if it stops,
            // this test no longer shows that the proof is needed.
            assert!(strayed > 0, "length {length}: Newton found every point");
        }
    }

    /// A point a little off the surface, as a boundary point of a face from
    /// a file can be, gets the foot of its normal.
    #[test]
    fn a_point_just_off_a_strip_that_bends_back_projects_to_its_foot() {
        let strip = strip_that_bends_back(10.0);
        for off in [1e-7, 1e-5, 1e-3] {
            for k in 1..200 {
                let v = f64::from(k) / 200.0;
                let foot = strip.evaluate(0.4, v);
                let normal = strip.normal(0.4, v).expect("a normal");
                let found = project_point_to_surface(&strip, foot + normal * off, 1e-9)
                    .expect("a projection");
                assert!(
                    (found.distance - off).abs() < 1e-9 && (found.v - v).abs() < 1e-5,
                    "off {off}, v = {v}: {} away at v = {}",
                    found.distance,
                    found.v
                );
            }
        }
    }

    /// Whether each of `points` projects onto `surface` no farther than the
    /// nearest of an `n_u` by `n_v` grid of its points, which the nearest
    /// point is no farther than.
    #[allow(clippy::cast_precision_loss)]
    fn assert_nearest(
        name: &str,
        surface: &NurbsSurface,
        points: &[Point3],
        (n_u, n_v): (usize, usize),
    ) {
        let (u0, u1) = surface.domain_u();
        let (v0, v1) = surface.domain_v();
        let samples: Vec<Point3> = (0..=n_u)
            .flat_map(|i| (0..=n_v).map(move |j| (i, j)))
            .map(|(i, j)| {
                surface.evaluate(
                    u0 + (u1 - u0) * i as f64 / n_u as f64,
                    v0 + (v1 - v0) * j as f64 / n_v as f64,
                )
            })
            .collect();
        for point in points {
            let sampled = samples
                .iter()
                .map(|s| (*s - *point).length())
                .fold(f64::INFINITY, f64::min);
            let found = project_point_to_surface(surface, *point, 1e-9).expect("a projection");
            assert!(
                found.distance <= sampled + 1e-9,
                "{name}, {point:?}: {} away at ({}, {}), a sample is {sampled} away",
                found.distance,
                found.u,
                found.v
            );
            let at = surface.evaluate(found.u, found.v);
            assert!(
                ((at - *point).length() - found.distance).abs() < 1e-9,
                "{name}, {point:?}: the distance is not that of its parameters"
            );
        }
    }

    /// Points on, near and far from a strip that bends back, a lune of a
    /// ball (rational, with a pole at each end), a wall of 117 spans and a
    /// strip that runs close under itself, and points on the axis of the
    /// lune, where each pole is the nearest point or a whole circle is.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn points_round_a_surface_get_their_nearest_points() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut unit = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let surfaces = [
            ("bends back", strip_that_bends_back(10.0), (40, 400)),
            ("runs close under", strip_of(10.0, 0.02, 1), (40, 400)),
            ("lune", ball_lune(1, 1.0), (200, 200)),
            ("wall", wavy_ring(), (1200, 40)),
        ];
        for (name, surface, grid) in &surfaces {
            let (u0, u1) = surface.domain_u();
            let (v0, v1) = surface.domain_v();
            let mut points = Vec::new();
            for off in [0.0, 1e-6, 1e-3, 0.3, 3.0, 30.0] {
                for _ in 0..12 {
                    let (u, v) = (u0 + (u1 - u0) * unit(), v0 + (v1 - v0) * unit());
                    let normal = surface.normal(u, v).unwrap_or(Vec3::new(0.0, 0.0, 1.0));
                    points.push(surface.evaluate(u, v) + normal * (off * (2.0 * unit() - 1.0)));
                }
            }
            assert_nearest(name, surface, &points, *grid);
        }
        let axis: Vec<Point3> = [-20.0, -9.0, -7.6, -7.0, -3.0, 0.0, 3.0, 7.0, 7.6, 9.0, 20.0]
            .iter()
            .map(|&z| Point3::new(0.0, 0.0, z))
            .collect();
        assert_nearest("lune axis", &surfaces[2].1, &axis, (200, 200));
    }

    /// A quarter of a cone, rational, of degree one along its rulings, and
    /// the same with its parameters swapped: points on both sides of it,
    /// near and far, and on its axis, where each ring of it is the same
    /// distance away all round.
    #[test]
    fn points_round_a_ruled_surface_get_their_nearest_points() {
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let ring = |r: f64, z: f64| {
            vec![
                Point3::new(r, 0.0, z),
                Point3::new(r, r, z),
                Point3::new(0.0, r, z),
            ]
        };
        let rings = vec![ring(1.0, 0.0), ring(2.0, 1.0)];
        let weights = vec![vec![1.0, half, 1.0]; 2];
        let along_v = NurbsSurface::new(
            1,
            2,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            rings.clone(),
            weights.clone(),
        )
        .expect("a cone");
        let swap = |rows: &[Vec<Point3>]| -> Vec<Vec<Point3>> {
            (0..rows[0].len())
                .map(|j| rows.iter().map(|row| row[j]).collect())
                .collect()
        };
        let swapped = |rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
            (0..rows[0].len())
                .map(|j| rows.iter().map(|row| row[j]).collect())
                .collect()
        };
        let along_u = NurbsSurface::new(
            2,
            1,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            swap(&rings),
            swapped(&weights),
        )
        .expect("a cone");
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut unit = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for (name, surface, grid) in [
            ("cone along v", &along_v, (200, 800)),
            ("cone along u", &along_u, (800, 200)),
        ] {
            let mut points = Vec::new();
            for off in [0.0, 1e-6, 1e-3, 0.3, 0.9, 3.0] {
                for _ in 0..16 {
                    let (u, v) = (unit(), unit());
                    let normal = surface.normal(u, v).unwrap_or(Vec3::new(0.0, 0.0, 1.0));
                    points.push(surface.evaluate(u, v) + normal * (off * (2.0 * unit() - 1.0)));
                }
            }
            points.extend(
                [-1.0, 0.0, 0.5, 1.0, 2.0]
                    .iter()
                    .map(|&z| Point3::new(0.0, 0.0, z)),
            );
            assert_nearest(name, surface, &points, grid);
        }
    }

    /// A surface whose knots are not clamped: each span is still a Bezier
    /// patch of it, so the proof reads it as any other.
    #[test]
    fn a_point_beside_a_surface_that_is_not_clamped_gets_its_nearest_point() {
        let net: Vec<Vec<Point3>> = (0..2)
            .map(|i| {
                (0..6)
                    .map(|j| Point3::new(f64::from(j), f64::from(i), f64::from(j % 2)))
                    .collect()
            })
            .collect();
        let wave = NurbsSurface::new(
            1,
            2,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            net,
            vec![vec![1.0; 6]; 2],
        )
        .expect("a surface");
        let mut points = vec![wave.evaluate(0.5, 3.7) + Vec3::new(0.0, 0.0, 1e-4)];
        for k in 0..20 {
            let x = 1.0 + 0.2 * f64::from(k);
            points.push(Point3::new(x, 0.3, 2.0));
            points.push(Point3::new(x, 0.7, -1.5));
        }
        assert_nearest("wave", &wave, &points, (20, 2000));
    }

    /// A surface of degree zero along u is a step along u: each knot span
    /// of u is one curve along v.
    #[test]
    fn a_point_beside_a_surface_of_degree_zero_gets_its_nearest_point() {
        let line = NurbsSurface::new(
            0,
            1,
            vec![0.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 1.0, 0.0)]],
            vec![vec![1.0, 1.0]],
        )
        .expect("a surface");
        let found =
            project_point_to_surface(&line, Point3::new(0.0, 0.5, 1e-5), 1e-6).expect("projection");
        assert!((found.distance - 1e-5).abs() < 1e-9, "{found:?}");
        assert!((found.v - 0.5).abs() < 1e-6, "{found:?}");
        let steps = NurbsSurface::new(
            0,
            1,
            vec![0.0, 0.5, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 1.0, 0.0)],
                vec![Point3::new(5.0, 0.0, 0.0), Point3::new(5.0, 1.0, 1.0)],
            ],
            vec![vec![1.0, 1.0]; 2],
        )
        .expect("a surface");
        let points: Vec<Point3> = (0..=10)
            .map(|k| Point3::new(0.5 * f64::from(k), 0.5, 0.4))
            .collect();
        assert_nearest("steps", &steps, &points, (2, 4000));
        // A narrow middle step: its own points, not the next step's, are
        // read for it.
        let rows = [5.0, 0.0, 1.0]
            .map(|x| vec![Point3::new(x, 0.0, 0.0), Point3::new(x, 1.0, 0.0)])
            .to_vec();
        let narrow = NurbsSurface::new(
            0,
            1,
            vec![0.0, 0.01, 0.02, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            rows,
            vec![vec![1.0, 1.0]; 3],
        )
        .expect("a surface");
        let found = project_point_to_surface(&narrow, Point3::new(0.0, 0.5, 0.1), 1e-9)
            .expect("projection");
        assert!((found.distance - 0.1).abs() < 1e-9, "{found:?}");
    }

    /// Weights of 1e-200 and 1 across a line put most of it at a parameter
    /// near 1e-200, where no sum of the proof keeps its digits. The proof
    /// fails there rather than prove the end of the line nearest.
    #[test]
    fn weights_too_far_apart_to_bound_fail_rather_than_mislead() {
        let line = NurbsSurface::new(
            0,
            1,
            vec![0.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)]],
            vec![vec![1e-200, 1.0]],
        )
        .expect("a surface");
        let point = Point3::new(0.25, 0.0, 0.0);
        assert!(line.evaluate(0.5, 1.0 / 3.0 * 1e-200).x() > 0.2);
        let found = project_point_to_surface(&line, point, 1e-9);
        assert!(
            matches!(found, Err(MathError::ConvergenceFailure { .. }))
                || found.as_ref().is_ok_and(|f| f.distance < 1e-6),
            "{found:?}"
        );
    }

    /// Weights of `1e-90` and 1 across a line: close enough for the proof
    /// to read the line's own sums, whose products of products would fall
    /// below the least float.
    #[test]
    fn weights_far_apart_but_within_reach_prove_the_nearest_point() {
        let line = NurbsSurface::new(
            0,
            1,
            vec![0.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)]],
            vec![vec![1e-90, 1.0]],
        )
        .expect("a surface");
        for x in [0.25, 0.5, 0.999] {
            let point = Point3::new(x, 1e-3, 0.0);
            let found = project_point_to_surface(&line, point, 1e-9);
            assert!(
                matches!(found, Err(MathError::ConvergenceFailure { .. }))
                    || found
                        .as_ref()
                        .is_ok_and(|f| (f.distance - 1e-3).abs() < 1e-6),
                "x = {x}: {found:?}"
            );
        }
    }

    /// Weights of `1e200` and `1e-200` across a line: taken as shares of
    /// the larger, the smaller is less than the least float, and no sum of
    /// the proof can bound the line.
    #[test]
    fn weights_whose_shares_underflow_fail() {
        let line = NurbsSurface::new(
            0,
            1,
            vec![0.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![vec![
                Point3::new(10.0, 0.0, 0.0),
                Point3::new(0.0, 0.0, 0.0),
            ]],
            vec![vec![1e200, 1e-200]],
        )
        .expect("a surface");
        // Halfway along, 0.5 off the line: its nearest point is at a
        // parameter that no float reaches, so no projection is proved.
        let found = project_point_to_surface(&line, Point3::new(5.0, 0.5, 0.0), 1e-9);
        assert!(
            matches!(found, Err(MathError::ConvergenceFailure { .. })),
            "{found:?}"
        );
    }

    /// A ruled patch with one weight of `1e-90`: the products of the
    /// coefficients at that corner fall below the least float, where one
    /// that is negative must not count as zero.
    #[test]
    fn products_below_the_least_float_do_not_prove_a_part() {
        let rows = [
            [(-94.0, 0.99), (-500.0, 2.0), (-500.0, 1.0), (-500.0, 1.0)],
            [(6.0, 0.99), (500.0, 2.0), (500.0, 1.0), (500.0, 1.0)],
        ];
        let patch = NurbsSurface::new(
            1,
            3,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            rows.iter()
                .map(|row| row.iter().map(|&(x, y)| Point3::new(x, y, 0.0)).collect())
                .collect(),
            vec![vec![1e-90, 1.0, 1.0, 1.0]; 2],
        )
        .expect("a surface");
        let origin = Point3::new(0.0, 0.0, 0.0);
        assert!((patch.evaluate(0.94, 0.0) - origin).length() < 0.991);
        let found = project_point_to_surface(&patch, origin, 1e-9);
        assert!(
            matches!(found, Err(MathError::ConvergenceFailure { .. }))
                || found.as_ref().is_ok_and(|f| f.distance <= 0.99 + 1e-9),
            "{found:?}"
        );
    }

    /// A straight run of `1e154` drawn as a quadratic: its squared sizes
    /// stay below the largest float, but their second differences do not.
    /// A bound that comes out infinite proves nothing.
    #[test]
    fn sums_past_the_largest_float_do_not_prove_a_part() {
        let run = NurbsSurface::new(
            0,
            2,
            vec![0.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![vec![
                Point3::new(-5e153, 0.0, 0.0),
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(5e153, 0.0, 0.0),
            ]],
            vec![vec![1.0; 3]],
        )
        .expect("a surface");
        let point = Point3::new(1e153, 0.0, 0.0);
        assert!((run.evaluate(0.5, 0.6) - point).length() < 1e140);
        let found = project_point_to_surface(&run, point, 1e-9);
        assert!(
            matches!(found, Err(MathError::ConvergenceFailure { .. }))
                || found.as_ref().is_ok_and(|f| f.distance < 1e142),
            "{found:?}"
        );
    }

    /// A line `1e-130` long with weights of `1e-90` and 1: the products of
    /// its coordinates fall below the least float unless the proof scales
    /// them, and the point `8e-131` along it is on it.
    #[test]
    fn coordinates_near_the_least_float_still_bound_the_part() {
        let line = NurbsSurface::new(
            0,
            1,
            vec![0.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1e-130, 0.0, 0.0),
            ]],
            vec![vec![1e-90, 1.0]],
        )
        .expect("a surface");
        let point = Point3::new(8e-131, 0.0, 0.0);
        assert!((line.evaluate(0.5, 4e-90) - point).length() < 1e-141);
        let found = project_point_to_surface(&line, point, 1e-150);
        assert!(
            matches!(found, Err(MathError::ConvergenceFailure { .. }))
                || found.as_ref().is_ok_and(|f| f.distance < 1e-141),
            "{found:?}"
        );
    }

    /// Weights of `1e-200` give the surface of weights of 1, though their
    /// squares are less than the least float.
    #[test]
    fn a_tiny_common_weight_does_not_matter() {
        let strip = strip_that_bends_back(10.0);
        let tiny = NurbsSurface::new(
            strip.degree_u(),
            strip.degree_v(),
            strip.knots_u().to_vec(),
            strip.knots_v().to_vec(),
            strip.control_points().to_vec(),
            vec![vec![1e-200; 4]; 2],
        )
        .expect("a surface");
        for k in 1..20 {
            let v = f64::from(k) / 20.0;
            let point = tiny.evaluate(0.4, v);
            let found = project_point_to_surface(&tiny, point, 1e-9).expect("projection");
            assert!(found.distance < 1e-7, "v = {v}: {found:?}");
        }
    }

    #[test]
    fn a_point_far_from_the_surface_gets_its_nearest_point() {
        let strip = strip_that_bends_back(10.0);
        let points = [
            Point3::new(3.0, 5.0, 9.0),
            Point3::new(-30.0, 5.0, 1.0),
            Point3::new(3.0, 500.0, -9.0),
        ];
        assert_nearest("strip", &strip, &points, (100, 1000));
    }

    /// A span with a negative weight leaves its control points' box, so it
    /// is never pruned: here the exact hit at u = 0.75 lies outside the box
    /// of the span holding it.
    #[test]
    #[allow(clippy::unwrap_used)]
    fn projection_keeps_a_span_with_a_negative_weight() {
        let x = [0.5, 0.5, 0.0, -1.0, 0.0];
        let curve = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
            x.iter().map(|&x| Point3::new(x, 0.0, 0.0)).collect(),
            vec![1.0, 1.0, 1.0, -0.5, 1.0],
        )
        .unwrap();
        let q = Point3::new(1.0, 0.0, 0.0);
        let on = curve.evaluate(0.75);
        assert!(
            (on - q).length() < 1e-9,
            "the curve passes through q: {on:?}"
        );
        let proj = project_point_to_curve(&curve, q, 1e-10).unwrap();
        assert!(proj.distance < 1e-6, "projected {} away", proj.distance);
    }

    /// Spans either side of a window of repeated knots touch; spans either
    /// side of a span left out do not.
    #[test]
    fn spans_touch_across_repeated_knots_only() {
        let knots = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 3.0];
        assert_eq!(super::touching(&knots, &[2, 4, 6]), [false, true, true]);
        assert_eq!(super::touching(&knots, &[2, 6]), [false, false]);
    }

    /// A quadratic zigzag of eight spans joined at corners (every interior
    /// knot doubled): points on, near and far from it project no farther
    /// than the closest of 20 000 samples along it.
    #[test]
    #[allow(clippy::cast_precision_loss, clippy::unwrap_used)]
    fn projection_on_a_cornered_curve_finds_the_closest_point() {
        let corners: Vec<Point3> = (0..=8)
            .map(|i| Point3::new(f64::from(i), if i % 2 == 0 { 0.0 } else { 1.5 }, 0.0))
            .collect();
        let mut cps = vec![corners[0]];
        for w in corners.windows(2) {
            let mid = Point3::new(
                0.5 * (w[0].x() + w[1].x()),
                0.5 * (w[0].y() + w[1].y()) + 0.4,
                0.0,
            );
            cps.push(mid);
            cps.push(w[1]);
        }
        let mut knots = vec![0.0, 0.0, 0.0];
        for i in 1..8 {
            knots.extend([f64::from(i), f64::from(i)]);
        }
        knots.extend([8.0, 8.0, 8.0]);
        let weights = vec![1.0; cps.len()];
        let curve = NurbsCurve::new(2, knots, cps, weights).unwrap();
        let n = 20_000;
        let dense: Vec<Point3> = (0..=n)
            .map(|i| curve.evaluate(8.0 * (i as f64 / n as f64)))
            .collect();
        for k in 0..60 {
            let s = f64::from(k) * 0.137;
            let q = Point3::new(s, 0.75 + 0.6 * (3.1 * s).sin(), 0.05 * f64::from(k % 3));
            let best = dense
                .iter()
                .map(|p| (*p - q).length())
                .fold(f64::INFINITY, f64::min);
            let proj = project_point_to_curve(&curve, q, 1e-10).unwrap();
            assert!(
                proj.distance <= best + 1e-6,
                "point {k}: projected {} but a sample is {best} away",
                proj.distance
            );
        }
    }

    /// On a fitted curve of many spans (a helix through 60 points), the
    /// pruned coarse search still finds the closest point: for points on,
    /// near and far from the curve, the projection is never farther than
    /// the closest of 20 000 samples along it.
    #[test]
    #[allow(clippy::cast_precision_loss, clippy::unwrap_used)]
    fn projection_on_a_many_span_curve_finds_the_closest_point() {
        let pts: Vec<Point3> = (0..60)
            .map(|i| {
                let t = f64::from(i) * 0.3;
                Point3::new(5.0 * t.cos(), 5.0 * t.sin(), 0.4 * t)
            })
            .collect();
        let curve = crate::nurbs::fitting::interpolate(&pts, 3).unwrap();
        let (lo, hi) = (
            curve.knots()[curve.degree()],
            curve.knots()[curve.knots().len() - curve.degree() - 1],
        );
        let n = 20_000;
        let dense: Vec<Point3> = (0..=n)
            .map(|i| curve.evaluate(lo + (hi - lo) * (i as f64 / n as f64)))
            .collect();
        for k in 0..40 {
            let s = f64::from(k) * 0.43;
            let off = [0.0, 0.3, 4.0, 12.0][k as usize % 4];
            let q = Point3::new(
                (5.0 + off) * s.cos(),
                (5.0 + off) * s.sin(),
                0.4 * s + off * 0.5,
            );
            let best = dense
                .iter()
                .map(|p| (*p - q).length())
                .fold(f64::INFINITY, f64::min);
            let proj = project_point_to_curve(&curve, q, 1e-10).unwrap();
            assert!(
                proj.distance <= best + 1e-6,
                "point {k}: projected {} but a sample is {best} away",
                proj.distance
            );
        }
    }

    /// A simple line from (0,0,0) to (10,0,0) as a degree-1 NURBS.
    fn line_curve() -> NurbsCurve {
        NurbsCurve::new(
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(10.0, 0.0, 0.0)],
            vec![1.0, 1.0],
        )
        .expect("valid line")
    }

    /// Quarter circle arc as a rational NURBS (degree 2).
    fn quarter_circle() -> NurbsCurve {
        let w = std::f64::consts::FRAC_1_SQRT_2;
        NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(1.0, 1.0, 0.0),
                Point3::new(0.0, 1.0, 0.0),
            ],
            vec![1.0, w, 1.0],
        )
        .expect("valid quarter circle")
    }

    /// Cubic Bezier curve.
    fn cubic_bezier() -> NurbsCurve {
        NurbsCurve::new(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 2.0, 0.0),
                Point3::new(3.0, 2.0, 0.0),
                Point3::new(4.0, 0.0, 0.0),
            ],
            vec![1.0, 1.0, 1.0, 1.0],
        )
        .expect("valid cubic")
    }

    /// Bilinear flat patch (z=0 plane, from (0,0) to (1,1)).
    fn flat_patch() -> NurbsSurface {
        NurbsSurface::new(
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
        .expect("valid flat patch")
    }

    // -- Curve tests -------------------------------------------------------

    #[test]
    fn project_to_line() {
        let c = line_curve();
        // Point (5, 3, 0) — closest point should be (5, 0, 0) at u=0.5.
        let res =
            project_point_to_curve(&c, Point3::new(5.0, 3.0, 0.0), TOL).expect("should converge");
        assert!((res.parameter - 0.5).abs() < TOL, "u={}", res.parameter);
        assert!((res.point.x() - 5.0).abs() < TOL);
        assert!((res.point.y()).abs() < TOL);
        assert!((res.distance - 3.0).abs() < TOL, "dist={}", res.distance);
    }

    #[test]
    #[allow(clippy::suboptimal_flops)]
    fn project_to_circle() {
        let c = quarter_circle();
        // Point (2, 2, 0) — closest point should be on the unit circle at 45°.
        let res =
            project_point_to_curve(&c, Point3::new(2.0, 2.0, 0.0), TOL).expect("should converge");
        let expected = std::f64::consts::FRAC_1_SQRT_2;
        assert!(
            (res.point.x() - expected).abs() < 1e-6,
            "x={} expected={}",
            res.point.x(),
            expected
        );
        assert!(
            (res.point.y() - expected).abs() < 1e-6,
            "y={} expected={}",
            res.point.y(),
            expected
        );
        // Distance from (2,2) to unit circle at 45° = sqrt(8) - 1.
        let expected_dist = 2.0_f64.hypot(2.0) - 1.0;
        assert!(
            (res.distance - expected_dist).abs() < 1e-6,
            "dist={} expected={}",
            res.distance,
            expected_dist
        );
    }

    #[test]
    fn project_endpoint() {
        let c = cubic_bezier();
        // Project a point very close to the start endpoint.
        let res =
            project_point_to_curve(&c, Point3::new(0.0, 0.01, 0.0), TOL).expect("should converge");
        assert!(res.distance < 0.02, "dist={}", res.distance);
        assert!(res.parameter < 0.1, "u={}", res.parameter);
    }

    #[test]
    fn project_far_point() {
        let c = cubic_bezier();
        // A point far away should still converge.
        let res =
            project_point_to_curve(&c, Point3::new(2.0, 100.0, 0.0), TOL).expect("should converge");
        // The closest point should be roughly at the top of the curve (y ≈ 1.5).
        assert!(res.point.y() > 0.0);
        assert!(res.distance < 100.0);
    }

    #[test]
    fn project_on_curve() {
        let c = cubic_bezier();
        // Evaluate a point on the curve, then project it back.
        let u_orig = 0.3;
        let pt_on = c.evaluate(u_orig);
        let res = project_point_to_curve(&c, pt_on, TOL).expect("should converge");
        assert!(res.distance < TOL, "dist={}", res.distance);
        assert!(
            (res.parameter - u_orig).abs() < 1e-4,
            "u={} expected={}",
            res.parameter,
            u_orig
        );
    }

    /// A cubic B-spline over four spans: points on it at and beside its
    /// interior knots, and points off it, project to the closest of 100,001
    /// samples or closer.
    #[test]
    fn project_across_knot_spans() {
        let c = NurbsCurve::new(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 2.0, 0.0),
                Point3::new(2.0, -1.0, 0.5),
                Point3::new(3.0, 2.5, 0.0),
                Point3::new(4.0, 0.0, -0.5),
                Point3::new(5.0, 1.5, 0.0),
                Point3::new(6.0, 0.0, 0.0),
            ],
            vec![1.0; 7],
        )
        .expect("valid cubic");
        let dense = dense_samples(&c);
        for u in [0.25, 0.25 + 1e-3, 0.5 - 1e-3, 0.5, 0.75, 0.75 + 1e-3] {
            let on = c.evaluate(u);
            let res = project_point_to_curve(&c, on, TOL).expect("should converge");
            assert!(res.distance < TOL, "u={u}: dist {}", res.distance);
            for off in [Vec3::new(0.0, 0.3, 0.2), Vec3::new(0.1, -0.4, 0.0)] {
                let p = on + off;
                let res = project_point_to_curve(&c, p, TOL).expect("should converge");
                let brute = closest_sample(&dense, p);
                assert!(
                    res.distance <= brute + 1e-9,
                    "u={u}: {} > {brute}",
                    res.distance
                );
            }
        }
    }

    /// 100,001 points evenly spaced in the parameter of a curve on `[0, 1]`.
    fn dense_samples(c: &NurbsCurve) -> Vec<Point3> {
        (0..=100_000)
            .map(|k| c.evaluate(f64::from(k) / 100_000.0))
            .collect()
    }

    fn closest_sample(dense: &[Point3], p: Point3) -> f64 {
        dense
            .iter()
            .map(|q| (*q - p).length())
            .fold(f64::INFINITY, f64::min)
    }

    /// A rational quadratic with a corner (a double knot) at `u = 0.5`:
    /// points on it beside the corner project to themselves, and points
    /// below the corner to the closest of 100,001 samples or closer. A run
    /// seeded at the corner reads the far piece's derivatives there unless
    /// it stays in its own span.
    #[test]
    fn project_beside_a_rational_corner() {
        let c = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
            vec![
                Point3::new(0.0, 1.0, 0.0),
                Point3::new(0.8, 0.2, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(1.2, 0.2, 0.0),
                Point3::new(2.0, 1.0, 0.0),
            ],
            vec![1.0, 2.0, 1.0, 0.5, 1.0],
        )
        .expect("valid quadratic");
        for u in [0.48, 0.495, 0.4999, 0.5, 0.5001, 0.505, 0.52] {
            let res = project_point_to_curve(&c, c.evaluate(u), TOL).expect("should converge");
            assert!(res.distance < TOL, "u={u}: dist {}", res.distance);
        }
        let corner = project_point_to_curve(&c, Point3::new(1.038, -0.282, 0.0), TOL)
            .expect("should converge");
        assert!(
            (corner.parameter - 0.5).abs() < 1e-9,
            "u={}",
            corner.parameter
        );
        let dense = dense_samples(&c);
        for i in 0..6 {
            for j in 0..6 {
                let p = Point3::new(0.5 + 0.2 * f64::from(i), -1.0 + 0.2 * f64::from(j), 0.0);
                let res = project_point_to_curve(&c, p, TOL).expect("should converge");
                let brute = closest_sample(&dense, p);
                assert!(
                    res.distance <= brute + 1e-9,
                    "{p:?}: {} > {brute}",
                    res.distance
                );
            }
        }
    }

    /// A quadratic with a span 0.0008 long beside a long one: the short
    /// span's samples crowd together, and points on the long span beside it
    /// project to themselves.
    #[test]
    fn project_beside_a_short_span() {
        let pts = [
            (0.369, 2.254, 0.523),
            (1.49, 0.935, 1.239),
            (2.611, 2.353, 0.691),
            (3.864, 0.113, 0.841),
            (4.381, 1.241, 0.004),
            (5.108, 0.051, 1.203),
            (6.235, 2.743, 1.368),
        ];
        let c = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 0.404, 0.404, 0.5225, 0.5233, 1.0, 1.0, 1.0],
            pts.iter().map(|&(x, y, z)| Point3::new(x, y, z)).collect(),
            vec![1.0; 7],
        )
        .expect("valid quadratic");
        for u in [0.526, 0.527, 0.528, 0.53, 0.535, 0.54] {
            let res = project_point_to_curve(&c, c.evaluate(u), TOL).expect("should converge");
            assert!(
                res.distance < TOL,
                "u={u}: at {} dist {}",
                res.parameter,
                res.distance
            );
        }
    }

    /// A rational quartic whose long span ends at a double knot: from the
    /// seed at that knot a Newton step overshoots the point on the curve at
    /// `u = 0.847` and the next one clamps back to the knot, a cycle that
    /// halving the steps back toward the closer iterate breaks.
    #[test]
    fn project_where_newton_overshoots() {
        let pts = [
            (0.214, 2.374, 0.023),
            (1.728, 0.844, 0.444),
            (2.048, 2.959, 0.461),
            (3.318, 2.28, 1.146),
            (4.482, 0.889, 1.641),
            (5.768, 1.669, 1.668),
            (6.109, 0.189, 0.556),
            (7.604, 0.684, 1.081),
            (8.086, 1.522, 1.079),
            (9.709, 2.279, 1.852),
            (10.577, 2.794, 1.997),
            (11.147, 0.728, 1.253),
            (12.239, 2.713, 1.874),
        ];
        let c = NurbsCurve::new(
            4,
            vec![
                0.0, 0.0, 0.0, 0.0, 0.0, 0.247, 0.247, 0.247, 0.247, 0.877, 0.877, 0.913, 0.913,
                1.0, 1.0, 1.0, 1.0, 1.0,
            ],
            pts.iter().map(|&(x, y, z)| Point3::new(x, y, z)).collect(),
            vec![
                1.138, 1.092, 0.938, 1.464, 0.77, 1.44, 1.286, 0.536, 1.319, 0.675, 1.002, 0.793,
                1.279,
            ],
        )
        .expect("valid quartic");
        let res = project_point_to_curve(&c, c.evaluate(0.847), TOL).expect("should converge");
        assert!(
            res.distance < TOL,
            "u={}: dist {}",
            res.parameter,
            res.distance
        );
    }

    // -- Surface tests -----------------------------------------------------

    #[test]
    fn project_to_flat_quad() {
        let s = flat_patch();
        // Point (0.5, 0.5, 3.0) — should project to (0.5, 0.5, 0.0).
        let res =
            project_point_to_surface(&s, Point3::new(0.5, 0.5, 3.0), TOL).expect("should converge");
        assert!((res.point.x() - 0.5).abs() < TOL, "x={}", res.point.x());
        assert!((res.point.y() - 0.5).abs() < TOL, "y={}", res.point.y());
        assert!((res.point.z()).abs() < TOL, "z={}", res.point.z());
        assert!((res.distance - 3.0).abs() < TOL, "dist={}", res.distance);
    }

    #[test]
    fn project_on_surface() {
        let s = flat_patch();
        // Point directly on the surface.
        let res =
            project_point_to_surface(&s, Point3::new(0.3, 0.7, 0.0), TOL).expect("should converge");
        assert!(res.distance < TOL, "dist={}", res.distance);
    }

    #[test]
    fn project_above_surface() {
        let s = flat_patch();
        // Point at height 1 above the center.
        let res =
            project_point_to_surface(&s, Point3::new(0.5, 0.5, 1.0), TOL).expect("should converge");
        assert!(
            (res.distance - 1.0).abs() < TOL,
            "dist={} expected=1.0",
            res.distance
        );
        assert!((res.u - 0.5).abs() < TOL, "u={}", res.u);
        assert!((res.v - 0.5).abs() < TOL, "v={}", res.v);
    }

    /// Bilinear degenerate "cone apex" patch.
    ///
    /// Control grid:
    ///   v=0 row: apex=(0,0,0)  apex=(0,0,0)   ← S_u = 0 everywhere on this row
    ///   v=1 row: (-1,0,1)      (1,0,1)
    ///
    /// Parametric formula: S(u,v) = (v·(2u-1), 0, v)
    ///
    /// The Jacobian is rank-1 at v=0 (both S_u and S_v are degenerate there),
    /// which triggers the LM-regularisation branch in `project_point_to_surface`.
    fn apex_patch() -> NurbsSurface {
        NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 0.0)], // v=0: apex
                vec![Point3::new(-1.0, 0.0, 1.0), Point3::new(1.0, 0.0, 1.0)], // v=1: base
            ],
            vec![vec![1.0, 1.0], vec![1.0, 1.0]],
        )
        .expect("valid apex patch")
    }

    /// Project a point whose nearest surface location is the degenerate apex.
    ///
    /// The surface S(u,v)=(v(2u−1), 0, v) lies in the xz-plane.  The query
    /// point (0, 1, 0) is displaced only in y, so its nearest surface point is
    /// the apex (0,0,0) — the only point that minimises the xz-distance.
    /// Without LM regularisation the Newton step blows up at v→0; with it the
    /// solver should converge and return (u≈0.5, v≈0, dist≈1).
    #[test]
    fn project_to_apex_singularity() {
        let s = apex_patch();
        let res = project_point_to_surface(&s, Point3::new(0.0, 1.0, 0.0), 1e-6)
            .expect("should converge at cone apex singularity");
        // Nearest point must be the apex.
        assert!(
            res.point.x().abs() < 1e-6 && res.point.y().abs() < 1e-6 && res.point.z().abs() < 1e-6,
            "nearest point should be apex, got ({:.4},{:.4},{:.4})",
            res.point.x(),
            res.point.y(),
            res.point.z()
        );
        assert!(
            (res.distance - 1.0).abs() < 1e-6,
            "distance to apex should be 1.0, got {:.8}",
            res.distance
        );
    }

    /// Project a point off-axis but close to the apex.  The solver must still
    /// converge despite starting near the singularity.
    #[test]
    fn project_near_apex_off_axis() {
        let s = apex_patch();
        // S(0.7, 0.05) = (0.05*(2*0.7-1), 0, 0.05) = (0.05*0.4, 0, 0.05) = (0.02, 0, 0.05)
        // Query close to that surface point but displaced in y.
        let res = project_point_to_surface(&s, Point3::new(0.02, 0.3, 0.05), 1e-6)
            .expect("should converge near apex");
        assert!(
            (res.distance - 0.3).abs() < 0.02,
            "expected distance ≈ 0.3, got {:.6}",
            res.distance
        );
        // Nearest surface point should be close to S(0.7, 0.05) = (0.02, 0, 0.05).
        assert!(
            (res.point.z() - 0.05).abs() < 0.02,
            "nearest point z should be ≈ 0.05, got z={:.4}",
            res.point.z()
        );
    }

    /// A closed cubic wall about 940 mm round, its control net wiggling in
    /// and out across 117 knot spans.
    #[allow(clippy::cast_precision_loss)]
    fn wavy_ring() -> NurbsSurface {
        let columns = 120;
        let mut knots_u = vec![0.0; 4];
        knots_u.extend((1..columns - 3).map(|k| k as f64));
        knots_u.extend([(columns - 3) as f64; 4]);
        let ring = |i: usize, z: f64| {
            let a = std::f64::consts::TAU * (i % (columns - 1)) as f64 / (columns - 1) as f64;
            let r = if i.is_multiple_of(2) { 150.0 } else { 140.0 } + 0.2 * z;
            Point3::new(r * a.cos(), r * a.sin(), z)
        };
        NurbsSurface::new(
            3,
            3,
            knots_u,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            (0..columns)
                .map(|i| (0..4).map(|j| ring(i, 15.0 * j as f64 - 10.0)).collect())
                .collect(),
            vec![vec![1.0; 4]; columns],
        )
        .expect("valid wall")
    }

    /// The coarse grid samples the wavy ring about every fifteenth span,
    /// 120 mm apart, and Newton from there settles in a valley of the
    /// wiggle or fails to settle at all. Every point on the wall must
    /// project back onto it.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn points_on_a_wall_of_many_spans_project_onto_it() {
        let wall = wavy_ring();
        for k in 0..400 {
            let u = 117.0 * (k as f64 + 0.5) / 400.0;
            let v = 0.2 + 0.6 * f64::from(k % 7) / 6.0;
            let on = wall.evaluate(u, v);
            let res = project_point_to_surface(&wall, on, 1e-6).expect("projects");
            assert!(
                res.distance < 1e-5,
                "S({u}, {v}) projects {} away, to ({}, {})",
                res.distance,
                res.u,
                res.v
            );
        }
    }

    /// A point with no position fails, and a tolerance nothing can meet
    /// still returns, rather than searching the spans without end.
    #[test]
    fn a_nan_point_fails_and_a_zero_tolerance_returns() {
        let wall = wavy_ring();
        let nan = Point3::new(f64::NAN, 0.0, 0.0);
        assert!(project_point_to_surface(&wall, nan, 1e-6).is_err());
        let off = Point3::new(70.0, 0.0, 5.0);
        let _ = project_point_to_surface(&wall, off, 0.0);
    }

    /// A quarter of a ball of radius 5 stretched to 7.5 along z, between two
    /// meridians, pole to pole in u, its v knots `scale` apart: one of the
    /// lunes a ball written as one face is read as.
    fn ball_lune(quarter: u8, scale: f64) -> NurbsSurface {
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let (r, h) = (5.0, 7.5);
        let meridian = [
            (0.0, -h, 1.0),
            (r, -h, w),
            (r, 0.0, 1.0),
            (r, h, w),
            (0.0, h, 1.0),
        ];
        let round = [
            (1.0, 0.0, 1.0),
            (1.0, 1.0, w),
            (0.0, 1.0, 1.0),
            (-1.0, 1.0, w),
            (-1.0, 0.0, 1.0),
            (-1.0, -1.0, w),
            (0.0, -1.0, 1.0),
            (1.0, -1.0, w),
            (1.0, 0.0, 1.0),
        ];
        let cols = &round[2 * usize::from(quarter)..=2 * usize::from(quarter) + 2];
        let points = meridian
            .iter()
            .map(|&(x, z, _)| {
                cols.iter()
                    .map(|&(cx, cy, _)| Point3::new(x * cx, x * cy, z))
                    .collect()
            })
            .collect();
        let weights = meridian
            .iter()
            .map(|&(_, _, wm)| cols.iter().map(|&(_, _, wc)| wm * wc).collect())
            .collect();
        let (a, b) = (f64::from(quarter) * scale, f64::from(quarter + 1) * scale);
        NurbsSurface::new(
            2,
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            vec![a, a, a, b, b, b],
            points,
            weights,
        )
        .expect("lune")
    }

    /// A point beside a pole on either meridian of a lune projects onto the
    /// lune, whichever v of the grid's pole row rounding puts nearest.
    #[test]
    fn a_point_beside_a_pole_projects_along_its_own_meridian() {
        for scale in [1.0, 1e-9, 1e-10, 1e-13] {
            for quarter in 0..4 {
                let lune = ball_lune(quarter, scale);
                let (v0, v1) = lune.domain_v();
                for (u, v) in [(1.88, v0), (1.88, v1), (0.12, v0), (0.12, v1)] {
                    let target = lune.evaluate(u, v);
                    let found = project_point_to_surface(&lune, target, 1e-6).expect("projection");
                    assert!(
                        found.distance < 1e-6,
                        "scale {scale} quarter {quarter} at ({u}, {v:e}): {} off at ({}, {:e})",
                        found.distance,
                        found.u,
                        found.v
                    );
                }
            }
        }
    }

    /// A bilinear patch between rows `a` (u = 0) and `b` (u = 1).
    fn bilinear(a: [Point3; 2], b: [Point3; 2]) -> NurbsSurface {
        NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![a.to_vec(), b.to_vec()],
            vec![vec![1.0; 2]; 2],
        )
        .expect("patch")
    }

    /// A row short beside the patch reads as one point to the pole test,
    /// but the grid point on it nearest the target is exact.
    #[test]
    fn a_point_on_a_short_row_keeps_its_exact_seed() {
        let patch = bilinear(
            [Point3::new(0.0, 0.0, 0.0), Point3::new(5e-7, 0.0, 0.0)],
            [Point3::new(0.0, 1000.0, 0.0), Point3::new(1.0, 1000.0, 0.0)],
        );
        let found = project_point_to_surface(&patch, Point3::new(2.5e-7, 0.0, 0.0), 1e-9)
            .expect("projection");
        assert!(found.distance < 1e-9, "{found:?}");
    }

    /// Beside a pole whose generators differ in length, the row beside it
    /// can point to the wrong one; the seed on the pole's own row still
    /// reaches the point.
    #[test]
    fn a_point_beside_a_pole_with_unequal_generators_projects_onto_it() {
        let patch = bilinear(
            [Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 0.0)],
            [Point3::new(100.0, 0.0, 0.0), Point3::new(-1.0, 0.0, 1.0)],
        );
        let found =
            project_point_to_surface(&patch, Point3::new(0.1, 0.0, 0.0), 1e-6).expect("projection");
        assert!(found.distance < 1e-6, "{found:?}");
    }

    /// A patch swept 10 up from the cubic over (-20, -20), (-20, 20),
    /// (-20, -20), (-20, 20): the line x = -20, y = 20 (2v - 1)³, whose
    /// partial along v vanishes on the whole row v = 1/2. A point on the
    /// patch 0.147 beside that row, nearest the coarse grid's point on it,
    /// still projects onto itself, at v = (1 + ∛(-0.147 / 20)) / 2.
    #[test]
    fn a_point_beside_a_row_where_the_surface_stands_still_projects_onto_it() {
        let row = |z: f64| {
            [-20.0, 20.0, -20.0, 20.0]
                .map(|y| Point3::new(-20.0, y, z))
                .to_vec()
        };
        let patch = NurbsSurface::new(
            1,
            3,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            vec![row(0.0), row(10.0)],
            vec![vec![1.0; 4]; 2],
        )
        .expect("patch");
        assert!(patch.derivatives(0.5, 0.5, 1)[0][1].length() < 1e-12);
        let on = Point3::new(-20.0, -0.147, 5.0);
        let found = project_point_to_surface(&patch, on, 1e-9).expect("projection");
        assert!(found.distance < 1e-9, "{found:?}");
        let v = 0.5 * (1.0 + (-0.147_f64 / 20.0).cbrt());
        assert!((found.v - v).abs() < 1e-6, "{found:?} for v {v}");
    }

    /// A rational patch, quadratic by cubic over the unit grid (i, j) with
    /// z = (i j mod 3) / 2 and weights 1 + ((i + 2 j) mod 3) / 2. A point
    /// straight out from its u = 0 edge projects onto that edge: Newton's
    /// step there clamps to nothing, which settles it rather than reading as
    /// a still iso-line to step off, round and round until its iterations
    /// run out.
    #[test]
    fn a_point_beyond_a_rational_patchs_edge_projects_onto_the_edge() {
        let net = (0..3_u32)
            .map(|i| {
                (0..4_u32)
                    .map(|j| Point3::new(f64::from(i), f64::from(j), f64::from(i * j % 3) * 0.5))
                    .collect()
            })
            .collect();
        let weights = (0..3_u32)
            .map(|i| {
                (0..4_u32)
                    .map(|j| 1.0 + f64::from((i + 2 * j) % 3) * 0.5)
                    .collect()
            })
            .collect();
        let patch = NurbsSurface::new(
            2,
            3,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            net,
            weights,
        )
        .expect("patch");
        for v in [0.14, 0.5, 0.86] {
            for beyond in [0.3, 1.0] {
                let ders = patch.derivatives(0.0, v, 1);
                let out = ders[1][0] * -beyond;
                let q = Point3::new(
                    ders[0][0].x() + out.x(),
                    ders[0][0].y() + out.y(),
                    ders[0][0].z() + out.z(),
                );
                let found = project_point_to_surface_from(&patch, q, (0.5, 0.5), 1e-9);
                assert!(found.is_ok(), "v {v}, beyond {beyond}: {found:?}");
                let found = found.expect("projection");
                assert!(found.u.abs() < 1e-12, "v {v}, beyond {beyond}: {found:?}");
                assert!(
                    found.distance <= out.length() + 1e-9,
                    "v {v}, beyond {beyond}: {found:?}"
                );
            }
        }
    }

    /// A flat patch far from the origin: the bound is never above the true
    /// distance, where the projection's own distance can be by its slack,
    /// and is within that slack of it.
    #[test]
    #[allow(clippy::unwrap_used)]
    fn a_distance_at_least_is_below_the_true_distance_far_from_the_origin() {
        for x in [0.0, 1e9, 1e11] {
            let row = |y: f64| vec![Point3::new(x, y, 0.0), Point3::new(x + 10.0, y, 0.0)];
            let patch = NurbsSurface::new(
                1,
                1,
                vec![0.0, 0.0, 1.0, 1.0],
                vec![0.0, 0.0, 1.0, 1.0],
                vec![row(0.0), row(10.0)],
                vec![vec![1.0; 2]; 2],
            )
            .unwrap();
            for h in [0.0, 1e-4, 0.5] {
                let point = Point3::new(x + 3.3, 6.1, h);
                let slack = nearest::slack(&patch, point, 1e-6);
                let bound = distance_to_surface_at_least(&patch, point, 1e-6)
                    .unwrap()
                    .unwrap();
                assert!(bound <= h, "{x} {h}: {bound} above {h}");
                assert!(bound >= h - 2.0 * slack, "{x} {h}: {bound} far below {h}");
            }
        }
    }

    /// A weight too small to bound leaves the surface without an index of
    /// its spans, so its projection is not proved: no bound.
    #[test]
    #[allow(clippy::unwrap_used)]
    fn a_distance_at_least_is_unknown_where_the_projection_is_not_proved() {
        let row = |y: f64| vec![Point3::new(0.0, y, 0.0), Point3::new(10.0, y, 0.0)];
        let patch = NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![row(0.0), row(10.0)],
            vec![vec![1.0, 1e-310], vec![1.0, 1.0]],
        )
        .unwrap();
        assert!(patch.span_index().is_none());
        let bound = distance_to_surface_at_least(&patch, Point3::new(3.3, 6.1, 0.5), 1e-6);
        assert!(matches!(bound, Ok(None)), "{bound:?}");
    }
}
