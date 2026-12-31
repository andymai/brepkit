//! Chaining intersection points into curves.

use crate::MathError;
use crate::madd::Madd;
use crate::nurbs::curve::NurbsCurve;
use crate::nurbs::fitting::{chord_length_params, interpolate};
use crate::vec::{Point3, Vec3};

use super::surface_marching::{Between, on_existing_trace, point_to_segment_dist};
use super::{IntersectionCurve, IntersectionPoint};

/// How many steps back from a march's end its own steps are read.
const END_STEPS: usize = 4;

/// The least cosine between a chain's way out of its end and the gap to the
/// chain that runs on from it.
const RUNS_ON: f64 = 0.5;

/// A chain's end.
#[derive(Clone, Copy)]
struct End {
    point: Point3,
    /// The unit way out of the chain.
    out: Vec3,
    /// How long the chain's steps are beside it.
    step: f64,
    /// Whether it lies on a patch's rim, where the section itself ends.
    on_rim: bool,
    at: IntersectionPoint,
}

/// What a chain's ends are read against.
pub(super) struct Ends<'a> {
    /// Whether a point lies on a patch's rim.
    pub on_rim: &'a dyn Fn(&IntersectionPoint) -> bool,
    /// Whether the middle of the straight way between two points lies on both
    /// surfaces.
    pub straight: &'a dyn Fn(&IntersectionPoint, &IntersectionPoint) -> bool,
}

/// The first and the last end of a chain, its steps `at_ends` long there.
fn ends_of(
    chain: &[IntersectionPoint],
    at_ends: [f64; 2],
    on_rim: &dyn Fn(&IntersectionPoint) -> bool,
) -> [End; 2] {
    let out = |end: Point3, mut inner: std::slice::Iter<'_, IntersectionPoint>, back: bool| {
        let far = |p: &&IntersectionPoint| (end - p.point).length() > 1e-9;
        let before = if back {
            inner.rfind(far)
        } else {
            inner.find(far)
        };
        before
            .and_then(|p| (end - p.point).normalize().ok())
            .unwrap_or(Vec3::new(0.0, 0.0, 0.0))
    };
    let (first, last) = (&chain[0], &chain[chain.len() - 1]);
    [(first, false, at_ends[0]), (last, true, at_ends[1])].map(|(end, back, step)| End {
        point: end.point,
        out: out(end.point, chain.iter(), back),
        step,
        on_rim: on_rim(end),
        at: *end,
    })
}

/// Assemble the marcher's traced segments into ordered chains.
///
/// Each segment is already ordered along its curve, so its points are never
/// re-chained by proximity: a proximity threshold taken from their spacing
/// collapses where a march refines toward a boundary in short steps, and
/// once widened its nearest-neighbour walk no longer follows the curve. The
/// points of a later segment within `near` of an earlier one (a seed just
/// past that segment's end re-tracing it) are dropped, splitting it where
/// they fall, `between` telling where the section runs between two points of
/// a segment; chains whose ends meet within `join` are then concatenated, if
/// the gap between them runs on along both: the ends of two sections that
/// leave a patch side by side have it across them. At a sharp fold it runs on
/// along one of them, and is `straight`. Two ends `on_rim` of a patch, further
/// apart than `near`, are where the section leaves the patch and where it
/// comes back: a section that grazes out over an edge runs on along the gap
/// between them. They are joined only where the gap is `straight`, the section
/// touching the edge.
///
/// `join` is `None` for marches whose steps differ widely in length: two ends
/// then meet within `near` past the longer of their own steps. A longest step
/// far off along the section would join two sections across the gap between
/// them.
pub(super) fn chain_traced_segments(
    segments: Vec<Vec<IntersectionPoint>>,
    near: f64,
    join: Option<f64>,
    between: Between,
    ends: &Ends<'_>,
) -> Vec<Vec<IntersectionPoint>> {
    let mut chains: Vec<Vec<IntersectionPoint>> = Vec::new();
    // How long the step at each chain's two ends is: the one its trim cut, or
    // the longest of its last few where nothing was cut (a march shortens its
    // steps up to where it ends).
    let mut steps: Vec<[f64; 2]> = Vec::new();
    for segment in segments {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut from = 0;
        for (k, p) in segment.iter().enumerate() {
            if on_existing_trace(&chains, p, near, between) {
                if k - from >= 2 {
                    runs.push((from, k));
                }
                from = k + 1;
            }
        }
        if segment.len() - from.min(segment.len()) >= 2 {
            runs.push((from, segment.len()));
        }
        let step = |k: usize| (segment[k + 1].point - segment[k].point).length();
        for (from, to) in runs {
            let few = |ks: std::ops::Range<usize>| ks.map(step).fold(0.0, f64::max);
            steps.push([
                if from > 0 {
                    step(from - 1)
                } else {
                    few(from..(from + END_STEPS).min(to - 1))
                },
                if to < segment.len() {
                    step(to - 1)
                } else {
                    few((to - 1).saturating_sub(END_STEPS).max(from)..to - 1)
                },
            ]);
            chains.push(segment[from..to].to_vec());
        }
    }
    let reach = |a: f64, b: f64| join.unwrap_or_else(|| near + a.max(b));
    let meets = |a: End, b: End| {
        let gap = b.point - a.point;
        let length = gap.length();
        if length < near {
            return true;
        }
        let on = [gap.dot(a.out), -gap.dot(b.out)].map(|along| along >= RUNS_ON * length);
        length < reach(a.step, b.step)
            && (on[0] || on[1])
            && (on[0] && on[1] && !(a.on_rim && b.on_rim) || (ends.straight)(&a.at, &b.at))
    };
    'join: loop {
        for i in 0..chains.len() {
            for j in 0..chains.len() {
                if i == j {
                    continue;
                }
                let (first_i, last_i) = (chains[i][0].point, chains[i][chains[i].len() - 1].point);
                let (first_j, last_j) = (chains[j][0].point, chains[j][chains[j].len() - 1].point);
                // A closed loop joins nothing, on either side of the pair.
                if (first_i - last_i).length() < 1e-12 || (first_j - last_j).length() < 1e-12 {
                    continue;
                }
                let [head_i, tail_i] = ends_of(&chains[i], steps[i], ends.on_rim);
                let [head_j, tail_j] = ends_of(&chains[j], steps[j], ends.on_rim);
                let joined = if meets(tail_i, head_j) {
                    Some((false, false))
                } else if meets(tail_i, tail_j) {
                    Some((false, true))
                } else if meets(head_i, head_j) {
                    Some((true, false))
                } else {
                    None
                };
                if let Some((flip_i, flip_j)) = joined {
                    let mut tail = chains.remove(j);
                    let mut tail_steps = steps.remove(j);
                    let i = if j < i { i - 1 } else { i };
                    if flip_j {
                        tail.reverse();
                        tail_steps.reverse();
                    }
                    if flip_i {
                        chains[i].reverse();
                        steps[i].reverse();
                    }
                    chains[i].extend(tail);
                    steps[i][1] = tail_steps[1];
                    continue 'join;
                }
            }
        }
        break;
    }
    // A loop cut at a patch's seam is marched to just short of it from
    // either side, and joined it is a chain whose ends face each other
    // across the cut, the gap running on along both ends' steps (up to a
    // step wide, where the second piece's end beside the first's start was
    // trimmed as a re-trace). It is closed there; a hairpin's ends lie side
    // by side, the gap across them.
    for (chain, at_ends) in chains.iter_mut().zip(&steps) {
        let n = chain.len();
        if n < 4 {
            continue;
        }
        let (first, second) = (chain[0].point, chain[1].point);
        let (before, last) = (chain[n - 2].point, chain[n - 1].point);
        let gap = first - last;
        let length = gap.length();
        if length < 1e-12 || length >= reach(at_ends[0], at_ends[1]) {
            continue;
        }
        let along = |a: Vec3, b: Vec3| {
            let (la, lb) = (a.length(), b.length());
            la > 0.0 && lb > 0.0 && a.dot(b) > 0.9 * la * lb
        };
        if along(last - before, gap) && along(gap, second - first) {
            chain.push(chain[0]);
        }
    }
    chains
}

/// A section's two surfaces as a fit sees them, each closure started from
/// a chain point beside the point it is given.
pub(super) struct Section<'a> {
    /// How far a point lies from the farther surface.
    pub off: &'a dyn Fn(Point3, &IntersectionPoint) -> Option<f64>,
    /// The intersection point Newton reaches from a point.
    pub settle: &'a dyn Fn(Point3, &IntersectionPoint) -> Option<IntersectionPoint>,
}

/// Fit a NURBS curve through each ALREADY-ORDERED chain of points.
///
/// The proximity chainer above cannot serve callers that know connectivity
/// exactly (the plane x NURBS grid scan links crossings through shared
/// cells): its distance threshold cannot separate a sampling gap along one
/// branch from two genuinely-close branches, and no statistic fixes that.
/// Each fit holds `tolerance` against `section` (see [`fit_within`]). `far`
/// is for chains marched in steps that grow ([`fit_marched`]).
pub(super) fn build_curves_from_chains(
    chains: &[Vec<IntersectionPoint>],
    tolerance: f64,
    section: &Section<'_>,
    far: bool,
) -> Result<Vec<IntersectionCurve>, MathError> {
    let mut curves = Vec::with_capacity(chains.len());

    for chain in chains {
        // Deduplicate closely spaced points within the chain.
        let mut deduped: Vec<IntersectionPoint> = Vec::new();
        for pt in chain {
            let is_dup = deduped
                .last()
                .is_some_and(|last: &IntersectionPoint| (last.point - pt.point).length() < 1e-6);
            if !is_dup {
                deduped.push(*pt);
            }
        }

        if deduped.len() < 2 {
            continue;
        }

        let (curve, points) = if far {
            fit_marched(deduped, tolerance, section)?
        } else {
            (fit_within(&mut deduped, tolerance, section)?, deduped)
        };
        curves.push(IntersectionCurve { curve, points });
    }

    Ok(curves)
}

/// A marched chain of more points than this is thinned before it is fitted.
const LONG_CHAIN: usize = 256;

/// About how many points a long chain is thinned to where it runs straight.
const THINNED: usize = 64;

/// How far a point dropped from a chain may stand off the chord over it, over
/// the chord's length.
const THIN_SAG: f64 = 0.01;

/// A long marched chain without most of its points where it runs nearly
/// straight, `None` for a short one.
///
/// A march's points lie as close as it needs to follow the section and to
/// tell a retrace, not as a curve through them needs: a section metres long
/// came out with a span every few millimetres, and every integral along it
/// pays for each. [`fit_within`] puts points back wherever the curve through
/// those left strays from the section.
fn thinned(chain: &[IntersectionPoint]) -> Option<Vec<IntersectionPoint>> {
    if chain.len() <= LONG_CHAIN {
        return None;
    }
    let most = chain.len() / THINNED;
    let mut kept = vec![chain[0]];
    let mut at = 0;
    while at + 1 < chain.len() {
        let mut next = (at + most).min(chain.len() - 1);
        while next > at + 1 {
            let (a, b) = (chain[at].point, chain[next].point);
            let sag = THIN_SAG * (b - a).length();
            if chain[at + 1..next]
                .iter()
                .all(|p| point_to_segment_dist(p.point, a, b) <= sag)
            {
                break;
            }
            next = at + (next - at) / 2;
        }
        kept.push(chain[next]);
        at = next;
    }
    Some(kept)
}

/// The curve through a marched chain, which may be long and its points
/// spaced most unevenly, and the points it runs through.
///
/// A long chain is thinned first. Where the curve through the points left
/// does not come within `tolerance` of the section, all of them are fitted;
/// and where a cubic strays farther than its points' chords do (it swings out
/// between points a millionth of their neighbours' spacing apart), the chords
/// are taken.
pub(super) fn fit_marched(
    mut chain: Vec<IntersectionPoint>,
    tolerance: f64,
    section: &Section<'_>,
) -> Result<(NurbsCurve, Vec<IntersectionPoint>), MathError> {
    if let Some(mut few) = thinned(&chain) {
        let curve = fit_within(&mut few, tolerance, section)?;
        if stray(&curve, &few, section) <= tolerance {
            return Ok((curve, few));
        }
    }
    let chords = chain.clone();
    let curve = fit_within(&mut chain, tolerance, section)?;
    let off = stray(&curve, &chain, section);
    if off > tolerance {
        let positions: Vec<Point3> = chords.iter().map(|p| p.point).collect();
        let straight = interpolate(&positions, 1)?;
        if off > stray(&straight, &chords, section) {
            return Ok((straight, chords));
        }
    }
    Ok((curve, chain))
}

/// The farthest a curve through `chain` lies off `section` at the quarter
/// marks between two neighbours.
fn stray(curve: &NurbsCurve, chain: &[IntersectionPoint], section: &Section<'_>) -> f64 {
    let positions: Vec<Point3> = chain.iter().map(|p| p.point).collect();
    let params = chord_length_params(&positions);
    chain
        .windows(2)
        .zip(params.windows(2))
        .flat_map(|(pair, t)| {
            [(0.25, 0), (0.5, 0), (0.75, 1)].map(|(f, near)| {
                (section.off)(curve.evaluate(t[0] + f * (t[1] - t[0])), &pair[near])
            })
        })
        .flatten()
        .fold(0.0, f64::max)
}

/// Most points a chain grows to while its fit is refined.
const MAX_FIT_POINTS: usize = 4096;

/// Most rounds of refinement for one fit; each halves the spacing where the
/// curve strays, which cuts a cubic's error about sixteenfold.
const MAX_FIT_ROUNDS: usize = 8;

/// Interpolate an ordered chain of intersection points, adding points until
/// the curve holds `tolerance` between each pair of neighbours.
///
/// The curve is measured at the quarter, half and three-quarter marks (in
/// its own parameter) between two neighbours: a span bending through an
/// inflection can pass its middle on the section and stray either side of
/// it. Where any mark strays past `tolerance`, the point the middle settles
/// to joins the chain between them, if it lands nearer each of them than
/// they are to each other. A marched chain is accurate at its points, but a
/// cubic through points a fixed step apart strays between them by the
/// fourth power of that step, so a split cuts the stray about sixteenfold.
/// The spline is global, though, and one split can leave a half straying
/// more than its whole did, so a span is left as it is only when two splits
/// have not halved its stray: the chain there is no smooth run of the
/// section (a crossing, a tangency, points out of order), and more points
/// cannot fix it. No round adds more points than `MAX_FIT_POINTS` leaves.
pub(super) fn fit_within(
    chain: &mut Vec<IntersectionPoint>,
    tolerance: f64,
    section: &Section<'_>,
) -> Result<NurbsCurve, MathError> {
    // The strays of the splits that made each span, the latest first; a
    // span left as it is holds zeros.
    let mut split_at = vec![[f64::INFINITY; 2]; chain.len() - 1];
    let mut round = 0;
    loop {
        let positions: Vec<Point3> = chain.iter().map(|p| p.point).collect();
        let degree = if positions.len() <= 3 { 1 } else { 3 };
        let curve = interpolate(&positions, degree)?;
        round += 1;
        if round > MAX_FIT_ROUNDS || chain.len() >= MAX_FIT_POINTS {
            return Ok(curve);
        }
        let mut budget = MAX_FIT_POINTS - chain.len();
        let params = chord_length_params(&positions);
        let mut grown = Vec::with_capacity(chain.len() * 2);
        let mut grown_at = Vec::with_capacity(split_at.len() * 2);
        for ((pair, t), &[last, before]) in chain.windows(2).zip(params.windows(2)).zip(&split_at) {
            grown.push(pair[0]);
            let at = |f: f64| curve.evaluate(t[0] + f * (t[1] - t[0]));
            let stray = if last > 0.0 {
                [(0.25, &pair[0]), (0.5, &pair[0]), (0.75, &pair[1])]
                    .into_iter()
                    .filter_map(|(f, near)| (section.off)(at(f), near))
                    .fold(None, |far: Option<f64>, off| {
                        Some(far.map_or(off, |far| far.max(off)))
                    })
            } else {
                None
            };
            let Some(stray) = stray.filter(|&stray| stray > tolerance) else {
                grown_at.push(if last > 0.0 {
                    [f64::INFINITY; 2]
                } else {
                    [0.0; 2]
                });
                continue;
            };
            let gap = (pair[1].point - pair[0].point).length();
            let split = (budget > 0 && stray <= 0.5 * before)
                .then(|| (section.settle)(at(0.5), &pair[0]))
                .flatten()
                .filter(|q| {
                    (q.point - pair[0].point).length() < gap
                        && (q.point - pair[1].point).length() < gap
                });
            if let Some(q) = split {
                grown.push(q);
                grown_at.extend([[stray, last], [stray, last]]);
                budget -= 1;
            } else {
                grown_at.push([0.0; 2]);
            }
        }
        grown.push(chain[chain.len() - 1]);
        if grown.len() == chain.len() {
            return Ok(curve);
        }
        *chain = grown;
        split_at = grown_at;
    }
}

/// Chain intersection points into connected components using proximity.
///
/// Points within `threshold` distance are considered connected. Returns
/// ordered chains (each chain is a connected component, ordered by
/// nearest-neighbor walk). Closed loops are detected when the last
/// point is within `threshold` of the first.
#[must_use]
pub fn chain_intersection_points(
    points: &[IntersectionPoint],
    threshold: f64,
) -> Vec<Vec<IntersectionPoint>> {
    if points.is_empty() {
        return Vec::new();
    }

    let n = points.len();
    let threshold_sq = threshold * threshold;

    // Build adjacency: for each point, find neighbors within threshold.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = points[i].point - points[j].point;
            if d.x().madd(d.x(), d.y().madd(d.y(), d.z() * d.z())) < threshold_sq {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }

    // BFS to find connected components.
    let mut visited = vec![false; n];
    let mut components: Vec<Vec<usize>> = Vec::new();

    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut component = Vec::new();
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(start);
        visited[start] = true;
        while let Some(idx) = queue.pop_front() {
            component.push(idx);
            for &neighbor in &adj[idx] {
                if !visited[neighbor] {
                    visited[neighbor] = true;
                    queue.push_back(neighbor);
                }
            }
        }
        components.push(component);
    }

    // Order each component via nearest-neighbor walk.
    let mut chains = Vec::with_capacity(components.len());
    for comp in &components {
        if comp.is_empty() {
            continue;
        }

        // Find endpoint: a point with degree <= 1 in the adjacency (within component).
        let start_idx = comp
            .iter()
            .copied()
            .min_by_key(|&i| adj[i].iter().filter(|&&j| comp.contains(&j)).count())
            .unwrap_or(comp[0]);

        let mut chain = Vec::with_capacity(comp.len());
        let mut used = vec![false; n];
        let mut current = start_idx;
        used[current] = true;
        chain.push(points[current]);

        for _ in 1..comp.len() {
            // Find nearest unused point in the component.
            let mut best_dist = f64::MAX;
            let mut best_idx = None;
            for &idx in comp {
                if used[idx] {
                    continue;
                }
                let d = points[current].point - points[idx].point;
                let dist_sq = d.x().madd(d.x(), d.y().madd(d.y(), d.z() * d.z()));
                if dist_sq < best_dist {
                    best_dist = dist_sq;
                    best_idx = Some(idx);
                }
            }

            if let Some(next) = best_idx {
                used[next] = true;
                chain.push(points[next]);
                current = next;
            } else {
                break;
            }
        }

        chains.push(chain);
    }

    chains
}
