//! The range of a surface's `(u, v)` that a face covers.
//!
//! A line of constant `u` that meets no edge lies wholly in the face or
//! wholly off it. So the range is what the edges cover, and each gap between
//! them, whose side one point tells: a ball with a hole in its side has all
//! of the turn, though its one edge covers a part.

use std::f64::consts::{FRAC_PI_2, TAU};

use brepkit_math::madd::Madd;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::traits::ParametricSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::{FaceId, FaceSurface};

use brepkit_math::nurbs::surface::NurbsSurface;

use super::boundary::{
    BoundaryEdge, edge_pieces, edges_along, off_surface_reach, point_on_surface,
};
use crate::CheckError;
use crate::classify::boundary::{face_contains_each, nurbs_periods};

/// A parameter's least and greatest value.
pub type Range = (f64, f64);

/// Readings taken in each piece of an edge before its turning points are
/// searched for. Two turns closer than this to each other are not seen.
const PIECE_STEPS: u32 = 24;

/// Places read along a parameter, less one, to tell if it moves no point.
const ACROSS: u32 = 7;

/// Gaps no wider than this part of a parameter's whole length are rounding.
const GAP: f64 = 1e-9;

/// Readings taken between two samples of an edge at most. An edge on a round
/// wall's axis has a turn there that is only rounding, and no halving ends it.
const MOST_READINGS: usize = 1024;

/// One parameter of a surface.
#[derive(Clone, Copy)]
struct Axis {
    /// The whole range, where it has ends, or one period from its start.
    whole: Option<Range>,
    periodic: bool,
    /// Whether the surface narrows to a point at 0, where a face can end with
    /// no edge.
    tip: bool,
}

impl Axis {
    const TURN: Self = Self {
        whole: Some((0.0, TAU)),
        periodic: true,
        tip: false,
    };
    const ENDLESS: Self = Self {
        whole: None,
        periodic: false,
        tip: false,
    };
    const FROM_APEX: Self = Self {
        tip: true,
        ..Self::ENDLESS
    };

    fn period(self) -> Option<f64> {
        self.whole.filter(|_| self.periodic).map(|(a, b)| b - a)
    }

    /// `x`, or its copy a whole number of periods off, nearest `near`.
    fn beside(self, x: f64, near: f64) -> f64 {
        self.period()
            .map_or(x, |p| p.madd(((near - x) / p).round(), x))
    }
}

type Uv = (f64, f64);

/// A surface as the range reads it.
struct Chart<'a> {
    axes: [Axis; 2],
    /// A point's `(u, v)`, searched for from a neighbour's.
    locate: &'a dyn Fn(Point3, Option<Uv>) -> Option<Uv>,
    /// Whether `u`, and whether `v`, has no value of its own there, as `u` at
    /// a pole or an apex.
    pole: &'a dyn Fn(Uv) -> [bool; 2],
    evaluate: &'a dyn Fn(Uv) -> Point3,
}

/// A reading of an edge: where along it, and its `(u, v)`, each only where it
/// has a value.
type Reading = (f64, [Option<f64>; 2]);

fn read(chart: &Chart<'_>, edge: &BoundaryEdge<'_>, t: f64, seed: Option<Uv>) -> Option<Reading> {
    let uv = (chart.locate)(edge.point_at(t), seed)?;
    let [no_u, no_v] = (chart.pole)(uv);
    Some((t, [(!no_u).then_some(uv.0), (!no_v).then_some(uv.1)]))
}

/// The edge read from `a` to `b`, `a` already read: halved where a parameter
/// turns by more than an eighth of its period, which a copy a period off
/// could be taken for. `None` where `out` would hold more than `most`.
fn follow(
    chart: &Chart<'_>,
    edge: &BoundaryEdge<'_>,
    a: Reading,
    b: f64,
    (depth, most): (u32, usize),
    out: &mut Vec<Reading>,
) -> Option<()> {
    if out.len() >= most {
        return None;
    }
    let seed = a.1[0].zip(a.1[1]);
    let end = read(chart, edge, b, seed)?;
    let wide = (0..2).any(|k| match (a.1[k], end.1[k], chart.axes[k].period()) {
        (Some(x), Some(y), Some(p)) => (chart.axes[k].beside(y, x) - x).abs() > p / 8.0,
        _ => false,
    });
    if wide && depth > 0 {
        let mid = 0.5 * (a.0 + b);
        follow(chart, edge, a, mid, (depth - 1, most), out)?;
        let from = *out.last()?;
        return follow(chart, edge, from, b, (depth - 1, most), out);
    }
    out.push(end);
    Some(())
}

/// Whether a parameter has no value at a reading.
fn lacks(reading: &Reading) -> bool {
    reading.1.iter().any(Option::is_none)
}

/// The readings on the way from `near` to `pole`, where a parameter has no
/// value: the last one is at the pole, with the limit the parameter runs to.
fn approach(
    chart: &Chart<'_>,
    edge: &BoundaryEdge<'_>,
    near: Reading,
    pole: Reading,
) -> Vec<Reading> {
    const HALVINGS: u32 = 14;
    const DEPTH: u32 = 8;
    let mut way = vec![near];
    for i in 1..=HALVINGS {
        let t = (near.0 - pole.0).madd(0.5_f64.powi(i.cast_signed()), pole.0);
        let (known, last) = (way.len(), way[way.len() - 1]);
        let read_on = follow(
            chart,
            edge,
            last,
            t,
            (DEPTH, known + MOST_READINGS),
            &mut way,
        )
        .is_some();
        if !read_on || way[known..].iter().any(lacks) {
            way.truncate(known);
            break;
        }
    }
    let last = way[way.len() - 1];
    let before = way.len().checked_sub(2).map(|i| way[i]);
    let limit = |k: usize| {
        let x = last.1[k]?;
        let Some(before) = before else {
            return Some(x);
        };
        let on = (pole.0 - last.0) / (last.0 - before.0);
        Some((x - chart.axes[k].beside(before.1[k]?, x)).madd(on, x))
    };
    let end = [0, 1].map(|k| pole.1[k].or_else(|| limit(k)));
    way.push((pole.0, end));
    way.remove(0);
    way
}

/// The edge's readings with the way to each pole on it filled in.
fn with_ways_to_poles(
    chart: &Chart<'_>,
    edge: &BoundaryEdge<'_>,
    readings: &[Reading],
) -> Vec<Reading> {
    let mut out = Vec::with_capacity(readings.len());
    for (i, &here) in readings.iter().enumerate() {
        if !lacks(&here) {
            out.push(here);
            continue;
        }
        let beside = |j: Option<usize>| j.and_then(|j| readings.get(j)).filter(|r| !lacks(r));
        if let Some(&near) = beside(i.checked_sub(1)) {
            out.extend(approach(chart, edge, near, here));
        }
        out.push(here);
        if let Some(&near) = beside(Some(i + 1)) {
            out.extend(approach(chart, edge, near, here).into_iter().rev());
        }
    }
    out
}

/// The most a parameter reaches between two readings of an edge, on the side
/// `sign` gives, by golden sections.
fn turning_point(
    chart: &Chart<'_>,
    edge: &BoundaryEdge<'_>,
    (mut a, mut b): (f64, f64),
    near: [f64; 2],
    k: usize,
    sign: f64,
) -> Option<f64> {
    let golden = 0.5 * (5.0_f64.sqrt() - 1.0);
    let at = |t: f64| -> Option<f64> {
        let x = read(chart, edge, t, Some((near[0], near[1])))?.1[k]?;
        Some(sign * chart.axes[k].beside(x, near[k]))
    };
    let (mut c, mut d) = (b - golden * (b - a), golden.madd(b - a, a));
    let (mut at_c, mut at_d) = (at(c)?, at(d)?);
    for _ in 0..48 {
        if at_c >= at_d {
            (b, d, at_d) = (d, c, at_c);
            c = b - golden * (b - a);
            at_c = at(c)?;
        } else {
            (a, c, at_c) = (c, d, at_d);
            d = golden.madd(b - a, a);
            at_d = at(d)?;
        }
    }
    Some(sign * at_c.max(at_d))
}

/// The runs of each parameter an edge covers, one for each stretch on which
/// the parameter has a value.
fn runs_of(chart: &Chart<'_>, edge: &BoundaryEdge<'_>) -> Option<[Vec<Range>; 2]> {
    const MOST_HALVINGS: u32 = 40;
    let mut readings = vec![read(chart, edge, edge.from, None)?];
    for (from, to) in edge_pieces(edge) {
        for i in 1..=PIECE_STEPS {
            let t = (to - from).madd(f64::from(i) / f64::from(PIECE_STEPS), from);
            let last = *readings.last()?;
            let limits = (MOST_HALVINGS, readings.len() + MOST_READINGS);
            follow(chart, edge, last, t, limits, &mut readings)?;
        }
    }
    let readings = with_ways_to_poles(chart, edge, &readings);
    let mut out = [Vec::new(), Vec::new()];
    for (k, runs) in out.iter_mut().enumerate() {
        let axis = chart.axes[k];
        let broken = axis.period().map_or(f64::INFINITY, |p| p / 8.0);
        let mut stretch: Vec<(usize, f64)> = Vec::new();
        for i in 0..=readings.len() {
            let here = readings.get(i).and_then(|r| r.1[k]);
            let carried = here.map(|x| stretch.last().map_or(x, |&(_, y)| axis.beside(x, y)));
            let goes_on = match (carried, stretch.last()) {
                (Some(x), Some(&(_, y))) => (x - y).abs() <= broken,
                _ => false,
            };
            if !goes_on && !stretch.is_empty() {
                runs.push(span_of(chart, edge, &readings, &stretch, k));
                stretch.clear();
            }
            if let Some(x) = if goes_on { carried } else { here } {
                stretch.push((i, x));
            }
        }
    }
    Some(out)
}

/// The least and greatest value of a stretch of an edge's readings, its
/// turning points searched for between them.
fn span_of(
    chart: &Chart<'_>,
    edge: &BoundaryEdge<'_>,
    readings: &[Reading],
    stretch: &[(usize, f64)],
    k: usize,
) -> Range {
    // Of an interval: where one that turns beside its end has risen from it.
    const BESIDE: f64 = 1e-4;
    let at = |(i, x): (usize, f64)| {
        let other = readings[i].1[1 - k].unwrap_or(0.0);
        if k == 0 { [x, other] } else { [other, x] }
    };
    let side = |sign: f64| {
        let mut best = stretch
            .iter()
            .map(|s| sign * s.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let least = stretch
            .iter()
            .map(|s| sign * s.1)
            .fold(f64::INFINITY, f64::min);
        let rounding = 4.0 * f64::EPSILON * best.abs().max(least.abs());
        let whole = chart.axes[k].whole.map_or(0.0, |(a, b)| b - a);
        // Along an edge of constant parameter each turn is rounding.
        if best - least <= rounding.max(GAP * whole) {
            return sign * best;
        }
        let slack = rounding.max(1e-12 * (best - least));
        let mut search = |between: (f64, f64), near: [f64; 2]| {
            if let Some(x) = turning_point(chart, edge, between, near, k, sign) {
                best = best.max(sign * x);
            }
        };
        for w in stretch.windows(3) {
            let [before, mid, after] = [w[0], w[1], w[2]];
            let (x, y, z) = (sign * before.1, sign * mid.1, sign * after.1);
            if y < x || y < z || (y - x).max(y - z) <= slack {
                continue;
            }
            search((readings[before.0].0, readings[after.0].0), at(mid));
        }
        let from_end = |i: usize| stretch.len().checked_sub(i).and_then(|i| stretch.get(i));
        for (end, next) in [
            (stretch.first(), stretch.get(1)),
            (from_end(1), from_end(2)),
        ] {
            let Some((&end, &next)) = end.zip(next) else {
                continue;
            };
            let (from, to) = (readings[end.0].0, readings[next.0].0);
            if sign * end.1 < sign * next.1 || from.total_cmp(&to).is_eq() {
                continue;
            }
            let near = at(end);
            let beside = read(
                chart,
                edge,
                (to - from).madd(BESIDE, from),
                Some((near[0], near[1])),
            );
            let rises = beside
                .and_then(|r| r.1[k])
                .is_some_and(|x| sign * chart.axes[k].beside(x, end.1) > sign.madd(end.1, slack));
            if rises {
                search((from, to), near);
            }
        }
        sign * best
    };
    (side(-1.0), side(1.0))
}

/// The runs of `[0, period]` that `runs` cover, in order and apart by more
/// than `slack`.
fn merged(runs: &[Range], period: f64, slack: f64) -> Vec<Range> {
    let mut cut = Vec::new();
    for &(lo, hi) in runs {
        if hi - lo >= period - slack {
            return vec![(0.0, period)];
        }
        let start = lo.rem_euclid(period);
        let end = start + (hi - lo);
        cut.push((start, end.min(period)));
        if end > period {
            cut.push((0.0, end - period));
        }
    }
    cut.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<Range> = Vec::new();
    for (lo, hi) in cut {
        match out.last_mut() {
            Some(last) if lo <= last.1 + slack => last.1 = last.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    out
}

/// Whether the face holds the lines of constant parameter at each of these.
type Holds<'a> = &'a dyn Fn(&[f64]) -> Result<Vec<bool>, CheckError>;

/// The one run round a period that the edges' `runs` and the gaps in the
/// face cover.
fn round(
    (start, period): (f64, f64),
    runs: &[Range],
    holds: Holds<'_>,
) -> Result<Option<Range>, CheckError> {
    let slack = GAP * period;
    let shifted: Vec<Range> = runs.iter().map(|r| (r.0 - start, r.1 - start)).collect();
    let covered = merged(&shifted, period, slack);
    let whole = (start, start + period);
    let Some(&first) = covered.first() else {
        return Ok(Some(whole));
    };
    let nexts = covered
        .iter()
        .skip(1)
        .copied()
        .chain([(first.0 + period, 0.0)]);
    let gaps: Vec<Range> = covered
        .iter()
        .zip(nexts)
        .map(|(run, next)| (run.1, next.0))
        .filter(|gap| gap.1 - gap.0 > slack)
        .collect();
    let middles: Vec<f64> = gaps.iter().map(|g| 0.5f64.madd(g.0 + g.1, start)).collect();
    let held = holds(&middles)?;
    let off = gaps.iter().zip(held).filter(|&(_, held)| !held);
    let widest = off.max_by(|(a, _), (b, _)| (a.1 - a.0).total_cmp(&(b.1 - b.0)));
    let Some((&(end, next), _)) = widest else {
        return Ok(Some(whole));
    };
    let from = if next > period - slack {
        next - period
    } else {
        next
    };
    let width = period - (next - end);
    Ok((width > f64::EPSILON * period).then_some((start + from, start + from + width)))
}

/// The run between two ends that the edges' `runs` and what the face holds
/// past them cover. With no ends, a face round the surface's `tip` reaches it.
fn straight(
    whole: Option<Range>,
    tip: bool,
    runs: &[Range],
    holds: Holds<'_>,
) -> Result<Option<Range>, CheckError> {
    let lo = runs.iter().map(|r| r.0).fold(f64::INFINITY, f64::min);
    let hi = runs.iter().map(|r| r.1).fold(f64::NEG_INFINITY, f64::max);
    let Some((least, most)) = whole else {
        let near = if lo > 0.0 { lo } else { hi };
        let reaches = tip && lo * hi > 0.0 && holds(&[0.5 * near])?.contains(&true);
        let (lo, hi) = if reaches {
            (lo.min(0.0), hi.max(0.0))
        } else {
            (lo, hi)
        };
        return Ok((lo < hi).then_some((lo, hi)));
    };
    if lo > hi {
        return Ok(whole);
    }
    let slack = GAP * (most - least);
    let past = holds(&[0.5 * (least + lo), 0.5 * (hi + most)])?;
    let held = |i: usize| past.get(i).copied().unwrap_or(false);
    let low = if lo <= least + slack || held(0) {
        least
    } else {
        lo
    };
    let high = if hi >= most - slack || held(1) {
        most
    } else {
        hi
    };
    Ok((low < high).then_some((low, high)))
}

fn range_in(
    topo: &Topology,
    face_id: FaceId,
    chart: &Chart<'_>,
) -> Result<Option<(Range, Range)>, CheckError> {
    let face = topo.face(face_id)?;
    let mut ids = vec![face.outer_wire()];
    ids.extend_from_slice(face.inner_wires());
    let mut runs = [Vec::new(), Vec::new()];
    for &id in &ids {
        for edge in edges_along(topo, id)?.0 {
            let Some([u, v]) = runs_of(chart, &edge) else {
                return Ok(None);
            };
            runs[0].extend(u);
            runs[1].extend(v);
        }
    }
    // A line of constant `u` that the edges do not meet is bounded, so it
    // can lie in the face, only where `v` is.
    let bounded = |k: usize| chart.axes[k].whole.is_some();
    let holds = |k: usize, at: &[f64]| -> Result<Vec<bool>, CheckError> {
        let Some((a, b)) = chart.axes[1 - k].whole else {
            return Ok(vec![false; at.len()]);
        };
        let across = (b - a).madd(0.437, a);
        let points: Vec<Point3> = at
            .iter()
            .map(|&x| (chart.evaluate)(if k == 0 { (x, across) } else { (across, x) }))
            .collect();
        face_contains_each(topo, face_id, &points)
    };
    let mut out = [None, None];
    for (k, range) in out.iter_mut().enumerate() {
        let axis = chart.axes[k];
        let on_axis = |at: &[f64]| holds(k, at);
        *range = match (axis.whole, axis.period()) {
            (Some((start, _)), Some(period)) => round((start, period), &runs[k], &on_axis)?,
            (whole, _) => {
                let open = whole.filter(|_| chart.axes[1 - k].periodic && bounded(1 - k));
                straight(open, axis.tip, &runs[k], &on_axis)?
            }
        };
    }
    Ok(out[0].zip(out[1]))
}

/// `size` is the surface's own about a point, against which an edge lies off
/// it, and `narrows` whether its turns shrink to a point.
fn on_analytic<S: ParametricSurface>(
    topo: &Topology,
    face_id: FaceId,
    surface: &S,
    v: Axis,
    narrows: bool,
    size: &dyn Fn(Point3) -> f64,
    locate: &dyn Fn(Point3) -> Uv,
) -> Result<Option<(Range, Range)>, CheckError> {
    const OFF: f64 = 1e-3;
    // A file's six decimals leave a vertex this far off an apex.
    const NEAR: f64 = 1e-6;
    let linear = Tolerance::new().linear;
    let chart = Chart {
        axes: [Axis::TURN, v],
        locate: &|p, _| {
            let (u, v) = locate(p);
            let off = (surface.evaluate(u, v) - p).length();
            (off <= OFF.madd(size(p), NEAR)).then_some((u, v))
        },
        pole: &|(u, v)| {
            let across = surface.evaluate(u, v) - surface.evaluate(u + 0.5 * TAU, v);
            [narrows && across.length() <= linear, false]
        },
        evaluate: &|(u, v)| surface.evaluate(u, v),
    };
    range_in(topo, face_id, &chart)
}

/// `(u, v)` moved back by whole turns into the surface's own range, where it
/// can be evaluated.
///
/// Only a parameter of a direction that closes on itself moves. [`face_range`]
/// gives such ends for a face across the closing.
#[must_use]
pub fn in_domain(surface: &NurbsSurface, (u, v): Uv) -> Uv {
    let (du, dv) = (surface.domain_u(), surface.domain_v());
    let past = |x: f64, (a, b): Range| x < a || x > b;
    if !past(u, du) && !past(v, dv) {
        return (u, v);
    }
    let (round_u, round_v) = nurbs_periods(surface);
    let back = |x: f64, own: Range, period: Option<f64>| match period {
        Some(p) if past(x, own) => own.0 + (x - own.0).rem_euclid(p),
        _ => x,
    };
    (back(u, du, round_u), back(v, dv, round_v))
}

/// The range of `u` and of `v` that a face covers on its surface.
///
/// On a parameter that closes on itself the range is one run, which starts in
/// the surface's own range and ends past it where the face lies across its
/// start: `u` from 5.5 to 7.1, for example. A face that goes all the way
/// round has the surface's own range.
///
/// `None` for a plane, which has no parameters of its own ([`plane_range`]
/// takes its axes), for a face with no extent, and where an edge has no
/// readable way in `(u, v)`, as one off the surface can.
///
/// # Errors
///
/// Returns an error if topology lookups fail.
pub fn face_range(topo: &Topology, face_id: FaceId) -> Result<Option<(Range, Range)>, CheckError> {
    match topo.face(face_id)?.surface() {
        FaceSurface::Plane { .. } => Ok(None),
        FaceSurface::Cylinder(s) => on_analytic(
            topo,
            face_id,
            s,
            Axis::ENDLESS,
            false,
            &|_| s.radius(),
            &|p| s.project_point(p),
        ),
        FaceSurface::Cone(s) => on_analytic(
            topo,
            face_id,
            s,
            Axis::FROM_APEX,
            true,
            &|p| (p - s.apex()).length(),
            &|p| {
                // Before the apex the surface's `u` runs from the other side.
                let (u, v) = s.project_point(p);
                (if v < 0.0 { u + 0.5 * TAU } else { u }, v)
            },
        ),
        FaceSurface::Sphere(s) => {
            let v = Axis {
                whole: Some((-FRAC_PI_2, FRAC_PI_2)),
                periodic: false,
                tip: false,
            };
            on_analytic(topo, face_id, s, v, true, &|_| s.radius(), &|p| {
                s.project_point(p)
            })
        }
        FaceSurface::Torus(s) => on_analytic(
            topo,
            face_id,
            s,
            Axis::TURN,
            true,
            &|_| s.major_radius() + s.minor_radius(),
            &|p| s.project_point_nearest(p),
        ),
        FaceSurface::Nurbs(s) => {
            let (du, dv) = (s.domain_u(), s.domain_v());
            let axis = |whole, periodic| Axis {
                whole: Some(whole),
                periodic,
                tip: false,
            };
            let (round_u, round_v) = nurbs_periods(s);
            let reach = off_surface_reach(s);
            let linear = Tolerance::new().linear;
            let chart = Chart {
                axes: [axis(du, round_u.is_some()), axis(dv, round_v.is_some())],
                locate: &|p, seed| point_on_surface(s, p, seed, reach),
                pole: &|(u, v)| {
                    let (u, v) = in_domain(s, (u, v));
                    let p = ParametricSurface::evaluate(s, u, v);
                    let on_one_point = |(a, b): Range, at: &dyn Fn(f64) -> Point3| {
                        (0..=ACROSS).all(|i| {
                            let x = (b - a).madd(f64::from(i) / f64::from(ACROSS), a);
                            (at(x) - p).length() <= linear
                        })
                    };
                    [
                        on_one_point(du, &|x| ParametricSurface::evaluate(s, x, v)),
                        on_one_point(dv, &|x| ParametricSurface::evaluate(s, u, x)),
                    ]
                },
                evaluate: &|uv| {
                    let (u, v) = in_domain(s, uv);
                    ParametricSurface::evaluate(s, u, v)
                },
            };
            range_in(topo, face_id, &chart)
        }
    }
}

/// The range a face covers along two axes from `origin`, for a plane face.
///
/// `None` for a face with no extent.
///
/// # Errors
///
/// Returns an error if topology lookups fail.
pub fn plane_range(
    topo: &Topology,
    face_id: FaceId,
    origin: Point3,
    (u_axis, v_axis): (Vec3, Vec3),
) -> Result<Option<(Range, Range)>, CheckError> {
    let chart = Chart {
        axes: [Axis::ENDLESS; 2],
        locate: &|p, _| Some(((p - origin).dot(u_axis), (p - origin).dot(v_axis))),
        pole: &|_| [false; 2],
        evaluate: &|(u, v)| origin + u_axis * u + v_axis * v,
    };
    range_in(topo, face_id, &chart)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use brepkit_math::curves::{Circle3D, Ellipse3D};
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::nurbs::knot_ops::closed_curve_span;
    use brepkit_math::surfaces::{ConicalSurface, CylindricalSurface, SphericalSurface};
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::Face;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    fn assert_range(found: (Range, Range), wanted: [f64; 4], within: f64) {
        let ((a, b), (c, d)) = found;
        assert!(
            [a, b, c, d]
                .iter()
                .zip(wanted)
                .all(|(x, y)| (x - y).abs() < within),
            "{found:?}, expected {wanted:?}"
        );
    }

    /// A window across the seam of a wall on periodic cubic knots, whose first
    /// and last control rows lie apart: one run, past the surface's end, whose
    /// corners are the face's.
    #[test]
    fn a_window_across_the_seam_of_periodic_knots_is_one_run() {
        let (degree, n) = (3, 8_u32);
        let knots: Vec<f64> = (0..n + 7).map(f64::from).collect();
        let ring = |z: f64| -> Vec<Point3> {
            (0..n + 3)
                .map(|k| {
                    let turn = TAU * f64::from(k % n) / f64::from(n);
                    Point3::new(3.0 * turn.cos(), 2.0 * turn.sin(), z)
                })
                .collect()
        };
        let rows = ring(0.0).into_iter().zip(ring(1.0));
        let wall = NurbsSurface::new(
            degree,
            1,
            knots.clone(),
            vec![0.0, 0.0, 1.0, 1.0],
            rows.map(|(a, b)| vec![a, b]).collect(),
            vec![vec![1.0; 2]; ring(0.0).len()],
        )
        .unwrap();
        let (lo, hi) = wall.domain_u();
        let (from, to, heights) = (hi - 1.2, lo + 1.3, [0.25, 0.75]);
        let mut topo = Topology::new();
        let mut side =
            |u: f64| heights.map(|z| topo.add_vertex(Vertex::new(wall.evaluate(u, z), 1e-7)));
        let (a, b) = (side(from), side(to));
        let arcs = [0, 1].map(|i| {
            let points = ring(heights[i]);
            let weights = vec![1.0; points.len()];
            let rim = NurbsCurve::new(degree, knots.clone(), points, weights).unwrap();
            let arc = closed_curve_span(&rim, from, to).unwrap();
            topo.add_edge(Edge::new(a[i], b[i], EdgeCurve::NurbsCurve(arc)))
        });
        let up = topo.add_edge(Edge::new(b[0], b[1], EdgeCurve::Line));
        let down = topo.add_edge(Edge::new(a[0], a[1], EdgeCurve::Line));
        let wire = [(arcs[0], true), (up, true), (arcs[1], false), (down, false)]
            .map(|(edge, forward)| OrientedEdge::new(edge, forward));
        let wire = topo.add_wire(Wire::new(wire.to_vec(), true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(wall.clone())));

        let found = face_range(&topo, face).unwrap().unwrap();
        assert_range(found, [from, to + (hi - lo), 0.25, 0.75], 1e-6);
        let (u, v) = in_domain(&wall, (found.0.1, found.1.0));
        let corner = topo.vertex(b[0]).unwrap().point();
        assert!((wall.evaluate(u, v) - corner).length() < 1e-6);
    }

    /// A patch whose `v` shrinks to a point at `u = 0`, and a face on it from
    /// that point over a part of `v`, with and without an edge at the point.
    #[test]
    fn a_face_from_a_point_where_v_has_no_value_keeps_its_part_of_v() {
        let tip = Point3::new(1.0, 2.0, 0.5);
        let (low, high) = (Point3::new(4.0, 0.0, 0.0), Point3::new(4.0, 5.0, 1.0));
        let patch = NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![vec![tip, tip], vec![low, high]],
            vec![vec![1.0; 2]; 2],
        )
        .unwrap();
        for point_edge in [false, true] {
            let mut topo = Topology::new();
            let corners = [tip, patch.evaluate(1.0, 0.2), patch.evaluate(1.0, 0.7)]
                .map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
            let mut line = |a: usize, b: usize| {
                let edge = Edge::new(corners[a], corners[b], EdgeCurve::Line);
                OrientedEdge::new(topo.add_edge(edge), true)
            };
            let mut wire = vec![line(0, 1), line(1, 2), line(2, 0)];
            if point_edge {
                wire.push(line(0, 0));
            }
            let wire = topo.add_wire(Wire::new(wire, true).unwrap());
            let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(patch.clone())));
            let found = face_range(&topo, face).unwrap().unwrap();
            assert_range(found, [0.0, 1.0, 0.2, 0.7], 1e-6);
        }
    }

    /// The small cap a plane through a ball's pole cuts off: its one edge runs
    /// through the pole, and `u` covers half a turn beside it.
    #[test]
    fn a_cap_whose_rim_runs_through_the_pole_covers_half_a_turn() {
        for split_at_pole in [true, false] {
            let centre = Point3::new(0.0, 0.0, 0.0);
            let ball = SphericalSurface::new(centre, 5.0).unwrap();
            let normal = Vec3::new(2.0, 0.0, 1.0).normalize().unwrap();
            let middle = centre + normal * (5.0 / 5.0_f64.sqrt());
            let to_pole = Point3::new(0.0, 0.0, 5.0) - middle;
            let ahead = to_pole.normalize().unwrap();
            let across = normal.cross(ahead);
            let rim = Circle3D::with_axes(middle, normal, to_pole.length(), ahead, across).unwrap();
            let at = if split_at_pole { 0.0 } else { 1.0 };
            let mut topo = Topology::new();
            let vertex = topo.add_vertex(Vertex::new(rim.evaluate(at), 1e-7));
            let edge = topo.add_edge(Edge::new(vertex, vertex, EdgeCurve::Circle(rim)));
            let wire = Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap();
            let wire = topo.add_wire(wire);
            let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Sphere(ball)));
            let ((a, b), (_, top)) = face_range(&topo, face).unwrap().unwrap();
            assert!((b - a - 0.5 * TAU).abs() < 1e-6, "{a} to {b}");
            assert!((top - FRAC_PI_2).abs() < 1e-7, "{top}");
        }
    }

    /// A cone face round its apex, whose one edge is a level or a slanted rim
    /// and which has no vertex at the apex, on either nappe: `v` starts at the
    /// apex.
    #[test]
    fn a_cone_face_round_its_apex_reaches_it() {
        let apex = Point3::new(1.0, -2.0, 0.5);
        let axis = Vec3::new(0.3, 0.4, 1.0).normalize().unwrap();
        let cone = ConicalSurface::new(apex, axis, 0.125 * TAU).unwrap();
        let root = 2.0_f64.sqrt();
        for side in [1.0, -1.0] {
            let along = axis * side;
            let across = cone.x_axis();
            // The plane z = 5 + x / 2 from the apex: x from -10/3 to 10.
            let normal = (along - across * 0.5).normalize().unwrap();
            let middle = apex + across * (10.0 / 3.0) + along * (20.0 / 3.0);
            let (long, short) = (10.0 / 3.0 * 5.0_f64.sqrt(), 10.0 / 3.0_f64.sqrt());
            let level = Circle3D::new(apex + along * 5.0, along, 5.0).unwrap();
            let ahead = (across + along * 0.5).normalize().unwrap();
            let slanted =
                Ellipse3D::with_axes(middle, normal, long, short, ahead, normal.cross(ahead))
                    .unwrap();
            for (start, rim, reach) in [
                (level.evaluate(0.0), EdgeCurve::Circle(level), 5.0 * root),
                (
                    slanted.evaluate(0.0),
                    EdgeCurve::Ellipse(slanted),
                    10.0 * root,
                ),
            ] {
                let mut topo = Topology::new();
                let vertex = topo.add_vertex(Vertex::new(start, 1e-7));
                let edge = topo.add_edge(Edge::new(vertex, vertex, rim));
                let wire = Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap();
                let wire = topo.add_wire(wire);
                let face = Face::new(wire, vec![], FaceSurface::Cone(cone.clone()));
                let face = topo.add_face(face);
                let found = face_range(&topo, face).unwrap().unwrap();
                let (low, high) = if side > 0.0 {
                    (0.0, reach)
                } else {
                    (-reach, 0.0)
                };
                assert_range(found, [0.0, TAU, low, high], 1e-6);
            }
        }
    }

    /// A face on a cylinder with an edge along the cylinder's axis, where `u`
    /// is rounding alone: no range, and no endless search for one.
    #[test]
    fn an_edge_on_the_axis_of_its_wall_gives_no_range() {
        let origin = Point3::new(0.1, -2.3, 0.7);
        let axis = Vec3::new(0.3, 0.4, 1.0).normalize().unwrap();
        for radius in [2.0, 5e-8] {
            let wall = CylindricalSurface::new(origin, axis, radius).unwrap();
            let mut topo = Topology::new();
            let ends =
                [1.0 / 3.0, 7.1].map(|t| topo.add_vertex(Vertex::new(origin + axis * t, 1e-7)));
            let edge = topo.add_edge(Edge::new(ends[0], ends[1], EdgeCurve::Line));
            let wire = [true, false].map(|forward| OrientedEdge::new(edge, forward));
            let wire = topo.add_wire(Wire::new(wire.to_vec(), true).unwrap());
            let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(wall)));
            let found = face_range(&topo, face).unwrap();
            assert!(found.is_none(), "radius {radius}: {found:?}");
        }
    }

    /// A quarter of a cylinder thinner than a surface's turn is long where it
    /// narrows to a point: still a quarter.
    #[test]
    fn a_quarter_of_a_hair_thin_cylinder_covers_a_quarter() {
        let radius = 8e-7;
        let origin = Point3::new(0.0, 0.0, 0.0);
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let wall = CylindricalSurface::new(origin, axis, radius).unwrap();
        let (from, to) = (0.5, 0.5 + 0.25 * TAU);
        let mut topo = Topology::new();
        let corners = [(from, 0.0), (to, 0.0), (to, 1.0), (from, 1.0)]
            .map(|(u, v)| topo.add_vertex(Vertex::new(wall.evaluate(u, v), 1e-9)));
        let arc = |z: f64| {
            let centre = origin + axis * z;
            let (x, y) = (wall.x_axis(), axis.cross(wall.x_axis()));
            EdgeCurve::Circle(Circle3D::with_axes(centre, axis, radius, x, y).unwrap())
        };
        let wire = [
            (Edge::new(corners[0], corners[1], arc(0.0)), true),
            (Edge::new(corners[1], corners[2], EdgeCurve::Line), true),
            (Edge::new(corners[3], corners[2], arc(1.0)), false),
            (Edge::new(corners[3], corners[0], EdgeCurve::Line), true),
        ]
        .map(|(edge, forward)| OrientedEdge::new(topo.add_edge(edge), forward));
        let wire = topo.add_wire(Wire::new(wire.to_vec(), true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cylinder(wall)));
        let found = face_range(&topo, face).unwrap().unwrap();
        assert_range(found, [from, to, 0.0, 1.0], 1e-6);
    }

    /// A quarter of a turn on a cone's far side of the apex: the range's ends
    /// give back the face's corners.
    #[test]
    fn a_face_before_the_apex_reads_the_surface_s_own_turn() {
        let apex = Point3::new(0.0, 0.0, 0.0);
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let cone = ConicalSurface::new(apex, axis, 0.125 * TAU).unwrap();
        let (from, to) = (0.3, 0.3 + 0.25 * TAU);
        let mut topo = Topology::new();
        let corners = [(from, -2.0), (to, -2.0), (to, -1.0), (from, -1.0)]
            .map(|(u, v)| topo.add_vertex(Vertex::new(cone.evaluate(u, v), 1e-7)));
        let arc = |v: f64| {
            let across = cone.evaluate(0.0, v);
            let centre = Point3::new(0.0, 0.0, across.z());
            let x = (across - centre).normalize().unwrap();
            let radius = (across - centre).length();
            EdgeCurve::Circle(Circle3D::with_axes(centre, axis, radius, x, axis.cross(x)).unwrap())
        };
        let wire = [
            (Edge::new(corners[0], corners[1], arc(-2.0)), true),
            (Edge::new(corners[1], corners[2], EdgeCurve::Line), true),
            (Edge::new(corners[3], corners[2], arc(-1.0)), false),
            (Edge::new(corners[3], corners[0], EdgeCurve::Line), true),
        ]
        .map(|(edge, forward)| OrientedEdge::new(topo.add_edge(edge), forward));
        let wire = topo.add_wire(Wire::new(wire.to_vec(), true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cone(cone)));
        let found = face_range(&topo, face).unwrap().unwrap();
        assert_range(found, [from, to, -2.0, -1.0], 1e-9);
    }

    /// An outline with a dip and a rise close to its corner, and a disc far
    /// from the origin: the plane's range reaches the curve's own ends.
    #[test]
    fn a_plane_face_reaches_the_turns_of_its_outline() {
        let (x, y) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let plane = |topo: &mut Topology, edges: Vec<(Edge, bool)>| {
            let run = edges
                .into_iter()
                .map(|(edge, forward)| OrientedEdge::new(topo.add_edge(edge), forward))
                .collect();
            let wire = topo.add_wire(Wire::new(run, true).unwrap());
            let normal = Vec3::new(0.0, 0.0, 1.0);
            topo.add_face(Face::new(
                wire,
                vec![],
                FaceSurface::Plane { normal, d: 0.0 },
            ))
        };
        let origin = Point3::new(0.0, 0.0, 0.0);

        // y = -t + 55 t^2 - 1000/3 t^3 over x = t.
        let poles = [0.0, -1.0 / 3.0, 53.0 / 3.0, 54.0 - 1000.0 / 3.0];
        let poles = [0.0, 1.0, 2.0, 3.0]
            .map(|i| i / 3.0)
            .into_iter()
            .zip(poles)
            .map(|(x, y)| Point3::new(x, y, 0.0))
            .collect();
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let curve = NurbsCurve::new(3, knots, poles, vec![1.0; 4]).unwrap();
        let mut topo = Topology::new();
        let ends = [curve.evaluate(0.0), curve.evaluate(1.0)]
            .map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
        let bent = Edge::new(ends[0], ends[1], EdgeCurve::NurbsCurve(curve.clone()));
        let back = Edge::new(ends[1], ends[0], EdgeCurve::Line);
        let face = plane(&mut topo, vec![(bent, true), (back, true)]);
        let (_, v) = plane_range(&topo, face, origin, (x, y)).unwrap().unwrap();
        let peak = (55.0 + (55.0_f64 * 55.0 - 1000.0).sqrt()) / 1000.0;
        assert!((v.1 - curve.evaluate(peak).y()).abs() < 1e-9, "{v:?}");

        let centre = Point3::new(1e9, 0.0, 0.0);
        let rim = Circle3D::new(centre, Vec3::new(0.0, 0.0, 1.0), 10.0).unwrap();
        let mut topo = Topology::new();
        let start = topo.add_vertex(Vertex::new(rim.evaluate(TAU / 48.0), 1e-7));
        let disc = plane(
            &mut topo,
            vec![(Edge::new(start, start, EdgeCurve::Circle(rim)), true)],
        );
        let (u, _) = plane_range(&topo, disc, origin, (x, y)).unwrap().unwrap();
        assert!((u.1 - (1e9 + 10.0)).abs() < 1e-5, "{u:?}");
    }

    /// The face on `surface` over a box of its `(u, v)`, its edges lines and
    /// arcs of circles round the z axis. A ball's meridian is straight over a
    /// hair.
    fn boxed(
        topo: &mut Topology,
        surface: FaceSurface,
        at: &dyn Fn(f64, f64) -> Point3,
        [u0, u1, v0, v1]: [f64; 4],
        round: bool,
    ) -> FaceId {
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            .map(|(u, v)| topo.add_vertex(Vertex::new(at(u, v), 1e-9)));
        let arc = |v: f64| {
            if !round {
                return EdgeCurve::Line;
            }
            let across = at(0.0, v);
            let centre = Point3::new(0.0, 0.0, across.z());
            let radius = (across - centre).length();
            let (x, y) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
            EdgeCurve::Circle(Circle3D::with_axes(centre, axis, radius, x, y).unwrap())
        };
        let wire = [
            (Edge::new(corners[0], corners[1], arc(v0)), true),
            (Edge::new(corners[1], corners[2], EdgeCurve::Line), true),
            (Edge::new(corners[3], corners[2], arc(v1)), false),
            (Edge::new(corners[3], corners[0], EdgeCurve::Line), true),
        ]
        .map(|(edge, forward)| OrientedEdge::new(topo.add_edge(edge), forward));
        let wire = topo.add_wire(Wire::new(wire.to_vec(), true).unwrap());
        topo.add_face(Face::new(wire, vec![], surface))
    }

    /// Faces close to a pole and an apex without reaching it, and on a patch
    /// far faster in one knot span than in the face's: each keeps its range.
    #[test]
    fn a_face_beside_a_place_where_a_parameter_ends_keeps_its_range() {
        let (apex, up) = (Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        let (from, to) = (0.3, 0.3 + 0.25 * TAU);

        let mut topo = Topology::new();
        let ball = SphericalSurface::new(apex, 1e6).unwrap();
        let range = [from, to, FRAC_PI_2 - 8e-7, FRAC_PI_2 - 4e-7];
        let at = |u: f64, v: f64| ball.evaluate(u, v);
        let face = boxed(
            &mut topo,
            FaceSurface::Sphere(ball.clone()),
            &at,
            range,
            true,
        );
        let found = face_range(&topo, face).unwrap().unwrap();
        assert_range(found, range, 1e-6);

        let mut topo = Topology::new();
        let cone = ConicalSurface::new(apex, up, 0.125 * TAU).unwrap();
        let range = [from, to, 5e-7, 1e-6];
        let at = |u: f64, v: f64| cone.evaluate(u, v);
        let face = boxed(&mut topo, FaceSurface::Cone(cone.clone()), &at, range, true);
        let found = face_range(&topo, face).unwrap().unwrap();
        assert_range((found.0, found.0), [from, to, from, to], 1e-6);

        let mut topo = Topology::new();
        let row = |x: f64| vec![Point3::new(x, 0.0, 0.0), Point3::new(x, 1.0, 0.0)];
        let patch = NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 0.5, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![row(0.0), row(5e7), row(5e7 + 25.0)],
            vec![vec![1.0; 2]; 3],
        )
        .unwrap();
        let range = [0.6, 0.8, 0.2, 0.7];
        let at = |u: f64, v: f64| patch.evaluate(u, v);
        let face = boxed(
            &mut topo,
            FaceSurface::Nurbs(patch.clone()),
            &at,
            range,
            false,
        );
        let found = face_range(&topo, face).unwrap().unwrap();
        assert_range(found, range, 1e-6);
    }

    /// A quarter of a cone whose vertex lies off the apex by a file's last
    /// decimal keeps about its quarter of the turn.
    #[test]
    fn a_vertex_a_hair_off_the_apex_leaves_the_turn() {
        let cone = ConicalSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            0.125 * TAU,
        )
        .unwrap();
        let (from, to, reach) = (0.3, 0.3 + 0.25 * TAU, 2.0);
        let mut topo = Topology::new();
        let corners = [
            Point3::new(-3e-7, -3e-7, 0.0),
            cone.evaluate(from, reach),
            cone.evaluate(to, reach),
        ]
        .map(|p| topo.add_vertex(Vertex::new(p, 1e-6)));
        let across = cone.evaluate(0.0, reach);
        let centre = Point3::new(0.0, 0.0, across.z());
        let radius = (across - centre).length();
        let x = (across - centre).normalize().unwrap();
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let rim = Circle3D::with_axes(centre, axis, radius, x, axis.cross(x)).unwrap();
        let wire = [
            Edge::new(corners[0], corners[1], EdgeCurve::Line),
            Edge::new(corners[1], corners[2], EdgeCurve::Circle(rim)),
            Edge::new(corners[2], corners[0], EdgeCurve::Line),
        ]
        .map(|edge| OrientedEdge::new(topo.add_edge(edge), true));
        let wire = topo.add_wire(Wire::new(wire.to_vec(), true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cone(cone)));
        let found = face_range(&topo, face).unwrap().unwrap();
        let (u, v) = found;
        assert!(
            (v.0.abs() < 1e-5) && (v.1 - reach).abs() < 1e-5,
            "{found:?}"
        );
        // The sides miss the apex, so `u` swings a little past them there.
        assert!(u.0 > from - 0.2 && u.0 <= from + 1e-6, "{found:?}");
        assert!(u.1 < to + 0.2 && u.1 >= to - 1e-6, "{found:?}");
    }
}
