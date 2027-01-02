//! The range of a surface's `(u, v)` that a face covers.
//!
//! A line of constant `u` that meets no edge lies wholly in the face or
//! wholly off it. So the range is what the edges cover, and each gap between
//! them, whose side one point tells: a ball with a hole in its side has all
//! of the turn, though its one edge covers a part.

use std::f64::consts::{FRAC_PI_2, TAU};

use brepkit_math::madd::Madd;
use brepkit_math::traits::ParametricSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::{FaceId, FaceSurface};

use super::boundary::{BoundaryEdge, edge_pieces, off_surface_reach, point_on_surface, wires_of};
use crate::CheckError;
use crate::classify::boundary::face_contains;

/// A parameter's least and greatest value.
pub type Range = (f64, f64);

/// Readings taken in each piece of an edge before its turning points are
/// searched for.
const PIECE_STEPS: u32 = 6;

/// Gaps no wider than this part of a parameter's whole length are rounding.
const GAP: f64 = 1e-9;

/// One parameter of a surface.
#[derive(Clone, Copy)]
struct Axis {
    /// The whole range, where it has ends, or one period from its start.
    whole: Option<Range>,
    periodic: bool,
}

impl Axis {
    const TURN: Self = Self {
        whole: Some((0.0, TAU)),
        periodic: true,
    };
    const ENDLESS: Self = Self {
        whole: None,
        periodic: false,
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
    /// Whether `u` has no value of its own there, as at a pole or an apex.
    pole: &'a dyn Fn(Uv) -> bool,
    evaluate: &'a dyn Fn(Uv) -> Point3,
}

/// A reading of an edge: where along it, and its `(u, v)`, `u` only where it
/// has one.
type Reading = (f64, [Option<f64>; 2]);

fn read(chart: &Chart<'_>, edge: &BoundaryEdge<'_>, t: f64, seed: Option<Uv>) -> Option<Reading> {
    let uv = (chart.locate)(edge.point_at(t), seed)?;
    let u = (!(chart.pole)(uv)).then_some(uv.0);
    Some((t, [u, Some(uv.1)]))
}

/// The edge read from `a` to `b`, `a` already read: halved where a parameter
/// turns by more than an eighth of its period, which a copy a period off
/// could be taken for.
fn follow(
    chart: &Chart<'_>,
    edge: &BoundaryEdge<'_>,
    a: Reading,
    b: f64,
    depth: u32,
    out: &mut Vec<Reading>,
) -> Option<()> {
    let seed = a.1[0].zip(a.1[1]);
    let end = read(chart, edge, b, seed)?;
    let wide = (0..2).any(|k| match (a.1[k], end.1[k], chart.axes[k].period()) {
        (Some(x), Some(y), Some(p)) => (chart.axes[k].beside(y, x) - x).abs() > p / 8.0,
        _ => false,
    });
    if wide && depth > 0 {
        let mid = 0.5 * (a.0 + b);
        follow(chart, edge, a, mid, depth - 1, out)?;
        let from = *out.last()?;
        return follow(chart, edge, from, b, depth - 1, out);
    }
    out.push(end);
    Some(())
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
            follow(chart, edge, last, t, MOST_HALVINGS, &mut readings)?;
        }
    }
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
    let side = |sign: f64| {
        let mut best = stretch
            .iter()
            .map(|s| sign * s.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let slack = 1e-12 * best.abs().max(1.0);
        for w in stretch.windows(3) {
            let [before, mid, after] = [w[0], w[1], w[2]];
            let (x, y, z) = (sign * before.1, sign * mid.1, sign * after.1);
            if y < x || y < z || (y - x).max(y - z) <= slack {
                continue;
            }
            let other = readings[mid.0].1[1 - k].unwrap_or(0.0);
            let near = if k == 0 {
                [mid.1, other]
            } else {
                [other, mid.1]
            };
            let between = (readings[before.0].0, readings[after.0].0);
            if let Some(x) = turning_point(chart, edge, between, near, k, sign) {
                best = best.max(sign * x);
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

/// The one run round a period that the edges' `runs` and the gaps in the
/// face cover.
fn round(
    (start, period): (f64, f64),
    runs: &[Range],
    in_face: &dyn Fn(f64) -> Result<bool, CheckError>,
) -> Result<Range, CheckError> {
    let slack = GAP * period;
    let shifted: Vec<Range> = runs.iter().map(|r| (r.0 - start, r.1 - start)).collect();
    let covered = merged(&shifted, period, slack);
    let whole = (start, start + period);
    let Some(&first) = covered.first() else {
        return Ok(whole);
    };
    let nexts = covered
        .iter()
        .skip(1)
        .copied()
        .chain([(first.0 + period, 0.0)]);
    let mut off: Option<Range> = None;
    for (run, next) in covered.iter().zip(nexts) {
        let gap = (run.1, next.0);
        let wider = off.is_none_or(|o| gap.1 - gap.0 > o.1 - o.0);
        if gap.1 - gap.0 > slack && wider && !in_face(start + 0.5 * (gap.0 + gap.1))? {
            off = Some(gap);
        }
    }
    let Some((end, next)) = off else {
        return Ok(whole);
    };
    let from = if next > period - slack {
        next - period
    } else {
        next
    };
    Ok((start + from, start + from + (period - (next - end))))
}

/// The run between two ends that the edges' `runs` and what the face holds
/// past them cover.
fn straight(
    whole: Option<Range>,
    runs: &[Range],
    in_face: &dyn Fn(f64) -> Result<bool, CheckError>,
) -> Result<Option<Range>, CheckError> {
    let lo = runs.iter().map(|r| r.0).fold(f64::INFINITY, f64::min);
    let hi = runs.iter().map(|r| r.1).fold(f64::NEG_INFINITY, f64::max);
    let Some((least, most)) = whole else {
        return Ok((lo < hi).then_some((lo, hi)));
    };
    if lo > hi {
        return Ok(whole);
    }
    let slack = GAP * (most - least);
    let low = if lo <= least + slack || in_face(0.5 * (least + lo))? {
        least
    } else {
        lo
    };
    let high = if hi >= most - slack || in_face(0.5 * (hi + most))? {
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
        let Some(wires) = wires_of(topo, &[id])? else {
            continue;
        };
        for edge in wires.iter().flatten() {
            let Some([u, v]) = runs_of(chart, edge) else {
                return Ok(None);
            };
            runs[0].extend(u);
            runs[1].extend(v);
        }
    }
    // A line of constant `u` that the edges do not meet is bounded, so it
    // can lie in the face, only where `v` is.
    let bounded = |k: usize| chart.axes[k].whole.is_some();
    let holds = |k: usize, x: f64| -> Result<bool, CheckError> {
        let Some((a, b)) = chart.axes[1 - k].whole else {
            return Ok(false);
        };
        let across = (b - a).madd(0.437, a);
        let uv = if k == 0 { (x, across) } else { (across, x) };
        face_contains(topo, face_id, (chart.evaluate)(uv))
    };
    let mut out = [None, None];
    for (k, range) in out.iter_mut().enumerate() {
        let axis = chart.axes[k];
        let in_face = |x: f64| holds(k, x);
        *range = match (axis.whole, axis.period()) {
            (Some((start, _)), Some(period)) => Some(round((start, period), &runs[k], &in_face)?),
            (whole, _) => {
                let open = whole.filter(|_| chart.axes[1 - k].periodic && bounded(1 - k));
                straight(open, &runs[k], &in_face)?
            }
        };
    }
    Ok(out[0].zip(out[1]))
}

fn on_analytic<S: ParametricSurface>(
    topo: &Topology,
    face_id: FaceId,
    surface: &S,
    v: Axis,
    locate: &dyn Fn(Point3) -> Uv,
) -> Result<Option<(Range, Range)>, CheckError> {
    let chart = Chart {
        axes: [Axis::TURN, v],
        locate: &|p, _| Some(locate(p)),
        pole: &|(u, v)| surface.partial_u(u, v).length() <= 1e-6 * surface.partial_v(u, v).length(),
        evaluate: &|(u, v)| surface.evaluate(u, v),
    };
    range_in(topo, face_id, &chart)
}

/// The range of `u` and of `v` that a face covers on its surface.
///
/// On a parameter that closes on itself the range is one run, which starts in
/// the surface's own range and ends past it where the face lies across its
/// start: `u` from 5.5 to 7.1, for example. A face that goes all the way
/// round has the surface's own range.
///
/// `None` for a plane, which has no parameters of its own ([`plane_range`]
/// takes its axes), and for a face with no extent or whose edges do not lie
/// on its surface.
///
/// # Errors
///
/// Returns an error if topology lookups fail.
pub fn face_range(topo: &Topology, face_id: FaceId) -> Result<Option<(Range, Range)>, CheckError> {
    match topo.face(face_id)?.surface() {
        FaceSurface::Plane { .. } => Ok(None),
        FaceSurface::Cylinder(s) => {
            on_analytic(topo, face_id, s, Axis::ENDLESS, &|p| s.project_point(p))
        }
        FaceSurface::Cone(s) => {
            on_analytic(topo, face_id, s, Axis::ENDLESS, &|p| s.project_point(p))
        }
        FaceSurface::Sphere(s) => {
            let v = Axis {
                whole: Some((-FRAC_PI_2, FRAC_PI_2)),
                periodic: false,
            };
            on_analytic(topo, face_id, s, v, &|p| s.project_point(p))
        }
        FaceSurface::Torus(s) => on_analytic(topo, face_id, s, Axis::TURN, &|p| {
            s.project_point_nearest(p)
        }),
        FaceSurface::Nurbs(s) => {
            let (du, dv) = (s.domain_u(), s.domain_v());
            let axis = |whole, periodic| Axis {
                whole: Some(whole),
                periodic,
            };
            let reach = off_surface_reach(s);
            let chart = Chart {
                axes: [axis(du, s.is_periodic_u()), axis(dv, s.is_periodic_v())],
                locate: &|p, seed| point_on_surface(s, p, seed, reach),
                pole: &|(u, v)| {
                    let (_, su, sv) = s.first_derivatives(u, v);
                    su.length() * (du.1 - du.0) <= 1e-6 * sv.length() * (dv.1 - dv.0)
                },
                evaluate: &|(u, v)| ParametricSurface::evaluate(s, u, v),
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
        pole: &|_| false,
        evaluate: &|(u, v)| origin + u_axis * u + v_axis * v,
    };
    range_in(topo, face_id, &chart)
}
