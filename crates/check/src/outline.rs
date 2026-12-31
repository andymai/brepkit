//! A wire as chords, each with the stretch of its edge that it stands for, so
//! that a point close to a chord can be read against the edge itself.

use std::borrow::Cow;

use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::vertex::VertexId;
use brepkit_topology::wire::WireId;

use crate::CheckError;
use crate::util::{
    CLOSED_CURVE_SAMPLES, OPEN_CURVE_SAMPLES, nurbs_seam_parameter, sample_edge_curve,
};

/// The most times a chord is cut in four towards a point close to its edge.
/// Each cut leaves a sixteenth of the gap between chord and edge.
const MOST_CUTS: u32 = 10;

/// A chord of a wire's polygon.
#[derive(Debug, Clone, Copy)]
pub struct Chord {
    /// Where the chord starts, on its edge.
    pub from: Point3,
    /// Where the next chord starts.
    pub to: Point3,
    edge: EdgeId,
    /// The edge's parameters where the chord starts and ends, in the order of
    /// the walk; on a closed edge they can run past the ends of its curve.
    /// `None` for a curve that spans no parameters.
    span: Option<(f64, f64)>,
}

/// A wire's chords in loop order: a line whole, and each other edge in
/// [`OPEN_CURVE_SAMPLES`] or [`CLOSED_CURVE_SAMPLES`] of them.
///
/// Wires store edges in loop order, but the per-edge orientation flags are
/// not guaranteed to chain head-to-tail; each edge's traversal direction is
/// re-derived from vertex connectivity with the previous edge so the chords
/// follow the actual loop.
///
/// # Errors
///
/// Returns an error if any topology entity referenced by the wire is missing.
pub fn wire_chords(topo: &Topology, wire: WireId) -> Result<Vec<Chord>, CheckError> {
    let mut chords: Vec<Chord> = Vec::new();
    let mut prev_end: Option<VertexId> = None;
    for oe in topo.wire(wire)?.edges() {
        let edge = topo.edge(oe.edge())?;
        let curve = edge.curve();
        let (start_vid, end_vid) = (edge.start(), edge.end());
        let sp = topo.vertex(start_vid)?.point();
        let ep = topo.vertex(end_vid)?.point();
        let forward = match prev_end {
            Some(pe) if start_vid == pe && end_vid != pe => true,
            Some(pe) if end_vid == pe && start_vid != pe => false,
            // A closed edge's endpoints coincide, so positional chaining is
            // meaningless: keep the stored traversal flag (the partial-turn
            // torus band's rim phase coherence depends on it).
            _ if start_vid == end_vid => oe.is_forward(),
            // OPEN edges: consecutive wire edges can hold position-equal but
            // DISTINCT vertex ids (assembly refinement mints sub-edge
            // vertices from a different pool than the neighbours). Fall back
            // to positional chaining against the end of the edge before; an
            // orientation-flag guess can bow-tie the polygon and flip
            // containment inside the mis-ordered region.
            Some(pe) => {
                let from = topo.vertex(pe)?.point();
                (sp - from).length_squared() <= (ep - from).length_squared()
            }
            None => oe.is_forward(),
        };
        let mut push = |from: Point3, span: Option<(f64, f64)>| {
            chords.push(Chord {
                from,
                to: from,
                edge: oe.edge(),
                span,
            });
        };
        prev_end = Some(if forward { end_vid } else { start_vid });
        if matches!(curve, EdgeCurve::Line) {
            if start_vid == end_vid || forward {
                push(sp, Some((0.0, 1.0)));
            } else {
                push(ep, Some((1.0, 0.0)));
            }
            continue;
        }
        if start_vid == end_vid {
            // Start at the edge's seam vertex so the polygon chains cleanly
            // with adjacent edges; the curve's own parameter origin is
            // unrelated to the vertex.
            let (t0, period) = match curve {
                EdgeCurve::Circle(c) => (c.project(sp), std::f64::consts::TAU),
                EdgeCurve::Ellipse(e) => (e.project(sp), std::f64::consts::TAU),
                EdgeCurve::NurbsCurve(nc) => {
                    let (u0, u1) = nc.domain();
                    let period = u1 - u0;
                    if !(period.is_finite() && period > 0.0) {
                        let mut points = sample_edge_curve(curve, CLOSED_CURVE_SAMPLES);
                        if !forward {
                            points.reverse();
                        }
                        for p in points {
                            push(p, None);
                        }
                        continue;
                    }
                    (nurbs_seam_parameter(nc, sp, u0, u1), period)
                }
                EdgeCurve::Line => continue,
            };
            // Forward covers `[t0, t0 + period)`; reversed covers
            // `(t0, t0 + period]` walked backwards. The next edge supplies
            // the closing point either way.
            let n = CLOSED_CURVE_SAMPLES;
            #[allow(clippy::cast_precision_loss)]
            let at = |i: usize| t0 + period * (i as f64) / (n as f64);
            for i in 0..n {
                let (a, b) = if forward {
                    (at(i), at(i + 1))
                } else {
                    (at(n - i), at(n - i - 1))
                };
                push(closed_point(curve, a, sp), Some((a, b)));
            }
            continue;
        }
        // Open curved edge (an arc or a marched conic piece): sample its
        // endpoint-trimmed span. A single vertex would represent the edge by
        // its chord, and any UV containment built from the polygon then
        // rejects real hits between the chord and the true curve: a
        // winding-chain band's wall lobes classified Outside this way.
        let (t0, t1) = curve.domain_with_endpoints(sp, ep);
        let n = OPEN_CURVE_SAMPLES;
        #[allow(clippy::cast_precision_loss)]
        let at = |i: usize| t0 + (t1 - t0) * (i as f64) / (n as f64);
        let point = |i: usize| curve.evaluate_with_endpoints(at(i), sp, ep);
        // The parametric walk follows the CURVE's own direction, which can
        // oppose the vertex order (a marched conic stores whichever direction
        // the fit produced), so it is oriented to the traversal start by
        // position.
        let start = if forward { sp } else { ep };
        let backward = (point(0) - start).length_squared() > (point(n) - start).length_squared();
        for i in 0..n {
            let (a, b) = if backward {
                (n - i, n - i - 1)
            } else {
                (i, i + 1)
            };
            push(point(a), Some((at(a), at(b))));
        }
    }
    let first = chords.first().map(|chord| chord.from);
    for i in 0..chords.len() {
        if let Some(to) = chords.get(i + 1).map(|chord| chord.from).or(first) {
            chords[i].to = to;
        }
    }
    Ok(chords)
}

/// The point of a closed edge's curve at `t`, which can run past the end of a
/// B-spline curve's domain.
fn closed_point(curve: &EdgeCurve, t: f64, vertex: Point3) -> Point3 {
    if let EdgeCurve::NurbsCurve(nc) = curve {
        let (u0, u1) = nc.domain();
        return nc.evaluate(u0 + (t - u0).rem_euclid(u1 - u0));
    }
    curve.evaluate_with_endpoints(t, vertex, vertex)
}

/// A B-spline curve and stretches of its domain.
type SplineParts<'a> = (&'a NurbsCurve, Vec<(f64, f64)>);

impl Chord {
    /// The point of the chord's edge at `t`.
    fn point(&self, topo: &Topology, t: f64) -> Result<Point3, CheckError> {
        let edge = topo.edge(self.edge)?;
        let start = topo.vertex(edge.start())?.point();
        if edge.start() == edge.end() {
            return Ok(closed_point(edge.curve(), t, start));
        }
        let end = topo.vertex(edge.end())?.point();
        Ok(edge.curve().evaluate_with_endpoints(t, start, end))
    }

    /// The parts of the chord's span on its B-spline curve's domain, each
    /// ascending; none on another curve.
    fn parts<'a>(&self, topo: &'a Topology) -> Result<Option<SplineParts<'a>>, CheckError> {
        let (EdgeCurve::NurbsCurve(nc), Some((a, b))) = (topo.edge(self.edge)?.curve(), self.span)
        else {
            return Ok(None);
        };
        let (u0, u1) = nc.domain();
        let (lo, hi) = (a.min(b), a.max(b));
        let past = u1 - u0;
        Ok(Some((
            nc,
            if lo >= u1 {
                vec![(lo - past, hi - past)]
            } else if hi > u1 {
                vec![(lo, u1), (u0, hi - past)]
            } else {
                vec![(lo, hi)]
            },
        )))
    }

    /// How far the chord's edge can lie from the chord along its stretch,
    /// where `bends` are its curve's [`bends`].
    ///
    /// A curve leaves its chord by at most an eighth of the most it bends
    /// times the squared stretch, and a stretch across a closed curve's start
    /// bows off two chords that meet there. The edge also lies in the hull of
    /// the control points of its stretch, which is the closer bound at a kink,
    /// on a rational curve, and where a curve speeds up along itself.
    fn reach(&self, topo: &Topology, bends: Option<&[f64]>) -> Result<f64, CheckError> {
        let Some((a, b)) = self.span else {
            return Ok((self.to - self.from).length());
        };
        let bow = |bend: f64| bend * (b - a) * (b - a) / 8.0;
        let most = |bends: &[f64]| bends.iter().copied().fold(0.0, f64::max);
        let Some((nc, parts)) = self.parts(topo)? else {
            return Ok(bow(bends.map_or(f64::INFINITY, most)));
        };
        let (degree, points) = (nc.degree(), nc.control_points());
        let last = points.len().max(degree + 1);
        let span_from = |t: f64| {
            nc.knots()
                .partition_point(|&k| k <= t)
                .clamp(degree + 1, last)
                - 1
        };
        let span_to = |t: f64| {
            nc.knots()
                .partition_point(|&k| k < t)
                .clamp(degree + 1, last)
                - 1
        };
        let bend = bends.map_or(f64::INFINITY, |bends| {
            let along = |&(lo, hi): &(f64, f64)| {
                bends
                    .get(span_from(lo) - degree..=span_to(hi) - 2)
                    .map_or(f64::INFINITY, most)
            };
            parts.iter().map(along).fold(0.0, f64::max)
        });
        let closure = nc.domain().1;
        let corner = if (a.min(b)..a.max(b)).contains(&closure) {
            distance_to_segment(nc.evaluate(closure), self.from, self.to)
        } else {
            0.0
        };
        let bowed = corner + bow(bend);
        if bowed <= (self.to - self.from).length() {
            return Ok(bowed);
        }
        let mut farthest = 0.0_f64;
        for (lo, hi) in parts {
            let held = span_from(lo) - degree..=span_to(hi);
            let (Some(points), Some(weights)) = (points.get(held.clone()), nc.weights().get(held))
            else {
                return Ok(bowed);
            };
            if weights.iter().any(|&w| w <= 0.0) {
                return Ok(bowed);
            }
            for &point in points {
                farthest = farthest.max((point - self.from).length_squared());
            }
        }
        Ok(farthest.sqrt().min(bowed))
    }

    /// The parameters strictly inside the chord's span where its B-spline
    /// curve has a knot, in the order of the walk.
    fn knots(&self, topo: &Topology) -> Result<Vec<f64>, CheckError> {
        let (Some((nc, parts)), Some((a, b))) = (self.parts(topo)?, self.span) else {
            return Ok(Vec::new());
        };
        let (u0, u1) = nc.domain();
        let (lo, hi) = (a.min(b), a.max(b));
        let mut inside: Vec<f64> = Vec::new();
        for (k, &(from, to)) in parts.iter().enumerate() {
            let shift = if k > 0 || lo >= u1 { u1 - u0 } else { 0.0 };
            let within = nc.knots().iter().filter(|&&t| t >= from && t <= to);
            inside.extend(within.map(|t| t + shift).filter(|&t| t > lo && t < hi));
        }
        inside.dedup();
        if a > b {
            inside.reverse();
        }
        Ok(inside)
    }
}

/// Bounds on the length of a curve's second derivative: one for a line or a
/// conic, and on a B-spline curve the lengths of that derivative's control
/// vectors, infinite where the first derivative can jump. `None` for a rational
/// B-spline curve, or one of straight pieces.
fn bends(curve: &EdgeCurve) -> Option<Vec<f64>> {
    let nc = match curve {
        EdgeCurve::Line => return Some(vec![0.0]),
        EdgeCurve::Circle(c) => return Some(vec![c.radius()]),
        EdgeCurve::Ellipse(e) => return Some(vec![e.semi_major().max(e.semi_minor())]),
        EdgeCurve::NurbsCurve(nc) => nc,
    };
    let (degree, knots, points) = (nc.degree(), nc.knots(), nc.control_points());
    let same = |w: &[f64]| w[0] > 0.0 && w[0].to_bits() == w[1].to_bits();
    if degree < 2 || !nc.weights().windows(2).all(same) {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let times = |k: usize, over: f64| (over > 0.0).then(|| k as f64 / over);
    let slope = |i: usize| -> Option<Vec3> {
        let per = times(degree, knots[i + degree + 1] - knots[i + 1])?;
        Some((points[i + 1] - points[i]) * per)
    };
    let mut before = slope(0);
    let bends = (1..points.len() - 1).map(|i| {
        let after = slope(i);
        let per = times(degree - 1, knots[i + degree] - knots[i + 1]);
        let bend = match (before, after, per) {
            (Some(before), Some(after), Some(per)) => (after - before).length() * per,
            _ => f64::INFINITY,
        };
        before = after;
        bend
    });
    Some(bends.collect())
}

/// How far each of a wire's chords can lie from its edge along its stretch,
/// and at an edge's end from the start of the next one.
fn reaches(topo: &Topology, chords: &[Chord]) -> Result<Vec<f64>, CheckError> {
    let mut along = None;
    let mut reaches = Vec::with_capacity(chords.len());
    for (i, chord) in chords.iter().enumerate() {
        if i == 0 || chords[i - 1].edge != chord.edge {
            along = bends(topo.edge(chord.edge)?.curve());
        }
        let mut reach = chord.reach(topo, along.as_deref())?;
        let ends = chords.get(i + 1).is_none_or(|next| next.edge != chord.edge);
        if ends && let Some((_, end)) = chord.span {
            reach += (chord.point(topo, end)? - chord.to).length();
        }
        reaches.push(reach);
    }
    Ok(reaches)
}

/// The distance from `p` to the segment from `a` to `b`.
fn distance_to_segment(p: Point3, a: Point3, b: Point3) -> f64 {
    let (ab, ap) = (b - a, p - a);
    let len2 = ab.dot(ab);
    let t = if len2 > 0.0 {
        (ap.dot(ab) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (ap - ab * t).length()
}

/// Reads a surface's `(u, v)` along a wire.
pub struct Reader<'a> {
    /// A point's `(u, v)`.
    pub project: &'a dyn Fn(Point3) -> (f64, f64),
    /// The copy of the second `(u, v)` that follows on from the first.
    pub follow: &'a dyn Fn((f64, f64), (f64, f64)) -> (f64, f64),
}

/// A wire drawn in a surface's `(u, v)`: a polygon, each point following on
/// from the one before it.
pub struct UvLoop {
    /// The polygon. It can go on past the wire's chords, where the face closes
    /// along a row that no edge runs on.
    pub uv: Vec<(f64, f64)>,
    chords: Vec<Chord>,
    /// How close to each chord a point must come to be read against its edge.
    near: Vec<f64>,
}

impl UvLoop {
    /// The wire of `chords` drawn by `reader`.
    ///
    /// # Errors
    ///
    /// Returns an error if any topology entity of the wire is missing.
    pub fn of(
        topo: &Topology,
        chords: Vec<Chord>,
        reader: &Reader<'_>,
    ) -> Result<Self, CheckError> {
        let mut uv: Vec<(f64, f64)> = Vec::with_capacity(chords.len());
        for chord in &chords {
            let next = (reader.project)(chord.from);
            uv.push(uv.last().map_or(next, |&prev| (reader.follow)(prev, next)));
        }
        let n = chords.len();
        let long: Vec<f64> = chords.iter().map(|c| (c.to - c.from).length()).collect();
        let mut near = Vec::with_capacity(n);
        let reaches = reaches(topo, &chords)?;
        for (i, chord) in chords.iter().enumerate() {
            // Inside one knot span an edge that bends away from a chord by
            // more than the chord's length bends the chords beside it too.
            let around = long[(i + n - 1) % n] + long[i] + long[(i + 1) % n];
            near.push(if chord.knots(topo)?.is_empty() {
                around
            } else {
                around.max(reaches[i])
            });
        }
        Ok(Self { uv, chords, near })
    }

    /// A polygon that no edge runs along.
    #[must_use]
    pub fn row(uv: Vec<(f64, f64)>) -> Self {
        Self {
            uv,
            chords: Vec::new(),
            near: Vec::new(),
        }
    }

    /// The polygon to read `p`, at `at` in `(u, v)`, against: each chord with
    /// `p` close to it is cut up along its edge, until `p` lies clear of the
    /// gap between the two or the gap is closed.
    ///
    /// # Errors
    ///
    /// Returns an error if any topology entity of the wire is missing.
    pub fn read_near(
        &self,
        topo: &Topology,
        p: Point3,
        at: (f64, f64),
        reader: &Reader<'_>,
    ) -> Result<Cow<'_, [(f64, f64)]>, CheckError> {
        if ![p.x(), p.y(), p.z(), at.0, at.1]
            .iter()
            .all(|x| x.is_finite())
        {
            return Ok(Cow::Borrowed(&self.uv));
        }
        let mut cut_up: Option<Vec<(f64, f64)>> = None;
        for (i, (chord, &near)) in self.chords.iter().zip(&self.near).enumerate() {
            if let Some(out) = &mut cut_up {
                out.push(self.uv[i]);
            }
            let Some((a, b)) = chord.span else {
                continue;
            };
            if distance_to_segment(p, chord.from, chord.to) > near {
                continue;
            }
            let cut = Cut {
                topo,
                chord,
                reader,
                at,
            };
            let mut inner = Vec::new();
            let mut from = (a, self.uv[i]);
            for t in chord.knots(topo)? {
                let q = cut.follow(from.1, t)?;
                cut.towards(from, (t, q), MOST_CUTS, &mut inner)?;
                inner.push(q);
                from = (t, q);
            }
            let end = (reader.follow)(from.1, self.uv[(i + 1) % self.uv.len()]);
            cut.towards(from, (b, end), MOST_CUTS, &mut inner)?;
            if !inner.is_empty() {
                cut_up
                    .get_or_insert_with(|| self.uv[..=i].to_vec())
                    .extend(inner);
            }
        }
        Ok(cut_up.map_or_else(
            || Cow::Borrowed(self.uv.as_slice()),
            |mut out| {
                out.extend_from_slice(&self.uv[self.chords.len()..]);
                Cow::Owned(out)
            },
        ))
    }
}

/// A chord cut up towards a point.
struct Cut<'a> {
    topo: &'a Topology,
    chord: &'a Chord,
    reader: &'a Reader<'a>,
    at: (f64, f64),
}

impl Cut<'_> {
    /// The edge's `(u, v)` at `t`, following on from `prev`.
    fn follow(&self, prev: (f64, f64), t: f64) -> Result<(f64, f64), CheckError> {
        let next = (self.reader.project)(self.chord.point(self.topo, t)?);
        Ok((self.reader.follow)(prev, next))
    }

    /// Adds to `out` the points between `a` and `b` that the edge must be cut
    /// at for the point to lie clear of the gap between it and its chords.
    fn towards(
        &self,
        a: (f64, (f64, f64)),
        b: (f64, (f64, f64)),
        cuts: u32,
        out: &mut Vec<(f64, f64)>,
    ) -> Result<(), CheckError> {
        if cuts == 0 {
            return Ok(());
        }
        let share = |from: f64, to: f64, k: usize| {
            let f = [0.0, 0.25, 0.5, 0.75, 1.0][k];
            (to - from).madd(f, from)
        };
        let mut on = [a; 5];
        for k in 1..4 {
            let t = share(a.0, b.0, k);
            on[k] = (t, self.follow(on[k - 1].1, t)?);
        }
        on[4] = (b.0, (self.reader.follow)(on[3].1, b.1));
        let at = (self.reader.follow)(on[2].1, self.at);
        let clear = |of: fn((f64, f64)) -> f64| {
            let (first, last) = (of(on[0].1), of(on[4].1));
            let (mut lo, mut hi) = (first.min(last), first.max(last));
            let mut bow = 0.0_f64;
            for (k, &(_, q)) in on.iter().enumerate() {
                (lo, hi) = (lo.min(of(q)), hi.max(of(q)));
                bow = bow.max((of(q) - share(first, last, k)).abs());
            }
            of(at) < lo - bow || of(at) > hi + bow
        };
        if clear(|q| q.0) || clear(|q| q.1) {
            return Ok(());
        }
        for k in 0..4 {
            self.towards(on[k], on[k + 1], cuts - 1, out)?;
            if k < 3 {
                out.push(on[k + 1].1);
            }
        }
        Ok(())
    }
}

/// A flat face's wires as chords, read only where a point lies clear of every
/// gap between a chord and its edge.
pub struct FlatOutline {
    chords: Vec<(Chord, f64)>,
}

impl FlatOutline {
    /// The chords of `wires`, a flat face's outline and holes.
    ///
    /// # Errors
    ///
    /// Returns an error if any topology entity of a wire is missing.
    pub fn of(topo: &Topology, wires: &[WireId]) -> Result<Self, CheckError> {
        let mut chords = Vec::new();
        for &wire in wires {
            let on = wire_chords(topo, wire)?;
            let reaches = reaches(topo, &on)?;
            chords.extend(on.into_iter().zip(reaches));
        }
        Ok(Self { chords })
    }

    /// Whether `p` lies inside the face, by the parity of the chords that a
    /// line from it along `across` meets; `across` and `up` span the face's
    /// plane. `None` where `p` lies within `margin` of the reach of an edge.
    #[must_use]
    pub fn holds(&self, p: Point3, (across, up): (Vec3, Vec3), margin: f64) -> Option<bool> {
        let mut inside = false;
        for &(chord, reach) in &self.chords {
            if distance_to_segment(p, chord.from, chord.to) <= reach + margin {
                return None;
            }
            let (a, b) = (chord.from - p, chord.to - p);
            let (av, bv) = (a.dot(up), b.dot(up));
            if (av <= 0.0) != (bv <= 0.0) {
                let (au, bu) = (a.dot(across), b.dot(across));
                inside ^= (bu - au).madd(av / (av - bv), au) > 0.0;
            }
        }
        Some(inside)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::cast_precision_loss)]

    use brepkit_math::predicates::point_in_polygon;
    use brepkit_math::vec::Point2;
    use brepkit_topology::edge::Edge;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    use super::*;

    /// A closed curve of `degree` on `n` spans round a wavy ring, its knots
    /// `uneven` or not, its weights `rational` or not.
    fn ring(degree: usize, n: usize, uneven: bool, rational: bool) -> NurbsCurve {
        let mut points: Vec<Point3> = (0..n + degree - 1)
            .map(|k| {
                let a = std::f64::consts::TAU * k as f64 / (n + degree - 1) as f64;
                let r = (3.0 * a).sin().madd(2.0, 10.0);
                Point3::new(r * a.cos(), r * a.sin(), (2.0 * a).cos())
            })
            .collect();
        points.push(points[0]);
        let mut knots = vec![0.0; degree + 1];
        for k in 1..n {
            let f = k as f64 / n as f64;
            knots.push(if uneven { f * f } else { f });
        }
        knots.extend(vec![1.0; degree + 1]);
        let weights = (0..points.len())
            .map(|k| if rational && k % 3 == 1 { 0.6 } else { 1.0 })
            .collect();
        NurbsCurve::new(degree, knots, points, weights).unwrap()
    }

    /// How far each edge of a wire's chords bows off them, over 40 points of
    /// its stretch, and each chord's reach.
    fn bows(topo: &Topology, wire: WireId) -> Vec<(f64, f64)> {
        let chords = wire_chords(topo, wire).unwrap();
        let reaches = reaches(topo, &chords).unwrap();
        let bow = |chord: &Chord| {
            let (a, b) = chord.span.unwrap();
            let off = |k: i32| {
                let on = chord.point(topo, a + (b - a) * f64::from(k) / 40.0);
                distance_to_segment(on.unwrap(), chord.from, chord.to)
            };
            (0..=40).map(off).fold(0.0, f64::max)
        };
        chords.iter().map(bow).zip(reaches).collect()
    }

    fn closed_wire(topo: &mut Topology, curve: NurbsCurve, at: f64) -> WireId {
        let vertex = topo.add_vertex(Vertex::new(curve.evaluate(at), 1e-7));
        let edge = Edge::new(vertex, vertex, EdgeCurve::NurbsCurve(curve));
        wire_of(topo, vec![edge])
    }

    fn wire_of(topo: &mut Topology, edges: Vec<Edge>) -> WireId {
        let edges = edges
            .into_iter()
            .map(|edge| OrientedEdge::new(topo.add_edge(edge), true))
            .collect();
        topo.add_wire(Wire::new(edges, true).unwrap())
    }

    #[test]
    fn a_closed_edge_lies_within_the_reach_of_its_chords() {
        for degree in [1, 2, 3, 5] {
            for n in [4, 11, 60] {
                for (uneven, rational) in [(false, false), (true, false), (false, true)] {
                    for at in [0.0, 0.013, 0.4, 0.97] {
                        let mut topo = Topology::new();
                        let curve = ring(degree, n, uneven, rational);
                        let wire = closed_wire(&mut topo, curve, at);
                        for (bow, reach) in bows(&topo, wire) {
                            assert!(
                                bow < reach + 1e-9,
                                "degree {degree}, {n} spans, uneven {uneven}, rational \
                                 {rational}, vertex at {at}: bow {bow}, reach {reach}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// `curve` with the knot nearest its middle repeated `degree - 1` times
    /// more, and the control points there moved apart into a kink.
    fn kinked(curve: &NurbsCurve) -> NurbsCurve {
        let knots = curve.knots();
        let middle = knots[knots.partition_point(|&k| k < 0.5)];
        let mut cut = curve.clone();
        for _ in 1..curve.degree() {
            cut = brepkit_math::nurbs::knot_ops::curve_knot_insert(&cut, middle, 1).unwrap();
        }
        let tip = cut.knots().partition_point(|&k| k < middle) - 1;
        let mut points = cut.control_points().to_vec();
        points[tip] = points[tip] + Vec3::new(0.3, 0.3, 0.0);
        let (degree, knots) = (cut.degree(), cut.knots().to_vec());
        NurbsCurve::new(degree, knots, points, cut.weights().to_vec()).unwrap()
    }

    /// A curve's chords reach a few times as far as it bows off them. A kink
    /// lengthens only the reach of the chords beside it, and so does each end
    /// of the curve, where its points bunch together.
    #[test]
    fn a_smooth_edge_has_a_short_reach() {
        for n in [8, 60, 400] {
            let smooth = ring(3, n, false, false);
            for (curve, long) in [(kinked(&smooth), 4), (smooth, 2)] {
                let mut topo = Topology::new();
                let wire = closed_wire(&mut topo, curve, 0.0);
                let mut bows = bows(&topo, wire);
                assert!(bows.iter().all(|(bow, reach)| *bow < reach + 1e-9));
                bows.sort_by(|a, b| (b.1 - b.0).total_cmp(&(a.1 - a.0)));
                let (bow, reach) = bows[long..]
                    .iter()
                    .fold((0.0, 0.0), |sum, one| (sum.0 + one.0, sum.1 + one.1));
                assert!(reach < 3.0 * bow, "{n} spans: bow {bow}, reach {reach}");
            }
        }
    }

    /// An arch of one knot span, `y = 20 x (1 - x)`, whose weights run it on
    /// faster towards one end.
    #[test]
    fn points_beside_a_weighted_arch_read_on_their_side_of_it() {
        let points = [(0.0, 0.0), (0.5, 10.0), (1.0, 0.0)].map(|(x, y)| Point3::new(x, y, 0.0));
        for ratio in [1.0, 0.2] {
            let weights = vec![1.0, ratio, ratio * ratio];
            let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
            let arch = NurbsCurve::new(2, knots, points.to_vec(), weights).unwrap();
            let mut topo = Topology::new();
            let [a, b] = [points[0], points[2]].map(|p| topo.add_vertex(Vertex::new(p, 1e-7)));
            let edges = vec![
                Edge::new(a, b, EdgeCurve::NurbsCurve(arch)),
                Edge::new(b, a, EdgeCurve::Line),
            ];
            let wire = wire_of(&mut topo, edges);
            let reader = Reader {
                project: &|p| (p.x(), p.y()),
                follow: &|_, next| next,
            };
            let chords = wire_chords(&topo, wire).unwrap();
            let outline = UvLoop::of(&topo, chords, &reader).unwrap();
            for (x, y, inside) in [
                (0.5, 2.5, true),
                (0.5, 4.999, true),
                (0.5, 5.001, false),
                (0.1, 1.799, true),
                (0.1, 1.801, false),
                (0.9, 1.799, true),
                (0.9, 1.801, false),
            ] {
                let p = Point3::new(x, y, 0.0);
                let uv = outline.read_near(&topo, p, (x, y), &reader).unwrap();
                let polygon: Vec<Point2> = uv.iter().map(|&(u, v)| Point2::new(u, v)).collect();
                let read = point_in_polygon(Point2::new(x, y), &polygon);
                assert_eq!(read, inside, "({x}, {y}) under weights of ratio {ratio}");
            }
        }
    }

    /// Two edges whose ends lie apart: the chord across the gap reaches over
    /// it.
    #[test]
    fn a_gap_between_two_edges_is_within_reach() {
        let mut topo = Topology::new();
        let at = |x: f64, y: f64| Vertex::new(Point3::new(x, y, 0.0), 1e-7);
        let a = topo.add_vertex(at(0.0, 0.0));
        let b = topo.add_vertex(at(4.0, 0.0));
        let c = topo.add_vertex(at(4.0, 0.5));
        let d = topo.add_vertex(at(0.0, 5.0));
        let edges = vec![
            Edge::new(a, b, EdgeCurve::Line),
            Edge::new(c, d, EdgeCurve::Line),
            Edge::new(d, a, EdgeCurve::Line),
        ];
        let wire = wire_of(&mut topo, edges);
        let bows = bows(&topo, wire);
        assert!(bows.iter().all(|(bow, reach)| *bow < reach + 1e-12));
        assert!((bows[0].1 - 0.5).abs() < 1e-12, "{bows:?}");
    }
}
