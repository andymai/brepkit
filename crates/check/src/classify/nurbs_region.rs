//! Which points of its surface a B-spline face holds, read from the face's
//! loops in the surface's own parameters.
//!
//! Each parameter is taken as a share of its domain, so neither the scale of
//! the knots nor where they start counts, and a parameter the surface closes
//! round comes back to where it was after one.
//!
//! A line drawn from a point of the surface along one parameter, to an end of
//! the surface that the face does not reach, crosses the face's loops an odd
//! number of times where the face holds the point. That holds for a patch,
//! for a band between two rims that wind the wall, and for a cap over a pole.
//! A seam is crossed on its way out and on its way back, so it does not
//! count. A surface that closes round both parameters has no such end: there
//! a loop is a polygon, read at each copy of the point.
//!
//! Some loops bound the surface on either side of them alike: one rim round a
//! wall with a pole at each end, or two rims round a ring. The face then lies
//! to the left of its loops about the surface's normal, as on a sphere.

use brepkit_math::aabb::Aabb3;
use brepkit_math::madd::Madd;
use brepkit_math::nurbs::projection::project_point_to_surface_from;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::predicates::point_in_polygon;
use brepkit_math::traits::ParametricSurface;
use brepkit_math::vec::{Point2, Point3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::face::FaceId;
use brepkit_topology::wire::WireId;

use crate::CheckError;
use crate::classify::boundary::{uv_area, uv_extent};
use crate::properties::boundary::{BoundaryEdge, edges_along};

/// Shares of a surface's two parameters: first the one it closes round, if
/// it closes round one alone, and then the other.
type Share = [f64; 2];

/// Two ends of a surface this near each other, as a share of its size, are
/// one: a file closes a wall to within its own tolerance.
const SHUT: f64 = 1e-6;

/// A share this near a seam is on it.
const ON_SEAM: f64 = 1e-9;

/// How many times a chord's stray a point may lie from it and still count as
/// by the edge: room past the farthest of the few points that tell the stray.
const ROOM: f64 = 2.0;

/// A B-spline face's loops in the parameters of its surface.
pub struct NurbsFaceRegion {
    chart: Chart,
    reading: Reading,
    /// The chords that an edge strays from.
    chords: Vec<Chord>,
}

/// A piece of a loop, read as straight in the surface's shares.
struct Chord {
    from: Share,
    step: Share,
    /// How far, along the surface, the face's edge strays from it: the most
    /// at points between its ends.
    stray: f64,
    /// A ball that holds every point within [`ROOM`] times the stray of the
    /// chord: a point outside it needs no look at the chord itself.
    middle: Point3,
    radius: f64,
}

enum Reading {
    /// A line along the second share, to its high end or its low one, crosses
    /// the chords an odd number of times, or an even one, where the face
    /// holds the point it starts from.
    Crossings {
        chords: Vec<[Share; 2]>,
        to_high: bool,
        odd: bool,
    },
    /// The chord next to a point along the second share, or the first one if
    /// `across`, tells by the way it runs whether the face holds the point.
    Sides { sides: Vec<Side>, across: bool },
    /// On a surface that closes round both parameters, the polygons of the
    /// outline, if it bounds a patch, and of the holes that do.
    Polygons {
        outline: Option<Vec<Point2>>,
        holes: Vec<Vec<Point2>>,
    },
}

struct Side {
    chord: [Share; 2],
    /// Whether the face lies past the chord, and not before it.
    past: bool,
}

impl NurbsFaceRegion {
    /// The region of a B-spline face on `surface`.
    ///
    /// # Errors
    ///
    /// Returns an error if a loop of the face cannot be read.
    pub fn of(
        topo: &Topology,
        face_id: FaceId,
        surface: &NurbsSurface,
    ) -> Result<Self, CheckError> {
        let face = topo.face(face_id)?;
        let (sides, near) = (Sides::of(surface), SHUT * size(surface));
        let chart = Chart::of(surface, &sides, near);
        let mut tracer = Tracer {
            surface,
            chart: &chart,
            ends: Ends::of(&sides, &chart, near),
            traced: Vec::new(),
            chords: Vec::new(),
        };
        let outline = tracer.trace(topo, face.outer_wire())?;
        let holes = face
            .inner_wires()
            .iter()
            .map(|&hole| tracer.trace(topo, hole))
            .collect::<Result<Vec<_>, _>>()?;
        let (chords, ends) = (tracer.chords, tracer.ends);
        let reading = if chart.closes == [true, true] {
            polygons(&chart, &ends, &outline, &holes)
        } else {
            crossings(&chart, &ends, &outline, &holes)
        };
        Ok(Self {
            chart,
            reading,
            chords,
        })
    }

    /// Whether the surface's point nearest `p` lies in the face.
    #[must_use]
    pub fn contains(&self, surface: &NurbsSurface, p: Point3) -> bool {
        self.contains_at(surface.project_point(p))
    }

    /// Whether the surface's point at `(u, v)` lies in the face.
    #[must_use]
    pub fn contains_at(&self, at: (f64, f64)) -> bool {
        let q = self.chart.share(at);
        match &self.reading {
            Reading::Crossings {
                chords,
                to_high,
                odd,
            } => {
                let crossed = chords
                    .iter()
                    .filter_map(|chord| self.chart.crossing(chord, q[0]))
                    .filter(|&at| if *to_high { at > q[1] } else { at < q[1] })
                    .count();
                (crossed % 2 == 1) == *odd
            }
            Reading::Sides { sides, across } => {
                let q = if *across { [q[1], q[0]] } else { q };
                sides
                    .iter()
                    .filter_map(|side| {
                        let up = self.chart.crossing(&side.chord, q[0])? - q[1];
                        Some(if self.chart.closes[1] {
                            (up.rem_euclid(1.0), !side.past)
                        } else if up >= 0.0 {
                            (up, !side.past)
                        } else {
                            (1.0 - up, side.past)
                        })
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .is_some_and(|(_, holds)| holds)
            }
            Reading::Polygons { outline, holes } => {
                let holds = |polygon: &Vec<Point2>, hold: fn([bool; 4]) -> bool| {
                    in_copies(polygon, q).any(hold)
                };
                outline
                    .as_ref()
                    .is_none_or(|outline| holds(outline, |by| by.contains(&true)))
                    && !holes.iter().any(|hole| holds(hole, |by| by == [true; 4]))
            }
        }
    }

    /// Whether the surface's point at `(u, v)` lies in the face, or can: it is
    /// so near an edge that the edge can run on its other side from the chord
    /// it is read by, or only the way the loops run tells it from the face,
    /// which a file can have wrong.
    #[must_use]
    pub fn may_contain_at(&self, surface: &NurbsSurface, at: (f64, f64)) -> bool {
        matches!(self.reading, Reading::Sides { .. })
            || self.contains_at(at)
            || self.beside_edge_at(surface, at)
    }

    /// Whether the surface's point at `(u, v)` lies so near an edge that the
    /// edge can run on its other side from the chord it is read by.
    #[must_use]
    pub fn beside_edge_at(&self, surface: &NurbsSurface, at: (f64, f64)) -> bool {
        let q = self.chart.share(at);
        let p = self.chart.point(surface, q);
        self.chords.iter().any(|chord| {
            (p - chord.middle).length() <= chord.radius
                && self
                    .chart
                    .off_chord(surface, (q, p), chord.from, chord.step)
                    <= ROOM * chord.stray
        })
    }
}

/// How the surface's parameters are taken as shares of their domains.
struct Chart {
    u: (f64, f64),
    v: (f64, f64),
    /// The first share is of `v`.
    turned: bool,
    closes: [bool; 2],
}

impl Chart {
    fn of(surface: &NurbsSurface, sides: &Sides<'_>, near: f64) -> Self {
        let meets = |across| {
            let [start, end] = [0, 1].map(|end| sides.along(across, end));
            start.zip(end).all(|(p, q)| (p - q).length() <= near)
                && !shrinks(sides.along(across, 0), near)
        };
        let closes = [0, 1].map(meets);
        let turned = closes == [false, true];
        Self {
            u: surface.domain_u(),
            v: surface.domain_v(),
            turned,
            closes: if turned { [true, false] } else { closes },
        }
    }

    fn share(&self, (u, v): (f64, f64)) -> Share {
        let of = |x: f64, (from, to): (f64, f64)| (x - from) / (to - from);
        let (u, v) = (of(u, self.u), of(v, self.v));
        let mut share = if self.turned { [v, u] } else { [u, v] };
        for (x, closes) in share.iter_mut().zip(self.closes) {
            if closes {
                *x = x.rem_euclid(1.0);
                if *x > 1.0 - ON_SEAM || *x < ON_SEAM {
                    *x = 0.0;
                }
            }
        }
        share
    }

    fn parameters(&self, share: Share) -> (f64, f64) {
        let mut share = share;
        for (x, closes) in share.iter_mut().zip(self.closes) {
            *x = if closes {
                x.rem_euclid(1.0)
            } else {
                x.clamp(0.0, 1.0)
            };
        }
        let [u, v] = if self.turned {
            [share[1], share[0]]
        } else {
            share
        };
        let on = |x: f64, (from, to): (f64, f64)| (to - from).madd(x, from);
        (on(u, self.u), on(v, self.v))
    }

    fn point(&self, surface: &NurbsSurface, share: Share) -> Point3 {
        let (u, v) = self.parameters(share);
        surface.evaluate(u, v)
    }

    /// The way from `a` to `b`, the shorter one round where the surface
    /// closes.
    fn step(&self, a: Share, b: Share) -> Share {
        std::array::from_fn(|k| {
            let step = b[k] - a[k];
            if self.closes[k] && step.abs() > 0.5 {
                step - step.signum()
            } else {
                step
            }
        })
    }

    /// How far, along the surface, its point `p` at `at` lies from the chord
    /// that starts at `start` and runs by `step`.
    fn off_chord(
        &self,
        surface: &NurbsSurface,
        (at, p): (Share, Point3),
        start: Share,
        step: Share,
    ) -> f64 {
        let to = self.step(start, at);
        let long = step[0].madd(step[0], step[1] * step[1]);
        let f = if long > 0.0 {
            (step[0].madd(to[0], step[1] * to[1]) / long).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let foot = [step[0].madd(f, start[0]), step[1].madd(f, start[1])];
        (p - self.point(surface, foot)).length()
    }

    /// The point of the surface at the middle of a chord, and a distance that
    /// no point of the chord lies past from it: infinite for a chord that
    /// comes to a seam, where the surface can part by its tolerance.
    fn ball(&self, surface: &NurbsSurface, from: Share, step: Share) -> (Point3, f64) {
        let over: [_; 2] = std::array::from_fn(|k| {
            let end = from[k] + step[k];
            (from[k].min(end), from[k].max(end))
        });
        let middle = [step[0].madd(0.5, from[0]), step[1].madd(0.5, from[1])];
        let middle = self.point(surface, middle);
        if (0..2).any(|k| self.closes[k] && (over[k].0 < 0.0 || over[k].1 >= 1.0)) {
            return (middle, f64::INFINITY);
        }
        let (low, high) = (
            self.parameters([over[0].0, over[1].0]),
            self.parameters([over[0].1, over[1].1]),
        );
        let [along_u, along_v] = speeds(surface, (low.0, high.0), (low.1, high.1));
        let radius = 0.5 * along_u.madd(high.0 - low.0, along_v * (high.1 - low.1));
        let radius = if radius.is_finite() {
            radius
        } else {
            f64::INFINITY
        };
        (middle, radius)
    }

    /// Where the chord crosses the line of the first share `at`, if it does.
    /// A chord holds the end it starts from, going up, and not the other, so
    /// that a line through a corner of a loop crosses it once; and it crosses
    /// at the same place whichever way it runs.
    fn crossing(&self, &[a, b]: &[Share; 2], at: f64) -> Option<f64> {
        let (low, high) = if a[0] <= b[0] { (a, b) } else { (b, a) };
        let (from, to, end, at) = if self.closes[0] && high[0] - low[0] > 0.5 {
            let at = if at < low[0] { at + 1.0 } else { at };
            (high, low, low[0] + 1.0, at)
        } else {
            (low, high, high[0], at)
        };
        (from[0] <= at && at < end).then(|| {
            let rise = self.step(from, to)[1];
            rise.madd((at - from[0]) / (end - from[0]), from[1])
        })
    }
}

/// The most the surface moves for a step of one in `u`, and in `v`, over a
/// rectangle of its parameters. Its derivative there is a mean of the steps
/// between the control points that shape it, each over the knots it spans;
/// where the weights differ, a step also turns the surface about its own
/// point, which lies within the box of those control points.
fn speeds(surface: &NurbsSurface, u: (f64, f64), v: (f64, f64)) -> [f64; 2] {
    let (net, weights) = (surface.control_points(), surface.weights());
    let columns = net.first().map_or(0, Vec::len);
    // The first and the last control point that shape the surface over a span.
    let shaping = |knots: &[f64], degree: usize, n: usize, (from, to): (f64, f64)| {
        let past = |t: f64| knots[degree + 1..n].partition_point(|&k| k <= t);
        (past(from), past(to) + degree)
    };
    let (p, q) = (surface.degree_u(), surface.degree_v());
    let rows = shaping(surface.knots_u(), p, net.len(), u);
    let cols = shaping(surface.knots_v(), q, columns, v);
    let mut least = f64::INFINITY;
    let mut hull = Aabb3 {
        min: net[rows.0][cols.0],
        max: net[rows.0][cols.0],
    };
    for i in rows.0..=rows.1 {
        for j in cols.0..=cols.1 {
            least = least.min(weights[i][j]);
            hull = hull.union(Aabb3 {
                min: net[i][j],
                max: net[i][j],
            });
        }
    }
    if least <= 0.0 {
        return [f64::INFINITY; 2];
    }
    let across = (hull.max - hull.min).length();
    let step = |a: (usize, usize), b: (usize, usize)| {
        let (w, x) = (weights[a.0][a.1], weights[b.0][b.1]);
        let moved = (net[b.0][b.1] - net[a.0][a.1]).length();
        x.madd(moved, (x - w).abs() * across) / least
    };
    #[allow(clippy::cast_precision_loss)]
    let rate = |knots: &[f64], degree: usize, i: usize| {
        degree as f64 / (knots[i + degree + 1] - knots[i + 1])
    };
    let mut most = [0.0_f64; 2];
    for i in rows.0..=rows.1 {
        for j in cols.0..=cols.1 {
            if i < rows.1 {
                let rate = rate(surface.knots_u(), p, i);
                most[0] = most[0].max(rate * step((i, j), (i + 1, j)));
            }
            if j < cols.1 {
                let rate = rate(surface.knots_v(), q, j);
                most[1] = most[1].max(rate * step((i, j), (i, j + 1)));
            }
        }
    }
    most
}

/// Points along each side of a surface, as many to a span of its knots as fix
/// the side's curve there.
struct Sides<'s> {
    surface: &'s NurbsSurface,
    /// The points' parameters: `u` along the sides at the ends of `v`, and
    /// `v` along those at the ends of `u`.
    at: [Vec<f64>; 2],
}

impl<'s> Sides<'s> {
    fn of(surface: &'s NurbsSurface) -> Self {
        let us = along(surface.knots_u(), surface.degree_u(), surface.domain_u());
        let vs = along(surface.knots_v(), surface.degree_v(), surface.domain_v());
        Self {
            surface,
            at: [us, vs],
        }
    }

    /// The side at the start of a parameter, or at its end. Each point is
    /// found as it is asked for: the first two tell most surfaces open.
    fn along(&self, across: usize, end: usize) -> impl Iterator<Item = Point3> + '_ {
        let domain = [self.surface.domain_u(), self.surface.domain_v()][across];
        let fixed = [domain.0, domain.1][end];
        self.at[1 - across].iter().map(move |&t| {
            let (u, v) = if across == 0 { (fixed, t) } else { (t, fixed) };
            self.surface.evaluate(u, v)
        })
    }
}

/// Parameters over each span of `knots` within `domain`, twice the degree and
/// one more to a span: as many as tell two rational curves apart.
fn along(knots: &[f64], degree: usize, (from, to): (f64, f64)) -> Vec<f64> {
    let mut ends = vec![from];
    ends.extend(knots.iter().copied().filter(|&t| t > from && t < to));
    ends.push(to);
    ends.dedup();
    subdivided(&ends, 2 * degree)
}

/// `ends` with each span between them cut in `pieces` of one length.
fn subdivided(ends: &[f64], pieces: usize) -> Vec<f64> {
    let pieces = u32::try_from(pieces).unwrap_or(u32::MAX).max(1);
    let share = |k: u32| f64::from(k) / f64::from(pieces);
    let cuts = |w: &[f64]| {
        let (a, b) = (w[0], w[1]);
        (0..pieces).map(move |k| (b - a).madd(share(k), a))
    };
    let mut all: Vec<f64> = ends.windows(2).flat_map(cuts).collect();
    all.extend(ends.last());
    all
}

fn size(surface: &NurbsSurface) -> f64 {
    let hull = surface.aabb();
    (hull.max - hull.min).length()
}

/// Whether a side of a surface draws together to a point.
fn shrinks(mut side: impl Iterator<Item = Point3>, near: f64) -> bool {
    let first = side.next();
    first.is_some_and(|first| side.all(|p| (p - first).length() <= near))
}

/// The points that the ends of a surface draw together to: for each share,
/// at its start and at its end.
struct Ends {
    poles: [[Option<Point3>; 2]; 2],
    near: f64,
}

impl Ends {
    fn of(sides: &Sides<'_>, chart: &Chart, near: f64) -> Self {
        let poles = |across| {
            [0, 1].map(|end| {
                let first = sides.along(across, end).next();
                first.filter(|_| shrinks(sides.along(across, end), near))
            })
        };
        let [u, v] = [0, 1].map(poles);
        Self {
            poles: if chart.turned { [v, u] } else { [u, v] },
            near,
        }
    }
}

/// A point of a loop. At a pole every value of the other share is the same
/// point.
#[derive(Clone, Copy)]
struct Mark {
    at: Share,
    /// The share that ends in the pole the point is at.
    pole: Option<usize>,
}

/// A loop of the face, closed by the chord from its last point to its first.
struct Loop {
    points: Vec<Share>,
    /// Some edge of it is not run out and back.
    bounds: bool,
    /// Whether it passes through the pole at the start of the second share,
    /// and through the one at its end.
    through: [bool; 2],
}

impl Loop {
    /// The loop through `marks`. At a pole it runs along the end of the
    /// surface, from beside the point before to beside the point after.
    fn through(marks: &[Mark], bounds: bool) -> Self {
        let mut through = [false; 2];
        for mark in marks {
            if mark.pole == Some(1) {
                through[usize::from(mark.at[1] > 0.5)] = true;
            }
        }
        let Some(first) = marks.iter().position(|mark| mark.pole.is_none()) else {
            return Self {
                points: Vec::new(),
                bounds: false,
                through,
            };
        };
        let n = marks.len();
        let walk = |k: usize| marks[(first + k) % n];
        let mut points: Vec<Share> = Vec::with_capacity(n + 2);
        let mut before = walk(0);
        for k in 0..n {
            let mark = walk(k);
            if mark.pole.is_none() {
                points.push(mark.at);
                before = mark;
                continue;
            }
            if walk(k - 1).pole.is_some() {
                continue;
            }
            let after = (k + 1..=n).map(walk).find(|mark| mark.pole.is_none());
            points.push(beside(before, mark).1);
            points.push(beside(mark, after.unwrap_or(before)).0);
        }
        Self {
            points,
            bounds,
            through,
        }
    }

    fn chords(&self) -> impl Iterator<Item = [Share; 2]> + '_ {
        let n = self.points.len();
        (0..n).map(move |k| [self.points[k], self.points[(k + 1) % n]])
    }

    /// Whether the loop winds the wall an odd number of times: it then
    /// crosses each line along the wall an odd number of times.
    fn winds(&self, chart: &Chart) -> bool {
        self.chords()
            .filter(|chord| chart.crossing(chord, 0.5).is_some())
            .count()
            % 2
            == 1
    }

    /// The loop as a polygon, carried on across each seam, if it comes back
    /// to where it starts.
    fn polygon(&self, chart: &Chart) -> Option<Vec<Point2>> {
        let mut at = *self.points.first()?;
        let mut polygon = Vec::with_capacity(self.points.len());
        for chord in self.chords() {
            polygon.push(Point2::new(at[0], at[1]));
            let step = chart.step(chord[0], chord[1]);
            at = [at[0] + step[0], at[1] + step[1]];
        }
        let off = [at[0] - self.points[0][0], at[1] - self.points[0][1]];
        (off[0].abs() < 0.5 && off[1].abs() < 0.5).then_some(polygon)
    }
}

/// An edge followed over one span of its curve, from its first parameter to
/// its last.
struct Traced<'t> {
    curve: &'t EdgeCurve,
    span: (f64, f64),
    marks: Vec<Mark>,
}

struct Tracer<'s, 't> {
    surface: &'s NurbsSurface,
    chart: &'s Chart,
    ends: Ends,
    traced: Vec<Traced<'t>>,
    chords: Vec<Chord>,
}

impl<'t> Tracer<'_, 't> {
    fn trace(&mut self, topo: &'t Topology, wire: WireId) -> Result<Loop, CheckError> {
        let (edges, _) = edges_along(topo, wire)?;
        let same = |a: &BoundaryEdge<'_>, b: &BoundaryEdge<'_>| std::ptr::eq(a.curve, b.curve);
        let bounds = edges.iter().any(|edge| {
            let runs = edges.iter().filter(|other| same(edge, other));
            runs.map(|run| (run.to - run.from).signum())
                .sum::<f64>()
                .abs()
                > 0.0
        });
        let marks: Vec<Mark> = edges.iter().flat_map(|edge| self.follow(edge)).collect();
        Ok(Loop::through(&marks, bounds))
    }

    /// The surface's point at `p`, a point of an edge just past `last`.
    ///
    /// Newton's steps from there keep to the part of the surface that the
    /// edge runs on, where another part comes about as near to `p`.
    fn mark(&self, p: Point3, last: Option<Mark>) -> Mark {
        for (k, ends) in self.ends.poles.iter().enumerate() {
            for (end, pole) in [0.0, 1.0].into_iter().zip(ends) {
                if pole.is_some_and(|pole| (p - pole).length() <= self.ends.near) {
                    let mut at = last.map_or([0.0; 2], |last| last.at);
                    at[k] = end;
                    return Mark { at, pole: Some(k) };
                }
            }
        }
        let followed = last.and_then(|last| {
            let from = self.chart.parameters(last.at);
            project_point_to_surface_from(self.surface, p, from, 1e-2 * self.ends.near).ok()
        });
        let at = match followed {
            Some(found) if found.distance <= self.ends.near => (found.u, found.v),
            _ => {
                let nearest = self.surface.project_point(p);
                let least = (p - self.surface.evaluate(nearest.0, nearest.1)).length();
                followed
                    .filter(|found| found.distance <= 2.0 * least)
                    .map_or(nearest, |found| (found.u, found.v))
            }
        };
        Mark {
            at: self.chart.share(at),
            pole: None,
        }
    }

    /// The points of an edge, near enough to each other that the chords
    /// between them keep to it. An edge that a loop runs out and back is
    /// followed once, so that its chords are the same both ways.
    fn follow(&mut self, edge: &BoundaryEdge<'t>) -> Vec<Mark> {
        let known = self.traced.iter().find(|known| {
            let span = [known.span.0.to_bits(), known.span.1.to_bits()];
            std::ptr::eq(known.curve, edge.curve)
                && (span == [edge.from.to_bits(), edge.to.to_bits()]
                    || span == [edge.to.to_bits(), edge.from.to_bits()])
        });
        if let Some(known) = known {
            let mut marks = known.marks.clone();
            if known.span.0.to_bits() != edge.from.to_bits() {
                marks.reverse();
            }
            return marks;
        }
        let marks = self.follow_anew(edge);
        self.traced.push(Traced {
            curve: edge.curve,
            span: (edge.from, edge.to),
            marks: marks.clone(),
        });
        marks
    }

    fn follow_anew(&mut self, edge: &BoundaryEdge<'_>) -> Vec<Mark> {
        /// The least number of pieces that an edge is cut in.
        const PIECES: usize = 8;
        const HALVINGS: u32 = 6;
        /// The most a chord may stray, as a share of the edge's length.
        const CLOSE: f64 = 1e-4;
        let on = |f: f64| {
            let t = (edge.to - edge.from).madd(f, edge.from);
            edge.curve.evaluate_with_endpoints(t, edge.start, edge.end)
        };
        let mut ends = vec![0.0, 1.0];
        if let EdgeCurve::NurbsCurve(curve) = edge.curve {
            let share = |t: f64| (t - edge.from) / (edge.to - edge.from);
            let within = curve.knots().iter().map(|&t| share(t));
            ends.extend(within.filter(|&f| f > 0.0 && f < 1.0));
            ends.sort_by(f64::total_cmp);
            ends.dedup();
        }
        let each = PIECES.div_ceil(ends.len() - 1);
        let ends = subdivided(&ends, each);
        let length: f64 = ends
            .windows(2)
            .map(|w| (on(w[1]) - on(w[0])).length())
            .sum();
        let mut last = self.mark(on(0.0), None);
        let mut marks = vec![last];
        for span in ends.windows(2) {
            let (from, to) = (span[0], span[1]);
            let mut at = [last; 5];
            for (at, f) in at[1..].iter_mut().zip([0.25, 0.5, 0.75, 1.0]) {
                last = self.mark(on((to - from).madd(f, from)), Some(last));
                *at = last;
            }
            self.cut(&on, (from, to), at, (CLOSE * length, HALVINGS), &mut marks);
        }
        marks
    }

    /// Adds the points of the edge over `span`, past its start: its end alone
    /// where the chord there strays from the edge no more than `close`, and
    /// otherwise those of its halves. `at` are the span's quarters.
    fn cut(
        &mut self,
        on: &impl Fn(f64) -> Point3,
        span: (f64, f64),
        at: [Mark; 5],
        (close, halvings): (f64, u32),
        marks: &mut Vec<Mark>,
    ) {
        /// The farthest a chord may run round a closed surface.
        const FAR: f64 = 0.125;
        let (from, end) = beside(at[0], at[4]);
        let step = self.chart.step(from, end);
        let stray = at[1..4]
            .iter()
            .filter(|mark| mark.pole.is_none())
            .map(|mark| {
                let at = (mark.at, self.chart.point(self.surface, mark.at));
                self.chart.off_chord(self.surface, at, from, step)
            })
            .fold(0.0, f64::max);
        let far = (0..2).any(|k| self.chart.closes[k] && step[k].abs() > FAR);
        if halvings > 0 && (far || stray > close) {
            let mid = f64::midpoint(span.0, span.1);
            for (k, (a, b)) in [(span.0, mid), (mid, span.1)].into_iter().enumerate() {
                let [low, high] = [(0.25, 2 * k), (0.75, 2 * k + 1)]
                    .map(|(f, last)| self.mark(on((b - a).madd(f, a)), Some(at[last])));
                let at = [at[2 * k], low, at[2 * k + 1], high, at[2 * k + 2]];
                self.cut(on, (a, b), at, (close, halvings - 1), marks);
            }
            return;
        }
        if stray > 1e-3 * self.ends.near {
            let (middle, reach) = self.chart.ball(self.surface, from, step);
            self.chords.push(Chord {
                from,
                step,
                stray,
                middle,
                radius: ROOM.madd(stray, reach) + self.ends.near,
            });
        }
        marks.push(at[4]);
    }
}

/// The two points, one at a pole taken beside the other.
fn beside(a: Mark, b: Mark) -> (Share, Share) {
    let (mut from, mut to) = (a.at, b.at);
    match (a.pole, b.pole) {
        (Some(k), None) => from[1 - k] = to[1 - k],
        (None, Some(k)) => to[1 - k] = from[1 - k],
        _ => {}
    }
    (from, to)
}

/// The reading of a face on a surface that closes round one parameter, or
/// round neither.
fn crossings(chart: &Chart, ends: &Ends, outline: &Loop, holes: &[Loop]) -> Reading {
    let bounds = outline.bounds && (chart.closes[0] || has_area(&outline.points));
    let loops = || bounds.then_some(outline).into_iter().chain(holes);
    let winding = if chart.closes[0] {
        loops().filter(|l| l.winds(chart)).count()
    } else {
        0
    };
    let reaches = |end: usize| ends.poles[1][end].is_some() && loops().any(|l| l.through[end]);
    // The end of the wall that the face does not reach.
    let to_high = match ends.poles[1].map(|pole| pole.is_some()) {
        _ if !chart.closes[0] => Some(false),
        [false, false] => (winding % 2 == 0).then_some(false),
        [false, true] => Some(false),
        [true, false] => Some(true),
        [true, true] => match (reaches(0), reaches(1)) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            (false, false) => (winding % 2 == 0).then_some(false),
            (true, true) => None,
        },
    };
    let Some(to_high) = to_high else {
        return sides(chart, ends, loops(), false);
    };
    Reading::Crossings {
        chords: loops().flat_map(Loop::chords).collect(),
        to_high,
        odd: bounds || winding > 0,
    }
}

/// The reading of a face on a surface that closes round both parameters.
fn polygons(chart: &Chart, ends: &Ends, outline: &Loop, holes: &[Loop]) -> Reading {
    let polygon = outline.bounds.then(|| outline.polygon(chart));
    if matches!(polygon, Some(None)) {
        let loops = std::iter::once(outline).chain(holes);
        return sides(chart, ends, loops, !outline.winds(chart));
    }
    Reading::Polygons {
        outline: polygon.flatten(),
        holes: holes
            .iter()
            .filter_map(|hole| hole.polygon(chart))
            .collect(),
    }
}

/// The reading of a face by the way its loops run, their shares swapped if
/// they are read `across`.
fn sides<'l>(
    chart: &Chart,
    ends: &Ends,
    loops: impl Iterator<Item = &'l Loop>,
    across: bool,
) -> Reading {
    // Swapping its parameters turns a surface's normal over.
    let left = chart.turned == across;
    let mut sides = Vec::new();
    for [a, b] in loops.flat_map(Loop::chords) {
        let at_pole = [0.0, 1.0]
            .into_iter()
            .zip(&ends.poles[1])
            .find(|&(end, pole)| {
                pole.is_some() && [a[1], b[1]].map(f64::to_bits) == [f64::to_bits(end); 2]
            });
        if let Some((end, _)) = at_pole {
            // The way round the pole that has the face on its left.
            let onward = (end < 0.5) == left;
            let turn = if a[0].to_bits() == b[0].to_bits() {
                // Out to the pole along a seam and back: the face lies on
                // both sides of it, and so all the way round the pole.
                1.0
            } else {
                if onward { b[0] - a[0] } else { a[0] - b[0] }.rem_euclid(1.0)
            };
            let step = if onward { turn } else { -turn } / 4.0;
            let on = |k: f64| [step.madd(k, a[0]).rem_euclid(1.0), end];
            sides.extend([0.0, 1.0, 2.0, 3.0].map(|k| Side {
                chord: [on(k), on(k + 1.0)],
                past: end < 0.5,
            }));
            continue;
        }
        let chord = if across {
            [[a[1], a[0]], [b[1], b[0]]]
        } else {
            [a, b]
        };
        let onward = chart.step(chord[0], chord[1])[0] > 0.0;
        sides.push(Side {
            chord,
            past: onward == left,
        });
    }
    Reading::Sides { sides, across }
}

/// Whether a loop on an open surface encloses more than rounding.
fn has_area(points: &[Share]) -> bool {
    let points: Vec<(f64, f64)> = points.iter().map(|&[a, b]| (a, b)).collect();
    uv_area(&points) > 1e-9 * uv_extent(&points)
}

/// Whether the polygon holds each copy of `q` that comes within its box, read
/// a hair to each side: `q` can lie on the seam that the polygon runs along.
fn in_copies(polygon: &[Point2], q: Share) -> impl Iterator<Item = [bool; 4]> + '_ {
    const HAIR: f64 = 2.0 * ON_SEAM;
    let copies = |of: fn(Point2) -> f64, q: f64| {
        let (low, high) = polygon
            .iter()
            .map(|&p| of(p))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), x| {
                (low.min(x), high.max(x))
            });
        let first = (low - q - HAIR).ceil() + q;
        std::iter::successors(Some(first), |x| Some(x + 1.0))
            .take_while(move |&x| x <= high + HAIR)
            .collect::<Vec<_>>()
    };
    let (us, vs) = (copies(Point2::x, q[0]), copies(Point2::y, q[1]));
    us.into_iter().flat_map(move |u| {
        vs.clone().into_iter().map(move |v| {
            [(HAIR, HAIR), (-HAIR, HAIR), (-HAIR, -HAIR), (HAIR, -HAIR)]
                .map(|(du, dv)| point_in_polygon(Point2::new(u + du, v + dv), polygon))
        })
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use brepkit_geometry::convert::cylinder_to_nurbs;
    use brepkit_math::surfaces::CylindricalSurface;
    use brepkit_math::vec::Vec3;

    /// A stream of numbers in `[0, 1)`, the same each run.
    fn numbers(mut state: u64) -> impl FnMut() -> f64 {
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            f64::from(u32::try_from(state >> 33).unwrap()) / f64::from(1u32 << 31)
        }
    }

    /// A bumpy sheet, its knots `crowded` toward one side or even, its weights
    /// all one or up to `heavy` apart.
    fn sheet(next: &mut impl FnMut() -> f64, crowded: bool, heavy: f64) -> NurbsSurface {
        const N: u32 = 9;
        let mut knots = |degree: usize| {
            let spans = N as usize - degree;
            let mut inner: Vec<f64> = if crowded {
                (1..spans).map(|_| 1e-3 * next().powi(3)).collect()
            } else {
                let even = subdivided(&[0.0, 1.0], spans);
                even[1..spans].to_vec()
            };
            if crowded {
                inner[1] = inner[0];
            }
            inner.sort_by(f64::total_cmp);
            let ends = |t: f64| std::iter::repeat_n(t, degree + 1);
            ends(0.0).chain(inner).chain(ends(1.0)).collect::<Vec<_>>()
        };
        let (us, vs) = (knots(3), knots(2));
        let net = (0..N)
            .map(|i| {
                let point = |j| Point3::new(f64::from(i), f64::from(j), next());
                (0..N).map(point).collect()
            })
            .collect();
        let weights = (0..N)
            .map(|_| (0..N).map(|_| (heavy - 1.0).madd(next(), 1.0)).collect())
            .collect();
        NurbsSurface::new(3, 2, us, vs, net, weights).unwrap()
    }

    /// No point of a chord lies outside its ball, whatever the knots and the
    /// weights, and on an even sheet the ball is not much larger than the
    /// chord.
    #[test]
    fn a_chords_ball_holds_the_chord() {
        let mut next = numbers(7);
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let wall = CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), axis, 4.0).unwrap();
        let wall = cylinder_to_nurbs(&wall, (0.0, 5.0)).unwrap();
        let mut unbounded = 0;
        for k in 0..60 {
            let (crowded, heavy) = (k % 2 == 1, if k % 3 == 0 { 1.0 } else { 20.0 });
            let closed = k >= 50;
            let surface = if closed {
                wall.clone()
            } else {
                sheet(&mut next, crowded, heavy)
            };
            let near = SHUT * size(&surface);
            let chart = Chart::of(&surface, &Sides::of(&surface), near);
            assert_eq!(chart.closes, [closed, false]);
            for _ in 0..200 {
                let from = [next(), next()];
                let long = if next() < 0.5 { 0.02 } else { 0.4 };
                let step: Share = std::array::from_fn(|k| {
                    let end = from[k] + long * (next() - 0.5);
                    let end = if chart.closes[k] {
                        end
                    } else {
                        end.clamp(0.0, 1.0)
                    };
                    end - from[k]
                });
                let (middle, reach) = chart.ball(&surface, from, step);
                if reach.is_infinite() {
                    let end = from[0] + step[0];
                    assert!(closed && !(0.0..1.0).contains(&end), "{from:?} {step:?}");
                    unbounded += 1;
                    continue;
                }
                let on = |f: f64| {
                    let at = [step[0].madd(f, from[0]), step[1].madd(f, from[1])];
                    chart.point(&surface, at)
                };
                let chord: Vec<Point3> = (0..=64).map(|k| on(f64::from(k) / 64.0)).collect();
                let farthest = chord
                    .iter()
                    .fold(0.0_f64, |far, p| far.max((*p - middle).length()));
                assert!(farthest <= reach + near, "{farthest} past {reach}");
                if !crowded && !closed && heavy < 2.0 {
                    let length: f64 = chord.windows(2).map(|w| (w[1] - w[0]).length()).sum();
                    assert!(reach <= 2.0 * length, "{reach} for a chord of {length}");
                }
            }
        }
        assert!(unbounded > 0);
    }
}
