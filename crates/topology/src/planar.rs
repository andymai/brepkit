//! A planar face's boundary flattened into its plane.

use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::decompose::curve_bezier_between;
use brepkit_math::nurbs::projection::project_point_to_curve;
use brepkit_math::quadrature;
use brepkit_math::region2d::{Boundary2, closing_segments, distance_to_boundary, point_in_region};
use brepkit_math::vec::{Point2, Point3, Vec2, Vec3};

use crate::Topology;
use crate::TopologyError;
use crate::edge::EdgeCurve;
use crate::face::FaceId;
use crate::wire::{OrientedEdge, WireId};

/// How far a NURBS edge's control points may stray from the segment between
/// its ends for it to be read as that segment.
const STRAIGHT_TOL: f64 = 1e-9;

/// The plane through `origin` spanned by the orthonormal `x` and `y`.
#[derive(Clone, Copy)]
struct Plane2 {
    origin: Point3,
    x: Vec3,
    y: Vec3,
}

impl Plane2 {
    /// [`Self::exact_piece`], with a NURBS curve that lies on the segment
    /// between its ends, within [`STRAIGHT_TOL`], read as that segment.
    fn boundary_piece(self, curve: &EdgeCurve, a: Point3, b: Point3) -> Option<Boundary2> {
        if matches!(curve, EdgeCurve::NurbsCurve(_))
            && curve.is_straight_between(a, b, STRAIGHT_TOL)
        {
            return Some(Boundary2::Segment(self.point(a), self.point(b)));
        }
        self.exact_piece(curve, a, b)
    }

    fn point(self, p: Point3) -> Point2 {
        let d = p - self.origin;
        Point2::new(d.dot(self.x), d.dot(self.y))
    }

    fn direction(self, v: Vec3) -> Vec2 {
        Vec2::new(v.dot(self.x), v.dot(self.y))
    }

    /// The edge from `a` to `b` along `curve` as the piece it is: `None` for
    /// a NURBS curve, which has no exact piece.
    fn exact_piece(self, curve: &EdgeCurve, a: Point3, b: Point3) -> Option<Boundary2> {
        match curve {
            EdgeCurve::Line => Some(Boundary2::Segment(self.point(a), self.point(b))),
            EdgeCurve::NurbsCurve(_) => None,
            EdgeCurve::Circle(c) => {
                let (t0, t1) = curve.domain_with_endpoints(a, b);
                Some(Boundary2::Arc {
                    center: self.point(c.center()),
                    u: self.direction(c.u_axis()),
                    v: self.direction(c.v_axis()),
                    a: c.radius(),
                    b: c.radius(),
                    t0,
                    t1,
                })
            }
            EdgeCurve::Ellipse(e) => {
                let (t0, t1) = curve.domain_with_endpoints(a, b);
                Some(Boundary2::Arc {
                    center: self.point(e.center()),
                    u: self.direction(e.u_axis()),
                    v: self.direction(e.v_axis()),
                    a: e.semi_major(),
                    b: e.semi_minor(),
                    t0,
                    t1,
                })
            }
        }
    }

    /// Twice the area swept about the plane's origin from `a` to `b` along
    /// `curve`: `None` for a NURBS curve. On a conic
    /// `c + A cos t u + B sin t v` that is
    /// `c × (b - a) + A B (u × v) (t1 - t0)`.
    fn swept(self, curve: &EdgeCurve, a: Point3, b: Point3) -> Option<f64> {
        let conic = |c: Point3, u: Vec3, v: Vec3, semi_a: f64, semi_b: f64| {
            let (t0, t1) = curve.domain_with_endpoints(a, b);
            cross(self.flat(c), self.point(b) - self.point(a))
                + semi_a * semi_b * cross(self.direction(u), self.direction(v)) * (t1 - t0)
        };
        match curve {
            EdgeCurve::Line => Some(cross(self.flat(a), self.flat(b))),
            EdgeCurve::Circle(c) => Some(conic(
                c.center(),
                c.u_axis(),
                c.v_axis(),
                c.radius(),
                c.radius(),
            )),
            EdgeCurve::Ellipse(e) => Some(conic(
                e.center(),
                e.u_axis(),
                e.v_axis(),
                e.semi_major(),
                e.semi_minor(),
            )),
            EdgeCurve::NurbsCurve(_) => None,
        }
    }

    /// The way from the plane's origin to `p`.
    fn flat(self, p: Point3) -> Vec2 {
        self.direction(p - self.origin)
    }
}

fn cross(a: Vec2, b: Vec2) -> f64 {
    a.x() * b.y() - a.y() * b.x()
}

/// A planar face's boundary flattened into its plane, holes included.
///
/// The plane runs through `origin`, spanned by the orthonormal `x` and `y`.
/// A line, or a NURBS curve lying on the segment between its ends, becomes
/// that segment, and a circle or ellipse arc the arc it is. `None` when an
/// edge is any other NURBS curve.
///
/// # Errors
///
/// Returns [`TopologyError`] if an entity lookup fails.
pub fn face_boundary_2d(
    topo: &Topology,
    face: FaceId,
    origin: Point3,
    x: Vec3,
    y: Vec3,
) -> Result<Option<Vec<Boundary2>>, TopologyError> {
    let face = topo.face(face)?;
    let plane = Plane2 { origin, x, y };
    let wires: Vec<_> = std::iter::once(face.outer_wire())
        .chain(face.inner_wires().iter().copied())
        .map(|w| topo.wire(w))
        .collect::<Result<_, _>>()?;
    // A curved NURBS edge declines before any curve is projected: finding
    // its span costs point projections the caller's fallback repeats.
    for wire in &wires {
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge())?;
            if matches!(edge.curve(), EdgeCurve::NurbsCurve(_))
                && !edge.curve().is_straight_between(
                    topo.vertex(edge.start())?.point(),
                    topo.vertex(edge.end())?.point(),
                    STRAIGHT_TOL,
                )
            {
                return Ok(None);
            }
        }
    }
    let mut pieces = Vec::new();
    for wire in &wires {
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge())?;
            let (a, b) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            pieces.extend(plane.boundary_piece(edge.curve(), a, b));
        }
    }
    Ok(Some(pieces))
}

/// One wire flattened into the plane through `origin` spanned by the
/// orthonormal `x` and `y`.
///
/// Each line, or NURBS curve lying on the segment between its ends, becomes
/// that segment, and each circle or ellipse arc the arc it is. `None` when an
/// edge is any other NURBS curve.
///
/// # Errors
///
/// Returns [`TopologyError`] if an entity lookup fails.
pub fn wire_boundary_2d(
    topo: &Topology,
    wire: WireId,
    origin: Point3,
    x: Vec3,
    y: Vec3,
) -> Result<Option<Vec<Boundary2>>, TopologyError> {
    let plane = Plane2 { origin, x, y };
    let mut pieces = Vec::new();
    for oe in topo.wire(wire)?.edges() {
        let edge = topo.edge(oe.edge())?;
        let (a, b) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let Some(piece) = plane.boundary_piece(edge.curve(), a, b) else {
            return Ok(None);
        };
        pieces.push(piece);
    }
    Ok(Some(pieces))
}

/// The signed area a wire encloses in the plane spanned by the orthonormal
/// `x` and `y`: positive when it winds counterclockwise about `x × y`.
///
/// Exact for lines and conic arcs, so it does not depend on how a loop's
/// curves are split into edges. A NURBS edge is integrated knot span by
/// knot span; `None` when a rational curve's weights spread so far that its
/// area cannot be read reliably, or its halvings run out before it settles.
///
/// # Errors
///
/// Returns [`TopologyError`] if an entity lookup fails.
pub fn wire_area_2d(
    topo: &Topology,
    wire: WireId,
    x: Vec3,
    y: Vec3,
) -> Result<Option<f64>, TopologyError> {
    loop_area_2d(topo, topo.wire(wire)?.edges(), x, y)
}

/// [`wire_area_2d`] for a closed run of oriented edges not yet made a wire.
///
/// # Errors
///
/// Returns [`TopologyError`] if an entity lookup fails.
pub fn loop_area_2d(
    topo: &Topology,
    edges: &[OrientedEdge],
    x: Vec3,
    y: Vec3,
) -> Result<Option<f64>, TopologyError> {
    Ok(area_of_loop(&loop_edges(topo, edges)?, x, y))
}

/// An edge of a closed loop: its curve, its ends in the curve's own order, and
/// whether the loop runs it from the first to the second.
pub type LoopEdge<'a> = (&'a EdgeCurve, Point3, Point3, bool);

fn loop_edges<'a>(
    topo: &'a Topology,
    edges: &[OrientedEdge],
) -> Result<Vec<LoopEdge<'a>>, TopologyError> {
    edges
        .iter()
        .map(|oe| {
            let edge = topo.edge(oe.edge())?;
            Ok((
                edge.curve(),
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
                oe.is_forward(),
            ))
        })
        .collect()
}

/// Where a loop starts: a point of it to read its areas about. Far from the
/// world origin, areas swept about that are large and cancel to the loop's
/// small one.
fn loop_start(edges: &[LoopEdge<'_>]) -> Option<Point3> {
    edges
        .first()
        .map(|&(_, a, b, forward)| if forward { a } else { b })
}

/// [`loop_area_2d`] for a loop of curves.
fn area_of_loop(edges: &[LoopEdge<'_>], x: Vec3, y: Vec3) -> Option<f64> {
    let Some(origin) = loop_start(edges) else {
        return Some(0.0);
    };
    let plane = Plane2 { origin, x, y };
    let mut twice = 0.0;
    for &(curve, a, b, forward) in edges {
        let swept = if let EdgeCurve::NurbsCurve(n) = curve {
            let (t0, t1) = curve.domain_with_endpoints(a, b);
            nurbs_swept(n, t0, t1, origin, x, y)?
        } else {
            plane.swept(curve, a, b)?
        };
        twice += if forward { swept } else { -swept };
    }
    Some(0.5 * twice)
}

/// An area with the sign of the one a closed run of edges encloses in the
/// plane spanned by the orthonormal `x` and `y`: positive when it winds
/// counterclockwise about `x × y`.
///
/// Lines and conic arcs count exactly, and a NURBS edge by the chords of its
/// Bezier pieces. The pieces are halved until the area is larger than all
/// that can lie between them and their chords, so its sign is proved however
/// unevenly a curve spends its parameter. A loop so thin that thousands of
/// pieces do not settle it reads as [`loop_area_2d`] integrates it, or by its
/// chords where that declines. An edge whose curve has a weight of zero or
/// less counts by its chord.
///
/// # Errors
///
/// Returns [`TopologyError`] if an entity lookup fails.
pub(crate) fn winding_area_2d(
    topo: &Topology,
    edges: &[OrientedEdge],
    x: Vec3,
    y: Vec3,
) -> Result<f64, TopologyError> {
    Ok(loop_winding_area_2d(&loop_edges(topo, edges)?, x, y))
}

/// An area with the sign of the one a closed loop of curves encloses in the
/// plane spanned by the orthonormal `x` and `y`: positive when it winds
/// counterclockwise about `x × y`.
///
/// Lines and conic arcs count exactly, and a NURBS edge by the chords of its
/// Bezier pieces, halved until the area is larger than all that can lie
/// between them and their chords. So the sign is proved however thin the
/// loop, but for one so thin that thousands of pieces do not settle it: that
/// reads as its curves integrate, or by its chords where they do not.
#[must_use]
pub fn loop_winding_area_2d(edges: &[LoopEdge<'_>], x: Vec3, y: Vec3) -> f64 {
    /// Settles a bent strip whose width is a millionth of its length.
    const MOST_PIECES: usize = 1 << 14;
    let Some(origin) = loop_start(edges) else {
        return 0.0;
    };
    let plane = Plane2 { origin, x, y };
    let chord = |a: Point3, b: Point3| cross(plane.flat(a), plane.flat(b));
    let mut exact = 0.0;
    let mut pieces: Vec<(BezierPiece, f64)> = Vec::new();
    for &(curve, a, b, forward) in edges {
        let way = if forward { 1.0 } else { -1.0 };
        let EdgeCurve::NurbsCurve(spline) = curve else {
            exact += way * plane.swept(curve, a, b).unwrap_or(0.0);
            continue;
        };
        let mut at = a;
        for (t0, t1) in spline_stretches(curve, spline, a, b) {
            let (from, to) = (spline.evaluate(t0), spline.evaluate(t1));
            exact += way * chord(at, from);
            let mut run = Vec::new();
            if bezier_pieces(spline, (t0, t1), from, to, plane, &mut run) {
                pieces.extend(run.into_iter().map(|piece| (piece, way)));
            } else {
                exact += way * chord(from, to);
            }
            at = to;
        }
        exact += way * chord(at, b);
    }
    loop {
        let twice = exact
            + pieces
                .iter()
                .map(|(piece, way)| way * piece.chord_swept())
                .sum::<f64>();
        let doubts: Vec<f64> = pieces
            .iter()
            .map(|(piece, _)| 2.0 * piece.doubt())
            .collect();
        let share = 0.5 * twice.abs() / pieces.len().max(1) as f64;
        if twice.abs() > doubts.iter().sum::<f64>() {
            return 0.5 * twice;
        }
        if pieces.len() >= MOST_PIECES || !doubts.iter().any(|&d| d > share) {
            return area_of_loop(edges, x, y).unwrap_or(0.5 * twice);
        }
        pieces = pieces
            .into_iter()
            .zip(doubts)
            .flat_map(|((piece, way), doubt)| {
                if doubt > share {
                    let (left, right) = piece.split();
                    vec![(left, way), (right, way)]
                } else {
                    vec![(piece, way)]
                }
            })
            .collect();
    }
}

/// The stretches of its spline's parameters that the edge from `a` to `b`
/// runs over, in order.
///
/// That is one, but for an edge over the start of its closed spline, which
/// has no one range of parameters: [`EdgeCurve::domain_with_endpoints`] gives
/// the whole curve for it.
fn spline_stretches(
    curve: &EdgeCurve,
    spline: &NurbsCurve,
    a: Point3,
    b: Point3,
) -> Vec<(f64, f64)> {
    const ON_CURVE: f64 = 1e-5;
    let (t0, t1) = curve.domain_with_endpoints(a, b);
    let (from, to) = (spline.evaluate(t0), spline.evaluate(t1));
    let off_ends = (from - a).length().max((to - b).length()) > ON_CURVE;
    if off_ends && (to - from).length() < ON_CURVE && (b - a).length() > ON_CURVE {
        let foot = |p: Point3| project_point_to_curve(spline, p, 1e-9).map(|foot| foot.parameter);
        if let (Ok(leaves), Ok(comes)) = (foot(a), foot(b)) {
            return if leaves > comes {
                vec![(leaves, t0.max(t1)), (t0.min(t1), comes)]
            } else {
                vec![(leaves, comes)]
            };
        }
    }
    // Vertices too far off the curve's ends to tell it by read the whole
    // curve forward, and it can run from the edge's end to its start.
    if (from - b).length() < (from - a).length() {
        vec![(t1, t0)]
    } else {
        vec![(t0, t1)]
    }
}

/// Twice the area a NURBS curve sweeps about `origin` from `t0` to `t1`
/// (either way round) in the plane of `x` and `y`: `∫ q × q' dt` by Gauss
/// quadrature on each knot span, on the curve moved to `origin` so a
/// rational curve's derivatives do not cancel far from the world's.
///
/// A polynomial span's integrand is a polynomial the rule integrates
/// exactly. A rational span's is not, and steep weights crowd the curve
/// into a sliver of its span where no node may fall, so a piece is taken
/// only when its two halves agree with it and its points keep near the
/// chord's at the same fractions (its speed spread over it); otherwise it is
/// halved. `None` if a piece still fails after `MAX_HALVINGS` halvings.
fn nurbs_swept(
    curve: &NurbsCurve,
    t0: f64,
    t1: f64,
    origin: Point3,
    x: Vec3,
    y: Vec3,
) -> Option<f64> {
    const MAX_HALVINGS: u32 = 48;
    // Weights far apart crowd a span's curve into layers at its ends or
    // middle that no node or probe may see; past this spread the area is
    // not read at all rather than read wrong.
    const WEIGHT_SPREAD: f64 = 1e3;
    let o = Vec3::new(origin.x(), origin.y(), origin.z());
    let curve = NurbsCurve::new(
        curve.degree(),
        curve.knots().to_vec(),
        curve
            .control_points()
            .iter()
            .map(|&c| Point3::new(c.x() - o.x(), c.y() - o.y(), c.z() - o.z()))
            .collect(),
        curve.weights().to_vec(),
    )
    .ok()?;
    let (lo, hi) = (t0.min(t1), t0.max(t1));
    let rational = curve.is_rational();
    if rational {
        let (w_lo, w_hi) = curve
            .weights()
            .iter()
            .fold((f64::INFINITY, 0.0_f64), |(a, b), &w| (a.min(w), b.max(w)));
        if w_lo <= 0.0 || w_hi > WEIGHT_SPREAD * w_lo {
            return None;
        }
    }
    let points = quadrature::gauss_legendre_points(if rational {
        quadrature::MAX_ORDER
    } else {
        curve.degree() + 1
    });
    let gauss = |a: f64, b: f64| {
        let (mid, half) = (0.5 * (a + b), 0.5 * (b - a));
        points
            .iter()
            .map(|g| {
                let d = curve.derivatives(half.madd(g.x, mid), 1);
                let (Some(&q), Some(&dq)) = (d.first(), d.get(1)) else {
                    return 0.0;
                };
                g.w * half * (q.dot(x) * dq.dot(y) - q.dot(y) * dq.dot(x))
            })
            .sum::<f64>()
    };
    // Whether the curve keeps within half the chord's length of the chord's
    // own point at a quarter, a half and three quarters along.
    let even = |a: f64, b: f64| {
        let (pa, pb) = (curve.evaluate(a), curve.evaluate(b));
        let chord = (pb - pa).length();
        [0.25_f64, 0.5, 0.75].iter().all(|&f| {
            let on = curve.evaluate(f.madd(b - a, a));
            (on - (pa + (pb - pa) * f)).length() <= 0.5 * chord
        })
    };
    // The swept area's scale, for the agreement test: the control points'
    // reach from `origin` times their spread.
    let (reach, spread) = {
        let cps = curve.control_points();
        let reach = cps
            .iter()
            .map(|c| Vec3::new(c.x(), c.y(), c.z()).length())
            .fold(0.0, f64::max);
        let lo_hi = cps.iter().fold(None, |acc: Option<(Point3, Point3)>, c| {
            Some(acc.map_or((*c, *c), |(a, b)| {
                (
                    Point3::new(a.x().min(c.x()), a.y().min(c.y()), a.z().min(c.z())),
                    Point3::new(b.x().max(c.x()), b.y().max(c.y()), b.z().max(c.z())),
                )
            }))
        });
        (reach, lo_hi.map_or(0.0, |(a, b)| (b - a).length()))
    };
    let tolerance = 1e-13 * reach.max(spread) * spread;
    let mut cuts = vec![lo];
    cuts.extend(curve.knots().iter().copied().filter(|&k| k > lo && k < hi));
    cuts.push(hi);
    cuts.dedup();
    let mut total = 0.0;
    for span in cuts.windows(2) {
        if !rational {
            total += gauss(span[0], span[1]);
            continue;
        }
        let mut pending = vec![(span[0], span[1], gauss(span[0], span[1]), 0)];
        while let Some((a, b, whole, depth)) = pending.pop() {
            let m = 0.5 * (a + b);
            let (left, right) = (gauss(a, m), gauss(m, b));
            if (left + right - whole).abs() <= tolerance && even(a, b) {
                total += left + right;
            } else if depth >= MAX_HALVINGS {
                return None;
            } else {
                pending.push((a, m, left, depth + 1));
                pending.push((m, b, right, depth + 1));
            }
        }
    }
    Some(if t1 < t0 { -total } else { total })
}

/// A rational Bezier piece of a NURBS edge in the plane, and the chord
/// standing for it.
#[derive(Debug, Clone)]
struct BezierPiece {
    /// Control points in homogeneous form `[w x, w y, w]`, every weight
    /// positive.
    hull: Vec<[f64; 3]>,
    /// The chord's first end: the edge's vertex at its start, else the curve
    /// where the piece begins.
    start: Point2,
    /// The chord's last end, likewise.
    end: Point2,
    /// The farthest a control point lies from the chord (see
    /// [`BezierPiece::bound`]), worked out once: every query reads it.
    reach: f64,
    /// The piece's two halves, made the first time a query halves it: the
    /// queries near one stretch of the boundary halve the same pieces.
    halves: std::sync::OnceLock<Box<(Self, Self)>>,
}

/// How a NURBS piece stands to a point.
enum Reading {
    /// The point lies farther from the chord than the margin plus the
    /// piece's bound, so the chord may stand for the piece.
    Chord,
    /// An end of the chord, a point of the boundary, lies within the margin.
    Touches,
    /// Neither: the piece must be halved.
    Unsettled,
}

impl BezierPiece {
    /// The piece on `hull` with its chord from `start` to `end`.
    fn new(hull: Vec<[f64; 3]>, start: Point2, end: Point2) -> Self {
        let reach = hull
            .iter()
            .map(|&[x, y, w]| distance_to_segment(Point2::new(x / w, y / w), start, end))
            .fold(0.0, f64::max);
        Self {
            hull,
            start,
            end,
            reach,
            halves: std::sync::OnceLock::new(),
        }
    }

    /// The farthest a control point lies from the chord. With positive
    /// weights the piece, and the sliver between it and its chord, lie in
    /// the hull of the control points and the chord's ends, so no point of
    /// either lies farther.
    fn bound(&self) -> f64 {
        self.reach
    }

    /// The most area that can lie between the piece and its chord. Its
    /// distance from the chord, at most [`Self::bound`], is taken along the
    /// chord as far as the piece runs to and fro, which is no farther than
    /// its control points do: with positive weights it crosses no line more
    /// often than they do.
    fn doubt(&self) -> f64 {
        let points = self.hull.iter().map(|&[x, y, w]| Point2::new(x / w, y / w));
        let (length, last) = points.fold((0.0, self.start), |(length, last), p| {
            (length + (p - last).length(), p)
        });
        self.bound() * (length + (self.end - last).length())
    }

    /// Twice the area the chord sweeps about the plane's origin.
    fn chord_swept(&self) -> f64 {
        let origin = Point2::new(0.0, 0.0);
        cross(self.start - origin, self.end - origin)
    }

    fn read(&self, p: Point2, margin: f64) -> Reading {
        if distance_to_segment(p, self.start, self.end) > margin + self.bound() {
            Reading::Chord
        } else if (p - self.start).length() <= margin || (p - self.end).length() <= margin {
            Reading::Touches
        } else {
            Reading::Unsettled
        }
    }

    /// The piece's halves at its middle parameter, made once.
    fn halves(&self) -> (&Self, &Self) {
        let pair = self.halves.get_or_init(|| Box::new(self.split()));
        (&pair.0, &pair.1)
    }

    /// The piece split at its middle parameter, by de Casteljau in
    /// homogeneous form.
    fn split(&self) -> (Self, Self) {
        let mut work = self.hull.clone();
        let n = work.len();
        let mut left = Vec::with_capacity(n);
        let mut right = Vec::with_capacity(n);
        for r in 0..n {
            if r > 0 {
                for j in 0..n - r {
                    let (a, b) = (work[j], work[j + 1]);
                    work[j] = [
                        0.5 * (a[0] + b[0]),
                        0.5 * (a[1] + b[1]),
                        0.5 * (a[2] + b[2]),
                    ];
                }
            }
            left.push(work[0]);
            right.push(work[n - 1 - r]);
        }
        right.reverse();
        let [x, y, w] = work[0];
        let mid = Point2::new(x / w, y / w);
        (
            Self::new(left, self.start, mid),
            Self::new(right, mid, self.end),
        )
    }
}

/// The distance from `p` to the segment from `a` to `b`.
fn distance_to_segment(p: Point2, a: Point2, b: Point2) -> f64 {
    let (ab, ap) = (b - a, p - a);
    let len2 = ab.dot(ab);
    let t = if len2 > 0.0 {
        (ap.dot(ab) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (ap - ab * t).length()
}

/// The most halvings of NURBS pieces one containment query makes.
const MAX_HALVINGS: usize = 4096;

/// A planar face's region in its plane, a NURBS edge as rational Bezier
/// pieces whose control points bound it.
#[derive(Debug, Clone)]
pub struct PlanarRegion {
    exact: Vec<Boundary2>,
    beziers: Vec<BezierPiece>,
    /// The linear tolerance: a piece shorter than it is a point when
    /// crossings are counted.
    tol: f64,
}

impl PlanarRegion {
    /// Whether `p` lies inside the face and farther than `margin` from its
    /// boundary, a NURBS edge read along its curve.
    ///
    /// The clearance is each line's, circle's, and ellipse's own distance
    /// from `p`. A NURBS piece whose chord lies farther from `p` than
    /// `margin` plus the piece's bound stands as that chord: `p` then lies
    /// outside the sliver between the chord and the curve, so on the same
    /// side of both, and farther than `margin` from the curve. A nearer
    /// piece is halved until it stands so. A chord ending within `margin` of
    /// `p`, or a query that runs out of halvings, reads `false`.
    ///
    /// The side is read by counting crossings at the smaller of `margin`
    /// and the linear tolerance, so a piece shorter than the margin still
    /// counts, and a point already clear by `margin` never reads as on the
    /// boundary there.
    #[must_use]
    pub fn contains_clear(&self, p: Point2, margin: f64) -> bool {
        self.side(p, margin) == Some(true)
    }

    /// Whether `p` lies inside the region, read as
    /// [`contains_clear`](Self::contains_clear) reads it. `None` when `p`
    /// lies within `margin` of the boundary, or the query does not settle.
    #[must_use]
    pub fn side(&self, p: Point2, margin: f64) -> Option<bool> {
        if distance_to_boundary(&self.exact, p) <= margin {
            return None;
        }
        let mut pieces = Vec::with_capacity(self.exact.len() + self.beziers.len());
        pieces.extend_from_slice(&self.exact);
        let mut pending: Vec<&BezierPiece> = Vec::new();
        let mut halvings = 0_usize;
        let mut whole = self.beziers.iter();
        loop {
            let piece = if let Some(half) = pending.pop() {
                half
            } else if let Some(piece) = whole.next() {
                piece
            } else {
                break;
            };
            match piece.read(p, margin) {
                Reading::Chord => pieces.push(Boundary2::Segment(piece.start, piece.end)),
                Reading::Touches => return None,
                Reading::Unsettled => {
                    if halvings == MAX_HALVINGS {
                        return None;
                    }
                    halvings += 1;
                    let (first, second) = piece.halves();
                    pending.push(second);
                    pending.push(first);
                }
            }
        }
        point_in_region(&pieces, p, margin.min(self.tol))
    }
}

/// A planar face's region in its plane, holes included: lines, circles, and
/// ellipses flattened as [`face_boundary_2d`] flattens them, and each NURBS
/// edge as the rational Bezier pieces of its knot spans.
///
/// `tol` is the linear tolerance, below which a piece is too short to count
/// a crossing. `None` when a NURBS edge's piece of its curve has a weight of
/// zero or less, where its control points no longer bound it, or spans no
/// parameters.
///
/// # Errors
///
/// Returns [`TopologyError`] if an entity lookup fails.
pub fn face_region_2d(
    topo: &Topology,
    face: FaceId,
    origin: Point3,
    x: Vec3,
    y: Vec3,
    tol: f64,
) -> Result<Option<PlanarRegion>, TopologyError> {
    let face = topo.face(face)?;
    let wires: Vec<WireId> = std::iter::once(face.outer_wire())
        .chain(face.inner_wires().iter().copied())
        .collect();
    wires_region_2d(topo, &wires, origin, x, y, tol)
}

/// The region one wire encloses in the plane through `origin` spanned by the
/// orthonormal `x` and `y`, read as [`face_region_2d`] reads a face's.
///
/// # Errors
///
/// Returns [`TopologyError`] if an entity lookup fails.
pub fn wire_region_2d(
    topo: &Topology,
    wire: WireId,
    origin: Point3,
    x: Vec3,
    y: Vec3,
    tol: f64,
) -> Result<Option<PlanarRegion>, TopologyError> {
    wires_region_2d(topo, &[wire], origin, x, y, tol)
}

fn wires_region_2d(
    topo: &Topology,
    wires: &[WireId],
    origin: Point3,
    x: Vec3,
    y: Vec3,
    tol: f64,
) -> Result<Option<PlanarRegion>, TopologyError> {
    let plane = Plane2 { origin, x, y };
    let mut exact = Vec::new();
    let mut beziers = Vec::new();
    for &wid in wires {
        // Each edge from end to end, to find the ends that do not meet: a file
        // can end two edges on a vertex each.
        let mut run = Vec::new();
        for oe in topo.wire(wid)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let (a, b) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let curve = edge.curve();
            if let Some(piece) = plane.exact_piece(curve, a, b) {
                exact.push(piece);
                run.push(piece);
            } else if let EdgeCurve::NurbsCurve(n) = curve {
                run.push(Boundary2::Segment(plane.point(a), plane.point(b)));
                let span = curve.domain_with_endpoints(a, b);
                // A closed edge's vertex can lie anywhere along its curve.
                let (a, b) = if edge.start() == edge.end() {
                    let closing = n.evaluate(span.0);
                    (closing, closing)
                } else {
                    (a, b)
                };
                if !bezier_pieces(n, span, a, b, plane, &mut beziers) {
                    return Ok(None);
                }
            }
        }
        exact.extend(closing_segments(&run, tol));
    }
    Ok(Some(PlanarRegion {
        exact,
        beziers,
        tol,
    }))
}

/// The rational Bezier pieces of `curve` from parameter `t0` (at `a`) to
/// `t1` (at `b`), one per knot span, appended to `out`; `false` when a
/// weight is zero or less or the range is empty.
fn bezier_pieces(
    curve: &NurbsCurve,
    (t0, t1): (f64, f64),
    a: Point3,
    b: Point3,
    plane: Plane2,
    out: &mut Vec<BezierPiece>,
) -> bool {
    let (d0, d1) = curve.domain();
    let (lo, hi) = (t0.min(t1).max(d0), t0.max(t1).min(d1));
    let mut breaks: Vec<f64> = std::iter::once(lo)
        .chain(curve.knots().iter().copied().filter(|&k| k > lo && k < hi))
        .chain(std::iter::once(hi))
        .collect();
    breaks.dedup();
    if breaks.len() < 2 {
        return false;
    }
    if t0 > t1 {
        breaks.reverse();
    }
    let spans = breaks.len() - 1;
    let mut start = plane.point(a);
    for (i, w) in breaks.windows(2).enumerate() {
        let Ok(bezier) = curve_bezier_between(curve, w[0], w[1]) else {
            return false;
        };
        let mut hull = Vec::with_capacity(bezier.len());
        for [hx, hy, hz, hw] in bezier {
            if hw <= 0.0 {
                return false;
            }
            let flat = plane.point(Point3::new(hx / hw, hy / hw, hz / hw));
            hull.push([flat.x() * hw, flat.y() * hw, hw]);
        }
        let end = if i + 1 == spans {
            plane.point(b)
        } else if let Some(&[hx, hy, hw]) = hull.last() {
            Point2::new(hx / hw, hy / hw)
        } else {
            return false;
        };
        out.push(BezierPiece::new(hull, start, end));
        start = end;
    }
    true
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use brepkit_math::curves::Circle3D;
    use brepkit_math::nurbs::curve::NurbsCurve;
    use brepkit_math::region2d::point_in_region;

    use super::*;
    use crate::edge::Edge;
    use crate::face::{Face, FaceSurface};
    use crate::vertex::Vertex;
    use crate::wire::{OrientedEdge, Wire};

    /// The upper half of the unit disc in `z = 0`, its diameter a line, or a
    /// straight NURBS when `nurbs`.
    fn half_disc(topo: &mut Topology, nurbs: bool) -> FaceId {
        let (a, b) = (Point3::new(1.0, 0.0, 0.0), Point3::new(-1.0, 0.0, 0.0));
        let (va, vb) = (
            topo.add_vertex(Vertex::new(a, 1e-7)),
            topo.add_vertex(Vertex::new(b, 1e-7)),
        );
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
        let arc = topo.add_edge(Edge::new(va, vb, EdgeCurve::Circle(circle)));
        let curve = if nurbs {
            EdgeCurve::NurbsCurve(
                NurbsCurve::new(1, vec![0.0, 0.0, 1.0, 1.0], vec![b, a], vec![1.0, 1.0]).unwrap(),
            )
        } else {
            EdgeCurve::Line
        };
        let diameter = topo.add_edge(Edge::new(vb, va, curve));
        let wire = Wire::new(
            vec![
                OrientedEdge::new(arc, true),
                OrientedEdge::new(diameter, true),
            ],
            true,
        )
        .unwrap();
        let wire = topo.add_wire(wire);
        topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ))
    }

    /// The area between a rational piece and its chord never passes the bound
    /// on it, and the bounds of the piece's parts shrink to nothing.
    #[test]
    fn no_more_area_lies_by_a_chord_than_its_bound() {
        fn leaves(piece: BezierPiece, depth: u32) -> Vec<BezierPiece> {
            let mut pieces = vec![piece];
            for _ in 0..depth {
                pieces = pieces
                    .iter()
                    .flat_map(|piece| <[BezierPiece; 2]>::from(piece.split()))
                    .collect();
            }
            pieces
        }
        let mut seed = 7_u64;
        let mut random = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 40) as f64 / f64::from(1_u32 << 24)
        };
        for case in 0..60 {
            let hull: Vec<[f64; 3]> = (0..3 + case % 4)
                .map(|_| {
                    let w = 10.0_f64.powf(4.0 * random() - 2.0);
                    [w * (2.0 * random() - 1.0), w * (2.0 * random() - 1.0), w]
                })
                .collect();
            let ends = [hull[0], hull[hull.len() - 1]].map(|[x, y, w]| Point2::new(x / w, y / w));
            let piece = BezierPiece::new(hull, ends[0], ends[1]);
            for part in leaves(piece.clone(), 2) {
                let twice: f64 = leaves(part.clone(), 9)
                    .iter()
                    .map(BezierPiece::chord_swept)
                    .sum();
                let between = 0.5 * (twice - part.chord_swept()).abs();
                assert!(
                    between <= part.doubt() + 1e-12,
                    "case {case}: {between} between, bound {}",
                    part.doubt()
                );
            }
            let left: f64 = leaves(piece, 11).iter().map(BezierPiece::doubt).sum();
            assert!(left < 1e-3, "case {case}: a bound of {left} is left");
        }
    }

    /// A half disc flattens to its arc and its diameter: a point just inside
    /// the arc reads inside, one past the diameter outside.
    #[test]
    fn a_half_disc_flattens_to_its_arc_and_diameter() {
        let mut topo = Topology::new();
        let face = half_disc(&mut topo, false);
        let (x, y) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let pieces = face_boundary_2d(&topo, face, Point3::new(0.0, 0.0, 0.0), x, y)
            .unwrap()
            .unwrap();
        assert_eq!(pieces.len(), 2);
        let inside = |px: f64, py: f64| point_in_region(&pieces, Point2::new(px, py), 1e-9);
        assert_eq!(inside(0.0, 0.999), Some(true));
        assert_eq!(inside(0.7, 0.7), Some(true));
        assert_eq!(inside(0.0, -0.01), Some(false));
    }

    /// A loop of `edges`, each `(edge, forward)`.
    fn wire_of(topo: &mut Topology, edges: &[(crate::edge::EdgeId, bool)]) -> WireId {
        let oes = edges
            .iter()
            .map(|&(e, forward)| OrientedEdge::new(e, forward))
            .collect();
        topo.add_wire(Wire::new(oes, true).unwrap())
    }

    const XY: (Vec3, Vec3) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));

    /// A disc's area is the same whether its circle is one closed edge or two
    /// half circles, far from the origin, and turns negative run backward.
    #[test]
    fn a_disc_reads_its_exact_area_however_its_circle_is_split() {
        let mut topo = Topology::new();
        let c = Point3::new(300.0, -200.0, 1000.0);
        let circle = Circle3D::new(c, Vec3::new(0.0, 0.0, 1.0), 4.0).unwrap();
        let east = topo.add_vertex(Vertex::new(Point3::new(304.0, -200.0, 1000.0), 1e-7));
        let west = topo.add_vertex(Vertex::new(Point3::new(296.0, -200.0, 1000.0), 1e-7));
        let whole = topo.add_edge(Edge::new(east, east, EdgeCurve::Circle(circle.clone())));
        let upper = topo.add_edge(Edge::new(east, west, EdgeCurve::Circle(circle.clone())));
        let lower = topo.add_edge(Edge::new(west, east, EdgeCurve::Circle(circle)));
        let one = wire_of(&mut topo, &[(whole, true)]);
        let two = wire_of(&mut topo, &[(upper, true), (lower, true)]);
        let back = wire_of(&mut topo, &[(lower, false), (upper, false)]);
        let disc = 16.0 * std::f64::consts::PI;
        let (x, y) = XY;
        for (w, want) in [(one, disc), (two, disc), (back, -disc)] {
            let area = wire_area_2d(&topo, w, x, y).unwrap().unwrap();
            assert!((area - want).abs() < 1e-9, "{area} vs {want}");
        }
    }

    /// A half ellipse closed by its major axis: half of `pi a b`.
    #[test]
    fn a_half_ellipse_reads_half_its_area() {
        let mut topo = Topology::new();
        let ellipse = brepkit_math::curves::Ellipse3D::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            3.0,
            2.0,
        )
        .unwrap();
        let (u, v) = (ellipse.u_axis(), ellipse.v_axis());
        assert!(u.cross(v).z() > 0.0);
        let a = Point3::new(3.0 * u.x(), 3.0 * u.y(), 0.0);
        let b = Point3::new(-a.x(), -a.y(), 0.0);
        let (va, vb) = (
            topo.add_vertex(Vertex::new(a, 1e-7)),
            topo.add_vertex(Vertex::new(b, 1e-7)),
        );
        let arc = topo.add_edge(Edge::new(va, vb, EdgeCurve::Ellipse(ellipse)));
        let axis = topo.add_edge(Edge::new(vb, va, EdgeCurve::Line));
        let w = wire_of(&mut topo, &[(arc, true), (axis, true)]);
        let (x, y) = XY;
        let area = wire_area_2d(&topo, w, x, y).unwrap().unwrap();
        assert!((area - 3.0 * std::f64::consts::PI).abs() < 1e-9, "{area}");
    }

    /// A rational half circle reads its exact area, run with its curve and,
    /// as an edge stored against its curve, the other way round.
    #[test]
    fn a_rational_half_circle_reads_its_exact_area() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let curve = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
            vec![
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(1.0, 1.0, 0.0),
                Point3::new(0.0, 1.0, 0.0),
                Point3::new(-1.0, 1.0, 0.0),
                Point3::new(-1.0, 0.0, 0.0),
            ],
            vec![1.0, s, 1.0, s, 1.0],
        )
        .unwrap();
        let half = std::f64::consts::FRAC_PI_2;
        let (x, y) = XY;
        for (against, want) in [(false, half), (true, -half)] {
            let mut topo = Topology::new();
            let east = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), 1e-7));
            let west = topo.add_vertex(Vertex::new(Point3::new(-1.0, 0.0, 0.0), 1e-7));
            let (from, to) = if against { (west, east) } else { (east, west) };
            let arc = topo.add_edge(Edge::new(from, to, EdgeCurve::NurbsCurve(curve.clone())));
            let chord = topo.add_edge(Edge::new(to, from, EdgeCurve::Line));
            let w = wire_of(&mut topo, &[(arc, true), (chord, true)]);
            let area = wire_area_2d(&topo, w, x, y).unwrap().unwrap();
            assert!((area - want).abs() < 1e-9, "{area} vs {want}");
        }
    }

    /// The quarter disc at `at`, its arc a rational quadratic with the middle
    /// and last weights `w1` and `w2` (the standard ones, `1/√2` and 1,
    /// times `c` and `c²` give the same arc reparametrized), closed by two
    /// radii; its area as read.
    fn quarter_disc_area(at: (f64, f64), w1: f64, w2: f64) -> Option<f64> {
        let p = |x: f64, y: f64| Point3::new(at.0 + x, at.1 + y, 0.0);
        let curve = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![p(1.0, 0.0), p(1.0, 1.0), p(0.0, 1.0)],
            vec![1.0, w1, w2],
        )
        .unwrap();
        let mut topo = Topology::new();
        let o = topo.add_vertex(Vertex::new(p(0.0, 0.0), 1e-7));
        let east = topo.add_vertex(Vertex::new(p(1.0, 0.0), 1e-7));
        let north = topo.add_vertex(Vertex::new(p(0.0, 1.0), 1e-7));
        let to_east = topo.add_edge(Edge::new(o, east, EdgeCurve::Line));
        let arc = topo.add_edge(Edge::new(east, north, EdgeCurve::NurbsCurve(curve)));
        let back = topo.add_edge(Edge::new(north, o, EdgeCurve::Line));
        let w = wire_of(&mut topo, &[(to_east, true), (arc, true), (back, true)]);
        let (x, y) = XY;
        wire_area_2d(&topo, w, x, y).unwrap()
    }

    /// A quarter circle read the same far from the origin and with its
    /// weights spread a hundredfold, which crowds the arc toward one end of
    /// its domain.
    #[test]
    fn a_steeply_weighted_quarter_circle_reads_its_exact_area() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let quarter = std::f64::consts::FRAC_PI_4;
        for (at, c) in [
            ((0.0, 0.0), 1.0),
            ((1e6, 1e6), 1.0),
            ((0.0, 0.0), 10.0),
            ((1e6, -1e6), 10.0),
        ] {
            let area = quarter_disc_area(at, c * s, c * c).unwrap();
            assert!((area - quarter).abs() < 1e-9, "at {at:?}, c {c}: {area}");
        }
    }

    /// Weights spread so far that the arc runs within a sliver of its
    /// domain's end, or hugs its middle control point but at its two ends:
    /// the area is not read rather than read as the near-zero the
    /// quadrature nodes see.
    #[test]
    fn a_curve_weighted_too_steeply_reads_nothing_rather_than_wrong() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        assert_eq!(quarter_disc_area((0.0, 0.0), 300.0 * s, 9e4), None);
        assert_eq!(quarter_disc_area((0.0, 0.0), 1e20 * s, 1e40), None);

        let tent = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.5, 0.25, 0.0),
                Point3::new(1.0, 0.0, 0.0),
            ],
            vec![1.0, 1e20, 1.0],
        )
        .unwrap();
        let mut topo = Topology::new();
        let a = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let b = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), 1e-7));
        let arc = topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(tent)));
        let chord = topo.add_edge(Edge::new(b, a, EdgeCurve::Line));
        let w = wire_of(&mut topo, &[(arc, true), (chord, true)]);
        let (x, y) = XY;
        assert_eq!(wire_area_2d(&topo, w, x, y).unwrap(), None);
    }

    /// A curved NURBS edge declines the flattening.
    #[test]
    fn a_curved_nurbs_edge_declines() {
        let mut topo = Topology::new();
        let face = nurbs_half_disc(&mut topo, false, std::f64::consts::FRAC_1_SQRT_2);
        let (x, y) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        assert!(
            face_boundary_2d(&topo, face, Point3::new(0.0, 0.0, 0.0), x, y)
                .unwrap()
                .is_none()
        );
    }

    /// A NURBS edge lying on the segment between its ends flattens to that
    /// segment.
    #[test]
    fn a_straight_nurbs_edge_flattens_to_its_segment() {
        let mut topo = Topology::new();
        let face = half_disc(&mut topo, true);
        let (x, y) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let pieces = face_boundary_2d(&topo, face, Point3::new(0.0, 0.0, 0.0), x, y)
            .unwrap()
            .unwrap();
        assert_eq!(pieces.len(), 2);
        assert!(matches!(pieces[1], Boundary2::Segment(..)));
        let inside = |px: f64, py: f64| point_in_region(&pieces, Point2::new(px, py), 1e-9);
        assert_eq!(inside(0.0, 0.5), Some(true));
        assert_eq!(inside(0.0, -0.01), Some(false));
    }

    /// The region of a face in `z = 0`, read in the plane's own axes.
    fn region(topo: &Topology, face: FaceId) -> Option<PlanarRegion> {
        let (x, y) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        face_region_2d(topo, face, Point3::new(0.0, 0.0, 0.0), x, y, 1e-9).unwrap()
    }

    /// A straight NURBS diameter is one piece, its chord, bounding it
    /// exactly.
    #[test]
    fn a_straight_nurbs_edge_reads_as_its_line() {
        let mut topo = Topology::new();
        let face = half_disc(&mut topo, true);
        let region = region(&topo, face).unwrap();
        assert_eq!(region.exact.len(), 1);
        assert_eq!(region.beziers.len(), 1);
        assert!(region.beziers[0].bound() < 1e-12);
        assert!(region.contains_clear(Point2::new(0.0, 0.5), 1e-9));
        assert!(!region.contains_clear(Point2::new(0.0, -0.01), 1e-9));
    }

    /// The upper half of the unit disc in `z = 0` with its arc a rational
    /// quadratic NURBS whose corner weights are `w`, stored against the
    /// edge's direction when `reversed`.
    fn nurbs_half_disc(topo: &mut Topology, reversed: bool, w: f64) -> FaceId {
        let (a, b) = (Point3::new(1.0, 0.0, 0.0), Point3::new(-1.0, 0.0, 0.0));
        let (va, vb) = (
            topo.add_vertex(Vertex::new(a, 1e-7)),
            topo.add_vertex(Vertex::new(b, 1e-7)),
        );
        let mut points = vec![
            a,
            Point3::new(1.0, 1.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
            Point3::new(-1.0, 1.0, 0.0),
            b,
        ];
        if reversed {
            points.reverse();
        }
        let arc = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
            points,
            vec![1.0, w, 1.0, w, 1.0],
        )
        .unwrap();
        let arc = topo.add_edge(Edge::new(va, vb, EdgeCurve::NurbsCurve(arc)));
        let diameter = topo.add_edge(Edge::new(vb, va, EdgeCurve::Line));
        let wire = Wire::new(
            vec![
                OrientedEdge::new(arc, true),
                OrientedEdge::new(diameter, true),
            ],
            true,
        )
        .unwrap();
        let wire = topo.add_wire(wire);
        topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ))
    }

    /// A NURBS half circle is a piece per knot span chained from its start
    /// vertex to its end, whichever way its curve runs, and it is read along
    /// the curve to within the margin, however near.
    #[test]
    fn a_curved_nurbs_edge_reads_along_its_curve() {
        for reversed in [false, true] {
            let mut topo = Topology::new();
            let face = nurbs_half_disc(&mut topo, reversed, std::f64::consts::FRAC_1_SQRT_2);
            let region = region(&topo, face).unwrap();
            let pieces = &region.beziers;
            assert_eq!(pieces.len(), 2);
            assert!((pieces[0].start - Point2::new(1.0, 0.0)).length() < 1e-12);
            assert!((pieces[0].end - Point2::new(0.0, 1.0)).length() < 1e-12);
            assert!((pieces[1].start - pieces[0].end).length() < 1e-15);
            assert!((pieces[1].end - Point2::new(-1.0, 0.0)).length() < 1e-12);
            let clear = |px: f64, py: f64| region.contains_clear(Point2::new(px, py), 1e-9);
            let (c, s) = (1.0_f64.cos(), 1.0_f64.sin());
            assert!(clear(0.0, 0.5));
            assert!(clear(0.7, 0.7));
            assert!(clear(c * (1.0 - 1e-6), s * (1.0 - 1e-6)));
            assert!(!clear(c * (1.0 + 1e-6), s * (1.0 + 1e-6)));
            assert!(!clear(c * (1.0 - 1e-10), s * (1.0 - 1e-10)));
            assert!(!clear(0.0, -0.01));
        }
    }

    /// The unit circle as one closed rational quadratic from `(1, 0)` round,
    /// on an edge whose vertex is away from there: the disc reads right on
    /// the line between the two, which is no part of its boundary.
    #[test]
    fn a_closed_nurbs_edge_reads_right_wherever_its_vertex_lies() {
        let round = [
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
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let circle = NurbsCurve::new(
            2,
            vec![
                0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
            ],
            round
                .iter()
                .map(|&(px, py)| Point3::new(px, py, 0.0))
                .collect(),
            vec![1.0, w, 1.0, w, 1.0, w, 1.0, w, 1.0],
        )
        .unwrap();
        for angle in [0.3_f64, 2.0, 4.5] {
            let mut topo = Topology::new();
            let at = Point3::new(angle.cos(), angle.sin(), 0.0);
            let vertex = topo.add_vertex(Vertex::new(at, 1e-7));
            let edge = Edge::new(vertex, vertex, EdgeCurve::NurbsCurve(circle.clone()));
            let edge = topo.add_edge(edge);
            let wire = wire_of(&mut topo, &[(edge, true)]);
            let face = topo.add_face(Face::new(
                wire,
                vec![],
                FaceSurface::Plane {
                    normal: Vec3::new(0.0, 0.0, 1.0),
                    d: 0.0,
                },
            ));
            let region = region(&topo, face).unwrap();
            let across = Vec2::new(-at.y(), at.x() - 1.0);
            for step in 1..20 {
                let f = f64::from(step) / 20.0;
                for off in [0.0, 1e-10, 1e-7, 1e-3] {
                    let on = Point2::new((at.x() - 1.0).madd(f, 1.0), at.y() * f);
                    assert_eq!(
                        region.side(on + across * off, 1e-9),
                        Some(true),
                        "vertex at {angle}, {f} of the way to it, {off} off the line"
                    );
                }
            }
            let outside = Point2::new(1.001 * at.x(), 1.001 * at.y());
            assert_eq!(region.side(outside, 1e-9), Some(false));
        }
    }

    /// A plate whose corners a file leaves open by 1e-5, with a square hole
    /// whose first corner lies nearer to the end of the rim than the rim's
    /// start does: each wire closes on its own.
    #[test]
    fn a_gap_in_a_rim_is_not_closed_through_a_hole_beside_it() {
        let gap = 1e-5;
        let mut topo = Topology::new();
        let mut square = |at: f64, side: f64| {
            let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
                .map(|(x, y)| Point3::new(side.madd(x, at), side.madd(y, at), 0.0));
            let edges: Vec<_> = (0..4)
                .map(|i| {
                    let (a, b) = (corners[i], corners[(i + 1) % 4]);
                    let short = b + (a - b) * (gap / side);
                    let (a, b) = (
                        topo.add_vertex(Vertex::new(a, 1e-7)),
                        topo.add_vertex(Vertex::new(short, 1e-7)),
                    );
                    (topo.add_edge(Edge::new(a, b, EdgeCurve::Line)), true)
                })
                .collect();
            wire_of(&mut topo, &edges)
        };
        let (rim, hole) = (square(0.0, 1.0), square(4e-6, 0.5));
        let face = topo.add_face(Face::new(
            rim,
            vec![hole],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        let region = region(&topo, face).unwrap();
        assert_eq!(region.exact.len(), 16);
        for (x, y, inside) in [
            (0.7e-6, 5.7e-6, true),
            (3.3e-6, 8.3e-6, true),
            (0.9, 0.3, true),
            (5e-6, 5e-6, false),
            (0.25, 0.25, false),
            (1.1, 0.9, false),
        ] {
            let side = region.side(Point2::new(x, y), 1e-9);
            assert_eq!(side, Some(inside), "({x}, {y})");
        }
    }

    /// A weight of zero or less leaves the control points no hull of the
    /// curve, so the region is not read at all.
    #[test]
    fn a_nonpositive_weight_declines_the_region() {
        for w in [0.0, -0.5] {
            let mut topo = Topology::new();
            let face = nurbs_half_disc(&mut topo, false, w);
            assert!(region(&topo, face).is_none(), "weight {w}");
        }
    }

    /// The face below the quintic `x = t`, `y = 32 t (t - 1/4) (t - 1/2)
    /// (t - 3/4) (t - 1)` from `(0, 0)` to `(1, 0)`, closed by the unit
    /// square beneath. The curve meets its chord at a quarter, a half, and
    /// three quarters along, and dips to `y = -0.1025` at `t = 7/8`.
    fn below_a_wavy_quintic(topo: &mut Topology) -> FaceId {
        let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, -1.0), (0.0, -1.0)];
        let v: Vec<_> = corners
            .iter()
            .map(|&(px, py)| topo.add_vertex(Vertex::new(Point3::new(px, py, 0.0), 1e-7)))
            .collect();
        let points = [0.0, 0.6, -1.3, 1.3, -0.6, 0.0]
            .iter()
            .zip(0_u8..)
            .map(|(&py, j)| Point3::new(f64::from(j) / 5.0, py, 0.0))
            .collect();
        let mut knots = vec![0.0; 6];
        knots.extend([1.0; 6]);
        let wave = NurbsCurve::new(5, knots, points, vec![1.0; 6]).unwrap();
        let mut edges = vec![topo.add_edge(Edge::new(v[0], v[1], EdgeCurve::NurbsCurve(wave)))];
        for k in 1..4 {
            edges.push(topo.add_edge(Edge::new(v[k], v[(k + 1) % 4], EdgeCurve::Line)));
        }
        let wire = Wire::new(
            edges.iter().map(|&e| OrientedEdge::new(e, true)).collect(),
            true,
        )
        .unwrap();
        let wire = topo.add_wire(wire);
        topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ))
    }

    /// Where the wavy quintic dips below its chord, a point between the two
    /// is off the face, and where it rises above, one between is on it.
    #[test]
    fn a_wavy_nurbs_edge_is_read_where_it_leaves_its_chord() {
        let mut topo = Topology::new();
        let face = below_a_wavy_quintic(&mut topo);
        let region = region(&topo, face).unwrap();
        let clear = |px: f64, py: f64| region.contains_clear(Point2::new(px, py), 1e-9);
        assert!(!clear(0.875, -0.05));
        assert!(clear(0.875, -0.2));
        assert!(clear(0.125, 0.05));
        assert!(!clear(0.125, 0.2));
        assert!(clear(0.5, -0.5));
    }

    /// A square face 1000 across with a unit square hole at `(500, 500)`,
    /// each of the hole's sides cut into 1024 pieces: line edges, or the
    /// knot spans of one degree-1 NURBS when `nurbs`.
    fn square_with_a_finely_cut_hole(topo: &mut Topology, nurbs: bool) -> FaceId {
        let square = |corner: (f64, f64), side: f64, cuts: u32| {
            let along = |k: u32| side * f64::from(k) / f64::from(cuts);
            let mut points = Vec::new();
            for k in 0..cuts {
                points.push(Point3::new(corner.0 + along(k), corner.1, 0.0));
            }
            for k in 0..cuts {
                points.push(Point3::new(corner.0 + side, corner.1 + along(k), 0.0));
            }
            for k in 0..cuts {
                points.push(Point3::new(
                    corner.0 + side - along(k),
                    corner.1 + side,
                    0.0,
                ));
            }
            for k in 0..cuts {
                points.push(Point3::new(corner.0, corner.1 + side - along(k), 0.0));
            }
            points
        };
        let polygon = |topo: &mut Topology, points: &[Point3]| {
            let v: Vec<_> = points
                .iter()
                .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
                .collect();
            let edges = (0..v.len())
                .map(|k| {
                    let e = topo.add_edge(Edge::new(v[k], v[(k + 1) % v.len()], EdgeCurve::Line));
                    OrientedEdge::new(e, true)
                })
                .collect();
            topo.add_wire(Wire::new(edges, true).unwrap())
        };
        let outer = polygon(topo, &square((0.0, 0.0), 1000.0, 1));
        let mut ring = square((499.5, 499.5), 1.0, 1024);
        ring.reverse();
        let hole = if nurbs {
            let n = ring.len();
            ring.push(ring[0]);
            let mut knots = vec![0.0, 0.0];
            knots.extend((1..n).map(|k| k as f64 / n as f64));
            knots.extend([1.0, 1.0]);
            let weights = vec![1.0; ring.len()];
            let seam = topo.add_vertex(Vertex::new(ring[0], 1e-7));
            let curve = NurbsCurve::new(1, knots, ring, weights).unwrap();
            let edge = topo.add_edge(Edge::new(seam, seam, EdgeCurve::NurbsCurve(curve)));
            topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap())
        } else {
            polygon(topo, &ring)
        };
        topo.add_face(Face::new(
            outer,
            vec![hole],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ))
    }

    /// A hole whose pieces are each shorter than the clearance margin is
    /// still a hole, whether line edges or NURBS knot spans.
    #[test]
    fn a_hole_of_pieces_shorter_than_the_margin_is_still_a_hole() {
        for nurbs in [false, true] {
            let mut topo = Topology::new();
            let face = square_with_a_finely_cut_hole(&mut topo, nurbs);
            let region = region(&topo, face).unwrap();
            let clear = |px: f64, py: f64| region.contains_clear(Point2::new(px, py), 1.414e-3);
            assert!(!clear(500.0, 500.0), "nurbs {nurbs}: the hole's centre");
            assert!(!clear(500.0, 500.4999), "nurbs {nurbs}: inside its top");
            assert!(!clear(500.0, 500.5005), "nurbs {nurbs}: within the margin");
            assert!(clear(500.0, 500.51), "nurbs {nurbs}: just past it");
            assert!(clear(250.0, 250.0), "nurbs {nurbs}: far from it");
        }
    }
}
