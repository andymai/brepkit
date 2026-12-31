//! Whether a point lies in a plane region bounded by segments and conic arcs.
//!
//! The curves themselves are read, not a chord polygon, which misreads every
//! point between an arc and its chords.

use crate::madd::Madd;
use std::f64::consts::TAU;

use crate::vec::{Point2, Vec2};

/// A piece of a region's boundary in the plane's 2D frame.
#[derive(Debug, Clone, Copy)]
pub enum Boundary2 {
    /// A straight segment between two points.
    Segment(Point2, Point2),
    /// The arc of the ellipse `center + a cos t u + b sin t v` for `t` from
    /// `t0` to `t1` (`t0 < t1 <= t0 + 2 pi`); a circle when `a == b`. `u` and
    /// `v` are orthonormal.
    Arc {
        /// The ellipse's center.
        center: Point2,
        /// The direction of the `a` axis.
        u: Vec2,
        /// The direction of the `b` axis.
        v: Vec2,
        /// The semi-axis along `u`.
        a: f64,
        /// The semi-axis along `v`.
        b: f64,
        /// The arc's first angle.
        t0: f64,
        /// The arc's last angle.
        t1: f64,
    },
}

/// Ray directions tried in turn, none along an axis or a common diagonal.
const DIRECTIONS: [f64; 6] = [0.613, 1.931, 2.871, 4.127, 5.369, 0.229];

/// Whether `p` lies inside the region `pieces` enclose, holes included.
///
/// Read by the parity of a ray's crossings of every loop's pieces together.
/// `None` when `p` lies within `tol` of the boundary, or every trial ray
/// passes within `tol` of a piece's end or touches an arc without crossing.
#[must_use]
pub fn point_in_region(pieces: &[Boundary2], p: Point2, tol: f64) -> Option<bool> {
    'direction: for angle in DIRECTIONS {
        let d = Vec2::new(angle.cos(), angle.sin());
        let mut odd = false;
        for piece in pieces {
            match crossings(piece, p, d, tol) {
                Crossing::Count(n) => odd ^= n % 2 == 1,
                Crossing::Grazes => continue 'direction,
                Crossing::OnBoundary => return None,
            }
        }
        return Some(odd);
    }
    None
}

/// How wide a gap a loop may run on across from one piece to the next, over
/// the length of the shorter of the two.
const GAP: f64 = 0.01;

/// The segments that close the `pieces` of one wire where it is left open.
///
/// There is one between each two ends, over `tol` apart, that no other
/// piece's end meets. A ray that runs out through such a gap would miss a
/// crossing. Pieces in any order whose ends all meet need none. Close each
/// wire of a region on its own: an end can lie nearer to another wire than to
/// the end it runs on from.
#[must_use]
pub fn closing_segments(pieces: &[Boundary2], tol: f64) -> Vec<Boundary2> {
    // So few ends are tried against each other sooner than they are sorted.
    const FEW: usize = 8;
    if pieces.len() <= FEW {
        return closed_by_nearest(pieces, tol);
    }
    closed_in_order(pieces, tol)
        .filter(|closing| {
            closing.is_empty() || joins_nearest(closing, &open_ends(pieces, tol), tol)
        })
        .unwrap_or_else(|| closed_by_nearest(pieces, tol))
}

/// How far along a slant `p` lies: one that no row of corners is likely to run
/// square to, so that few ends share a place on it.
fn along_slant(p: Point2) -> f64 {
    let (sin, cos) = DIRECTIONS[0].sin_cos();
    p.x() * cos + p.y() * sin
}

/// The pieces' ends that no other piece's end meets, in order along the slant.
fn open_ends(pieces: &[Boundary2], tol: f64) -> Vec<(f64, Point2)> {
    let mut ends: Vec<(f64, Point2)> = pieces
        .iter()
        .flat_map(ends)
        .map(|end| (along_slant(end), end))
        .collect();
    ends.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut met = vec![false; ends.len()];
    for i in 0..ends.len() {
        if met[i] {
            continue;
        }
        let other = (i + 1..ends.len())
            .take_while(|&j| ends[j].0 - ends[i].0 <= tol)
            .find(|&j| !met[j] && (ends[j].1 - ends[i].1).length() <= tol);
        if let Some(j) = other {
            met[i] = true;
            met[j] = true;
        }
    }
    let mut met = met.into_iter();
    ends.retain(|_| met.next() == Some(false));
    ends
}

/// Whether `closing` joins the `open` ends alone, each to the nearest one.
/// Pieces out of order leave a join that is longer, or one between ends that
/// others meet.
fn joins_nearest(closing: &[Boundary2], open: &[(f64, Point2)], tol: f64) -> bool {
    2 * closing.len() == open.len()
        && closing.iter().map(ends).all(|[a, b]| {
            let gap = (b - a).length();
            [a, b].into_iter().all(|end| {
                let at = along_slant(end);
                let from = open.partition_point(|&(place, _)| place < at - gap);
                open[from..]
                    .iter()
                    .take_while(|&&(place, _)| place <= at + gap)
                    .map(|&(_, other)| (other - end).length())
                    .all(|off| off <= tol || off >= gap)
            })
        })
}

/// [`closing_segments`] between the nearest ends, whatever the order.
fn closed_by_nearest(pieces: &[Boundary2], tol: f64) -> Vec<Boundary2> {
    let meet = |a: Point2, b: Point2| (a - b).length() <= tol;
    let mut open: Vec<Point2> = Vec::new();
    for end in pieces.iter().flat_map(ends) {
        if let Some(met) = open.iter().position(|&q| meet(q, end)) {
            open.swap_remove(met);
        } else {
            open.push(end);
        }
    }
    let mut closing = Vec::new();
    while let Some(end) = open.pop() {
        let nearest = (0..open.len()).min_by(|&i, &j| {
            (open[i] - end)
                .length()
                .total_cmp(&(open[j] - end).length())
        });
        if let Some(i) = nearest {
            closing.push(Boundary2::Segment(end, open.swap_remove(i)));
        }
    }
    closing
}

/// A loop's pieces so far.
struct Run {
    home: Point2,
    at: Point2,
    /// The gap that the first and the last of them can stand off another.
    gaps: [f64; 2],
}

/// [`closing_segments`] in one pass, where each piece runs on from the one
/// before it until the loop is back home. `None` where a gap is too wide to
/// tell that the pieces are in order: a file can leave every corner of a face
/// of a thousand edges open, and the ends must not each be tried against all.
fn closed_in_order(pieces: &[Boundary2], tol: f64) -> Option<Vec<Boundary2>> {
    let mut closing = Vec::new();
    let mut run: Option<Run> = None;
    for (i, piece) in pieces.iter().enumerate() {
        let [a, b] = ends(piece);
        let gap = GAP * length(piece);
        let next = pieces.get(i + 1).map(ends);
        let to_next = |p: Point2| {
            next.map_or(f64::INFINITY, |[c, d]| {
                (c - p).length().min((d - p).length())
            })
        };
        let (home, first, at) = match run {
            Some(run) => {
                let near_a = (a - run.at).length() <= (b - run.at).length();
                let (from, to) = if near_a { (a, b) } else { (b, a) };
                let off = (from - run.at).length();
                if off > tol.max(gap.min(run.gaps[1])) {
                    return None;
                }
                if off > tol {
                    closing.push(Boundary2::Segment(run.at, from));
                }
                (run.home, run.gaps[0], to)
            }
            None if to_next(a) < to_next(b) => (b, gap, a),
            None => (a, gap, b),
        };
        let off = (home - at).length();
        if off <= tol {
            run = None;
        } else if off <= first.min(gap) && off <= to_next(at) {
            closing.push(Boundary2::Segment(at, home));
            run = None;
        } else {
            run = Some(Run {
                home,
                at,
                gaps: [first, gap],
            });
        }
    }
    run.is_none().then_some(closing)
}

/// A length that a piece is no shorter than.
fn length(piece: &Boundary2) -> f64 {
    match *piece {
        Boundary2::Segment(a, b) => (b - a).length(),
        Boundary2::Arc { a, b, t0, t1, .. } => (t1 - t0) * a.min(b),
    }
}

/// A piece's two ends.
fn ends(piece: &Boundary2) -> [Point2; 2] {
    match *piece {
        Boundary2::Segment(a, b) => [a, b],
        Boundary2::Arc {
            center,
            u,
            v,
            a,
            b,
            t0,
            t1,
        } => [t0, t1].map(|t| {
            let (sin, cos) = t.sin_cos();
            center + u * (a * cos) + v * (b * sin)
        }),
    }
}

/// Whether `p` lies within `tol` of one of the region's boundary pieces.
#[must_use]
pub fn on_boundary(pieces: &[Boundary2], p: Point2, tol: f64) -> bool {
    let along = Vec2::new(1.0, 0.0);
    pieces
        .iter()
        .any(|piece| matches!(crossings(piece, p, along, tol), Crossing::OnBoundary))
}

/// The distance from `p` to the nearest of `pieces`; infinite with none.
#[must_use]
pub fn distance_to_boundary(pieces: &[Boundary2], p: Point2) -> f64 {
    pieces
        .iter()
        .map(|piece| distance_to_piece(piece, p))
        .fold(f64::INFINITY, f64::min)
}

/// The distance from `p` to `piece`.
///
/// Exact for a segment and a circular arc. For an elliptical arc, a branch
/// and bound over its angles that never reads more than the true distance
/// and falls short of it by a millionth or so.
#[must_use]
pub fn distance_to_piece(piece: &Boundary2, p: Point2) -> f64 {
    match *piece {
        Boundary2::Segment(a, b) => {
            let (ab, ap) = (b - a, p - a);
            let len2 = ab.dot(ab);
            let along = if len2 > 0.0 {
                (ap.dot(ab) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (ap - ab * along).length()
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
            let q = p - center;
            let (x0, y0) = (q.dot(u), q.dot(v));
            #[allow(clippy::float_cmp)]
            let circle = a == b;
            if !circle {
                return ellipse_arc_distance(x0, y0, a, b, t0, t1);
            }
            if t0 + (y0.atan2(x0) - t0).rem_euclid(TAU) <= t1 {
                return (x0.hypot(y0) - a).abs();
            }
            let end = |t: f64| (a.madd(-t.cos(), x0)).hypot(b.madd(-t.sin(), y0));
            end(t0).min(end(t1))
        }
    }
}

/// The most halvings of an elliptical arc's angles a distance reads.
const ELLIPSE_DEPTH: u32 = 60;

/// The distance from `(x0, y0)` to the arc `(a cos t, b sin t)` for `t` from
/// `t0` to `t1`, by branch and bound on the squared distance `F`.
///
/// On an angle interval of half-width `r` about `m`, `F` is at least
/// `F(m) - |F'(m)| r - K r^2 / 2`, with `K = 2 (|a^2 - b^2| + a |x0| + b |y0|)`
/// bounding `|F''|`. An interval whose bound cannot undercut the least `F`
/// seen, less a millionth of it, is dropped; the rest are halved.
fn ellipse_arc_distance(x0: f64, y0: f64, a: f64, b: f64, t0: f64, t1: f64) -> f64 {
    // Bounds that cannot be compared prune nothing, and the halving would
    // run to its full depth everywhere: such an arc reads as touching.
    const MAX_INTERVALS: usize = 1 << 20;
    if ![x0, y0, a, b, t0, t1].iter().all(|v| v.is_finite()) {
        return 0.0;
    }
    let squared = |t: f64| {
        let (s, c) = t.sin_cos();
        a.madd(c, -x0).powi(2) + b.madd(s, -y0).powi(2)
    };
    let slope = |t: f64| {
        let (s, c) = t.sin_cos();
        2.0 * (a.madd(c, -x0) * (-a * s) + b.madd(s, -y0) * (b * c))
    };
    let k = 2.0 * (a.madd(a, -b * b).abs() + a * x0.abs() + b * y0.abs());
    let noise = (1e-15 * a.max(b).max(x0.hypot(y0))).powi(2);
    let slack = |best: f64| 1e-6_f64.madd(best, noise);
    let mut best = squared(t0).min(squared(t1));
    let mut unsettled = f64::INFINITY;
    let mut pending = vec![(t0, t1, 0_u32)];
    let mut visited = 0_usize;
    while let Some((lo, hi, depth)) = pending.pop() {
        visited += 1;
        let (m, r) = (0.5 * (lo + hi), 0.5 * (hi - lo));
        let at_m = squared(m);
        best = best.min(at_m);
        let low = at_m - slope(m).abs() * r - 0.5 * k * r * r;
        if low.is_nan() || visited > MAX_INTERVALS {
            return 0.0;
        }
        if low >= best - slack(best) {
            continue;
        }
        if depth == ELLIPSE_DEPTH {
            unsettled = unsettled.min(low);
            continue;
        }
        pending.push((lo, m, depth + 1));
        pending.push((m, hi, depth + 1));
    }
    (best - slack(best)).min(unsettled).max(0.0).sqrt()
}

/// How a ray from a point meets one boundary piece.
enum Crossing {
    /// The point itself lies on the piece.
    OnBoundary,
    /// The ray passes a piece's end or touches it without crossing: another
    /// ray is needed.
    Grazes,
    /// The ray crosses the piece this many times.
    Count(u32),
}

/// How the ray from `p` along `d` meets `piece`.
fn crossings(piece: &Boundary2, p: Point2, d: Vec2, tol: f64) -> Crossing {
    let cross = |x: Vec2, y: Vec2| x.x().madd(y.y(), -(x.y() * y.x()));
    match *piece {
        Boundary2::Segment(a, b) => {
            let (ab, ap) = (b - a, p - a);
            let len = ab.length();
            if len <= tol {
                return Crossing::Count(0);
            }
            // Within `tol` of the closed segment: a point at a vertex rounds
            // a hair past the end of both segments meeting there.
            let along = (ap.dot(ab) / (len * len)).clamp(0.0, 1.0);
            if (ap - ab * along).length() <= tol {
                return Crossing::OnBoundary;
            }
            let det = cross(d, ab);
            if det.abs() <= 1e-12 * len {
                // Parallel: a collinear segment ahead grazes the ray.
                return if cross(d, ap).abs() <= tol && ap.dot(d) < 0.0 {
                    Crossing::Grazes
                } else {
                    Crossing::Count(0)
                };
            }
            let s = cross(ap * -1.0, ab) / det;
            let w = cross(ap * -1.0, d) / det;
            if s <= 0.0 || w < -tol / len || w > 1.0 + tol / len {
                return Crossing::Count(0);
            }
            if w * len <= tol || (1.0 - w) * len <= tol {
                return Crossing::Grazes;
            }
            Crossing::Count(1)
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
            let q = p - center;
            let (x0, y0) = (q.dot(u) / a, q.dot(v) / b);
            let (dx, dy) = (d.dot(u) / a, d.dot(v) / b);
            let qa = dx.madd(dx, dy * dy);
            let qb = 2.0 * x0.madd(dx, y0 * dy);
            let qc = x0.madd(x0, y0 * y0) - 1.0;
            let size = a.max(b);
            let on_arc = |t: f64| t0 + (t - t0).rem_euclid(TAU) <= t1;
            // On the ellipse (within tol) and on the arc: on the boundary. The
            // offset is read along the ray from the center, where the ellipse
            // lies at `1 / rho` of the point's distance.
            let rho = x0.hypot(y0);
            let radial = if rho > 0.0 {
                q.length() * (rho - 1.0).abs() / rho
            } else {
                a.min(b)
            };
            let end = |t: f64| center + u * (a * t.cos()) + v * (b * t.sin());
            // Along a slender ellipse the ray from its center meets the curve
            // nearly tangent, so the radial offset can be many times the true
            // distance; it is never less than the square of the axes' ratio
            // of it. Within that margin the arc's own distance decides.
            let squash = (size / a.min(b)).powi(2);
            if (radial <= tol && on_arc(y0.atan2(x0)))
                || (p - end(t0)).length() <= tol
                || (p - end(t1)).length() <= tol
                || (squash > 1.0 + 1e-12
                    && squash.is_finite()
                    && radial <= tol * squash
                    && distance_to_piece(piece, p) <= tol)
            {
                return Crossing::OnBoundary;
            }
            let disc = qb.madd(qb, -4.0 * qa * qc);
            if disc < 0.0 {
                return Crossing::Count(0);
            }
            let half = disc.sqrt() / (2.0 * qa);
            if half <= tol {
                return Crossing::Grazes;
            }
            let mut n = 0;
            for s in [-qb / (2.0 * qa) - half, -qb / (2.0 * qa) + half] {
                if s <= 0.0 {
                    continue;
                }
                let t = (y0 + s * dy).atan2(x0 + s * dx);
                let t = t0 + (t - t0).rem_euclid(TAU);
                let (from_start, to_end) = (t - t0, t1 - t);
                if (from_start * size <= tol || to_end.abs() * size <= tol)
                    || (t > t1 && (t - TAU - t0).abs() * size <= tol)
                {
                    return Crossing::Grazes;
                }
                if t <= t1 {
                    n += 1;
                }
            }
            Crossing::Count(n)
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use std::f64::consts::PI;

    use super::*;

    /// An arc given a non-finite value reads as touching the point at once
    /// rather than halving without end.
    #[test]
    fn a_non_finite_ellipse_arc_reads_as_touching() {
        for bad in [f64::NAN, f64::INFINITY] {
            let off_centre = super::ellipse_arc_distance(bad, 0.0, 2.0, 1.0, 0.0, 1.0);
            let off_range = super::ellipse_arc_distance(0.5, 0.0, 2.0, 1.0, 0.0, bad);
            assert!(off_centre.abs() < f64::EPSILON && off_range.abs() < f64::EPSILON);
        }
    }

    fn circle(center: (f64, f64), r: f64, t0: f64, t1: f64) -> Boundary2 {
        Boundary2::Arc {
            center: Point2::new(center.0, center.1),
            u: Vec2::new(1.0, 0.0),
            v: Vec2::new(0.0, 1.0),
            a: r,
            b: r,
            t0,
            t1,
        }
    }

    /// A square whose sides each end `gap` short of the next one's start.
    fn square(gap: f64) -> Vec<Boundary2> {
        let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        let corners = corners.map(|(x, y)| Point2::new(x, y));
        (0..4)
            .map(|i| {
                let (a, b) = (corners[i], corners[(i + 1) % 4]);
                Boundary2::Segment(a, b + (a - b) * gap)
            })
            .collect()
    }

    /// The first ray from a point runs out through the gap at a corner, and
    /// misses the one crossing that would tell the side.
    #[test]
    fn a_ray_through_a_gap_at_a_corner_meets_its_closing_segment() {
        let (tol, gap) = (1e-7, 1e-5);
        let first = Vec2::new(DIRECTIONS[0].cos(), DIRECTIONS[0].sin());
        let from = Point2::new(1.0, 1.0 - 0.5 * gap) + first * -0.4;
        let mut pieces = square(gap);
        assert_eq!(point_in_region(&pieces, from, tol), Some(false));
        let closing = closing_segments(&pieces, tol);
        assert_eq!(closing.len(), 4);
        pieces.extend(closing);
        assert_eq!(point_in_region(&pieces, from, tol), Some(true));
        pieces.rotate_left(3);
        pieces.swap(0, 5);
        assert!(closing_segments(&pieces, tol).is_empty());
    }

    /// Slots in a plate, each corner between a side and an end open by the
    /// rounding of a file, are closed corner by corner, and so are they out of
    /// order.
    #[test]
    fn a_plate_of_slots_with_open_corners_is_closed_at_each() {
        let (tol, off) = (1e-7, 1e-6);
        let mut pieces = square(0.0);
        for (i, j) in (0..4).flat_map(|i| (0..4).map(move |j| (i, j))) {
            let (x, y) = (
                0.24f64.madd(f64::from(i), 0.1),
                0.24f64.madd(f64::from(j), 0.1),
            );
            let (r, long) = (0.02, 0.05);
            let at = |x: f64, y: f64| Point2::new(x, y);
            pieces.push(Boundary2::Segment(
                at(x, y - r - off),
                at(x + long, y - r - off),
            ));
            pieces.push(circle((x + long, y), r, -0.5 * PI, 0.5 * PI));
            pieces.push(Boundary2::Segment(
                at(x + long, y + r + off),
                at(x, y + r + off),
            ));
            pieces.push(circle((x, y), r, 0.5 * PI, 1.5 * PI));
        }
        let closing = closed_in_order(&pieces, tol).unwrap();
        assert_eq!(closing.len(), 64);
        assert!(closing.iter().all(|piece| length(piece) < 2.0 * off));
        assert_eq!(closed_by_nearest(&pieces, tol).len(), 64);
        let whole: Vec<_> = pieces.iter().chain(&closing).copied().collect();
        assert_eq!(
            point_in_region(&whole, Point2::new(0.12, 0.1), tol),
            Some(false)
        );
        assert_eq!(
            point_in_region(&whole, Point2::new(0.12, 0.2), tol),
            Some(true)
        );
        let n = pieces.len();
        let mixed: Vec<_> = (0..n).map(|k| pieces[(k * 29) % n]).collect();
        assert!(closed_in_order(&mixed, tol).is_none());
        assert_eq!(closing_segments(&mixed, tol).len(), 64);
    }

    /// A plus sign of four thin arms, stored out of order: an arm's open end
    /// is as wide as a gap that its long sides could leave.
    #[test]
    fn thin_arms_out_of_order_are_not_closed_across_their_open_ends() {
        let tol = 1e-7;
        let arm = |k: u8, off: f64| {
            let (sin, cos) = (f64::from(k) * 0.5 * PI).sin_cos();
            let at = |x: f64, y: f64| Point2::new(x * cos - y * sin, x * sin + y * cos);
            [
                Boundary2::Segment(at(0.5, -0.5), at(150.0, -0.5)),
                Boundary2::Segment(at(150.0, -0.5), at(150.0, 0.5)),
                Boundary2::Segment(at(150.0, 0.5), at(0.5 + off, 0.5)),
            ]
        };
        for (off, gaps) in [(0.0, 0), (1e-6, 4)] {
            for order in [[0, 1, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2], [0, 3, 1, 2]] {
                let mut pieces: Vec<_> = order.iter().flat_map(|&k| arm(k, off)).collect();
                let closing = closing_segments(&pieces, tol);
                assert_eq!(closing.len(), gaps, "{order:?}");
                assert!(closing.iter().all(|piece| length(piece) < 2e-6));
                pieces.extend(closing);
                for (x, y) in [(0.0, 0.0), (0.2, 0.1), (-0.3, 0.3)] {
                    let p = Point2::new(x, y);
                    assert_eq!(point_in_region(&pieces, p, tol), Some(true), "{order:?}");
                }
            }
        }
    }

    #[test]
    fn a_loop_whose_ends_meet_needs_no_closing_segment() {
        let mut pieces = square(0.0);
        pieces.push(circle((0.5, 0.5), 0.2, 0.0, TAU));
        pieces.push(circle((0.5, 0.5), 0.1, 0.0, PI));
        pieces.push(circle((0.5, 0.5), 0.1, PI, TAU));
        assert!(closing_segments(&pieces, 1e-7).is_empty());
        if let Boundary2::Segment(a, b) = pieces[1] {
            pieces[1] = Boundary2::Segment(b, a);
        }
        assert!(closing_segments(&pieces, 1e-7).is_empty());
        pieces.swap(0, 2);
        assert!(closing_segments(&pieces, 1e-7).is_empty());
    }

    /// A unit disc bounded by one whole circle: a point a sagitta inside its
    /// rim is inside, however few chords a polygon would give it.
    #[test]
    fn a_disc_holds_points_up_to_its_rim() {
        let disc = [circle((0.0, 0.0), 1.0, 0.0, TAU)];
        for r in [0.0, 0.5, 0.999, 0.9999] {
            for k in 0..12 {
                let t = f64::from(k) * PI / 6.0 + 0.1;
                let p = Point2::new(r * t.cos(), r * t.sin());
                assert_eq!(point_in_region(&disc, p, 1e-9), Some(true), "r {r} t {t}");
            }
        }
        assert_eq!(
            point_in_region(&disc, Point2::new(1.001, 0.0), 1e-9),
            Some(false)
        );
        assert_eq!(point_in_region(&disc, Point2::new(1.0, 0.0), 1e-9), None);
    }

    /// A triangle's corners, nudged by rounding past the ends of both edges
    /// meeting there, and an arc's ends, read on the boundary.
    #[test]
    fn points_at_corners_read_on_the_boundary() {
        let (a, b, c) = (
            Point2::new(-18.75, -16.75),
            Point2::new(-20.673_141_121_612_92, -17.530_361_288_064_512),
            Point2::new(-20.75, 4.0),
        );
        let triangle = [
            Boundary2::Segment(a, b),
            Boundary2::Segment(b, c),
            Boundary2::Segment(c, a),
        ];
        for corner in [a, b, c] {
            for (dx, dy) in [(0.0, 0.0), (3e-15, -2e-15), (-4e-15, 1e-15)] {
                let p = Point2::new(corner.x() + dx, corner.y() + dy);
                assert_eq!(point_in_region(&triangle, p, 1e-9), None, "{p:?}");
            }
        }
        let half = [
            circle((0.0, 0.0), 2.0, 0.3, 2.9),
            Boundary2::Segment(
                Point2::new(2.0 * 2.9_f64.cos(), 2.0 * 2.9_f64.sin()),
                Point2::new(2.0 * 0.3_f64.cos(), 2.0 * 0.3_f64.sin()),
            ),
        ];
        for t in [0.3_f64, 2.9] {
            let p = Point2::new(2.0 * t.cos() + 1e-15, 2.0 * t.sin());
            assert_eq!(point_in_region(&half, p, 1e-9), None, "t {t}");
        }
    }

    /// Points on a side or an arc read on the boundary, and points a ray
    /// from which grazes a corner do not.
    #[test]
    fn on_boundary_reads_distance_not_ray_parity() {
        let half = [
            circle((0.0, 0.0), 2.0, 0.0, PI),
            Boundary2::Segment(Point2::new(-2.0, 0.0), Point2::new(2.0, 0.0)),
        ];
        assert!(on_boundary(&half, Point2::new(0.5, 0.0), 1e-9));
        assert!(on_boundary(&half, Point2::new(0.0, 2.0), 1e-9));
        assert!(on_boundary(&half, Point2::new(2.0, 1e-15), 1e-9));
        assert!(!on_boundary(&half, Point2::new(0.5, 0.5), 1e-9));
        assert!(!on_boundary(&half, Point2::new(0.0, 2.1), 1e-9));
    }

    /// A half disc: its diameter and a half circle. Points just inside the
    /// arc read inside, points past the diameter outside.
    #[test]
    fn a_half_disc_of_a_segment_and_an_arc() {
        let half = [
            circle((0.0, 0.0), 2.0, 0.0, PI),
            Boundary2::Segment(Point2::new(-2.0, 0.0), Point2::new(2.0, 0.0)),
        ];
        assert_eq!(
            point_in_region(&half, Point2::new(0.0, 1.999), 1e-9),
            Some(true)
        );
        assert_eq!(
            point_in_region(&half, Point2::new(1.4, 1.4), 1e-9),
            Some(true)
        );
        assert_eq!(
            point_in_region(&half, Point2::new(0.0, -0.001), 1e-9),
            Some(false)
        );
        assert_eq!(
            point_in_region(&half, Point2::new(1.42, 1.42), 1e-9),
            Some(false)
        );
    }

    /// A square with a round hole: the hole's inside reads outside, the ring
    /// inside.
    #[test]
    fn a_square_with_a_round_hole() {
        let (lo, hi) = (Point2::new(-3.0, -3.0), Point2::new(3.0, 3.0));
        let region = [
            Boundary2::Segment(lo, Point2::new(hi.x(), lo.y())),
            Boundary2::Segment(Point2::new(hi.x(), lo.y()), hi),
            Boundary2::Segment(hi, Point2::new(lo.x(), hi.y())),
            Boundary2::Segment(Point2::new(lo.x(), hi.y()), lo),
            circle((0.0, 0.0), 1.0, 0.0, TAU),
        ];
        assert_eq!(
            point_in_region(&region, Point2::new(0.0, 0.0), 1e-9),
            Some(false)
        );
        assert_eq!(
            point_in_region(&region, Point2::new(0.0, 1.0005), 1e-9),
            Some(true)
        );
        assert_eq!(
            point_in_region(&region, Point2::new(0.0, 0.9995), 1e-9),
            Some(false)
        );
        assert_eq!(
            point_in_region(&region, Point2::new(2.9, -2.9), 1e-9),
            Some(true)
        );
        assert_eq!(
            point_in_region(&region, Point2::new(3.1, 0.0), 1e-9),
            Some(false)
        );
    }

    /// An ellipse 3 by 1, turned: a point just inside its end reads inside.
    #[test]
    fn a_turned_ellipse() {
        let (c, s) = (0.5_f64.cos(), 0.5_f64.sin());
        let ellipse = [Boundary2::Arc {
            center: Point2::new(1.0, 2.0),
            u: Vec2::new(c, s),
            v: Vec2::new(-s, c),
            a: 3.0,
            b: 1.0,
            t0: 0.3,
            t1: 0.3 + TAU,
        }];
        let at = |x: f64, y: f64| Point2::new(1.0 + x * c - y * s, 2.0 + x * s + y * c);
        assert_eq!(point_in_region(&ellipse, at(2.999, 0.0), 1e-9), Some(true));
        assert_eq!(point_in_region(&ellipse, at(3.001, 0.0), 1e-9), Some(false));
        assert_eq!(point_in_region(&ellipse, at(0.0, 0.999), 1e-9), Some(true));
    }

    /// The first trial ray from a point passes through a triangle's vertex:
    /// it grazes, the next ray decides, inside and outside alike.
    #[test]
    fn a_ray_through_a_vertex_tries_another() {
        let d = Vec2::new(DIRECTIONS[0].cos(), DIRECTIONS[0].sin());
        let apex = Point2::new(0.0, 0.0) + d * 2.0;
        let (b, c) = (Point2::new(-2.0, 0.5), Point2::new(0.5, -2.0));
        let triangle = [
            Boundary2::Segment(apex, b),
            Boundary2::Segment(b, c),
            Boundary2::Segment(c, apex),
        ];
        assert_eq!(
            point_in_region(&triangle, Point2::new(0.0, 0.0), 1e-9),
            Some(true)
        );
        let behind = Point2::new(0.0, 0.0) + d * -3.0;
        assert_eq!(point_in_region(&triangle, behind, 1e-9), Some(false));
    }

    /// A side lying along the first trial ray: the ray grazes it, and the
    /// next ray reads the point outside.
    #[test]
    fn a_side_along_the_ray_tries_another() {
        let d = Vec2::new(DIRECTIONS[0].cos(), DIRECTIONS[0].sin());
        let n = Vec2::new(-d.y(), d.x());
        let p = Point2::new(0.0, 0.0);
        let (q1, q2) = (p + d, p + d * 2.0);
        let q3 = p + d * 1.5 + n;
        let triangle = [
            Boundary2::Segment(q1, q2),
            Boundary2::Segment(q2, q3),
            Boundary2::Segment(q3, q1),
        ];
        assert_eq!(point_in_region(&triangle, p, 1e-9), Some(false));
    }

    /// The segment of a unit circle between angles 2.5 and 4.0, across the
    /// angle's wrap at pi, closed by its chord.
    #[test]
    fn an_arc_across_the_wrap() {
        let (t0, t1) = (2.5_f64, 4.0_f64);
        let segment = [
            circle((0.0, 0.0), 1.0, t0, t1),
            Boundary2::Segment(
                Point2::new(t1.cos(), t1.sin()),
                Point2::new(t0.cos(), t0.sin()),
            ),
        ];
        assert_eq!(
            point_in_region(&segment, Point2::new(-0.9, 0.0), 1e-9),
            Some(true)
        );
        assert_eq!(
            point_in_region(&segment, Point2::new(-0.7, 0.0), 1e-9),
            Some(false)
        );
        assert_eq!(
            point_in_region(&segment, Point2::new(-1.01, 0.0), 1e-9),
            Some(false)
        );
    }

    /// The upper half of an ellipse 3 by 1, closed by its major axis.
    #[test]
    fn half_an_ellipse() {
        let half = [
            Boundary2::Arc {
                center: Point2::new(0.0, 0.0),
                u: Vec2::new(1.0, 0.0),
                v: Vec2::new(0.0, 1.0),
                a: 3.0,
                b: 1.0,
                t0: 0.0,
                t1: PI,
            },
            Boundary2::Segment(Point2::new(-3.0, 0.0), Point2::new(3.0, 0.0)),
        ];
        assert_eq!(
            point_in_region(&half, Point2::new(0.0, 0.99), 1e-9),
            Some(true)
        );
        assert_eq!(
            point_in_region(&half, Point2::new(0.0, 1.01), 1e-9),
            Some(false)
        );
        assert_eq!(
            point_in_region(&half, Point2::new(2.9, 0.1), 1e-9),
            Some(true)
        );
        assert_eq!(
            point_in_region(&half, Point2::new(2.9, 0.3), 1e-9),
            Some(false)
        );
        assert_eq!(
            point_in_region(&half, Point2::new(0.0, -0.1), 1e-9),
            Some(false)
        );
    }

    /// A long ellipse's end: a point 5e-7 past it is off the boundary.
    #[test]
    fn a_long_ellipse_reads_its_end_by_distance() {
        let ellipse = [Boundary2::Arc {
            center: Point2::new(0.0, 0.0),
            u: Vec2::new(1.0, 0.0),
            v: Vec2::new(0.0, 1.0),
            a: 100.0,
            b: 1.0,
            t0: 0.0,
            t1: TAU,
        }];
        let past = Point2::new(100.000_000_5, 0.0);
        assert_eq!(point_in_region(&ellipse, past, 1e-7), Some(false));
    }

    /// A segment's distance runs to its nearest point, its ends included,
    /// and a zero-length one is a point.
    #[test]
    fn distance_to_a_segment() {
        let seg = Boundary2::Segment(Point2::new(0.0, 0.0), Point2::new(2.0, 0.0));
        let at = |x: f64, y: f64| distance_to_piece(&seg, Point2::new(x, y));
        assert!((at(1.0, 0.5) - 0.5).abs() < 1e-15);
        assert!((at(3.0, 0.0) - 1.0).abs() < 1e-15);
        assert!((at(-3.0, 4.0) - 5.0).abs() < 1e-15);
        let dot = Boundary2::Segment(Point2::new(1.0, 1.0), Point2::new(1.0, 1.0));
        assert!((distance_to_piece(&dot, Point2::new(4.0, 5.0)) - 5.0).abs() < 1e-15);
    }

    /// A circular arc's distance is radial where the point's angle lies on
    /// the arc, and to the nearer end where it does not.
    #[test]
    fn distance_to_a_circular_arc() {
        let arc = circle((1.0, 1.0), 2.0, 0.0, PI / 2.0);
        let at = |x: f64, y: f64| distance_to_piece(&arc, Point2::new(x, y));
        assert!((at(1.0 + 3.0 * 0.6, 1.0 + 3.0 * 0.8) - 1.0).abs() < 1e-14);
        assert!((at(1.0 + 0.6, 1.0 + 0.8) - 1.0).abs() < 1e-14);
        assert!((at(1.0, 1.0) - 2.0).abs() < 1e-14);
        assert!((at(1.0, -1.0) - 2.0_f64.hypot(2.0)).abs() < 1e-14);
        assert!((at(-2.0, 1.0) - 3.0_f64.hypot(2.0)).abs() < 1e-14);
    }

    /// The least distance from `p` to the ellipse arc, by dense sampling
    /// refined by golden section: a value the curve reaches.
    fn sampled_ellipse_distance(arc: &Boundary2, p: Point2) -> f64 {
        let Boundary2::Arc {
            center,
            u,
            v,
            a,
            b,
            t0,
            t1,
        } = *arc
        else {
            return f64::NAN;
        };
        let at = |t: f64| (center + u * (a * t.cos()) + v * (b * t.sin()) - p).length();
        let n = 20_000;
        let step = (t1 - t0) / f64::from(n);
        let mut best = (at(t0), t0);
        for k in 1..=n {
            let t = step.madd(f64::from(k), t0);
            if at(t) < best.0 {
                best = (at(t), t);
            }
        }
        let (mut lo, mut hi) = ((best.1 - step).max(t0), (best.1 + step).min(t1));
        for _ in 0..100 {
            let (m1, m2) = (lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo));
            if at(m1) < at(m2) {
                hi = m2;
            } else {
                lo = m1;
            }
        }
        best.0.min(at(0.5 * (lo + hi)))
    }

    /// An ellipse's distance never exceeds what the curve reaches and falls
    /// short of it by no more than a millionth: from outside, from near the
    /// centre where two angles are nearest, from on and beside the curve,
    /// and from past an arc's end.
    #[test]
    fn a_point_beside_a_slender_ellipse_is_on_it() {
        // An ellipse 10 by 0.1, and a point 5e-8 off it along its normal at
        // the angle 0.1, where the ray from the centre runs 84 degrees off
        // that normal and meets the curve some ten times farther away.
        let piece = Boundary2::Arc {
            center: Point2::new(0.0, 0.0),
            u: Vec2::new(1.0, 0.0),
            v: Vec2::new(0.0, 1.0),
            a: 10.0,
            b: 0.1,
            t0: 0.0,
            t1: TAU,
        };
        let t: f64 = 0.1;
        let on = Point2::new(10.0 * t.cos(), 0.1 * t.sin());
        let normal = Vec2::new(0.1 * t.cos(), 10.0 * t.sin());
        let normal = normal * (1.0 / normal.length());
        for side in [1.0, -1.0] {
            let p = on + normal * (side * 5e-8);
            assert!(distance_to_piece(&piece, p) < 1e-7);
            assert_eq!(point_in_region(&[piece], p, 1e-7), None, "side {side}");
        }
    }

    #[test]
    fn distance_to_an_elliptical_arc() {
        let (c, s) = (0.5_f64.cos(), 0.5_f64.sin());
        let turned = |t0: f64, t1: f64| Boundary2::Arc {
            center: Point2::new(1.0, 2.0),
            u: Vec2::new(c, s),
            v: Vec2::new(-s, c),
            a: 3.0,
            b: 1.0,
            t0,
            t1,
        };
        let local = |x: f64, y: f64| Point2::new(1.0 + x * c - y * s, 2.0 + x * s + y * c);
        let whole = turned(0.3, 0.3 + TAU);
        let half = turned(0.0, PI);
        let cases = [
            (&whole, local(5.0, 4.0)),
            (&whole, local(0.1, 0.05)),
            (&whole, local(2.0, 0.0)),
            (&whole, local(3.0 * 0.8_f64.cos(), 0.8_f64.sin())),
            (
                &whole,
                local(3.0 * 0.8_f64.cos(), 1.000_001 * 0.8_f64.sin()),
            ),
            (&half, local(0.5, -2.0)),
            (&half, local(-3.5, -0.5)),
        ];
        for (arc, p) in cases {
            let read = distance_to_piece(arc, p);
            let reached = sampled_ellipse_distance(arc, p);
            assert!(read <= reached + 1e-12, "{p:?}: {read} above {reached}");
            assert!(
                read >= reached * (1.0 - 1e-6) - 1e-12,
                "{p:?}: {read} below {reached}"
            );
        }
    }

    /// The boundary's distance is its nearest piece's, and infinite with
    /// none.
    #[test]
    fn distance_to_the_nearest_piece() {
        let pieces = [
            Boundary2::Segment(Point2::new(0.0, 0.0), Point2::new(4.0, 0.0)),
            circle((2.0, 0.0), 1.0, 0.0, PI),
        ];
        let p = Point2::new(2.0, 0.5);
        assert!((distance_to_boundary(&pieces, p) - 0.5).abs() < 1e-15);
        assert!(distance_to_boundary(&[], p).is_infinite());
    }
}
