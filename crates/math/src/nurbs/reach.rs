//! How far a trimmed B-spline surface reaches along a direction, proved by
//! its Bezier nets.
//!
//! A trimmed face is farthest along a direction either on its boundary, which
//! its edges bound, or at a point inside it where the surface itself is
//! level: both derivatives of the height are zero there, unless the point
//! lies on a crease or on a side of the surface's domain. A climb from the
//! highest sample finds one such point, and neither the highest one nor one
//! the face holds. This search takes the pieces of the surface from the one
//! whose net reaches highest, so the first level point the face holds is the
//! highest it holds.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::madd::Madd;
use crate::nurbs::span_index::{Hpoint, halve};
use crate::nurbs::surface::NurbsSurface;
use crate::vec::{Point3, Vec3};

/// A parameter interval.
type Interval = (f64, f64);

/// How close a piece's net comes to one height before the piece counts as
/// level there.
const LEVEL: f64 = 1e-10;

/// Pieces split before the search gives up on a proof and answers with the
/// height no piece left can pass.
const MAX_SPLITS: usize = 1 << 14;

/// A Bezier piece of the surface, or of one of its creases or sides, which
/// has one row or one column.
struct Piece {
    /// `(h w, 0, 0, w)` for each control point, `h` its height over the
    /// floor of the search: row `i`, column `j` at `i * nv + j`.
    net: Vec<Hpoint>,
    nu: usize,
    nv: usize,
    u: Interval,
    v: Interval,
    /// Whether the surface can be farthest on this side without being level
    /// there: a crease, or a side of its domain. In the order low `u`, high
    /// `u`, low `v`, high `v`.
    creased: [bool; 4],
    /// The least and the greatest height of the control points.
    low: f64,
    top: f64,
}

impl Piece {
    fn new(
        net: Vec<Hpoint>,
        (nu, nv): (usize, usize),
        (u, v): (Interval, Interval),
        creased: [bool; 4],
    ) -> Self {
        let (low, top) = net
            .iter()
            .map(|h| h[0] / h[3])
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, top), h| {
                (low.min(h), top.max(h))
            });
        Self {
            net,
            nu,
            nv,
            u,
            v,
            creased,
            low,
            top,
        }
    }

    /// Each pair of control points next to each other along `u`, or along
    /// `v`.
    fn steps(&self, along_u: bool) -> impl Iterator<Item = (Hpoint, Hpoint)> + '_ {
        let (rows, cols, next) = if along_u {
            (self.nu - 1, self.nv, self.nv)
        } else {
            (self.nu, self.nv - 1, 1)
        };
        (0..rows).flat_map(move |i| {
            (0..cols).map(move |j| {
                let k = i * self.nv + j;
                (self.net[k], self.net[k + next])
            })
        })
    }

    /// Whether the height rises (`Some(true)`) or falls (`Some(false)`) all
    /// the way along `u`, or along `v`, wherever the piece is above the
    /// floor: then no point of it is level. Where the surface has the height
    /// `h`, its derivative has the sign of a mean of the control points'
    /// steps in `h_i w_i - h w_i`, so one sign of them all at the least and
    /// the greatest such height settles it. `noise` is the rounding of a
    /// height.
    fn slope(&self, along_u: bool, noise: f64) -> Option<bool> {
        let heights = [self.low.max(0.0), self.top];
        let mut signs = self.steps(along_u).map(|(a, b)| {
            let step = heights.map(|h| (b[3] - a[3]).madd(-h, b[0] - a[0]));
            let slack = noise * a[3].max(b[3]);
            if step.iter().all(|&s| s > slack) {
                Some(true)
            } else if step.iter().all(|&s| s < -slack) {
                Some(false)
            } else {
                None
            }
        });
        let first = signs.next()??;
        signs.all(|sign| sign == Some(first)).then_some(first)
    }

    /// The piece's high side along `u` or `v`, or its low one.
    fn side(&self, along_u: bool, high: bool) -> Self {
        let creased = self.creased;
        if along_u {
            let row = if high { self.nu - 1 } else { 0 };
            let u = if high { self.u.1 } else { self.u.0 };
            Self::new(
                self.net[row * self.nv..(row + 1) * self.nv].to_vec(),
                (1, self.nv),
                ((u, u), self.v),
                creased,
            )
        } else {
            let col = if high { self.nv - 1 } else { 0 };
            let v = if high { self.v.1 } else { self.v.0 };
            Self::new(
                self.net
                    .iter()
                    .skip(col)
                    .step_by(self.nv)
                    .copied()
                    .collect(),
                (self.nu, 1),
                (self.u, (v, v)),
                creased,
            )
        }
    }

    /// How much the height changes along the lines of the net that run along
    /// `u`, or along `v`.
    fn change(&self, along_u: bool) -> f64 {
        self.steps(along_u)
            .map(|(a, b)| (b[0] / b[3] - a[0] / a[3]).abs())
            .fold(0.0, f64::max)
    }

    /// The piece's halves along the parameter its height changes most in.
    fn halves(&self) -> [Self; 2] {
        let along_u = self.nv == 1 || (self.nu > 1 && self.change(true) >= self.change(false));
        let (lo, hi) = halve(&self.net, self.nu, self.nv, along_u);
        let [mut low, mut high] = [self.creased; 2];
        let (at, spans) = if along_u {
            let m = f64::midpoint(self.u.0, self.u.1);
            (0, [((self.u.0, m), self.v), ((m, self.u.1), self.v)])
        } else {
            let m = f64::midpoint(self.v.0, self.v.1);
            (2, [(self.u, (self.v.0, m)), (self.u, (m, self.v.1))])
        };
        low[at + 1] = false;
        high[at] = false;
        let size = (self.nu, self.nv);
        [
            Self::new(lo, size, spans[0], low),
            Self::new(hi, size, spans[1], high),
        ]
    }
}

impl PartialEq for Piece {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Piece {}

impl PartialOrd for Piece {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Piece {
    fn cmp(&self, other: &Self) -> Ordering {
        self.top.total_cmp(&other.top)
    }
}

/// How far `surface` reaches past `floor` along `dir` where `held` accepts it.
///
/// A point `p` has the height `dir · p`. The answer is a height that no point
/// whose parameters `held` accepts passes, and that one comes within `1e-10`
/// of (within rounding, for a surface far from the origin).
///
/// With `held` telling a trimmed face's points, and `floor` no lower than
/// the face's boundary reaches, this is how far the face reaches. `held` is
/// asked only at points where the surface is level, on a crease, or on a
/// side of its domain.
///
/// `None` where no point that `held` accepts passes `floor`, and where the
/// surface has a weight that is not positive, so its nets bound nothing. A
/// surface level along whole curves that `held` refuses can take more pieces
/// than the search allows: the answer is then a height that none passes, and
/// that none need come near.
pub fn reach_past(
    surface: &NurbsSurface,
    dir: Vec3,
    floor: f64,
    mut held: impl FnMut(f64, f64) -> bool,
) -> Option<f64> {
    let along = |p: Point3| dir.dot(p - Point3::new(0.0, 0.0, 0.0));
    let half = |b: crate::aabb::Aabb3| (b.max - b.min) * 0.5;
    let reach = |b: crate::aabb::Aabb3| {
        let r = half(b);
        let spread = dir
            .x()
            .abs()
            .madd(r.x(), dir.y().abs().madd(r.y(), dir.z().abs() * r.z()));
        along(b.min + r) + spread
    };
    let whole = surface.aabb();
    if reach(whole) <= floor {
        return None;
    }
    let index = surface.span_index()?;
    let farthest = [whole.min, whole.max]
        .iter()
        .flat_map(|p| [p.x(), p.y(), p.z()])
        .fold(0.0_f64, |m, c| m.max(c.abs()));
    let noise = 64.0 * f64::EPSILON * dir.length().madd(farthest, floor.abs());
    let level = LEVEL.max(4.0 * noise);

    let mut unread: Vec<(f64, usize)> = (0..index.len())
        .filter_map(|i| Some((reach(index.control_box(i)?), i)))
        .filter(|&(top, _)| top > floor)
        .collect();
    unread.sort_by(|a, b| a.0.total_cmp(&b.0));

    let sizes = (surface.degree_u() + 1, surface.degree_v() + 1);
    let creased = |knots: &[f64], degree: usize, (start, end): Interval, span: Interval| {
        let near = 1e-9 * (end - start);
        [span.0, span.1].map(|t| {
            t <= start + near
                || t >= end - near
                || knots.iter().filter(|&&k| (k - t).abs() <= near).count() >= degree
        })
    };
    let mut pieces: BinaryHeap<Piece> = BinaryHeap::new();
    let mut splits = 0;
    loop {
        // The spans whose control boxes reach past every piece so far come
        // first: a span's own net reaches no farther than its box.
        while let Some(&(top, i)) = unread.last()
            && pieces.peek().is_none_or(|p| top - floor > p.top)
        {
            unread.pop();
            let (net, u, v) = index.bezier_net(surface, i)?;
            let net = net
                .iter()
                .map(|h| {
                    let up = dir.x().madd(h[0], dir.y().madd(h[1], dir.z() * h[2]));
                    [floor.madd(-h[3], up), 0.0, 0.0, h[3]]
                })
                .collect();
            let [u_lo, u_hi] =
                creased(surface.knots_u(), surface.degree_u(), surface.domain_u(), u);
            let [v_lo, v_hi] =
                creased(surface.knots_v(), surface.degree_v(), surface.domain_v(), v);
            let piece = Piece::new(net, sizes, (u, v), [u_lo, u_hi, v_lo, v_hi]);
            if piece.top > 0.0 {
                pieces.push(piece);
            }
        }
        let piece = pieces.pop()?;
        if splits >= MAX_SPLITS {
            return Some(floor + piece.top);
        }
        if piece.top - piece.low <= level {
            let (u, v) = (
                f64::midpoint(piece.u.0, piece.u.1),
                f64::midpoint(piece.v.0, piece.v.1),
            );
            if held(u, v) {
                return Some(floor + piece.top);
            }
            continue;
        }
        let sloped = [true, false]
            .into_iter()
            .find_map(|along_u| Some((along_u, piece.slope(along_u, noise)?)));
        let next = if let Some((along_u, high)) = sloped {
            let side = 2 * usize::from(!along_u) + usize::from(high);
            let edge = piece.creased[side].then(|| piece.side(along_u, high));
            [edge, None]
        } else {
            splits += 1;
            piece.halves().map(Some)
        };
        pieces.extend(next.into_iter().flatten().filter(|p| p.top > 0.0));
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// A stream of numbers in `[0, 1)`, the same each run.
    fn numbers(mut state: u64) -> impl FnMut() -> f64 {
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            f64::from(u32::try_from(state >> 33).unwrap()) / f64::from(1u32 << 31)
        }
    }

    /// The highest of the surface's points that `held` accepts, of a grid
    /// over each knot span with its ends.
    fn sampled(surface: &NurbsSurface, dir: Vec3, held: impl Fn(f64, f64) -> bool) -> f64 {
        const STEPS: u32 = 60;
        let ticks = |knots: &[f64]| -> Vec<f64> {
            let step =
                |w: &[f64], k: u32| (w[1] - w[0]).madd(f64::from(k) / f64::from(STEPS), w[0]);
            let spans = knots.windows(2).filter(|w| w[1] > w[0]);
            spans
                .flat_map(|w| (0..=STEPS).map(move |k| step(w, k)))
                .collect()
        };
        let (us, vs) = (ticks(surface.knots_u()), ticks(surface.knots_v()));
        let mut best = f64::NEG_INFINITY;
        for &u in &us {
            for &v in vs.iter().filter(|&&v| held(u, v)) {
                let p = surface.evaluate(u, v);
                best = best.max(dir.dot(p - Point3::new(0.0, 0.0, 0.0)));
            }
        }
        best
    }

    /// Knots over `[0, 1]` for `n` control points, some as often as the degree
    /// so the surface creases there.
    fn knots(degree: usize, n: usize, next: &mut impl FnMut() -> f64) -> Vec<f64> {
        let mut knots = vec![0.0; degree + 1];
        let (mut at, mut times) = (0.0, degree);
        for _ in degree + 1..n {
            times += 1;
            if times > degree || next() < 0.5 {
                at = 0.4f64.madd((0.95 - at) * (0.2 + next()), at);
                times = 1;
            }
            knots.push(at);
        }
        knots.extend(vec![1.0; degree + 1]);
        knots
    }

    fn rough_surface(seed: u64) -> NurbsSurface {
        let mut next = numbers(seed);
        let mut pick = |most: f64| (next() * most).floor() as usize;
        let (pu, pv) = (1 + pick(3.0), 1 + pick(3.0));
        let (nu, nv) = (pu + 1 + pick(6.0), pv + 1 + pick(6.0));
        let rational = seed.is_multiple_of(2);
        let (ku, kv) = (knots(pu, nu, &mut next), knots(pv, nv, &mut next));
        let points = (0..nu)
            .map(|i| {
                (0..nv)
                    .map(|j| {
                        let x = i as f64 / (nu - 1) as f64 + 0.1 * next();
                        let y = j as f64 / (nv - 1) as f64 + 0.1 * next();
                        Point3::new(10.0 * x, 10.0 * y, 4.0 * next())
                    })
                    .collect()
            })
            .collect();
        let weights = (0..nu)
            .map(|_| {
                (0..nv)
                    .map(|_| if rational { 0.3 + 3.0 * next() } else { 1.0 })
                    .collect()
            })
            .collect();
        NurbsSurface::new(pu, pv, ku, kv, points, weights).unwrap()
    }

    fn directions() -> [Vec3; 5] {
        [
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.3, -0.5, 0.8),
            Vec3::new(-0.6, 0.1, -2.0),
        ]
    }

    /// Over surfaces of degree 1 to 3, with creases and with weights: no
    /// sample passes the answer, and the best of them comes near it.
    #[test]
    fn no_point_passes_the_reach_of_a_whole_surface() {
        let mut wrong = Vec::new();
        for seed in 0..60 {
            let surface = rough_surface(seed);
            for (k, dir) in directions().into_iter().enumerate() {
                let best = sampled(&surface, dir, |_, _| true);
                let reach = reach_past(&surface, dir, -100.0, |_, _| true).unwrap();
                if best > reach + 1e-9 || reach > best + 0.01 {
                    wrong.push(format!(
                        "surface {seed}, direction {k}: {reach}, a point at {best}"
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// The same over the part of each surface outside a disc of its
    /// parameters, whose rim gives the floor.
    #[test]
    fn a_higher_point_that_is_not_held_hides_no_lower_one() {
        let (mut wrong, mut hidden) = (Vec::new(), 0);
        for seed in 0..60 {
            let surface = rough_surface(seed);
            for (k, dir) in directions().into_iter().enumerate() {
                let height =
                    |u: f64, v: f64| dir.dot(surface.evaluate(u, v) - Point3::new(0.0, 0.0, 0.0));
                // The disc lies round the highest of a few points.
                let (mut top, mut at) = (f64::NEG_INFINITY, (0.0, 0.0));
                for i in 0..=20 {
                    for j in 0..=20 {
                        let (u, v) = (f64::from(i) / 20.0, f64::from(j) / 20.0);
                        if height(u, v) > top {
                            (top, at) = (height(u, v), (u, v));
                        }
                    }
                }
                let held = |u: f64, v: f64| (u - at.0).hypot(v - at.1) > 0.15;
                // The rim, with its ends on the sides of the domain.
                let round = (0..20_000)
                    .map(|n| f64::from(n) * std::f64::consts::TAU / 20_000.0)
                    .map(|a| (0.15f64.madd(a.cos(), at.0), 0.15f64.madd(a.sin(), at.1)));
                let ends = [0.0, 1.0].into_iter().flat_map(|side| {
                    let half = |c: f64| 0.15f64.madd(0.15, -(side - c) * (side - c)).sqrt();
                    let (p, q) = (half(at.0), half(at.1));
                    [
                        (side, at.1 - p),
                        (side, at.1 + p),
                        (at.0 - q, side),
                        (at.0 + q, side),
                    ]
                });
                let rim = round
                    .chain(ends)
                    .filter(|(u, v)| (0.0..=1.0).contains(u) && (0.0..=1.0).contains(v))
                    .map(|(u, v)| height(u, v))
                    .fold(f64::NEG_INFINITY, f64::max);
                let best = sampled(&surface, dir, held);
                let reach = reach_past(&surface, dir, rim, held).map_or(rim, |r| r.max(rim));
                hidden += usize::from(best > rim + 1e-6);
                if best > reach + 1e-6 || reach > best.max(rim) + 0.01 {
                    wrong.push(format!(
                        "surface {seed}, direction {k}: {reach}, a point at {best}"
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
        assert!(
            hidden > 50,
            "only {hidden} cases have a held point past the rim"
        );
    }

    /// A gutter level along its whole length, whose crest `held` refuses:
    /// the search does not take it apart along its length.
    #[test]
    fn a_level_crest_is_read_as_one_piece() {
        let points = [(0.0, 0.0), (1.0, 2.0), (2.0, 0.0)]
            .map(|(x, z)| [0.0, 50.0].map(|y| Point3::new(x, y, z)).to_vec())
            .to_vec();
        let flat = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let across = vec![0.0, 0.0, 1.0, 1.0];
        let surface = NurbsSurface::new(2, 1, flat, across, points, vec![vec![1.0; 2]; 3]).unwrap();
        let mut asked = 0;
        let up = Vec3::new(0.0, 0.0, 1.0);
        let reach = reach_past(&surface, up, 0.5, |_, _| {
            asked += 1;
            false
        });
        assert_eq!(reach, None);
        assert!(asked < 10, "asked {asked} times");
        let reach = reach_past(&surface, up, 0.5, |_, _| true).unwrap();
        assert!((reach - 1.0).abs() < 1e-9, "{reach}");
        assert_eq!(reach_past(&surface, up, 1.0 + 1e-9, |_, _| true), None);
    }
}
