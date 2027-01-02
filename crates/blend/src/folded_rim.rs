//! A closed rim on a leaning B-spline wall whose outline bends tighter than
//! the round's radius.
//!
//! The ball rolls all the way round, resting on the plane and the wall, and
//! its contact on the wall runs on without a break. At a tight tip of the
//! outline its centre runs back and crosses its own path, so its contact on
//! the plane does too, and the round folds back over itself. The round is
//! what the two sheets of the fold leave: they cut each other off along a
//! crease, which runs from the crossing on the plane down to where the fold
//! ends, inside the round. (`tight_tip` has the walls that stand square to
//! the plane, where the outline's own inset is the contact.)
//!
//! The ball's centre stays the radius under the plane, so all the balls'
//! sections stand upright, each across the centre's path. At a distance `d`
//! out from the centres, every sheet lies at one height. The crease at that
//! height is where the centre's path moved out by `d` crosses itself, and the
//! fold ends at the distance at which that crossing closes up.
//!
//! Each band's sections run up from the wall only as far as the crease they
//! end on, so that a band is its surface's whole patch and no surface folds.

use std::collections::HashSet;

use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::nurbs::projection::project_point_to_curve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::OrientedEdge;

use crate::kinked_rim::ON;
use crate::radius_law::RadiusLaw;
use crate::rim_roll_over::{
    Curve, add_face, along, arc, carry_pcurves, copy_face, declined, edge_points, edges_paired,
    faces_using, flip, outward, outward_wires,
};
use crate::rim_run_on::{
    Ball, Contact, Crossing, Wall, convex, cut_edge, floor_holds, height, side,
};
use crate::section::CircSection;
use crate::walker::{chord_params, interpolate_blend_surface};
use crate::{BlendError, BlendResult};

/// How far a wall may bend where it closes, in radians: a file's surface
/// closes to its digits.
const SEAM_BEND: f64 = 1e-4;

/// Points taken round the rim to find where the ball runs back.
const ROUND: u32 = 2048;

/// How far a band's edges may lie off it: as far as the builder lets a
/// walked round's sections lie off the faces it joins.
const OFF_FACE: f64 = 1e-5;

/// The most sections a band is made through.
const MOST_SECTIONS: usize = 4000;

fn failure(why: &str) -> BlendError {
    BlendError::PlanningFailure {
        reason: format!("rounding a rim that bends tighter than the radius: {why}"),
    }
}

/// The ball's way round the rim: its contact with the wall, for each place
/// round the wall's closed direction.
struct Path {
    wall: Wall,
    ball: Ball,
    /// Whether the wall closes round u, not v.
    round_u: bool,
    /// Whether the path runs with the wall's parameter. It runs with the part
    /// of the wall left standing on its left.
    forward: bool,
    /// The other parameter at even places round.
    across: Vec<f64>,
    /// The section on the wall's seam, where the two sides of the seam may
    /// each have their own by its bend.
    seam: Option<CircSection>,
}

impl Path {
    /// The path round `wall`, or `None` where the wall does not close, or its
    /// contact is not one point at each place round.
    fn read(wall: Wall, ball: Ball) -> Option<Self> {
        let surface = &wall.surface;
        let ((u0, u1), (v0, v1)) = (surface.domain_u(), surface.domain_v());
        let closes = |round_u: bool| {
            (0..=8).all(|k| {
                let x = f64::from(k) / 8.0;
                let ends = if round_u {
                    let v = (v1 - v0).madd(x, v0);
                    [(u0, v), (u1, v)]
                } else {
                    let u = (u1 - u0).madd(x, u0);
                    [(u, v0), (u, v1)]
                };
                let [a, b] = ends.map(|(u, v)| (surface.evaluate(u, v), surface.normal(u, v)));
                (a.0 - b.0).length() <= ON
                    && matches!((a.1, b.1), (Ok(a), Ok(b)) if a.cross(b).length() <= SEAM_BEND)
            })
        };
        let round_u = match (closes(true), closes(false)) {
            (true, false) => true,
            (false, true) => false,
            _ => return None,
        };
        let mut path = Self {
            wall,
            ball,
            round_u,
            forward: true,
            across: Vec::new(),
            seam: None,
        };
        // The first contact, between two places across the wall on either
        // side of it.
        let (lo, hi) = if round_u { (v0, v1) } else { (u0, u1) };
        let mut guess = None;
        let mut before: Option<f64> = None;
        for k in 0..=64 {
            let x = (hi - lo).madd(f64::from(k) / 64.0, lo);
            let over = path.over(0.0, x)?.over;
            if before.is_some_and(|b| (b > 0.0) != (over > 0.0)) {
                if guess.is_some() {
                    return None;
                }
                guess = Some((hi - lo).madd(-0.5 / 64.0, x));
            }
            before = Some(over);
        }
        let mut x = guess?;
        let mut across = Vec::new();
        for k in 0..=ROUND {
            let s = f64::from(k) / f64::from(ROUND);
            x = path.settle(s, x)?.0;
            across.push(x);
        }
        // Round to the contact it started from.
        let ends = [(0.0, *across.first()?), (1.0, *across.last()?)];
        let [first, last] = ends.map(|(s, x)| {
            let (u, v) = path.uv(s, x);
            path.wall.surface.evaluate(u, v)
        });
        if (first - last).length() > path.seam_doubt() {
            return None;
        }
        path.across = across;
        let start = path.contact(0.0)?;
        let along = if round_u {
            start.run_uv.0
        } else {
            start.run_uv.1
        };
        path.forward = along > 0.0;
        Some(path)
    }

    /// How far apart the contacts on the two sides of the seam may lie.
    fn seam_doubt(&self) -> f64 {
        ON.max(4.0 * SEAM_BEND * self.ball.radius)
    }

    /// The wall's parameters at `s` round and `x` across.
    fn uv(&self, s: f64, x: f64) -> (f64, f64) {
        let (lo, hi) = if self.round_u {
            self.wall.surface.domain_u()
        } else {
            self.wall.surface.domain_v()
        };
        let s = if self.forward { s } else { 1.0 - s };
        let at = (hi - lo).madd(s, lo);
        if self.round_u { (at, x) } else { (x, at) }
    }

    fn over(&self, s: f64, x: f64) -> Option<Contact> {
        self.wall.contact(self.ball, self.uv(s, x))
    }

    /// The contact at `s` round, looked for from `x` across.
    fn settle(&self, s: f64, mut x: f64) -> Option<(f64, Contact)> {
        let (lo, hi) = if self.round_u {
            self.wall.surface.domain_v()
        } else {
            self.wall.surface.domain_u()
        };
        for _ in 0..40 {
            let at = self.over(s, x)?;
            let rate = if self.round_u { at.rates.1 } else { at.rates.0 };
            let next = (x - at.over / rate).clamp(lo, hi);
            if !next.is_finite() {
                return None;
            }
            if (next - x).abs() <= 1e-15 * (hi - lo) || at.over.abs() <= 1e-13 * self.ball.radius {
                return Some((x, at));
            }
            x = next;
        }
        let at = self.over(s, x)?;
        (at.over.abs() <= 1e-9 * self.ball.radius).then_some((x, at))
    }

    /// The contact at `s`, a fraction of the way round (past 1 or below 0
    /// where it runs on over the wall's seam).
    fn contact(&self, s: f64) -> Option<Contact> {
        let s = s.rem_euclid(1.0);
        let place = (if self.forward { s } else { 1.0 - s }) * f64::from(ROUND);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let k = (place as usize).min(self.across.len().checked_sub(2)?);
        #[allow(clippy::cast_precision_loss)]
        let part = place - k as f64;
        let guess = (self.across[k + 1] - self.across[k]).madd(part, self.across[k]);
        Some(self.settle(s, guess)?.1)
    }

    fn section(&self, s: f64) -> Option<CircSection> {
        if let Some(seam) = &self.seam
            && s.rem_euclid(1.0) == 0.0
        {
            return Some(CircSection {
                t: s,
                ..seam.clone()
            });
        }
        let at = self.contact(s)?;
        Some(self.ball.section(at.point, at.out, s))
    }

    /// The ball's centre at `s`, and the way out from it across its path.
    fn centre(&self, s: f64) -> Option<(Point3, Vec3)> {
        let at = self.contact(s)?;
        let up = self.ball.up;
        let level = (at.out - up * up.dot(at.out)).normalize().ok()?;
        Some((at.point - at.out * self.ball.radius, level))
    }

    /// The centre's path moved out by `d`.
    fn moved(&self, s: f64, d: f64) -> Option<Point3> {
        let (centre, out) = self.centre(s)?;
        Some(centre + out * d)
    }

    /// The round's point `d` out from the centre at `s`.
    fn on_round(&self, s: f64, d: f64) -> Option<Point3> {
        let r = self.ball.radius;
        Some(self.moved(s, d)? + self.ball.up * (r * r - d * d).max(0.0).sqrt())
    }

    /// The distance out from the centre at `s` at which the round neither
    /// runs on nor back: nearer than that it runs back.
    fn fold(&self, s: f64) -> Option<f64> {
        let h = 1e-5;
        let ((c0, d0), (c1, d1)) = (self.centre(s - h)?, self.centre(s + h)?);
        let along = self.centre(s)?.1.cross(self.ball.up);
        let (run, turn) = ((c1 - c0).dot(along), (d1 - d0).dot(along));
        // Only an outline that bends about the ball brings it to run back.
        (turn > 0.0).then(|| -run / turn)
    }

    /// Where the centre's path moved out by some distance crosses itself, at
    /// two places `width` apart, looked for near `place`.
    fn crossing(&self, width: f64, place: Place) -> Option<Place> {
        let x = self.centre(place.mid)?.1;
        let y = self.ball.up.cross(x);
        let flat = |v: Vec3| (v.dot(x), v.dot(y));
        // The gap between the two places, and how it grows with the distance.
        let gap = |mid: f64, out: f64| -> Option<((f64, f64), (f64, f64))> {
            let (c0, d0) = self.centre(0.5f64.madd(-width, mid))?;
            let (c1, d1) = self.centre(0.5f64.madd(width, mid))?;
            Some((flat((c0 - c1) + (d0 - d1) * out), flat(d0 - d1)))
        };
        let h = 1e-5;
        let Place {
            mut mid, mut out, ..
        } = place;
        for _ in 0..40 {
            let (g, by_out) = gap(mid, out)?;
            let (g0, g1) = (gap(mid - h, out)?.0, gap(mid + h, out)?.0);
            let by_mid = ((g1.0 - g0.0) / (2.0 * h), (g1.1 - g0.1) / (2.0 * h));
            let det = by_mid.0 * by_out.1 - by_mid.1 * by_out.0;
            let step_mid = (g.0 * by_out.1 - g.1 * by_out.0) / det;
            let step_out = (by_mid.0 * g.1 - by_mid.1 * g.0) / det;
            if !(step_mid.is_finite() && step_out.is_finite()) {
                return None;
            }
            mid -= step_mid.clamp(-0.1 * width, 0.1 * width);
            out -= step_out;
            if step_mid.abs() <= 1e-9 && step_out.abs() <= 1e-10 * self.ball.radius {
                break;
            }
        }
        let (g, _) = gap(mid, out)?;
        (g.0.hypot(g.1) <= 1e-9 * self.ball.radius.max(1.0)).then_some(Place { width, mid, out })
    }
}

/// Two places of the ball whose sections cross: `width` apart about `mid`,
/// at the distance `out` from their centres.
#[derive(Clone, Copy, Debug)]
struct Place {
    width: f64,
    mid: f64,
    out: f64,
}

impl Place {
    fn before(self) -> f64 {
        0.5f64.madd(-self.width, self.mid)
    }

    fn after(self) -> f64 {
        0.5f64.madd(self.width, self.mid)
    }

    fn between(self, other: Self, x: f64) -> Self {
        Self {
            width: (other.width - self.width).madd(x, self.width),
            mid: (other.mid - self.mid).madd(x, self.mid),
            out: (other.out - self.out).madd(x, self.out),
        }
    }
}

/// A tight tip: the ball's places `a` and `b` over the crossing on the
/// plane, `a` before the tip and `b` past it, and the creases between the
/// round's sheets. The outline may bend tightly more than once in one tip:
/// the crease then forks, a branch to each of the bends.
struct Tip {
    a: f64,
    b: f64,
    /// Where the fold ends at each bend, in order.
    ends: Vec<f64>,
    /// The points on the round the creases run between: the crossing on the
    /// plane, then the end of the fold at each bend, then the forks.
    nodes: Vec<Point3>,
    creases: Vec<Crease>,
}

/// A crease between two of a tip's nodes, `to` the one nearer the plane.
struct Crease {
    from: usize,
    to: usize,
    curve: NurbsCurve,
    /// The places `curve` runs through.
    places: Vec<Place>,
}

impl Tip {
    /// The creases from node `from` to node `to`, each with whether it is
    /// run toward the plane, and the nodes they run through, both ends among
    /// them.
    #[allow(clippy::type_complexity)]
    fn run(&self, from: usize, to: usize) -> Result<(Vec<(usize, bool)>, Vec<usize>), BlendError> {
        let climb = |mut node: usize| {
            let (mut creases, mut nodes) = (Vec::new(), vec![node]);
            while let Some(k) = self.creases.iter().position(|c| c.from == node) {
                creases.push(k);
                node = self.creases[k].to;
                nodes.push(node);
                if nodes.len() > self.nodes.len() {
                    break;
                }
            }
            (creases, nodes)
        };
        let (up, over) = (climb(from), climb(to));
        let (i, j) =
            up.1.iter()
                .enumerate()
                .find_map(|(i, n)| over.1.iter().position(|m| m == n).map(|j| (i, j)))
                .ok_or_else(|| failure("a crease apart from its tip"))?;
        let mut creases: Vec<(usize, bool)> = up.0[..i].iter().map(|&k| (k, true)).collect();
        creases.extend(over.0[..j].iter().rev().map(|&k| (k, false)));
        let mut nodes = up.1[..=i].to_vec();
        nodes.extend(over.1[..j].iter().rev());
        Ok((creases, nodes))
    }
}

impl Tip {
    /// What the sections of the band along `creases` end on.
    fn tops(&self, creases: &[(usize, bool)]) -> Vec<Top<'_>> {
        creases
            .iter()
            .map(|&(k, past)| Top::Crease(&self.creases[k].places, past))
            .collect()
    }
}

/// A crease being followed from where its fold ends toward the plane.
struct Branch {
    /// The node it starts from.
    node: usize,
    /// The first and the last of the bends it goes round, by place.
    ends: (f64, f64),
    /// The places along it, from its start on past the plane, or to where it
    /// can be followed no further.
    trace: Vec<Place>,
}

impl Branch {
    fn reaches_plane(&self) -> bool {
        self.trace.last().is_some_and(|p| p.out <= 0.0)
    }
}

/// How far apart, and how far out, two branches side by side meet.
struct Fork {
    before: Place,
    after: Place,
}

/// The places along the branch from `start` until it passes the plane, or
/// its places reach past `limits`.
fn trace(path: &Path, start: Place, limits: (f64, f64)) -> Vec<Place> {
    let most = 1.0 / 400.0;
    let mut places = vec![start];
    let mut step = (0.25 * start.width).clamp(most / 64.0, most);
    let mut last = start;
    while last.out > 0.0 && last.before() >= limits.0 && last.after() <= limits.1 {
        let width = last.width + step;
        let guess = match places.len() {
            0 | 1 => last,
            n => {
                let first = places[n - 2];
                first.between(last, (width - first.width) / (last.width - first.width))
            }
        };
        let next = path.crossing(width, guess).filter(|next| {
            // The two places only ever move apart.
            next.before() <= last.before() + 1e-6
                && next.after() >= last.after() - 1e-6
                && (next.out - last.out).abs() <= 0.05 * path.ball.radius
        });
        match next {
            Some(next) => {
                places.push(next);
                last = next;
                step = (1.5 * step).min(most);
            }
            None if step > 1e-7 => step *= 0.25,
            None => break,
        }
    }
    places
}

/// Where the branch `p` and the one past it, `q`, meet: on the sheet between
/// them, both lie the same distance out from the same centre.
fn fork(path: &Path, p: &Branch, q: &Branch) -> Option<Fork> {
    // `p`'s distance less `q`'s at `p`'s places on the sheet.
    let less = |place: Place| -> Option<(f64, Place)> {
        let s = place.after();
        let k = q.trace.windows(2).position(|w| {
            // The branch runs back along the sheet.
            w[0].before() >= s && w[1].before() <= s
        })?;
        let (w0, w1) = (q.trace[k], q.trace[k + 1]);
        let run = w0.before() - w1.before();
        let x = if run > 0.0 {
            (w0.before() - s) / run
        } else {
            0.0
        };
        let beside = w0.between(w1, x);
        Some((place.out - beside.out, beside))
    };
    let mut found = None;
    for w in p.trace.windows(2) {
        let (Some((f0, q0)), Some((f1, q1))) = (less(w[0]), less(w[1])) else {
            continue;
        };
        if (f0 > 0.0) != (f1 > 0.0) {
            let x = f0 / (f0 - f1);
            found = Some((w[0].between(w[1], x), q0.between(q1, x)));
            break;
        }
    }
    // Settle the two on one place of the sheet, at one distance.
    let (mut before, mut after) = found?;
    let mut width = before.width;
    let doubt = |width: f64, near: (Place, Place)| -> Option<(f64, Place, Place)> {
        let before = path.crossing(width, near.0)?;
        let s = before.after();
        // The other's width that puts its first place on the same section.
        let mut wide = near.1.width;
        let mut after = path.crossing(wide, near.1)?;
        for _ in 0..30 {
            let off = after.before() - s;
            if off.abs() <= 1e-12 {
                break;
            }
            let h = 1e-6;
            let beside = path.crossing(wide + h, after)?;
            let rate = (beside.before() - after.before()) / h;
            wide -= (off / rate).clamp(-0.1 * wide, 0.1 * wide);
            after = path.crossing(wide, after)?;
        }
        ((after.before() - s).abs() <= 1e-9).then_some((before.out - after.out, before, after))
    };
    for _ in 0..30 {
        let (f, p0, q0) = doubt(width, (before, after))?;
        (before, after) = (p0, q0);
        if f.abs() <= 1e-9 * path.ball.radius {
            return (before.out > 0.0).then_some(Fork { before, after });
        }
        let h = 1e-6;
        let (g, ..) = doubt(width + h, (before, after))?;
        let step = f * h / (g - f);
        if !step.is_finite() {
            return None;
        }
        width -= step.clamp(-0.1 * width, 0.1 * width);
    }
    None
}

/// The curve of a crease through `places`, whose first point is `first` and
/// whose last is `last`: the round's points, close enough together to hold
/// every crossing between them. Returns the places it runs through too.
fn crease_curve(
    path: &Path,
    places: &[Place],
    first: Point3,
    last: Point3,
) -> Result<(NurbsCurve, Vec<Place>), BlendError> {
    let lost = || failure("a crease cannot be followed");
    let point = |p: &Place| path.on_round(p.before(), p.out).ok_or_else(lost);
    let mut places = places.to_vec();
    loop {
        let mut points = places.iter().map(point).collect::<Result<Vec<_>, _>>()?;
        let n = points.len();
        points[0] = first;
        points[n - 1] = last;
        let curve = interpolate(&points, 3)?;
        let mut more = Vec::new();
        for (k, w) in places.windows(2).enumerate() {
            if (points[k + 1] - points[k]).length() <= ON {
                continue;
            }
            let guess = w[0].between(w[1], 0.5);
            let mid = path.crossing(guess.width, guess).ok_or_else(lost)?;
            let on = project_point_to_curve(&curve, point(&mid)?, 1e-9)?;
            if on.distance > 0.1 * OFF_FACE {
                more.push((k, mid));
            }
        }
        if more.is_empty() {
            return Ok((curve, places));
        }
        if places.len() + more.len() > MOST_SECTIONS {
            return Err(failure("a crease through too many points"));
        }
        for (k, mid) in more.into_iter().rev() {
            places.insert(k + 1, mid);
        }
    }
}

/// The bends of `path` at which the round's fold ends: each place where the
/// fold reaches farthest out, and how far.
fn bends(path: &Path) -> Result<Vec<(f64, f64)>, BlendError> {
    let fold = |s: f64| path.fold(s).unwrap_or(f64::NEG_INFINITY);
    let at = |k: u32| f64::from(k) / f64::from(ROUND);
    let folds: Vec<f64> = (0..ROUND).map(|k| fold(at(k))).collect();
    let n = folds.len();
    let mut bends = Vec::new();
    for (k, place) in (0..ROUND).map(at).enumerate() {
        let (before, here, after) = (folds[(k + n - 1) % n], folds[k], folds[(k + 1) % n]);
        if !(here > before && here >= after) {
            continue;
        }
        let (mut lo, mut hi) = (place - at(1), place + at(1));
        for _ in 0..60 {
            let (m1, m2) = ((hi - lo).madd(1.0 / 3.0, lo), (hi - lo).madd(2.0 / 3.0, lo));
            if fold(m1) < fold(m2) {
                lo = m1;
            } else {
                hi = m2;
            }
        }
        let q = 0.5 * (lo + hi);
        let end = fold(q);
        if end <= 0.0 {
            continue;
        }
        let section = path
            .section(q)
            .ok_or_else(|| failure("the ball at the fold's end"))?;
        let up = path.ball.up;
        let reach = section.p2 - section.center;
        let reach = (reach - up * up.dot(reach)).length();
        if end >= 0.999 * reach {
            return Err(failure(&format!(
                "the round folds {end:.3} out of {reach:.3} to the wall"
            )));
        }
        bends.push((q, end));
    }
    // Two bends of one tip can lie either side of the wall's seam: start
    // round from the widest gap between two.
    let n = bends.len();
    let gap = |k: usize| {
        let before = if k == 0 {
            bends[n - 1].0 - 1.0
        } else {
            bends[k - 1].0
        };
        bends[k].0 - before
    };
    if let Some(first) = (0..n).max_by(|&i, &j| gap(i).total_cmp(&gap(j))) {
        bends.rotate_left(first);
        for bend in &mut bends[n - first..] {
            bend.0 += 1.0;
        }
    }
    Ok(bends)
}

/// The tips of `path`, in the order it runs, none where the ball nowhere
/// runs back.
fn tips(path: &Path) -> Result<Vec<Tip>, BlendError> {
    let bends = bends(path)?;
    if bends.is_empty() {
        return Ok(Vec::new());
    }
    log::debug!("rim bends tighter than the ball at {bends:?}");
    let lost = || failure("a crease cannot be followed");
    let n = bends.len();
    // Each tip's nodes and creases are kept together until the forks are
    // known: node `k` is bend `k`'s, and the forks' come after.
    let mut nodes = Vec::with_capacity(n);
    for &(q, end) in &bends {
        nodes.push(path.on_round(q, end).ok_or_else(lost)?);
    }
    let mut starts: Vec<(usize, (f64, f64), Vec<Place>)> = Vec::new();
    for (k, &(q, end)) in bends.iter().enumerate() {
        let at_end = Place {
            width: 0.0,
            mid: q,
            out: end,
        };
        // Close to the bend the crossing is lost in rounding.
        let first = [2e-3, 4e-3, 1e-3]
            .into_iter()
            .find_map(|width| path.crossing(width, Place { width, ..at_end }))
            .ok_or_else(lost)?;
        starts.push((k, (q, q), vec![at_end, first]));
    }
    // A branch's places stay between the bends on either side of it.
    let follow = |starts: &[(usize, (f64, f64), Vec<Place>)], k: usize| -> Branch {
        let m = starts.len();
        let (node, ends, ref given) = starts[k];
        let before = starts[(k + m - 1) % m].1.1 - if k == 0 { 1.0 } else { 0.0 };
        let after = starts[(k + 1) % m].1.0 + if k + 1 == m { 1.0 } else { 0.0 };
        let mut places = given.clone();
        if let Some(last) = places.pop() {
            places.extend(trace(path, last, (before, after)));
        }
        Branch {
            node,
            ends,
            trace: places,
        }
    };
    let mut creases: Vec<Crease> = Vec::new();
    let branches = loop {
        let branches: Vec<Branch> = (0..starts.len()).map(|k| follow(&starts, k)).collect();
        // The two branches that meet first, each before it meets another.
        let forks: Vec<Option<Fork>> = (1..branches.len())
            .map(|k| fork(path, &branches[k - 1], &branches[k]))
            .collect();
        let first = (0..forks.len()).find(|&k| {
            let Some(fork) = &forks[k] else { return false };
            let earlier = k.checked_sub(1).and_then(|j| forks[j].as_ref());
            let later = forks.get(k + 1).and_then(Option::as_ref);
            earlier.is_none_or(|e| e.after.width > fork.before.width)
                && later.is_none_or(|l| l.before.width > fork.after.width)
        });
        let Some(k) = first else {
            break branches;
        };
        let Some(Fork { before, after }) = forks.into_iter().nth(k).flatten() else {
            break branches;
        };
        let node = nodes.len();
        let at = path.on_round(before.after(), before.out).ok_or_else(lost)?;
        nodes.push(at);
        for (branch, end) in [(&branches[k], before), (&branches[k + 1], after)] {
            let mut places: Vec<Place> = branch
                .trace
                .iter()
                .copied()
                .filter(|p| p.width < end.width)
                .collect();
            places.push(end);
            let (curve, places) = crease_curve(path, &places, nodes[branch.node], at)?;
            creases.push(Crease {
                from: branch.node,
                to: node,
                curve,
                places,
            });
        }
        let (a, c) = (before.before(), after.after());
        let place = Place {
            width: c - a,
            mid: 0.5 * (a + c),
            out: before.out,
        };
        let ends = (branches[k].ends.0, branches[k + 1].ends.1);
        starts.splice(k..=k + 1, [(node, ends, vec![place])]);
    };
    let mut tips = Vec::new();
    for branch in &branches {
        if !branch.reaches_plane() {
            return Err(failure("a crease stops short of the plane"));
        }
        tips.push(tip(path, branch, &bends, &nodes, &creases)?);
    }
    let apart = |p: &Tip, q: &Tip, on: f64| p.b < q.a + on;
    let held = tips.windows(2).all(|pair| apart(&pair[0], &pair[1], 0.0))
        && matches!((tips.last(), tips.first()), (Some(last), Some(first))
            if apart(last, first, 1.0));
    if !held {
        return Err(failure("the outline's tips run into each other"));
    }
    log::debug!(
        "the round's creases at {:?}",
        tips.iter().map(|t| (t.a, &t.ends, t.b)).collect::<Vec<_>>()
    );
    Ok(tips)
}

/// The tip whose last crease is `branch`, of all the round's `nodes` and
/// the `creases` between them.
fn tip(
    path: &Path,
    branch: &Branch,
    bends: &[(f64, f64)],
    nodes: &[Point3],
    creases: &[Crease],
) -> Result<Tip, BlendError> {
    let lost = || failure("a crease cannot be followed");
    // Onto the plane, between the last two places.
    let (below, past) = match branch.trace.as_slice() {
        [.., p, q] => (*p, *q),
        _ => return Err(lost()),
    };
    let mut on = below.between(past, below.out / (below.out - past.out));
    for _ in 0..40 {
        on = path.crossing(on.width, on).ok_or_else(lost)?;
        if on.out.abs() <= 1e-10 * path.ball.radius {
            break;
        }
        let h = 1e-6;
        let beside = path.crossing(on.width + h, on).ok_or_else(lost)?;
        on.width -= on.out * h / (beside.out - on.out);
    }
    if on.out.abs() > 1e-8 * path.ball.radius {
        return Err(lost());
    }
    on.out = 0.0;
    let top = path.on_round(on.before(), 0.0).ok_or_else(lost)?;
    let mut places: Vec<Place> = branch
        .trace
        .iter()
        .copied()
        .filter(|p| p.width < on.width && p.out > 0.0)
        .collect();
    places.push(on);
    // This tip's own nodes, renumbered: the plane's, its bends', its forks'.
    let mut own: Vec<usize> = Vec::new();
    let mut ends = Vec::new();
    for (k, &(q, _)) in bends.iter().enumerate() {
        if q >= branch.ends.0 && q <= branch.ends.1 {
            own.push(k);
            ends.push(q);
        }
    }
    let mut kept = Vec::new();
    // A fork's node comes after those its branches start from.
    for crease in creases {
        if own.contains(&crease.from) {
            kept.push(crease);
            if !own.contains(&crease.to) {
                own.push(crease.to);
            }
        }
    }
    let number = |node: usize| own.iter().position(|&n| n == node).map(|k| k + 1);
    let mut mine = Vec::new();
    for crease in kept {
        mine.push(Crease {
            from: number(crease.from).ok_or_else(lost)?,
            to: number(crease.to).ok_or_else(lost)?,
            curve: crease.curve.clone(),
            places: crease.places.clone(),
        });
    }
    let (curve, places) = crease_curve(path, &places, nodes[branch.node], top)?;
    mine.push(Crease {
        from: number(branch.node).ok_or_else(lost)?,
        to: 0,
        curve,
        places,
    });
    let mut points = vec![top];
    points.extend(own.iter().map(|&k| nodes[k]));
    Ok(Tip {
        a: on.before(),
        b: on.after(),
        ends,
        nodes: points,
        creases: mine,
    })
}

/// What a stretch of a band's sections end on, up from the wall.
enum Top<'a> {
    /// The plane, between two places.
    Plane(f64, f64),
    /// A crease, run toward the plane (the band past it) or away from it
    /// (the band before it).
    Crease(&'a [Place], bool),
}

/// A section of a band, up from the wall to a crease or to the plane, and
/// the crossing it ends on.
#[derive(Clone)]
struct Row {
    section: CircSection,
    place: Option<Place>,
}

impl Row {
    fn on_plane(path: &Path, s: f64) -> Option<Self> {
        Some(Self {
            section: path.section(s)?,
            place: None,
        })
    }

    fn on_crease(path: &Path, place: Place, past: bool) -> Option<Self> {
        let s = if past { place.after() } else { place.before() };
        let mut section = path.section(s)?;
        section.p1 = path.on_round(s, place.out)?;
        Some(Self {
            section,
            place: Some(place),
        })
    }

    /// The row half way from this one to `next`.
    fn between(&self, next: &Self, path: &Path, top: &Top) -> Option<Self> {
        match (self.place, next.place, top) {
            (Some(p), Some(q), &Top::Crease(_, past)) => {
                let guess = p.between(q, 0.5);
                Self::on_crease(path, path.crossing(guess.width, guess)?, past)
            }
            _ => Self::on_plane(path, 0.5 * (self.section.t + next.section.t)),
        }
    }

    /// The row at `s` of a crease's band, between this one and `next`.
    fn at(&self, next: &Self, path: &Path, past: bool, s: f64) -> Option<Self> {
        let (p, q) = (self.place?, next.place?);
        let own = |p: Place| if past { p.after() } else { p.before() };
        let x = (s - own(p)) / (own(q) - own(p));
        let mut place = p.between(q, x);
        for _ in 0..30 {
            place = path.crossing(place.width, place)?;
            let off = own(place) - s;
            if off.abs() <= 1e-12 {
                break;
            }
            let h = 1e-6;
            let beside = path.crossing(place.width + h, place)?;
            let step = off * h / (own(beside) - own(place));
            place.width -= step.clamp(-0.1 * place.width, 0.1 * place.width);
        }
        ((own(place) - s).abs() <= 1e-9)
            .then(|| Self::on_crease(path, place, past))
            .flatten()
    }
}

/// A band of the round: the surface, and where along its sides its sections
/// lie.
struct Band {
    sections: Vec<CircSection>,
    params: Vec<f64>,
    surface: NurbsSurface,
}

impl Band {
    /// The band whose sections end on each of `tops` in turn, about `step`
    /// apart along the wall, one of them at each of `stops`.
    fn read(path: &Path, tops: &[Top], stops: &[f64], step: f64) -> Result<Self, BlendError> {
        let mut pieces = Vec::with_capacity(tops.len());
        for top in tops {
            pieces.push(stretch(path, top, stops, step)?);
        }
        join(&pieces)
    }

    /// The part of the band's side on the plane (`row` 0) or the wall (`row`
    /// 2) between its sections at the places `from` and `to`.
    fn side(&self, row: usize, from: f64, to: f64) -> Result<EdgeCurve, BlendError> {
        let param = |s: f64| {
            self.sections
                .iter()
                .zip(&self.params)
                .min_by(|x, y| (x.0.t - s).abs().total_cmp(&(y.0.t - s).abs()))
                .map(|(_, &t)| t)
                .ok_or_else(|| failure("a band with no sections"))
        };
        let (t0, t1) = (param(from)?, param(to)?);
        let mut curve: NurbsCurve = side(&self.surface, row)?;
        if t0 > 0.0 {
            curve = curve_split(&curve, t0)?.1;
        }
        if t1 < 1.0 {
            curve = curve_split(&curve, t1)?.0;
        }
        Ok(EdgeCurve::NurbsCurve(curve))
    }

    /// The band's outward side at its middle section.
    fn middle(&self) -> Result<(Point3, Vec3), BlendError> {
        let s = &self.sections[self.sections.len() / 2];
        let out = ((s.p1 - s.center) + (s.p2 - s.center)).normalize()?;
        Ok((s.center + out * s.radius, out))
    }
}

/// The surface through a band's rows that end on one crease, or on the
/// plane, and the rows' sections.
fn stretch(
    path: &Path,
    top: &Top,
    stops: &[f64],
    step: f64,
) -> Result<(Vec<CircSection>, NurbsSurface), BlendError> {
    let lost = || failure("the ball's contact cannot be followed");
    let mut rows: Vec<Row> = match *top {
        Top::Plane(from, to) => [from, to]
            .into_iter()
            .map(|s| Row::on_plane(path, s))
            .collect::<Option<_>>(),
        Top::Crease(places, true) => places
            .iter()
            .map(|&p| Row::on_crease(path, p, true))
            .collect(),
        Top::Crease(places, false) => places
            .iter()
            .rev()
            .map(|&p| Row::on_crease(path, p, false))
            .collect(),
    }
    .ok_or_else(lost)?;
    for &s in stops {
        let Some(k) = rows
            .windows(2)
            .position(|w| w[0].section.t < s && s < w[1].section.t)
        else {
            continue;
        };
        let row = match *top {
            Top::Plane(..) => Row::on_plane(path, s),
            Top::Crease(_, past) => rows[k].at(&rows[k + 1], path, past, s),
        };
        rows.insert(k + 1, row.ok_or_else(lost)?);
    }
    let split = |rows: &mut Vec<Row>, at: &[usize]| -> Result<(), BlendError> {
        if rows.len() + at.len() > MOST_SECTIONS {
            return Err(failure("a band through too many sections"));
        }
        for &k in at.iter().rev() {
            let row = rows[k].between(&rows[k + 1], path, top).ok_or_else(lost)?;
            rows.insert(k + 1, row);
        }
        Ok(())
    };
    loop {
        let few = rows.len() < 5;
        let far: Vec<usize> = (0..rows.len() - 1)
            .filter(|&k| {
                let (from, to) = (&rows[k].section, &rows[k + 1].section);
                let apart = (from.p2 - to.p2)
                    .length()
                    .max((from.center - to.center).length());
                few || ((to.t - from.t > 1.0 / 32.0 || apart > step) && to.t - from.t > 1e-9)
            })
            .collect();
        if far.is_empty() {
            break;
        }
        split(&mut rows, &far)?;
    }
    loop {
        let sections: Vec<CircSection> = rows.iter().map(|r| r.section.clone()).collect();
        let surface = interpolate_blend_surface(&sections)?;
        let (loose, _) = path
            .wall
            .loose(&sections, &side(&surface, 2)?, OFF_FACE, |a, _, _| {
                Some(a.clone())
            })
            .ok_or_else(|| failure("a band off its wall"))?;
        let mut loose: Vec<usize> = loose.into_iter().map(|(k, _)| k).collect();
        if matches!(top, Top::Crease(..)) {
            let over = side(&surface, 0)?;
            for (k, pair) in rows.windows(2).enumerate() {
                if (pair[1].section.p1 - pair[0].section.p1).length() <= ON {
                    continue;
                }
                let mid = pair[0].between(&pair[1], path, top).ok_or_else(lost)?;
                let on = project_point_to_curve(&over, mid.section.p1, 1e-9)?;
                if on.distance > 0.3 * OFF_FACE {
                    loose.push(k);
                }
            }
            loose.sort_unstable();
            loose.dedup();
        }
        if loose.is_empty() {
            return Ok((sections, surface));
        }
        split(&mut rows, &loose)?;
    }
}

/// One band of the `pieces`, each of which starts on the last section of the
/// one before it.
fn join(pieces: &[(Vec<CircSection>, NurbsSurface)]) -> Result<Band, BlendError> {
    let length = |sections: &[CircSection]| -> f64 {
        sections
            .windows(2)
            .map(|w| {
                (w[1].center - w[0].center)
                    .length()
                    .max((w[1].p2 - w[0].p2).length())
            })
            .sum()
    };
    let total: f64 = pieces.iter().map(|(s, _)| length(s)).sum();
    let mut sections: Vec<CircSection> = Vec::new();
    let (mut params, mut knots) = (Vec::new(), Vec::new());
    let (mut points, mut weights) = (vec![Vec::new(); 3], vec![Vec::new(); 3]);
    let mut start = 0.0;
    for (k, (own, surface)) in pieces.iter().enumerate() {
        let degree = surface.degree_v();
        if degree != 3 || total <= 0.0 {
            return Err(failure("a band of too few sections"));
        }
        let end = if k + 1 == pieces.len() {
            1.0
        } else {
            length(own).madd(1.0 / total, start)
        };
        let at = |t: f64| {
            if t < 1.0 {
                (end - start).madd(t, start)
            } else {
                end
            }
        };
        let own_params = chord_params(own).ok_or_else(|| failure("a band that does not move"))?;
        // A piece's last knot stands once less than a clamped end's, and the
        // next piece starts from there.
        let skip = usize::from(k > 0);
        if skip == 1 {
            knots.pop();
        }
        let first = if skip == 1 { degree + 1 } else { 0 };
        knots.extend(surface.knots_v()[first..].iter().map(|&t| at(t)));
        for row in 0..3 {
            points[row].extend_from_slice(&surface.control_points()[row][skip..]);
            weights[row].extend_from_slice(&surface.weights()[row][skip..]);
        }
        sections.extend_from_slice(&own[skip..]);
        params.extend(own_params[skip..].iter().map(|&t| at(t)));
        start = end;
    }
    let across = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let surface = NurbsSurface::new(2, 3, across, knots, points, weights)?;
    Ok(Band {
        sections,
        params,
        surface,
    })
}

/// The farthest a point of the edges `creases` lies off the side of `band`
/// that ends on them.
fn off_creases(topo: &Topology, band: &Band, creases: &[EdgeId]) -> Result<f64, BlendError> {
    let over = side(&band.surface, 0)?;
    let mut farthest: f64 = 0.0;
    for &crease in creases {
        for point in edge_points(topo, crease, true, 256)? {
            farthest = farthest.max(project_point_to_curve(&over, point, 1e-9)?.distance);
        }
    }
    Ok(farthest)
}

/// The round to build: the faces it joins, the ball's path round the rim,
/// and the path's tight tips.
struct Plan {
    floor: FaceId,
    rim: EdgeId,
    path: Path,
    tips: Vec<Tip>,
    /// The wall's seam, where the contact crosses it, and the place of that
    /// crossing on the path.
    seam: (EdgeId, Crossing, f64),
}

/// The round of `edge_sets` where it is one closed rim of a plane face on a
/// leaning B-spline wall, bending tighter than the radius somewhere. The
/// result is a new solid, and `solid` stays as it was.
///
/// Returns `None` where the pick is not such a rim, or where the round
/// cannot be made so; the fillet then goes its usual way.
///
/// # Errors
///
/// Returns [`BlendError`] if a topology lookup fails.
pub fn round(
    topo: &mut Topology,
    solid: SolidId,
    edge_sets: &[(Vec<EdgeId>, RadiusLaw)],
) -> Result<Option<BlendResult>, BlendError> {
    let [(edges, RadiusLaw::Constant(radius))] = edge_sets else {
        return Ok(None);
    };
    let [rim] = edges.as_slice() else {
        return Ok(None);
    };
    let made = match plan(topo, solid, *rim, *radius) {
        Ok(Some(plan)) => topo.transaction(|topo| make(topo, solid, &plan)),
        Ok(None) => return Ok(None),
        Err(error) => Err(error),
    };
    match made {
        Ok(made) => Ok(Some(BlendResult {
            solid: made,
            succeeded: vec![*rim],
            failed: Vec::new(),
            is_partial: false,
        })),
        Err(error) if declined(&error) => {
            log::debug!("{error}");
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

/// The plan of the round, or `None` where the pick is not this case.
fn plan(
    topo: &Topology,
    solid: SolidId,
    rim: EdgeId,
    radius: f64,
) -> Result<Option<Plan>, BlendError> {
    let edge = topo.edge(rim)?;
    if edge.start() != edge.end() || radius.is_nan() || radius <= 0.0 {
        return Ok(None);
    }
    let rim_at = topo.vertex(edge.start())?.point();
    let faces = faces_using(topo, solid, rim)?;
    let &[a, b] = faces.as_slice() else {
        return Ok(None);
    };
    let plane = |f: FaceId| -> Result<bool, BlendError> {
        Ok(matches!(topo.face(f)?.surface(), FaceSurface::Plane { .. }))
    };
    let (floor, wall) = match (plane(a)?, plane(b)?) {
        (true, false) => (a, b),
        (false, true) => (b, a),
        _ => return Ok(None),
    };
    let Some(wall) = Wall::read(topo, wall)? else {
        return Ok(None);
    };
    let up = outward(topo, floor, rim_at)?;
    let ball = Ball {
        up,
        level: height(rim_at, up),
        radius,
    };
    let Some(&rim_use) = wall.loops.iter().flatten().find(|oe| oe.edge() == rim) else {
        return Ok(None);
    };
    if !convex(topo, &wall, rim_use, up)? {
        return Ok(None);
    }
    // The contact crosses the wall's seam and no other edge of it.
    let edges: Vec<EdgeId> = wall
        .loops
        .iter()
        .flatten()
        .map(OrientedEdge::edge)
        .collect();
    let mut seam = None;
    let mut once = HashSet::new();
    for &edge in edges.iter().filter(|&&e| once.insert(e)) {
        if edge == rim {
            continue;
        }
        let mut cut = cut_edge(topo, ball, &wall, edge)?;
        let twice = edges.iter().filter(|&&e| e == edge).count() == 2;
        match (twice, cut.crossings.len()) {
            (true, 1) if seam.is_none() => seam = cut.crossings.pop().map(|c| (edge, c)),
            (_, 0) if !cut.starts_off => {}
            _ => return Ok(None),
        }
    }
    let Some((seam_edge, seam_at)) = seam else {
        return Ok(None);
    };
    let Some(mut path) = Path::read(wall, ball) else {
        return Ok(None);
    };
    // A wall square to the plane is `tight_tip`'s.
    let mut leans = false;
    for k in 0..16 {
        let at = path
            .contact(f64::from(k) / 16.0)
            .ok_or_else(|| failure("the ball's contact cannot be followed"))?;
        leans |= at.out.dot(up).abs() > 1e-6;
    }
    let tips = if leans { tips(&path)? } else { Vec::new() };
    if tips.is_empty() {
        return Ok(None);
    }
    // The seam runs across the wall where it closes.
    let start = path
        .contact(0.0)
        .ok_or_else(|| failure("the ball's contact cannot be followed"))?;
    if (start.point - seam_at.section.p2).length() > path.seam_doubt().max(2.0 * seam_at.gap) {
        return Ok(None);
    }
    path.seam = Some(seam_at.section.clone());
    let plan = Plan {
        floor,
        rim,
        path,
        tips,
        seam: (seam_edge, seam_at, 0.0),
    };
    // The plane face runs the contact the other way.
    let mut side = Vec::new();
    for (tip, next) in plan.sharp_to_sharp() {
        let steps = 512;
        for k in 0..steps {
            let s = (next - tip.b).madd(f64::from(k) / f64::from(steps), tip.b);
            let section = plan
                .path
                .section(s)
                .ok_or_else(|| failure("the ball's contact cannot be followed"))?;
            side.push(section.p1);
        }
    }
    side.reverse();
    floor_holds(topo, floor, rim, up, &side)?;
    Ok(Some(plan))
}

impl Plan {
    /// Each tip with the place, after its own, where the next tip starts.
    fn sharp_to_sharp(&self) -> impl Iterator<Item = (&Tip, f64)> {
        let n = self.tips.len();
        (0..n).map(move |k| {
            let next = self.tips[(k + 1) % n].a;
            (&self.tips[k], if k + 1 == n { next + 1.0 } else { next })
        })
    }

    /// The places between `from` and `to`, both among them, where the wall's
    /// seam crosses the path.
    fn stops(&self, from: f64, to: f64) -> Vec<f64> {
        let mut stops = vec![from];
        for turn in -1..=3 {
            let s = self.seam.2 + f64::from(turn);
            if s > from && s < to {
                stops.push(s);
            }
        }
        stops.push(to);
        stops
    }
}

/// The new vertices and edges at a tip.
struct Corner {
    /// At each of the tip's nodes, the one on the plane first.
    nodes: Vec<VertexId>,
    creases: Vec<EdgeId>,
    /// On the wall, under the crossing's first ball, and the section there.
    first: VertexId,
    section: EdgeId,
    /// On the wall, under the ball at each of the fold's ends, and the
    /// section there from the end down.
    lasts: Vec<VertexId>,
    middles: Vec<EdgeId>,
}

/// The round of `plan` on `solid`, as a new solid.
fn make(topo: &mut Topology, solid: SolidId, plan: &Plan) -> Result<SolidId, BlendError> {
    let mut step = 0.1 * plan.path.ball.radius;
    let mut attempt = 0;
    loop {
        let made = topo.transaction(|topo| {
            make_through(topo, solid, plan, step)?.ok_or_else(|| failure("a band off its edges"))
        });
        // Sections closer together bring a band nearer its crease.
        attempt += 1;
        if made.is_ok() || attempt == 4 {
            return made;
        }
        step *= 0.5;
    }
}

/// As [`make`], with sections at most `step` apart; `None` where a band lies
/// off its edges.
#[allow(clippy::too_many_lines)]
fn make_through(
    topo: &mut Topology,
    solid: SolidId,
    plan: &Plan,
    step: f64,
) -> Result<Option<SolidId>, BlendError> {
    let path = &plan.path;
    let at = |s: f64| {
        path.section(s)
            .ok_or_else(|| failure("the ball's contact cannot be followed"))
    };
    let mut corners = Vec::with_capacity(plan.tips.len());
    for tip in &plan.tips {
        let nodes: Vec<VertexId> = tip
            .nodes
            .iter()
            .map(|&p| topo.add_vertex(Vertex::new(p, ON)))
            .collect();
        let creases = tip
            .creases
            .iter()
            .map(|c| {
                let curve = EdgeCurve::NurbsCurve(c.curve.clone());
                topo.add_edge(Edge::new(nodes[c.from], nodes[c.to], curve))
            })
            .collect();
        let ball = at(tip.a)?;
        let first = topo.add_vertex(Vertex::new(ball.p2, ON));
        let section = arc(ball.center, tip.nodes[0], ball.p2)?;
        let section = topo.add_edge(Edge::new(nodes[0], first, section));
        let (mut lasts, mut middles) = (Vec::new(), Vec::new());
        for (k, &q) in tip.ends.iter().enumerate() {
            let ball = at(q)?;
            let last = topo.add_vertex(Vertex::new(ball.p2, ON));
            let middle = arc(ball.center, tip.nodes[k + 1], ball.p2)?;
            middles.push(topo.add_edge(Edge::new(nodes[k + 1], last, middle)));
            lasts.push(last);
        }
        corners.push(Corner {
            nodes,
            creases,
            first,
            section,
            lasts,
            middles,
        });
    }
    // The wall's seam ends on the contact.
    let (seam, crossing, _) = &plan.seam;
    let seam_data = topo.edge(*seam)?.clone();
    let on_seam = topo.add_vertex(Vertex::new(crossing.section.p2, ON.max(2.0 * crossing.gap)));
    let curve = Curve::read(topo, *seam)?;
    let starts_off = {
        let p = topo.vertex(seam_data.start())?.point();
        height(p, path.ball.up) > height(crossing.section.p2, path.ball.up)
    };
    let seam_left = if starts_off {
        Edge::with_tolerance(
            on_seam,
            seam_data.end(),
            curve.piece(crossing.s, 1.0)?,
            seam_data.tolerance(),
        )
    } else {
        Edge::with_tolerance(
            seam_data.start(),
            on_seam,
            curve.piece(0.0, crossing.s)?,
            seam_data.tolerance(),
        )
    };
    let seam_left = topo.add_edge(seam_left);

    // The band's side on the wall between `from` and `to`, cut at the seam,
    // as edges running with the path and the vertices they run through.
    let wall_side = |topo: &mut Topology,
                     band: &Band,
                     from: (f64, VertexId),
                     to: (f64, VertexId)|
     -> Result<(Vec<EdgeId>, Vec<VertexId>), BlendError> {
        let stops = plan.stops(from.0, to.0);
        let mut through = vec![from.1];
        through.extend(std::iter::repeat_n(on_seam, stops.len() - 2));
        through.push(to.1);
        let mut edges = Vec::new();
        for (k, pair) in stops.windows(2).enumerate() {
            let curve = band.side(2, pair[0], pair[1])?;
            edges.push(topo.add_edge(Edge::new(through[k], through[k + 1], curve)));
        }
        Ok((edges, through))
    };
    let mut new_faces = Vec::new();
    let mut off: f64 = 0.0;
    let mut contact: Vec<EdgeId> = Vec::new();
    let mut feet: Vec<EdgeId> = Vec::new();
    let n = plan.tips.len();
    for (k, (tip, next)) in plan.sharp_to_sharp().enumerate() {
        let (corner, beyond) = (&corners[k], &corners[(k + 1) % n]);
        // The sheets from the crossing's first ball to the fold's first end,
        // and on from each end to the next.
        for j in 0..tip.ends.len() {
            let (from, on_wall, down) = match j {
                0 => (tip.a, corner.first, corner.section),
                _ => (tip.ends[j - 1], corner.lasts[j - 1], corner.middles[j - 1]),
            };
            let to = tip.ends[j];
            let (creases, nodes) = tip.run(j, j + 1)?;
            let band = Band::read(path, &tip.tops(&creases), &plan.stops(from, to), step)?;
            let (edges, through) = wall_side(topo, &band, (from, on_wall), (to, corner.lasts[j]))?;
            contact.extend(&edges);
            let mut run: Vec<EdgeId> = edges.iter().rev().copied().collect();
            let mut by: Vec<VertexId> = through.iter().rev().copied().collect();
            run.push(down);
            let creases: Vec<EdgeId> = creases.iter().map(|&(k, _)| corner.creases[k]).collect();
            off = off.max(off_creases(topo, &band, &creases)?);
            run.extend(creases);
            run.push(corner.middles[j]);
            by.extend(nodes.iter().map(|&k| corner.nodes[k]));
            let sheet = along(topo, &run, &by)?;
            new_faces.push(add_face(
                topo,
                FaceSurface::Nurbs(band.surface.clone()),
                &[sheet],
                band.middle()?,
                false,
            )?);
        }

        // The last sheet, on to the next tip.
        let last = tip.ends.len();
        let (q, on_wall) = (tip.ends[last - 1], corner.lasts[last - 1]);
        let (creases, nodes) = tip.run(last, 0)?;
        let mut tops = tip.tops(&creases);
        tops.push(Top::Plane(tip.b, next));
        let band = Band::read(path, &tops, &plan.stops(q, next), step)?;
        let (edges, through) = wall_side(topo, &band, (q, on_wall), (next, beyond.first))?;
        contact.extend(&edges);
        let foot = topo.add_edge(Edge::new(
            corner.nodes[0],
            beyond.nodes[0],
            band.side(0, tip.b, next)?,
        ));
        feet.push(foot);
        let mut run: Vec<EdgeId> = edges.iter().rev().copied().collect();
        let mut by: Vec<VertexId> = through.iter().rev().copied().collect();
        run.push(corner.middles[last - 1]);
        let creases: Vec<EdgeId> = creases.iter().map(|&(k, _)| corner.creases[k]).collect();
        off = off.max(off_creases(topo, &band, &creases)?);
        run.extend(creases);
        by.extend(nodes.iter().map(|&k| corner.nodes[k]));
        let mut sheet = along(topo, &run, &by)?;
        // An only tip's foot runs from its corner round to it.
        sheet.push(OrientedEdge::new(foot, true));
        sheet.push(OrientedEdge::new(beyond.section, true));
        new_faces.push(add_face(
            topo,
            FaceSurface::Nurbs(band.surface.clone()),
            &[sheet],
            band.middle()?,
            false,
        )?);
    }
    if off > OFF_FACE {
        log::debug!("a folded rim's band lies {off:.1e} off its creases at a step of {step}");
        return Ok(None);
    }

    // The wall: its rim gives way to the contact, from the seam round to it.
    let on = contact
        .iter()
        .position(|&e| topo.edge(e).is_ok_and(|e| e.start() == on_seam))
        .ok_or_else(|| failure("a contact clear of the seam"))?;
    contact.rotate_left(on);
    let mut loops = Vec::new();
    for wire in &path.wall.loops {
        let mut out = Vec::new();
        for &oe in wire {
            if oe.edge() == plan.rim {
                out.extend(contact.iter().map(|&e| OrientedEdge::new(e, true)));
            } else if oe.edge() == *seam {
                out.push(OrientedEdge::new(seam_left, oe.is_forward()));
            } else {
                out.push(oe);
            }
        }
        loops.push(out);
    }
    let surface = topo.face(path.wall.face)?.surface().clone();
    let at = crossing.section.p2;
    let out = outward(topo, path.wall.face, at)?;
    let wall = add_face(topo, surface, &loops, (at, out), false)?;
    carry_pcurves(topo, path.wall.face, wall)?;
    new_faces.push(wall);

    // The plane face, its rim given way to the bands' feet.
    let feet: Vec<OrientedEdge> = feet.iter().map(|&e| OrientedEdge::new(e, true)).collect();
    let feet = flip(&feet);
    let loops: Vec<Vec<OrientedEdge>> = outward_wires(topo, plan.floor, false)?
        .into_iter()
        .map(|wire| {
            if wire.iter().any(|oe| oe.edge() == plan.rim) {
                feet.clone()
            } else {
                wire
            }
        })
        .collect();
    let surface = topo.face(plan.floor)?.surface().clone();
    let at = plan.tips[0].nodes[0];
    let floor = add_face(topo, surface, &loops, (at, path.ball.up), false)?;
    carry_pcurves(topo, plan.floor, floor)?;
    new_faces.push(floor);

    let input = topo.solid(solid)?.clone();
    let mut faces = Vec::new();
    for face in topo.shell(input.outer_shell())?.faces().to_vec() {
        if face != plan.floor && face != path.wall.face {
            faces.push(copy_face(topo, face)?);
        }
    }
    faces.extend(new_faces);
    let outer = topo.add_shell(Shell::new(faces)?);
    let inner = crate::builder_utils::copy_shells(topo, input.inner_shells())?;
    let result = topo.add_solid(Solid::new(outer, inner));
    if !edges_paired(topo, result)? {
        return Err(failure("the shell does not close round the round"));
    }
    Ok(Some(result))
}
