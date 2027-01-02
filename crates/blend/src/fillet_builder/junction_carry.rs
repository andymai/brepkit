//! A walked round carried on to the plane wall of the round it meets.
//!
//! Two rounds meet at a corner of three faces whose third edge is left
//! sharp: round `A`, a walked band between the face `F` they share and a
//! wall `WA`, and round `B` between `F` and a plane wall `WB`. Where `WA`
//! leans in over `F` (the corner between them acute), `A`'s section at the
//! corner stops short of `WB`'s plane on `WA`: `A` reaches farther along
//! `WB` than `B`'s strip, and the two meet along a crease, `A` running on to
//! `WB` and notching it, `B` ending on `A`. Where `WA` leans out below `F`
//! instead, `A`'s contact on it may run past `WB`'s plane before the corner,
//! and `A` is cut back to the plane there. Where `B`, a straight round, then
//! reaches farther along the third edge than `A`, it is `B` that is run on
//! to the third edge, meets `WA` along a curve and notches it, and `A` that
//! ends on `B`; else the two meet as before.
//!
//! Where both walls are curved and both rounds walked, each is carried so
//! to the other's wall. The one that reaches farther along the third edge
//! notches the other's wall; where they reach it at one point they meet
//! along a crease from there, and neither is notched.
//!
//! This carries `A` on past its end through the sections the ball rolls
//! through there ([`Stripe::beyond`]), or back through its own, to the one
//! whose contact on `WA` lies on `WB`'s plane, on the third edge, which is solved for exactly, the
//! ball resting on each face along its normal there. The section does not
//! lie in the plane: the band runs on past the plane, its contacts ending at
//! that section, and `A` meets the plane along a curve across the band, the
//! notch `WB` takes. A round met
//! this way at both of its ends is carried on at both in one rebuild. The
//! crossing is then built on the trimmed faces
//! ([`crate::corner::apply_junction_crossings`]), at the corners carried on
//! here only. Where it is not built at every one of them, the fillet is made
//! again without the carry.

use std::collections::{HashMap, HashSet};

use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::traits::ParametricSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::vertex::VertexId;

use crate::BlendError;
use crate::builder_utils::PlaneAdapter;
use crate::corner::{find_equal_two_edge_miter_junctions, shared_and_walls};
use crate::fillet_plan::{CornerClassification, FilletPlan, VertexJunction};
use crate::section::CircSection;
use crate::stripe::{Stripe, StripeResult};
use crate::walker::interpolate_blend_surface;

use super::{band_side, contact_end_at, line_meets_surface, outward_plane, spine_ends_at};

/// A face as the ball rests on it: a plane, by its unit normal and offset,
/// or a curved surface; each with the side of it the ball's centre is on
/// (`1.0` along its normal, `-1.0` against it).
enum Rest<'a> {
    Plane { normal: Vec3, level: f64, side: f64 },
    Surface { surface: &'a FaceSurface, side: f64 },
}

impl<'a> Rest<'a> {
    /// The face's surface as a section of the walk rests on it: the side
    /// read from the section's centre and its contact on the face.
    fn of(
        surface: &'a FaceSurface,
        contact: Point3,
        uv: (f64, f64),
        centre: Point3,
    ) -> Option<Self> {
        let toward = centre - contact;
        if let FaceSurface::Plane { normal, d } = surface {
            let length = normal.length();
            if length <= 0.0 {
                return None;
            }
            let unit = *normal * (1.0 / length);
            let along = toward.dot(unit);
            if along == 0.0 {
                return None;
            }
            return Some(Self::Plane {
                normal: unit,
                level: d / length,
                side: along.signum(),
            });
        }
        let along = toward.dot(surface.normal(uv.0, uv.1));
        if along == 0.0 || !along.is_finite() {
            return None;
        }
        Some(Self::Surface {
            surface,
            side: along.signum(),
        })
    }

    /// For a curved face, the contact at parameters `uv` and the centre of
    /// the ball of `radius` resting there.
    fn ball_at(&self, uv: (f64, f64), radius: f64) -> Option<(Point3, Point3)> {
        let Self::Surface { surface, side } = self else {
            return None;
        };
        let contact = surface.evaluate(uv.0, uv.1)?;
        let normal = surface.normal(uv.0, uv.1).normalize().ok()?;
        Some((contact, contact + normal * (side * radius)))
    }

    /// For a plane, how far `centre` lies from where a ball of `radius`
    /// resting on it has its centre, and the ball's contact on it.
    fn plane_reach(&self, centre: Point3, radius: f64) -> Option<(f64, Point3)> {
        let Self::Plane {
            normal,
            level,
            side,
        } = self
        else {
            return None;
        };
        let off = normal.dot(to_vec(centre)) - level;
        Some((off - side * radius, centre - *normal * off))
    }
}

/// The wall of the round met, which the carried round ends on: a plane by
/// its outward normal and level, or a curved surface with the sign of its
/// outward side along its normal.
enum Wall<'a> {
    Plane(Vec3, f64),
    Curved(&'a FaceSurface, f64),
}

impl<'a> Wall<'a> {
    fn of(topo: &'a Topology, face: FaceId) -> Result<Self, BlendError> {
        if let Some((normal, level)) = outward_plane(topo, face)? {
            return Ok(Self::Plane(normal, level));
        }
        let face = topo.face(face)?;
        let outward = if face.is_reversed() { -1.0 } else { 1.0 };
        Ok(Self::Curved(face.surface(), outward))
    }

    /// How far `point` stands out from the wall.
    fn offset(&self, point: Point3) -> Option<f64> {
        match self {
            Self::Plane(normal, level) => Some(normal.dot(to_vec(point)) - level),
            Self::Curved(surface, outward) => {
                let (u, v) = surface.project_point(point)?;
                let normal = surface.normal(u, v).normalize().ok()?;
                Some(outward * (point - surface.evaluate(u, v)?).dot(normal))
            }
        }
    }
}

fn to_vec(p: Point3) -> Vec3 {
    Vec3::new(p.x(), p.y(), p.z())
}

/// The ball of `radius` resting on `f` and `wall` whose contact on `wall`
/// lies on `to`: its centre and its contacts on `f` and on
/// `wall`, each with its parameters on a curved face (none on a plane).
/// Solved by Newton on the parameters of its contacts on the curved faces,
/// from `seed_f` and `seed_w`, the ball resting on each face along its
/// normal there. `None` where both faces are planes, or the solve does not
/// settle within a radius of where it starts.
#[allow(clippy::too_many_lines)]
fn ball_on_wall(
    f: &Rest<'_>,
    wall: &Rest<'_>,
    radius: f64,
    to: &Wall<'_>,
    (seed_f, seed_w): ((f64, f64), (f64, f64)),
) -> Option<(Point3, Foot, Foot)> {
    // The unknowns: the parameters of the contact on each curved face.
    let curved = [
        matches!(f, Rest::Surface { .. }),
        matches!(wall, Rest::Surface { .. }),
    ];
    let unknowns = 2 * curved.iter().filter(|&&c| c).count();
    if unknowns == 0 {
        return None;
    }
    let mut x = Vec::with_capacity(4);
    if curved[0] {
        x.extend([seed_f.0, seed_f.1]);
    }
    if curved[1] {
        x.extend([seed_w.0, seed_w.1]);
    }
    // The ball for parameters `x`: its centre, then its contacts on `f` and
    // on `wall`, each with its parameters.
    let ball = |x: &[f64]| -> Option<(Point3, Foot, Foot, Vec<f64>)> {
        let mut rest = x;
        let mut take = |on: bool| -> Option<(f64, f64)> {
            if !on {
                return None;
            }
            let (&u, &v) = (rest.first()?, rest.get(1)?);
            rest = &rest[2..];
            Some((u, v))
        };
        let uv_f = take(curved[0]);
        let uv_w = take(curved[1]);
        let on_f = uv_f.and_then(|uv| f.ball_at(uv, radius));
        let on_w = uv_w.and_then(|uv| wall.ball_at(uv, radius));
        let (centre, residual) = match (on_f, on_w) {
            (Some((_, cf)), Some((_, cw))) => {
                let gap = cf - cw;
                (cf, vec![gap.x(), gap.y(), gap.z()])
            }
            (Some((_, cf)), None) => (cf, vec![wall.plane_reach(cf, radius)?.0]),
            (None, Some((_, cw))) => (cw, vec![f.plane_reach(cw, radius)?.0]),
            (None, None) => return None,
        };
        let contact_f = match on_f {
            Some((p, _)) => p,
            None => f.plane_reach(centre, radius)?.1,
        };
        let contact_w = match on_w {
            Some((p, _)) => p,
            None => wall.plane_reach(centre, radius)?.1,
        };
        let mut residual = residual;
        residual.push(to.offset(contact_w)?);
        let nan = (f64::NAN, f64::NAN);
        Some((
            centre,
            (uv_f.unwrap_or(nan), contact_f),
            (uv_w.unwrap_or(nan), contact_w),
            residual,
        ))
    };
    // A curved wall's offset is read by projection.
    let fine = match to {
        Wall::Plane(..) => 1e-12,
        Wall::Curved(..) => 1e-10,
    };
    let tol = fine * radius.max(1.0);
    let (start, ..) = ball(&x)?;
    for _ in 0..60 {
        let (centre, on_f, on_w, g) = ball(&x)?;
        if (centre - start).length() > radius {
            return None;
        }
        if g.iter().all(|r| r.abs() <= tol) {
            return Some((centre, on_f, on_w));
        }
        // As many rows as unknowns: two for one curved face (its ball's
        // reach to the plane face, its contact's to the plane), four for two
        // (the gap between their centres, the contact's reach).
        if g.len() != unknowns {
            return None;
        }
        let mut system = vec![vec![0.0; unknowns + 1]; unknowns];
        for k in 0..unknowns {
            let h = 1e-7 * x[k].abs().max(1.0);
            let mut moved = x.clone();
            moved[k] += h;
            let (.., gp) = ball(&moved)?;
            for (row, line) in system.iter_mut().enumerate() {
                line[k] = (gp[row] - g[row]) / h;
            }
        }
        for (row, line) in system.iter_mut().enumerate() {
            line[unknowns] = -g[row];
        }
        let step = solve(system)?;
        for (xk, dk) in x.iter_mut().zip(step) {
            *xk += dk;
        }
    }
    None
}

/// The solution of the square system whose augmented rows are `m`, by
/// elimination with partial pivoting; `None` when it is singular.
fn solve(mut m: Vec<Vec<f64>>) -> Option<Vec<f64>> {
    let n = m.len();
    let scale = m
        .iter()
        .flat_map(|row| row[..n].iter())
        .fold(0.0_f64, |a, x| a.max(x.abs()));
    if scale <= 0.0 || !scale.is_finite() {
        return None;
    }
    for col in 0..n {
        let pivot = (col..n).max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))?;
        if m[pivot][col].abs() <= 1e-14 * scale {
            return None;
        }
        m.swap(col, pivot);
        for row in col + 1..n {
            let factor = m[row][col] / m[col][col];
            for k in col..=n {
                m[row][k] -= factor * m[col][k];
            }
        }
    }
    let mut out = vec![0.0; n];
    for row in (0..n).rev() {
        let tail: f64 = (row + 1..n).map(|k| m[row][k] * out[k]).sum();
        out[row] = (m[row][n] - tail) / m[row][row];
    }
    Some(out)
}

/// A surface point: its parameters (none on a plane) and the point.
type Foot = ((f64, f64), Point3);

/// The walk's parameters at `point` on a plane the ball rests on, read off
/// `known`, the contacts of three of its sections there, with the ball's
/// centre `ball` over the first. Contacts in line, as a straight round's
/// are, span no frame; the walk's own is then read from the plane, as it
/// faces the ball, where it gives the contacts their parameters.
pub(super) fn walk_plane_uv(
    known: &[(Point3, (f64, f64))],
    ball: Point3,
    point: Point3,
) -> Option<(f64, f64)> {
    if let Some(uv) = plane_uv(known, point) {
        return Some(uv);
    }
    let (first, _) = known.first()?;
    let normal = (ball - *first).normalize().ok()?;
    let frame = PlaneAdapter::from_normal_and_d(normal, normal.dot(to_vec(*first)));
    let near = 1e-6 * (ball - *first).length().max(1.0);
    known
        .iter()
        .all(|&(p, (u, v))| {
            let (fu, fv) = frame.project_point(p);
            (fu - u).hypot(fv - v) <= near
        })
        .then(|| frame.project_point(point))
}

/// The parameters at `point` of the affine frame that carries each of
/// `known`'s three points to its parameters, in the plane they span.
fn plane_uv(known: &[(Point3, (f64, f64))], point: Point3) -> Option<(f64, f64)> {
    let [(p0, a0), (p1, a1), (p2, a2)] = known else {
        return None;
    };
    let (e1, e2) = (*p1 - *p0, *p2 - *p0);
    let g = [[e1.dot(e1), e1.dot(e2)], [e1.dot(e2), e2.dot(e2)]];
    let det = g[0][0] * g[1][1] - g[0][1] * g[1][0];
    if det.abs() <= 1e-12 * g[0][0].max(g[1][1]).powi(2).max(1e-300) {
        return None;
    }
    let w = point - *p0;
    let (b1, b2) = (w.dot(e1), w.dot(e2));
    let s = (b1 * g[1][1] - b2 * g[0][1]) / det;
    let t = (b2 * g[0][0] - b1 * g[1][0]) / det;
    Some((
        a0.0 + s * (a1.0 - a0.0) + t * (a2.0 - a0.0),
        a0.1 + s * (a1.1 - a0.1) + t * (a2.1 - a0.1),
    ))
}

/// A round's end carried on to a plane wall: which end (0 at the spine's
/// start), how many of its own sections at that end lie past the last (none
/// where it is carried on), the sections from there outwards to the last,
/// whose contact on its wall lies on the wall's plane, and the sections past
/// the last that the band runs on through, outwards, to one whose contacts
/// both lie past the plane.
struct EndCarry {
    end: usize,
    cut: usize,
    sections: Vec<CircSection>,
    on: Vec<CircSection>,
}

/// How `a`'s end at `junction` is carried on to the wall of `b`, the
/// round it meets there (see the module docs); `None` where it is not.
#[allow(clippy::too_many_lines)]
fn end_carry(
    topo: &Topology,
    junction: &VertexJunction,
    a: &Stripe,
    b: &Stripe,
) -> Result<Option<EndCarry>, BlendError> {
    if !matches!(a.surface, FaceSurface::Nurbs(_)) {
        return Ok(None);
    }
    let Some((f, wa, wb)) = shared_and_walls(a, b) else {
        return Ok(None);
    };
    let to = Wall::of(topo, wb)?;
    let vertex = topo.vertex(junction.vertex)?.point();
    let end = usize::from(spine_ends_at(topo, a, vertex)?);
    let Some(section) = (if end == 1 {
        a.sections.last()
    } else {
        a.sections.first()
    }) else {
        return Ok(None);
    };
    let f_first = a.face1 == f;
    let on_f = |s: &CircSection| {
        if f_first {
            (s.p1, s.uv1)
        } else {
            (s.p2, s.uv2)
        }
    };
    let on_wall = |s: &CircSection| {
        if f_first {
            (s.p2, s.uv2)
        } else {
            (s.p1, s.uv1)
        }
    };
    let offset = |p: Point3| to.offset(p).unwrap_or(f64::NAN);
    let tol = 1e-7 * section.radius.max(1.0);
    let at_end = offset(on_wall(section).0);
    if at_end.is_nan() || at_end.abs() <= 1e-3 * tol {
        return Ok(None);
    }
    // The round's sections outwards, its own and then those past its end,
    // and the first after the last whose contact on the wall is short of the
    // plane.
    let own = a.sections.len();
    let past: Vec<&CircSection> = if end == 1 {
        a.sections.iter().chain(&a.beyond[end]).collect()
    } else {
        a.sections.iter().rev().chain(&a.beyond[end]).collect()
    };
    let short = |s: &&CircSection| offset(on_wall(s).0) < 0.0;
    let k = if short(&section) {
        past[own..].iter().position(|s| !short(s)).map(|k| own + k)
    } else {
        past[..own].iter().rposition(short).map(|k| k + 1)
    };
    // A round that runs along the plane's far side for most of its length
    // does not end on it.
    let Some(k) = k.filter(|&k| 2 * k > own) else {
        return Ok(None);
    };
    // The solve starts from the nearer of the two sections about the plane:
    // a round's own stand well over a radius apart.
    let gap = |s: &CircSection| offset(on_wall(s).0).abs();
    let near = if gap(past[k]) < gap(past[k - 1]) {
        past[k]
    } else {
        past[k - 1]
    };
    let (fs, ws) = (topo.face(f)?.surface(), topo.face(wa)?.surface());
    let (Some(rest_f), Some(rest_w)) = (
        Rest::of(fs, on_f(near).0, on_f(near).1, near.center),
        Rest::of(ws, on_wall(near).0, on_wall(near).1, near.center),
    ) else {
        return Ok(None);
    };
    let Some((centre, (uv_f, p_f), (uv_w, p_w))) = ball_on_wall(
        &rest_f,
        &rest_w,
        section.radius,
        &to,
        (on_f(near).1, on_wall(near).1),
    ) else {
        return Ok(None);
    };
    // A plane has no parameters of its own: the walk's are an affine frame
    // on it, read off three sections spread over those before, outwards.
    let outward = &past[..k];
    let spread = [0, outward.len() / 2, outward.len().saturating_sub(1)];
    let from_sections = |side_f: bool, point: Point3, uv: (f64, f64)| {
        if !uv.0.is_nan() {
            return Some(uv);
        }
        let known: Vec<(Point3, (f64, f64))> = spread
            .iter()
            .filter_map(|&i| outward.get(i))
            .map(|s| if side_f { on_f(s) } else { on_wall(s) })
            .collect();
        walk_plane_uv(&known, outward.first()?.center, point)
    };
    let (Some(uv_f), Some(uv_w)) = (
        from_sections(true, p_f, uv_f),
        from_sections(false, p_w, uv_w),
    ) else {
        return Ok(None);
    };
    let (p1, p2, uv1, uv2) = if f_first {
        (p_f, p_w, uv_f, uv_w)
    } else {
        (p_w, p_f, uv_w, uv_f)
    };
    let last = CircSection {
        p1,
        p2,
        center: centre,
        radius: section.radius,
        uv1,
        uv2,
        t: section.t,
    };
    // The band runs on past the plane, so that it meets the plane all the
    // way across, from the last section's contact on the wall to where its
    // side on `F` crosses the plane: the crease with the other round and the
    // wall's notch lie inside it. The contacts end at the last section.
    // Sections nearer the last than a tenth of the radius are passed over.
    let mut on = Vec::new();
    for s in &past[k..] {
        if (s.center - last.center).length() <= 0.1 * last.radius {
            continue;
        }
        on.push((*s).clone());
        if offset(on_f(s).0) > tol && offset(on_wall(s).0) > tol {
            break;
        }
    }
    if !on
        .last()
        .is_some_and(|s| offset(on_f(s).0) > tol && offset(on_wall(s).0) > tol)
    {
        return Ok(None);
    }
    // Nor do they lie just before it: a fit through two sections nearly one
    // misses both.
    let before = past[..k]
        .iter()
        .rposition(|s| (s.center - last.center).length() > 0.1 * last.radius)
        .map_or(0, |i| i + 1);
    let kept = before.min(own);
    let mut sections: Vec<CircSection> = past[kept..before].iter().map(|&s| s.clone()).collect();
    sections.push(last);
    Ok(Some(EndCarry {
        end,
        cut: own - kept,
        sections,
        on,
    }))
}

/// Where `b`, a straight round meeting the walked round `a` at `junction`,
/// reaches farther along the third edge than `a` carried to it does: `b`'s
/// end, and how far along its spine to the section whose contact on its
/// plane wall lies on `a`'s wall, on the third edge. `b` is then the round
/// that runs on, and notches `a`'s wall, and `a` ends on it. Where `a`
/// reaches farther and `b` ends past `a`'s wall, `b` is run back to it.
fn straight_run_on(
    topo: &Topology,
    junction: &VertexJunction,
    a: &Stripe,
    b: &Stripe,
    carry: &EndCarry,
) -> Result<Option<(usize, Vec3)>, BlendError> {
    let (FaceSurface::Cylinder(cylinder), [_, _]) = (&b.surface, b.sections.as_slice()) else {
        return Ok(None);
    };
    let Some((f, wa, _)) = shared_and_walls(a, b) else {
        return Ok(None);
    };
    let Some(reached) = carry.sections.last() else {
        return Ok(None);
    };
    let vertex = topo.vertex(junction.vertex)?.point();
    let end = usize::from(spine_ends_at(topo, b, vertex)?);
    let section = &b.sections[end];
    let from = if b.face1 == f { section.p2 } else { section.p1 };
    let on_a = if a.face1 == f { reached.p2 } else { reached.p1 };
    let wall = topo.face(wa)?.surface();
    let tol = 1e-7 * section.radius.max(1.0);
    let axis = cylinder.axis();
    let Some(along) = line_meets_surface(wall, from, axis, 0.0, tol) else {
        return Ok(None);
    };
    let run = axis * along;
    let deeper = (from + run - vertex).length() > (on_a - vertex).length() + tol;
    // Where it does not reach farther it still ends on the wall, run on or
    // back to it: short of it the round it ends on does not meet it, and a
    // contact ending a hair past an edge can neither split it nor leave it
    // whole. Far past the wall it is cut where the two meet.
    let back = run.dot(b.sections[1 - end].center - section.center) > 0.0;
    let most = if back && !deeper { 0.1 } else { 1.0 };
    Ok((run.length() <= most * section.radius).then_some((end, run)))
}

/// `b`, a straight round, with its end `end` moved by `run` along its spine:
/// its last section, and its contacts there.
fn run_on_stripe(b: &Stripe, end: usize, run: Vec3) -> Result<Stripe, BlendError> {
    let mut moved = b.clone();
    let section = &mut moved.sections[end];
    let ends = [section.p1, section.p2];
    section.p1 = section.p1 + run;
    section.p2 = section.p2 + run;
    section.center = section.center + run;
    for (contact, at) in [&mut moved.contact1, &mut moved.contact2]
        .into_iter()
        .zip(ends)
    {
        let (t0, t1) = contact.domain();
        let (near, at_end) = contact_end_at(contact, at);
        let points = if at_end {
            vec![contact.evaluate(t0), near + run]
        } else {
            vec![near + run, contact.evaluate(t1)]
        };
        *contact = NurbsCurve::new(1, vec![t0, t0, t1, t1], points, vec![1.0, 1.0])?;
    }
    Ok(moved)
}

/// A stripe's ends carried on, the corners they meet, and whether no end is
/// carried on from two corners.
type StripeEnds = ([Option<EndCarry>; 2], Vec<VertexId>, bool);

/// `a` rebuilt through its sections and those its ends are carried on
/// through, each end's sections past its last among them, its contacts cut
/// at each carried end's last section; `None` where a contact misses it.
fn carried_stripe(a: &Stripe, ends: &[Option<EndCarry>; 2]) -> Result<Option<Stripe>, BlendError> {
    let mut sections = Vec::with_capacity(a.sections.len() + 16);
    if let Some(carry) = &ends[0] {
        sections.extend(carry.sections.iter().rev().cloned());
    }
    let cut_at = |end: usize| ends[end].as_ref().map_or(0, |carry| carry.cut);
    let kept = cut_at(0)..a.sections.len().saturating_sub(cut_at(1));
    let Some(own) = a.sections.get(kept).filter(|own| own.len() >= 2) else {
        return Ok(None);
    };
    sections.extend(own.iter().cloned());
    if let Some(carry) = &ends[1] {
        sections.extend(carry.sections.iter().cloned());
    }
    let mut through = Vec::with_capacity(sections.len() + 8);
    if let Some(carry) = &ends[0] {
        through.extend(carry.on.iter().rev().cloned());
    }
    through.extend(sections.iter().cloned());
    if let Some(carry) = &ends[1] {
        through.extend(carry.on.iter().cloned());
    }
    let Ok(surface) = interpolate_blend_surface(&through) else {
        return Ok(None);
    };
    let radius = sections.first().map_or(1.0, |s| s.radius);
    let tol = 1e-7 * radius.max(1.0);
    // The band's side `row` cut at each carried end's last section, where
    // `at` reads that section's contact on this side.
    let cut = |row: usize, at: fn(&CircSection) -> Point3| -> Result<Option<_>, BlendError> {
        let mut side = band_side(&surface, row)?;
        for (end, carry) in ends.iter().enumerate().rev() {
            let Some(last) = carry.as_ref().and_then(|c| c.sections.last()) else {
                continue;
            };
            let found =
                brepkit_math::nurbs::projection::project_point_to_curve(&side, at(last), 1e-12)?;
            if found.distance > tol {
                return Ok(None);
            }
            let (low, high) = brepkit_math::nurbs::knot_ops::curve_split(&side, found.parameter)?;
            side = if end == 0 { high } else { low };
        }
        Ok(Some(side))
    };
    let rows = surface.control_points().len();
    let (Some(contact1), Some(contact2)) = (cut(0, |s| s.p1)?, cut(rows - 1, |s| s.p2)?) else {
        return Ok(None);
    };
    let mut carried = a.clone();
    carried.contact1 = contact1;
    carried.contact2 = contact2;
    carried.sections = sections;
    carried.surface = FaceSurface::Nurbs(surface);
    Ok(Some(carried))
}

/// Carry each walked round meeting a round along a plane wall at a corner,
/// or another walked one along a curved wall, short of that wall or past it,
/// on or back to it (see the module docs). Returns the corners carried on. A corner where
/// either round could be carried on to the other's wall, a round whose
/// ball never reaches the wall, or whose last section cannot be solved, is
/// left as it was.
pub(super) fn carry_walked_rounds_to_junction_walls(
    topo: &Topology,
    plan: &FilletPlan,
    stripe_results: &mut [StripeResult],
) -> Result<HashSet<VertexId>, BlendError> {
    let mut ends: HashMap<usize, StripeEnds> = HashMap::new();
    let mut runs: Vec<(VertexId, usize, usize, Vec3)> = Vec::new();
    // A mitre takes a corner whose walls stand square to the face.
    let mitred: HashSet<VertexId> = find_equal_two_edge_miter_junctions(topo, plan)
        .into_iter()
        .map(|mitre| mitre.vertex)
        .collect();
    for junction in &plan.junctions {
        if mitred.contains(&junction.vertex)
            || junction.classification != CornerClassification::Junction
            || junction.unselected_sharp_edges.len() != 1
            || junction.face_fan.len() != 3
        {
            continue;
        }
        let indices: Vec<usize> = junction
            .incident_contours
            .iter()
            .filter_map(|&c| {
                let contour = plan.contours.get(c)?;
                stripe_results
                    .iter()
                    .position(|r| r.stripe.spine_edges() == contour.spine.edges())
            })
            .collect();
        let &[i, j] = indices.as_slice() else {
            continue;
        };
        let mut found = Vec::with_capacity(2);
        for (ia, ib) in [(i, j), (j, i)] {
            let (a, b) = (&stripe_results[ia].stripe, &stripe_results[ib].stripe);
            if let Some(carry) = end_carry(topo, junction, a, b)? {
                let plane = match shared_and_walls(a, b) {
                    Some((_, _, wall)) => outward_plane(topo, wall)?.is_some(),
                    None => false,
                };
                found.push((ia, ib, carry, plane));
            }
        }
        // One round carried on to a plane wall, or two walked ones each to
        // the other's curved wall.
        if found.iter().any(|&(.., plane)| plane) {
            found.retain(|&(.., plane)| plane);
            if found.len() != 1 {
                continue;
            }
        } else if found.len() != 2 {
            continue;
        }
        if let [(ia, ib, carry, true)] = found.as_slice()
            && let Some((end, run)) = straight_run_on(
                topo,
                junction,
                &stripe_results[*ia].stripe,
                &stripe_results[*ib].stripe,
                carry,
            )?
        {
            runs.push((junction.vertex, *ib, end, run));
        }
        for (ia, _, carry, _) in found {
            let entry = ends
                .entry(ia)
                .or_insert_with(|| ([None, None], Vec::new(), true));
            let end = carry.end;
            if entry.0[end].is_some() {
                entry.2 = false;
            }
            entry.0[end] = Some(carry);
            entry.1.push(junction.vertex);
        }
    }
    let mut carried = HashSet::new();
    for (index, (stripe_ends, vertices, single)) in ends {
        if !single {
            continue;
        }
        let Some(stripe) = carried_stripe(&stripe_results[index].stripe, &stripe_ends)? else {
            continue;
        };
        log::debug!(
            "junctions {vertices:?}: walked round carried on to the wall of the round it meets"
        );
        stripe_results[index].stripe = stripe;
        carried.extend(vertices);
    }
    for (vertex, index, end, run) in runs {
        if carried.contains(&vertex) {
            stripe_results[index].stripe = run_on_stripe(&stripe_results[index].stripe, end, run)?;
        }
    }
    Ok(carried)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::spine::Spine;
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use brepkit_math::vec::{Point2, Vec2};
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::test_utils::make_unit_cube_manifold;
    use brepkit_topology::vertex::Vertex;

    /// The section at height `z` of a ball of radius 1 rolling along `z`
    /// between the planes `x = 0` and `y = 0`.
    fn section(z: f64) -> CircSection {
        CircSection {
            p1: Point3::new(0.0, 1.0, z),
            p2: Point3::new(1.0, 0.0, z),
            center: Point3::new(1.0, 1.0, z),
            radius: 1.0,
            uv1: (1.0, z),
            uv2: (1.0, z),
            t: z,
        }
    }

    fn line(from: Point3, to: Point3) -> NurbsCurve {
        NurbsCurve::new(1, vec![0.0, 0.0, 1.0, 1.0], vec![from, to], vec![1.0, 1.0]).unwrap()
    }

    /// A round carried on at both of its ends is rebuilt once, through its
    /// own sections and both ends' carried ones, and runs on past each end's
    /// last section through that end's run-on sections, its contacts ending
    /// at both last sections.
    #[test]
    fn a_round_carried_on_at_both_ends_is_rebuilt_once() {
        let mut topo = Topology::new();
        let a = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let b = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 4.0), 1e-7));
        let edge = topo.add_edge(Edge::new(a, b, EdgeCurve::Line));
        let spine = Spine::from_single_edge(&topo, edge).unwrap();
        let cube = make_unit_cube_manifold(&mut topo);
        let shell = topo.solid(cube).unwrap().outer_shell();
        let face = topo.shell(shell).unwrap().faces()[0];
        let pcurve =
            Curve2D::Line(Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap());
        let stripe = Stripe {
            spine,
            surface: FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
            pcurve1: pcurve.clone(),
            pcurve2: pcurve,
            contact1: line(section(0.0).p1, section(4.0).p1),
            contact2: line(section(0.0).p2, section(4.0).p2),
            face1: face,
            face2: face,
            sections: (0..=8).map(|k| section(f64::from(k) * 0.5)).collect(),
            beyond: [Vec::new(), Vec::new()],
        };
        let ends = [
            Some(EndCarry {
                end: 0,
                cut: 0,
                sections: vec![section(-0.4), section(-0.7)],
                on: vec![section(-1.0), section(-1.4)],
            }),
            Some(EndCarry {
                end: 1,
                cut: 0,
                sections: vec![section(4.3), section(4.6)],
                on: vec![section(5.0)],
            }),
        ];
        let carried = carried_stripe(&stripe, &ends).unwrap().unwrap();
        // Its sections run from one end's last section to the other's.
        let heights: Vec<f64> = carried.sections.iter().map(|s| s.center.z()).collect();
        assert_eq!(heights.len(), 13);
        assert!((heights[0] + 0.7).abs() < 1e-12 && (heights[12] - 4.6).abs() < 1e-12);
        // The band passes through every section, the run-on ones at both
        // ends among them.
        for z in [-1.4, -1.0, -0.7, -0.4, 0.0, 2.0, 4.0, 4.3, 4.6, 5.0] {
            let s = section(z);
            for p in [s.p1, s.p2] {
                let (u, v) = carried.surface.project_point(p).unwrap();
                let gap = (carried.surface.evaluate(u, v).unwrap() - p).length();
                assert!(gap < 1e-6, "band misses {p:?} by {gap}");
            }
        }
        // Each contact ends at both ends' last sections.
        for (contact, at) in [
            (&carried.contact1, section(-0.7).p1),
            (&carried.contact1, section(4.6).p1),
            (&carried.contact2, section(-0.7).p2),
            (&carried.contact2, section(4.6).p2),
        ] {
            let (t0, t1) = contact.domain();
            let near = (contact.evaluate(t0) - at)
                .length()
                .min((contact.evaluate(t1) - at).length());
            assert!(near < 1e-6, "contact ends {near} from {at:?}");
        }
    }
}
