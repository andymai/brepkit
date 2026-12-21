//! A walked round carried on to the plane wall of the round it meets.
//!
//! Two rounds meet at a corner of three faces whose third edge is left
//! sharp: round `A`, a walked band between the face `F` they share and a
//! wall `WA`, and round `B` between `F` and a plane wall `WB`. Where `WA`
//! leans in over `F` (the corner between them acute), `A`'s section at the
//! corner stops short of `WB`'s plane on `WA`: `A` reaches farther along
//! `WB` than `B`'s strip, and the two meet along a crease, `A` running on to
//! `WB` and notching it, `B` ending on `A`.
//!
//! This carries `A` on past its end through the sections the ball rolls
//! through there ([`Stripe::beyond`]) up to the one whose contact on `WA`
//! lies on `WB`'s plane, on the third edge, which is solved for exactly, the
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

use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::FaceSurface;
use brepkit_topology::vertex::VertexId;

use crate::BlendError;
use crate::corner::shared_and_walls;
use crate::fillet_plan::{CornerClassification, FilletPlan, VertexJunction};
use crate::section::CircSection;
use crate::stripe::{Stripe, StripeResult};
use crate::walker::interpolate_blend_surface;

use super::{band_side, outward_plane, spine_ends_at};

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

fn to_vec(p: Point3) -> Vec3 {
    Vec3::new(p.x(), p.y(), p.z())
}

/// The ball of `radius` resting on `f` and `wall` whose contact on `wall`
/// lies on the plane `(n, level)`: its centre and its contacts on `f` and on
/// `wall`, each with its parameters on a curved face (none on a plane).
/// Solved by Newton on the parameters of its contacts on the curved faces,
/// from `seed_f` and `seed_w`, the ball resting on each face along its
/// normal there. `None` where both faces are planes, or the solve does not
/// settle within a radius of where it starts.
#[allow(clippy::too_many_lines)]
fn ball_on_plane(
    f: &Rest<'_>,
    wall: &Rest<'_>,
    radius: f64,
    (n, level): (Vec3, f64),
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
        residual.push(n.dot(to_vec(contact_w)) - level);
        let nan = (f64::NAN, f64::NAN);
        Some((
            centre,
            (uv_f.unwrap_or(nan), contact_f),
            (uv_w.unwrap_or(nan), contact_w),
            residual,
        ))
    };
    let tol = 1e-12 * radius.max(1.0);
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

/// The parameters at `point` of the affine frame that carries each of
/// `known`'s three points to its parameters, in the plane they span.
pub(super) fn plane_uv(known: &[(Point3, (f64, f64))], point: Point3) -> Option<(f64, f64)> {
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
/// start), the sections from its end outwards to the last, whose contact on
/// its wall lies on the wall's plane, and the sections past the last that
/// the band runs on through, outwards, to one whose contacts both lie past
/// the plane.
struct EndCarry {
    end: usize,
    sections: Vec<CircSection>,
    on: Vec<CircSection>,
}

/// How `a`'s end at `junction` is carried on to the plane wall of `b`, the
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
    let Some(plane) = outward_plane(topo, wb)? else {
        return Ok(None);
    };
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
    let offset = |p: Point3| plane.0.dot(to_vec(p)) - plane.1;
    let tol = 1e-7 * section.radius.max(1.0);
    if offset(on_wall(section).0) >= -tol {
        return Ok(None);
    }
    let past = &a.beyond[end];
    let Some(k) = past.iter().position(|s| offset(on_wall(s).0) >= 0.0) else {
        return Ok(None);
    };
    let before = if k == 0 { section } else { &past[k - 1] };
    let (fs, ws) = (topo.face(f)?.surface(), topo.face(wa)?.surface());
    let (Some(rest_f), Some(rest_w)) = (
        Rest::of(fs, on_f(before).0, on_f(before).1, before.center),
        Rest::of(ws, on_wall(before).0, on_wall(before).1, before.center),
    ) else {
        return Ok(None);
    };
    let Some((centre, (uv_f, p_f), (uv_w, p_w))) = ball_on_plane(
        &rest_f,
        &rest_w,
        section.radius,
        plane,
        (on_f(before).1, on_wall(before).1),
    ) else {
        return Ok(None);
    };
    // A plane has no parameters of its own: the walk's are an affine frame
    // on it, read off three sections spread over those before, outwards.
    let outward: Vec<&CircSection> = if end == 1 {
        a.sections.iter().chain(past[..k].iter()).collect()
    } else {
        a.sections.iter().rev().chain(past[..k].iter()).collect()
    };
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
        plane_uv(&known, point)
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
        on.push(s.clone());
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
    let mut sections: Vec<CircSection> = past[..k].to_vec();
    sections.push(last);
    Ok(Some(EndCarry { end, sections, on }))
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
    sections.extend(a.sections.iter().cloned());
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
/// short of that wall, on to it (see the module docs), the stripes in
/// `skip` left as they are. Returns the corners carried on. A corner where
/// either round could be carried on to the other's wall, a round whose
/// ball never reaches the wall, or whose last section cannot be solved, is
/// left as it was.
pub(super) fn carry_walked_rounds_to_junction_walls(
    topo: &Topology,
    plan: &FilletPlan,
    stripe_results: &mut [StripeResult],
    skip: &HashSet<usize>,
) -> Result<HashSet<VertexId>, BlendError> {
    let mut ends: HashMap<usize, StripeEnds> = HashMap::new();
    for junction in &plan.junctions {
        if junction.classification != CornerClassification::Junction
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
            if skip.contains(&ia) {
                continue;
            }
            let (a, b) = (&stripe_results[ia].stripe, &stripe_results[ib].stripe);
            if let Some(carry) = end_carry(topo, junction, a, b)? {
                found.push((ia, carry));
            }
        }
        if found.len() != 1 {
            continue;
        }
        let Some((ia, carry)) = found.pop() else {
            continue;
        };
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
    Ok(carried)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::spine::Spine;
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use brepkit_math::nurbs::curve::NurbsCurve;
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
                sections: vec![section(-0.4), section(-0.7)],
                on: vec![section(-1.0), section(-1.4)],
            }),
            Some(EndCarry {
                end: 1,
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
