//! Two rounds handing the ball over where their walls meet tangentially.
//!
//! Two rounds meet at a corner of three faces, smoothly: round `A` between
//! the face `F` they share and a wall `WA`, round `B` between `F` and a wall
//! `WB`, the spines running on into each other without a kink and the edge
//! `E` between `WA` and `WB` (the corner's third edge, left as it is) one
//! along which the walls are tangent. The ball rolls on from `A` to `B`
//! without a crease, its contact on the walls crossing `E` from `WA` to
//! `WB`; but unless `E` lies in the corner's cross-section plane, it crosses
//! there off the corner's section. Each round walked alone to the corner
//! then ends on a different section, one of them with its wall contact past
//! `E`, on its wall's surface carried on beyond the face (a B-spline wall's
//! extension), and the two cannot be trimmed together.
//!
//! This moves the rounds' common end to the section through the crossing:
//! the ball resting on `F` and on `E`, tangent to both walls there. The
//! round reaching past it is cut back to it, and the other carried on to it
//! through the sections it rolls through past its end ([`Stripe::beyond`]).
//! Both then end on that one section, and the builder shares it between
//! them as it does any two rounds meeting tangentially. A round between two
//! planes keeps its exact cylinder: its end section moves along the
//! cylinder, and its contacts stay straight.
//!
//! Walls meeting at a slight kink (a drawn outline's pieces turning up to 2
//! degrees, the spines turning with them) are handed over the same way when
//! the builder asks (`FilletBuilder::hand_over_at_kinks`, or its own second
//! try where the fillet is not made whole otherwise): the common section's
//! ball touches the edge with its centre along the walls' mean normal, and
//! both rounds may run past it, each then cut back to it.

use std::cell::Cell;

use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::face::{FaceId, FaceSurface};

use crate::BlendError;
use crate::corner::shared_and_walls;
use crate::fillet_plan::{CornerClassification, FilletPlan};
use crate::section::CircSection;
use crate::stripe::{Stripe, StripeResult};
use crate::walker::interpolate_blend_surface;

use super::junction_carry::walk_plane_uv;
use super::{band_side, outward_plane, spine_ends_at};

thread_local! {
    /// Whether rounds are bridged in even steps, see [`with_even_bridges`].
    static EVENLY: Cell<bool> = const { Cell::new(false) };
}

/// Runs `build` with each round bridged to its hand-over at a kink in even
/// steps.
///
/// Its centre goes straight on to the common section's. Such a round leaves its ball by more, but its outline holds at some kinks of a fraction
/// of a degree where one kept to its ball crosses itself.
pub fn with_even_bridges<T>(build: impl FnOnce() -> T) -> T {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            EVENLY.set(self.0);
        }
    }
    let _back = Back(EVENLY.replace(true));
    build()
}

/// Walls whose normals differ by less than this along their common edge
/// meet tangentially there.
const TANGENT_COS: f64 = 1.0 - 1e-6;

/// How far the section two exact cylinders are slid to may stand off them.
const SECTION_OFF: f64 = 1e-8;

/// The cosine of the largest kink between two walls the rounds along them
/// hand over at when asked (`kink_degrees`): at a kink the rounds' common
/// section takes its ball's centre along the walls' mean normal, the ball
/// standing off each wall by `r (1 - cos(kink / 2))` (3e-3 at a 0.85 degree
/// kink and r = 100) and touching both on the edge.
fn kink_cos(kink_degrees: f64) -> f64 {
    if kink_degrees > 0.0 {
        kink_degrees.to_radians().cos()
    } else {
        TANGENT_COS
    }
}

/// How far off the walls' crossing, in radii, rounds along walls tangent
/// within [`TANGENT_COS`] may both end and be moved on to it.
const HAIR: f64 = 2e-3;

/// Rounds whose end sections stand no farther apart than this end together.
const TOGETHER: f64 = 1e-7;

/// How many radii out along the edge the crossing is looked for: walls
/// leaving it at a shallow angle cross the ball's path far from the corner.
const REACH_RADII: f64 = 16.0;

/// The steps the search for the crossing takes out along the edge.
const MARCH_STEPS: usize = 256;

/// A point on a face's surface, its parameters there and the face's
/// outward unit normal.
type Foot = (Point3, (f64, f64), Vec3);

/// The ball resting on a wall at a point of an edge and on a face: its
/// contact on the edge, its centre, its contact on the face and the face's
/// parameters there.
type EdgeBall = (Point3, Point3, Point3, Uv);

/// The ball resting on two faces: its centre, and each contact with the
/// face's parameters there.
type FaceBall = (Point3, [(Point3, Uv); 2]);

/// The shortest of the steps graded from a bridge's to the walk's, as a
/// share of the walk's: a bridge of no length has none.
const MIN_GRADE: f64 = 1e-6;

/// A surface's parameters.
type Uv = (f64, f64);

/// A face's outward unit normal at the foot of `p` on its surface, the foot
/// and its parameters.
pub(super) fn foot(
    topo: &Topology,
    face_id: FaceId,
    p: Point3,
) -> Result<Option<Foot>, BlendError> {
    let face = topo.face(face_id)?;
    let surface = face.surface();
    // A plane has no parameters of its own (see `plane_side_uv`).
    if let Some((normal, level)) = outward_plane(topo, face_id)? {
        let off = normal.dot(Vec3::new(p.x(), p.y(), p.z())) - level;
        return Ok(Some((p - normal * off, (f64::NAN, f64::NAN), normal)));
    }
    let Some(uv) = surface.project_point(p) else {
        return Ok(None);
    };
    let Some(at) = surface.evaluate(uv.0, uv.1) else {
        return Ok(None);
    };
    let Ok(normal) = surface.normal(uv.0, uv.1).normalize() else {
        return Ok(None);
    };
    Ok(Some((
        at,
        uv,
        if face.is_reversed() { -normal } else { normal },
    )))
}

/// The ball of `radius` resting on both `faces`, nearest the centre `guess`,
/// with its contacts and their parameters; on the side of each face `guess`
/// is on.
fn ball_on_faces(
    topo: &Topology,
    faces: [FaceId; 2],
    radius: f64,
    guess: Point3,
) -> Result<Option<FaceBall>, BlendError> {
    const ROUNDS: usize = 30;
    let mut centre = guess;
    for _ in 0..ROUNDS {
        let (Some(a), Some(b)) = (foot(topo, faces[0], centre)?, foot(topo, faces[1], centre)?)
        else {
            return Ok(None);
        };
        let (off_a, off_b) = (centre - a.0, centre - b.0);
        let (Ok(na), Ok(nb)) = (off_a.normalize(), off_b.normalize()) else {
            return Ok(None);
        };
        let (miss_a, miss_b) = (radius - off_a.length(), radius - off_b.length());
        if miss_a.abs().max(miss_b.abs()) <= 1e-10 * radius.max(1.0) {
            return Ok(Some((centre, [(a.0, a.1), (b.0, b.1)])));
        }
        // The least move, in the plane of the two normals, that puts both
        // distances right.
        let cos = na.dot(nb);
        let det = 1.0 - cos * cos;
        if det <= 1e-12 {
            return Ok(None);
        }
        centre =
            centre + na * ((miss_a - cos * miss_b) / det) + nb * ((miss_b - cos * miss_a) / det);
    }
    Ok(None)
}

/// The edge at `vertex` between `wa` and `wb` along which they are tangent
/// at the vertex.
fn tangent_edge(
    topo: &Topology,
    wa: FaceId,
    wb: FaceId,
    vertex: Point3,
    limit: f64,
) -> Result<Option<EdgeId>, BlendError> {
    let face = topo.face(wa)?;
    let wires: Vec<_> = std::iter::once(face.outer_wire())
        .chain(face.inner_wires().iter().copied())
        .collect();
    for wire in wires {
        for oe in topo.wire(wire)?.edges().to_vec() {
            let edge = topo.edge(oe.edge())?;
            let ends = [
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            ];
            if !ends.iter().any(|&p| (p - vertex).length() <= 1e-7) {
                continue;
            }
            if !topo.faces_of_edge(oe.edge()).contains(&wb) {
                continue;
            }
            let (Some((_, _, na)), Some((_, _, nb))) =
                (foot(topo, wa, vertex)?, foot(topo, wb, vertex)?)
            else {
                continue;
            };
            if na.dot(nb) >= limit {
                return Ok(Some(oe.edge()));
            }
        }
    }
    Ok(None)
}

/// The section of radius `radius` whose ball rests on `f` and on the edge
/// `edge` (tangent to the wall `wall` there), its centre on the side
/// `side_wall` of the wall's outward normal and `side_f` of `f`'s; searched
/// along the edge out from `vertex` to [`REACH_RADII`]. Returns the contact on
/// the edge, the centre, the contact on `f` and its parameters.
#[allow(clippy::too_many_arguments)]
fn ball_on_edge(
    topo: &Topology,
    f: FaceId,
    wall: FaceId,
    other_wall: FaceId,
    edge_id: EdgeId,
    vertex: Point3,
    radius: f64,
    side_wall: f64,
    side_f: f64,
) -> Result<Option<EdgeBall>, BlendError> {
    let edge = topo.edge(edge_id)?;
    let (ps, pe) = (
        topo.vertex(edge.start())?.point(),
        topo.vertex(edge.end())?.point(),
    );
    let curve = edge.curve().clone();
    let (t0, t1) = curve.domain_with_endpoints(ps, pe);
    let (from, to) = if (ps - vertex).length() <= (pe - vertex).length() {
        (t0, t1)
    } else {
        (t1, t0)
    };
    let at = |t: f64| curve.evaluate_with_endpoints(t, ps, pe);
    // The ball tangent to the wall at the edge's point `q`, and how far its
    // centre stands off `f` past the radius.
    let ball = |t: f64| -> Result<Option<(f64, EdgeBall)>, BlendError> {
        let q = at(t);
        let (Some((_, _, n)), Some((_, _, m))) = (foot(topo, wall, q)?, foot(topo, other_wall, q)?)
        else {
            return Ok(None);
        };
        // The walls' mean normal: the wall's own where they are tangent.
        let Ok(n) = (n + m).normalize() else {
            return Ok(None);
        };
        let centre = q + n * (side_wall * radius);
        let Some((on_f, uv_f, nf)) = foot(topo, f, centre)? else {
            return Ok(None);
        };
        Ok(Some((
            side_f * (centre - on_f).dot(nf) - radius,
            (q, centre, on_f, uv_f),
        )))
    };
    // March out along the edge to the first change of sign.
    let length = (at(to) - at(from)).length().max(1e-12);
    let reach = (REACH_RADII * radius / length).min(1.0);
    let Some(first) = ball(from)? else {
        return Ok(None);
    };
    let (mut low, mut g_low) = (from, first.0);
    let mut bracket = None;
    for k in 1..=MARCH_STEPS {
        #[allow(clippy::cast_precision_loss)]
        let t = from + (to - from) * reach * (k as f64 / MARCH_STEPS as f64);
        let Some(here) = ball(t)? else {
            return Ok(None);
        };
        if here.0 == 0.0 || (here.0 > 0.0) != (g_low > 0.0) {
            bracket = Some((low, g_low, t));
            break;
        }
        (low, g_low) = (t, here.0);
    }
    let Some((mut a, mut ga, mut b)) = bracket else {
        return Ok(None);
    };
    let tol = 1e-12 * radius.max(1.0);
    for _ in 0..200 {
        let mid = 0.5 * (a + b);
        let Some(here) = ball(mid)? else {
            return Ok(None);
        };
        if (here.0 > 0.0) == (ga > 0.0) {
            (a, ga) = (mid, here.0);
        } else {
            b = mid;
        }
        if here.0.abs() <= tol || (b - a).abs() <= 1e-15 * (to - from).abs() {
            break;
        }
    }
    let Some((g, (q, centre, on_f, uv_f))) = ball(0.5 * (a + b))? else {
        return Ok(None);
    };
    if g.abs() > 1e-7 * radius.max(1.0) {
        return Ok(None);
    }
    Ok(Some((q, centre, on_f, uv_f)))
}

/// `uv` where it is a surface's parameters; on a plane, which has none of
/// its own, the walk's parameters there, an affine frame on the plane read
/// off three of the stripe's sections on that side (`first` for side 1).
fn plane_side_uv(s: &Stripe, first: bool, point: Point3, uv: (f64, f64)) -> Option<(f64, f64)> {
    if !uv.0.is_nan() {
        return Some(uv);
    }
    let n = s.sections.len();
    let known: Vec<(Point3, (f64, f64))> = [0, n / 2, n.saturating_sub(1)]
        .iter()
        .filter_map(|&i| s.sections.get(i))
        .map(|c| if first { (c.p1, c.uv1) } else { (c.p2, c.uv2) })
        .collect();
    walk_plane_uv(&known, s.sections.first()?.center, point)
}

/// A round between two planes (an exact cylinder, two sections and straight
/// contacts) whose end `which` moves to the section through `centre`, its
/// contacts `on_f` on `f` and `q` on the other plane; the cylinder is kept.
/// `None` where the new end would leave the round no length or turn it
/// round, or either face is not a plane.
fn straight_rebuilt(
    topo: &Topology,
    s: &Stripe,
    which: usize,
    centre: Point3,
    on_f: Point3,
    q: Point3,
    f: FaceId,
) -> Result<Option<Stripe>, BlendError> {
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use brepkit_math::traits::ParametricSurface;
    use brepkit_math::vec::{Point2, Vec2};

    let (Some(start), Some(end)) = (s.sections.first(), s.sections.last()) else {
        return Ok(None);
    };
    let (keep, moved) = if which == 0 {
        (end, start)
    } else {
        (start, end)
    };
    // The new end lies on the same side of the kept one as the old, at a
    // length the round can be built along.
    let along = moved.center - keep.center;
    let Ok(axis) = along.normalize() else {
        return Ok(None);
    };
    if (centre - keep.center).dot(axis) <= 1e-6 * keep.radius.max(1.0) {
        return Ok(None);
    }
    let (p1, p2) = if s.face1 == f { (on_f, q) } else { (q, on_f) };
    let section = CircSection {
        p1,
        p2,
        center: centre,
        ..moved.clone()
    };
    let (first, last) = if which == 0 {
        (section, keep.clone())
    } else {
        (keep.clone(), section)
    };
    let plane = |face: FaceId| -> Result<Option<Vec3>, BlendError> {
        Ok(match topo.face(face)?.surface() {
            FaceSurface::Plane { normal, .. } => Some(*normal),
            FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_)
            | FaceSurface::Nurbs(_) => None,
        })
    };
    let (Some(n1), Some(n2)) = (plane(s.face1)?, plane(s.face2)?) else {
        return Ok(None);
    };
    // The contacts' pcurves, framed as the plane/plane round frames them.
    let pcurve = |n: Vec3, a: Point3, b: Point3| -> Result<Curve2D, BlendError> {
        let adapter = crate::builder_utils::PlaneAdapter::from_normal_and_d(n, 0.0);
        let (u0, v0) = adapter.project_point(a);
        let (u1, v1) = adapter.project_point(b);
        Ok(Curve2D::Line(Line2D::new(
            Point2::new(u0, v0),
            Vec2::new(u1 - u0, v1 - v0),
        )?))
    };
    let mut out = s.clone();
    out.contact1 = crate::analytic::nurbs_line(first.p1, last.p1)?;
    out.contact2 = crate::analytic::nurbs_line(first.p2, last.p2)?;
    out.pcurve1 = pcurve(n1, first.p1, last.p1)?;
    out.pcurve2 = pcurve(n2, first.p2, last.p2)?;
    out.sections = vec![first, last];
    Ok(Some(out))
}

/// The length of a round's last step, between the centres of its last two
/// sections.
fn last_step(sections: &[CircSection]) -> Option<f64> {
    let [.., a, b] = sections else {
        return None;
    };
    Some((b.center - a.center).length())
}

/// The stripe's band, contacts and sections rebuilt through `sections`.
fn rebuilt(
    stripe: &Stripe,
    sections: Vec<CircSection>,
    beyond: [Vec<CircSection>; 2],
) -> Result<Option<Stripe>, BlendError> {
    let Ok(surface) = interpolate_blend_surface(&sections) else {
        return Ok(None);
    };
    let rows = surface.control_points().len();
    if rows < 2 {
        return Ok(None);
    }
    let mut out = stripe.clone();
    out.contact1 = band_side(&surface, 0)?;
    out.contact2 = band_side(&surface, rows - 1)?;
    out.surface = FaceSurface::Nurbs(surface);
    out.sections = sections;
    out.beyond = beyond;
    Ok(Some(out))
}

/// Move the common end of each two rounds meeting smoothly at a corner whose
/// walls are tangent along its third edge to the section through the
/// walls' crossing (see the module docs). Returns how many corners moved.
///
/// Two rounds that end alike along walls bent by a hair move only once the
/// corners are set back (`set_back`): the section they come to share leans
/// off square, and a round cut back at its other end is read as square.
///
/// Rounds ending a hair off the crossing move on to it only where `hairs`
/// is given, which is set when any does.
pub(super) fn hand_over_at_tangent_walls(
    topo: &Topology,
    plan: &FilletPlan,
    stripe_results: &mut [StripeResult],
    kink_degrees: f64,
    hairs: Option<&Cell<bool>>,
    set_back: bool,
) -> Result<usize, BlendError> {
    let mut moved = 0;
    for junction in &plan.junctions {
        if junction.classification != CornerClassification::Junction
            || junction.incident_contours.len() != 2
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
        if i == j {
            continue;
        }
        let vertex = topo.vertex(junction.vertex)?.point();
        if let Some([a, b]) = hand_over(
            topo,
            vertex,
            &stripe_results[i].stripe,
            &stripe_results[j].stripe,
            kink_degrees,
            hairs,
            set_back,
        )? {
            log::debug!(
                "junction {:?}: rounds hand over where their walls meet tangentially",
                junction.vertex
            );
            stripe_results[i].stripe = a;
            stripe_results[j].stripe = b;
            moved += 1;
        }
    }
    Ok(moved)
}

/// A stripe's end at the corner: which end, its section, and the outward
/// direction of the spine there.
struct RoundEnd<'s> {
    which: usize,
    section: &'s CircSection,
    out: Vec3,
}

fn end_of<'s>(
    topo: &Topology,
    s: &'s Stripe,
    vertex: Point3,
) -> Result<Option<RoundEnd<'s>>, BlendError> {
    let end = usize::from(spine_ends_at(topo, s, vertex)?);
    let section = if end == 1 {
        s.sections.last()
    } else {
        s.sections.first()
    };
    let Some(section) = section else {
        return Ok(None);
    };
    let tangent = s
        .spine
        .tangent(topo, if end == 1 { s.spine.length() } else { 0.0 })?;
    let Ok(tangent) = tangent.normalize() else {
        return Ok(None);
    };
    Ok(Some(RoundEnd {
        which: end,
        section,
        out: if end == 1 { tangent } else { -tangent },
    }))
}

/// `a` and `b` rebuilt to end on the section through their walls' tangent
/// crossing at `vertex`; `None` where the corner is not such a one, the
/// section lies on the corner's own, or either round cannot reach it.
fn hand_over(
    topo: &Topology,
    vertex: Point3,
    a: &Stripe,
    b: &Stripe,
    kink_degrees: f64,
    hairs: Option<&Cell<bool>>,
    set_back: bool,
) -> Result<Option<[Stripe; 2]>, BlendError> {
    let limit = kink_cos(kink_degrees);
    let Some((f, wa, wb)) = shared_and_walls(a, b) else {
        return Ok(None);
    };
    let Some(edge) = tangent_edge(topo, wa, wb, vertex, limit)? else {
        return Ok(None);
    };
    let (Some(ea), Some(eb)) = (end_of(topo, a, vertex)?, end_of(topo, b, vertex)?) else {
        return Ok(None);
    };
    // The spines run on into each other.
    if ea.out.dot(eb.out) > -limit {
        return Ok(None);
    }
    let radius = ea.section.radius;
    if (eb.section.radius - radius).abs() > 1e-9 * radius.max(1.0) {
        return Ok(None);
    }
    // At a slight kink the rounds hand over only when asked to (a second
    // try, where the fillet is not made whole without it).
    let (kinked, bend) = match (foot(topo, wa, vertex)?, foot(topo, wb, vertex)?) {
        (Some((_, _, na)), Some((_, _, nb))) => (na.dot(nb) < 1.0 - 1e-6, (na - nb).length()),
        _ => return Ok(None),
    };
    if kinked && kink_degrees <= 0.0 {
        return Ok(None);
    }
    let sides = |s: &Stripe,
                 section: &CircSection,
                 wall: FaceId|
     -> Result<Option<(f64, f64)>, BlendError> {
        let (on_f, on_w) = if s.face1 == f {
            (section.p1, section.p2)
        } else {
            (section.p2, section.p1)
        };
        let (Some((_, _, nf)), Some((_, _, nw))) = (foot(topo, f, on_f)?, foot(topo, wall, on_w)?)
        else {
            return Ok(None);
        };
        let (sf, sw) = (
            (section.center - on_f).dot(nf),
            (section.center - on_w).dot(nw),
        );
        Ok((sf != 0.0 && sw != 0.0).then(|| (sf.signum(), sw.signum())))
    };
    let Some((side_f, side_w)) = sides(a, ea.section, wa)? else {
        return Ok(None);
    };
    if sides(b, eb.section, wb)? != Some((side_f, side_w)) {
        return Ok(None);
    }
    let Some((q, centre, on_f, uv_f)) =
        ball_on_edge(topo, f, wa, wb, edge, vertex, radius, side_w, side_f)?
    else {
        return Ok(None);
    };
    // How far past each round's end the crossing's centre lies.
    let past_a = (centre - ea.section.center).dot(ea.out);
    let past_b = (centre - eb.section.center).dot(eb.out);
    let tol = 1e-9 * radius.max(1.0);
    // A crossing on the corner's own section (to rounding) leaves the
    // rounds ending together already.
    let on_section = 1e-6 * radius.max(1.0);
    let straight =
        |s: &Stripe| matches!(s.surface, FaceSurface::Cylinder(_)) && s.sections.len() == 2;
    // Along walls tangent to the eye the spines may still turn by a hair (up
    // to 1.4e-3), and each round, square to its own, ends up to a radius of
    // that off the crossing, both short of it as well as both past it, or one
    // on it: farther apart than the contacts' ends are matched at, or
    // joined by a face that thin. Both end sections are put on the crossing.
    // Exact cylinders between planes slide to it instead, below.
    let hair = hairs.is_some()
        && !kinked
        && !straight(a)
        && !straight(b)
        && past_a.abs().max(past_b.abs()) <= HAIR * radius
        && past_a.abs().max(past_b.abs()) > 0.1 * on_section
        && (ea.section.center - eb.section.center).length() > TOGETHER;
    if let Some(moved) = hairs.filter(|_| hair) {
        moved.set(true);
    }
    if !hair && (past_a.abs() <= on_section || past_b.abs() <= on_section) {
        return Ok(None);
    }
    // Rounds along walls meeting at a slight kink may both end past the
    // crossing (their section planes, square to spines climbing alike, lean
    // the same way): each is cut back to it. Along tangent walls the
    // crossing lies between the ends, but where plane walls bend by a hair
    // both rounds stop short of it or both run past it: exact cylinders,
    // which each move along their own axis to it. The section leans half the
    // bend off square to each, so it stands off them by `r bend^2 / 8`; where
    // that is more than rounding the bend is wide enough to close as it is.
    let slides = set_back
        && !kinked
        && radius * bend * bend / 8.0 <= SECTION_OFF
        && straight(a)
        && straight(b);
    let meet = hair || slides || (kinked && past_a < 0.0);
    if (past_a > 0.0) == (past_b > 0.0) && !meet {
        return Ok(None);
    }
    let section_for =
        |s: &Stripe, wall: FaceId, t: f64| -> Result<Option<CircSection>, BlendError> {
            let Some((on_w, uv_w, _)) = foot(topo, wall, q)? else {
                return Ok(None);
            };
            if (on_w - q).length() > 1e-3 * radius.max(1.0) {
                return Ok(None);
            }
            let (Some(uv_f), Some(uv_w)) = (
                plane_side_uv(s, s.face1 == f, on_f, uv_f),
                plane_side_uv(s, s.face1 != f, q, uv_w),
            ) else {
                return Ok(None);
            };
            let (p1, p2, uv1, uv2) = if s.face1 == f {
                (on_f, q, uv_f, uv_w)
            } else {
                (q, on_f, uv_w, uv_f)
            };
            Ok(Some(CircSection {
                p1,
                p2,
                center: centre,
                radius,
                uv1,
                uv2,
                t,
            }))
        };
    // A section `share` of the way from one to another: its contacts on the
    // faces by the points that far between theirs, its centre a radius from
    // both, on the sections' side of them.
    let swung = |s: &Stripe,
                 wall: FaceId,
                 from: &CircSection,
                 to: &CircSection,
                 share: f64|
     -> Result<Option<CircSection>, BlendError> {
        let along = |a: Point3, b: Point3| a + (b - a) * share;
        let (one, two) = if s.face1 == f { (f, wall) } else { (wall, f) };
        let (Some((p1, uv1, _)), Some((p2, uv2, _))) = (
            foot(topo, one, along(from.p1, to.p1))?,
            foot(topo, two, along(from.p2, to.p2))?,
        ) else {
            return Ok(None);
        };
        let (Some(uv1), Some(uv2)) = (
            plane_side_uv(s, true, p1, uv1),
            plane_side_uv(s, false, p2, uv2),
        ) else {
            return Ok(None);
        };
        let half = (p2 - p1) * 0.5;
        let middle = p1 + half;
        let toward = along(from.center, to.center) - middle;
        let (Ok(across), rise) = (half.normalize(), radius * radius - half.dot(half)) else {
            return Ok(None);
        };
        let Ok(up) = (toward - across * toward.dot(across)).normalize() else {
            return Ok(None);
        };
        if rise <= 0.0 {
            return Ok(None);
        }
        Ok(Some(CircSection {
            p1,
            p2,
            center: middle + up * rise.sqrt(),
            radius,
            uv1,
            uv2,
            t: from.t + (to.t - from.t) * share,
        }))
    };
    // The ball resting on both faces by the point `share` of the way from
    // one section's centre to another's.
    let rolled = |s: &Stripe,
                  wall: FaceId,
                  from: &CircSection,
                  to: &CircSection,
                  share: f64|
     -> Result<Option<CircSection>, BlendError> {
        let guess = from.center + (to.center - from.center) * share;
        let Some((center, [on_f, on_w])) = ball_on_faces(topo, [f, wall], radius, guess)? else {
            return Ok(None);
        };
        let (Some(uv_f), Some(uv_w)) = (
            plane_side_uv(s, s.face1 == f, on_f.0, on_f.1),
            plane_side_uv(s, s.face1 != f, on_w.0, on_w.1),
        ) else {
            return Ok(None);
        };
        let (p1, p2, uv1, uv2) = if s.face1 == f {
            (on_f.0, on_w.0, uv_f, uv_w)
        } else {
            (on_w.0, on_f.0, uv_w, uv_f)
        };
        Ok(Some(CircSection {
            p1,
            p2,
            center,
            radius,
            uv1,
            uv2,
            t: from.t + (to.t - from.t) * share,
        }))
    };
    // Even steps between the two sections, each contact the foot of a centre
    // straight on the way between theirs.
    let even_bridge = |s: &Stripe,
                       wall: FaceId,
                       from: &CircSection,
                       to: &CircSection|
     -> Result<Option<Vec<CircSection>>, BlendError> {
        const STEPS: u32 = 8;
        let mut between = Vec::with_capacity(STEPS as usize);
        for k in 1..STEPS {
            let share = f64::from(k) / f64::from(STEPS);
            let center = from.center + (to.center - from.center) * share;
            let (one, two) = if s.face1 == f { (f, wall) } else { (wall, f) };
            let (Some((p1, uv1, _)), Some((p2, uv2, _))) =
                (foot(topo, one, center)?, foot(topo, two, center)?)
            else {
                return Ok(None);
            };
            let (Some(uv1), Some(uv2)) = (
                plane_side_uv(s, true, p1, uv1),
                plane_side_uv(s, false, p2, uv2),
            ) else {
                return Ok(None);
            };
            between.push(CircSection {
                p1,
                p2,
                center,
                radius,
                uv1,
                uv2,
                t: from.t + (to.t - from.t) * share,
            });
        }
        Ok(Some(between))
    };
    // At a kink the common section's ball stands off the walls by a hair, and
    // its contact on the wall, on the edge, lies as far past a rolling ball's
    // as the radius times half the kink. The ball rolls on from the round's
    // last kept section (its step `step`) to the common one, each step at
    // most twice the one before; over the last stretch, twice the contact's
    // swing long, the arc swings out to the common one by the square of the
    // way, so neither contact stops or turns back.
    let bridge = |s: &Stripe,
                  wall: FaceId,
                  from: &CircSection,
                  to: &CircSection,
                  step: Option<f64>|
     -> Result<Option<Vec<CircSection>>, BlendError> {
        const SWINGING: f64 = 8.0;
        const MOST: usize = 64;
        if !kinked {
            return Ok(Some(Vec::new()));
        }
        if EVENLY.get() {
            return even_bridge(s, wall, from, to);
        }
        let length = (to.center - from.center).length().max(1e-300);
        let Some(last) = rolled(s, wall, from, to, 1.0)? else {
            return Ok(None);
        };
        let swing = (to.p1 - last.p1).length().max((to.p2 - last.p2).length());
        let stretch = (2.0 * swing / length).clamp(MIN_GRADE, 1.0);
        let even = stretch / SWINGING;
        let mut step = step.map_or(even, |step| (2.0 * step / length).max(even / 64.0));
        let mut between = Vec::new();
        let mut share = 0.0;
        for _ in 0..MOST {
            // No longer a step than leaves the next ones room to shorten.
            let room = ((1.0 - stretch - share) / 2.0).max(even);
            step = step.min(room);
            share += step;
            if share > 1.0 - even / 2.0 {
                break;
            }
            let Some(mut section) = rolled(s, wall, from, to, share)? else {
                return Ok(None);
            };
            let out = (share - (1.0 - stretch)) / stretch;
            if out > 0.0 {
                let t = section.t;
                let Some(swung) = swung(s, wall, &section, to, out * out)? else {
                    return Ok(None);
                };
                section = CircSection { t, ..swung };
            }
            between.push(section);
            step *= 2.0;
        }
        Ok(Some(between))
    };
    // The bridge's sections lie far closer than the walk's: between the last
    // two sections kept, more where the ball rolls on both faces, each twice
    // as far from the bridge as the one before. Straight from the bridge's
    // steps to the walk's, the one cubic through them all swings off the
    // round over the walk's next steps.
    let graded = |s: &Stripe,
                  wall: FaceId,
                  sections: &mut Vec<CircSection>,
                  next: &CircSection|
     -> Result<(), BlendError> {
        let [.., before, from] = sections.as_slice() else {
            return Ok(());
        };
        if EVENLY.get() {
            return Ok(());
        }
        let (before, from) = (before.clone(), from.clone());
        let step = (before.center - from.center).length();
        let mut share = (next.center - from.center).length() / step.max(1e-300);
        let mut added = Vec::new();
        #[allow(clippy::while_float)]
        while share > MIN_GRADE && share < 0.5 {
            let Some(section) = rolled(s, wall, &from, &before, share)? else {
                return Ok(());
            };
            added.push(section);
            share *= 2.0;
        }
        sections.pop();
        sections.extend(added.into_iter().rev());
        sections.push(from);
        Ok(())
    };
    let mut out = Vec::with_capacity(2);
    for (s, e, wall, past) in [(a, &ea, wa, past_a), (b, &eb, wb, past_b)] {
        if straight(s) {
            // A round between two planes: its end section moves along its
            // cylinder to the crossing, back or on alike.
            let Some((on_w, _, _)) = foot(topo, wall, q)? else {
                return Ok(None);
            };
            if (on_w - q).length() > 1e-3 * radius.max(1.0) {
                return Ok(None);
            }
            let Some(stripe) = straight_rebuilt(topo, s, e.which, centre, on_f, q, f)? else {
                return Ok(None);
            };
            out.push(stripe);
            continue;
        }
        // Any other exact round holds only its two end sections, too few to
        // build its band again through: it stays as it is.
        if s.sections.len() < 3 {
            return Ok(None);
        }
        let ahead = |c: &CircSection| (c.center - centre).dot(e.out);
        let mut sections = s.sections.clone();
        let mut beyond = s.beyond.clone();
        if e.which == 0 {
            sections.reverse();
        }
        if hair {
            // The end section moves by a hair, far less than a step.
            let Some(last) = section_for(s, wall, e.section.t)? else {
                return Ok(None);
            };
            sections.pop();
            if sections.last().is_none_or(|before| ahead(before) >= -tol) {
                return Ok(None);
            }
            sections.push(last);
        } else if past < 0.0 {
            // Cut back: the sections past the crossing go to the run-on.
            let keep = sections.iter().rposition(|c| ahead(c) < -tol);
            let Some(keep) = keep else {
                return Ok(None);
            };
            let dropped: Vec<CircSection> = sections.drain(keep + 1..).collect();
            let (before, after) = (&sections[keep], dropped.first());
            let t = after.map_or(before.t, |after| {
                let (da, db) = (-ahead(before), ahead(after));
                before.t + (after.t - before.t) * da / (da + db).max(1e-300)
            });
            let Some(last) = section_for(s, wall, t)? else {
                return Ok(None);
            };
            let Some(between) = bridge(s, wall, &sections[keep], &last, last_step(&sections))?
            else {
                return Ok(None);
            };
            if let Some(next) = between.first() {
                graded(s, wall, &mut sections, next)?;
            }
            sections.extend(between);
            sections.push(last);
            let mut run_on: Vec<CircSection> =
                dropped.into_iter().filter(|c| ahead(c) > tol).collect();
            run_on.extend(beyond[e.which].iter().cloned());
            beyond[e.which] = run_on;
        } else {
            // Carried on through the sections it rolls through past its end.
            let run_on = std::mem::take(&mut beyond[e.which]);
            let (on, rest): (Vec<_>, Vec<_>) = run_on.into_iter().partition(|c| ahead(c) < -tol);
            sections.extend(on);
            let Some(last) = section_for(s, wall, e.section.t)? else {
                return Ok(None);
            };
            let Some(from) = sections.last().cloned() else {
                return Ok(None);
            };
            let Some(between) = bridge(s, wall, &from, &last, last_step(&sections))? else {
                return Ok(None);
            };
            if let Some(next) = between.first() {
                graded(s, wall, &mut sections, next)?;
            }
            sections.extend(between);
            sections.push(last);
            beyond[e.which] = rest;
        }
        if e.which == 0 {
            sections.reverse();
        }
        let Some(stripe) = rebuilt(s, sections, beyond)? else {
            return Ok(None);
        };
        out.push(stripe);
    }
    let (Some(b), Some(a)) = (out.pop(), out.pop()) else {
        return Ok(None);
    };
    Ok(Some([a, b]))
}
