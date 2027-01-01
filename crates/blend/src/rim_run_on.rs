//! A round of a plane face's closed rim whose ball rolls off the rim's wall
//! on to a face joined smoothly to it.
//!
//! Where the wall is lower than the round reaches, along part of the rim,
//! and the face above carries on smoothly from it (an earlier round, or the
//! wall's own next patch), the ball rolls across the edge between them. Its
//! contact is then in pieces, one on each face, that meet on the faces'
//! common edges.
//!
//! The ball touches the plane, so its centre lies the radius under it. The
//! contact on a face is the curve where the face's point, moved the radius
//! in along its normal, lies on that level. Each piece is followed from one
//! crossing of the edges to the next. The round is a band for each face, and
//! the bands meet on the section through the crossing, where both faces have
//! one normal. A face the ball leaves and comes back to has a piece for each
//! stretch, and may be left in several faces.

use std::collections::{HashMap, HashSet};

use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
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
use crate::section::CircSection;
use crate::walker::{chord_params, interpolate_blend_surface};
use crate::{BlendError, BlendResult};

/// Points taken along each edge of a face to find where the contact crosses
/// it.
const ALONG_EDGE: u32 = 256;

/// How far a band's sides may lie off the faces it joins: as far as the
/// builder lets a walked round's sections lie off them.
const OFF_FACE: f64 = 1e-5;

/// Sections from a band's end within which its side runs from the edge the
/// ball crosses, which may lie off the face by a file's gap, to the face.
const NEAR_END: usize = 5;

/// The largest angle between two faces' normals on an edge the ball rolls
/// across, in radians.
const SMOOTH: f64 = 1e-3;

/// The most sections a band is made through.
const MOST_SECTIONS: usize = 4000;

fn failure(why: &str) -> BlendError {
    BlendError::PlanningFailure {
        reason: format!("rounding a rim on to the face past its wall: {why}"),
    }
}

/// The ball rolling under the plane of the rim.
#[derive(Clone, Copy)]
pub struct Ball {
    /// The plane face's outward normal.
    pub up: Vec3,
    /// The plane's height along `up`.
    pub level: f64,
    pub radius: f64,
}

pub fn height(p: Point3, up: Vec3) -> f64 {
    up.dot(p - Point3::new(0.0, 0.0, 0.0))
}

impl Ball {
    /// How far above its level the ball touching a face at `p`, with the
    /// outward normal `out`, has its centre: above zero on the part of the
    /// face the round takes off, and below it on the part it leaves.
    fn over(&self, p: Point3, out: Vec3) -> f64 {
        height(p, self.up) - self.level + self.radius * (1.0 - self.up.dot(out))
    }

    /// The section of the ball touching a face at `p` and the plane.
    pub fn section(&self, p: Point3, out: Vec3, t: f64) -> CircSection {
        let center = p - out * self.radius;
        CircSection {
            p1: center + self.up * self.radius,
            p2: p,
            center,
            radius: self.radius,
            uv1: (0.0, 0.0),
            uv2: (0.0, 0.0),
            t,
        }
    }
}

/// A B-spline face the ball rolls on.
pub struct Wall {
    pub face: FaceId,
    pub surface: NurbsSurface,
    /// +1 where the face's outward side is its surface's, else -1.
    side: f64,
    pub loops: Vec<Vec<OrientedEdge>>,
}

/// The contact at one point of a wall: the point, the outward normal, the
/// height of the ball over its level, the way in (u, v) and in space that
/// the contact runs at unit speed with the part left standing on its left,
/// and the step in (u, v) to the contact. `over` is that height, and `rates`
/// how it changes with u and v.
pub struct Contact {
    pub point: Point3,
    pub out: Vec3,
    pub over: f64,
    pub rates: (f64, f64),
    pub run_uv: (f64, f64),
    run: Vec3,
    back: (f64, f64),
    back_length: f64,
}

impl Wall {
    pub fn read(topo: &Topology, face: FaceId) -> Result<Option<Self>, BlendError> {
        let data = topo.face(face)?;
        let FaceSurface::Nurbs(surface) = data.surface() else {
            return Ok(None);
        };
        Ok(Some(Self {
            face,
            surface: surface.clone(),
            side: if data.is_reversed() { -1.0 } else { 1.0 },
            loops: outward_wires(topo, face, false)?,
        }))
    }

    fn project(&self, p: Point3) -> Option<(f64, f64)> {
        FaceSurface::Nurbs(self.surface.clone()).project_point(p)
    }

    /// The outward normal at `p`, a point on the face.
    fn out(&self, p: Point3) -> Option<Vec3> {
        let (u, v) = self.project(p)?;
        Some(self.surface.normal(u, v).ok()? * self.side)
    }

    pub fn contact(&self, ball: Ball, (u, v): (f64, f64)) -> Option<Contact> {
        let d = self.surface.derivatives(u, v, 2);
        let point = self.surface.evaluate(u, v);
        let (su, sv) = (d[1][0], d[0][1]);
        let (suu, suv, svv) = (d[2][0], d[1][1], d[0][2]);
        let cross = su.cross(sv);
        let length = cross.length();
        if length < 1e-300 {
            return None;
        }
        let normal = cross * (1.0 / length);
        let turn = |by: Vec3| (by - normal * normal.dot(by)) * (self.side / length);
        let out = normal * self.side;
        let nu = turn(suu.cross(sv) + su.cross(suv));
        let nv = turn(suv.cross(sv) + su.cross(svv));
        let gu = ball.up.dot(su - nu * ball.radius);
        let gv = ball.up.dot(sv - nv * ball.radius);
        // The steepest way up over the face, and its rate.
        let (e, f, g) = (su.dot(su), su.dot(sv), sv.dot(sv));
        let det = e * g - f * f;
        let (a, b) = ((g * gu - f * gv) / det, (e * gv - f * gu) / det);
        let rate = gu * a + gv * b;
        if !rate.is_finite() || rate < 1e-20 {
            return None;
        }
        let off = -ball.over(point, out) / rate;
        let back = (off * a, off * b);
        // Along the contact, the height does not change.
        let run = su * -gv + sv * gu;
        let speed = run.length();
        let steepest = su * a + sv * b;
        let way = if out.cross(run).dot(steepest) < 0.0 {
            1.0 / speed
        } else {
            -1.0 / speed
        };
        Some(Contact {
            point,
            out,
            over: ball.over(point, out),
            rates: (gu, gv),
            run_uv: (-gv * way, gu * way),
            run: run * way,
            back_length: (su * back.0 + sv * back.1).length(),
            back,
        })
    }

    /// `(u, v)` kept to the surface: round it where it closes, else at its
    /// edge.
    fn inside(&self, (u, v): (f64, f64)) -> (f64, f64) {
        let keep = |t: f64, (lo, hi): (f64, f64), round: bool| {
            if round {
                lo + (t - lo).rem_euclid(hi - lo)
            } else {
                t.clamp(lo, hi)
            }
        };
        (
            keep(u, self.surface.domain_u(), self.surface.is_periodic_u()),
            keep(v, self.surface.domain_v(), self.surface.is_periodic_v()),
        )
    }

    /// The contact nearest `(u, v)`.
    fn settle(&self, ball: Ball, mut uv: (f64, f64)) -> Option<((f64, f64), Contact)> {
        for _ in 0..30 {
            let at = self.contact(ball, uv)?;
            if at.back_length <= 1e-11 * ball.radius.max(1.0) {
                return Some((uv, at));
            }
            uv = self.inside((uv.0 + at.back.0, uv.1 + at.back.1));
        }
        let at = self.contact(ball, uv)?;
        (at.back_length <= 1e-8 * ball.radius.max(1.0)).then_some((uv, at))
    }

    /// The sections of the ball from the one at `from` to the one at `to`,
    /// about `step` apart.
    fn follow(
        &self,
        ball: Ball,
        from: &CircSection,
        to: &CircSection,
        step: f64,
    ) -> Result<Vec<CircSection>, BlendError> {
        let lost = || failure("the ball's contact cannot be followed");
        let mut sections = vec![from.clone()];
        // The faces may not agree to the last digit on where the contact
        // crosses their edge, and on this face it may start a hair past it.
        let mut uv = self.project(from.p2).ok_or_else(lost)?;
        let mut at = self.contact(ball, uv).ok_or_else(lost)?;
        loop {
            let left = to.p2 - at.point;
            let distance = left.length();
            // The first step may start where the last one ends.
            let near = distance <= 1.5 * step && left.dot(at.run) > 0.0;
            if near && distance <= 0.75 * step {
                sections.push(to.clone());
                return Ok(sections);
            }
            let go = if near { 0.5 * distance } else { step };
            let half = self.inside((
                (0.5 * go).madd(at.run_uv.0, uv.0),
                (0.5 * go).madd(at.run_uv.1, uv.1),
            ));
            let mid = self.contact(ball, half).ok_or_else(lost)?;
            let guess = self.inside((go.madd(mid.run_uv.0, uv.0), go.madd(mid.run_uv.1, uv.1)));
            let (next_uv, next) = self.settle(ball, guess).ok_or_else(lost)?;
            let moved = next.point - at.point;
            if !(0.5 * go..=1.5 * go).contains(&moved.length()) || moved.dot(at.run) <= 0.0 {
                return Err(lost());
            }
            (uv, at) = (next_uv, next);
            sections.push(ball.section(at.point, at.out, 0.0));
            if sections.len() > MOST_SECTIONS {
                return Err(failure("the ball's contact does not end"));
            }
        }
    }

    /// How far `p` lies off the face's surface.
    pub fn off(&self, p: Point3) -> Option<f64> {
        let (u, v) = self.project(p)?;
        Some((self.surface.evaluate(u, v) - p).length())
    }

    /// The spans between `sections` where the band's `side` lies off the
    /// face by more than `OFF_FACE`, or than `gap` near its ends, with the
    /// contact to add in each; and how far it lies off.
    pub fn loose(
        &self,
        sections: &[CircSection],
        side: &NurbsCurve,
        gap: f64,
        between: impl Fn(&CircSection, &CircSection, Point3) -> Option<CircSection>,
    ) -> Option<(Vec<(usize, CircSection)>, f64)> {
        let params = chord_params(sections)?;
        let mut loose = Vec::new();
        let mut farthest: f64 = 0.0;
        for (k, pair) in params.windows(2).enumerate() {
            let at = |x: f64| side.evaluate((pair[1] - pair[0]).madd(x, pair[0]));
            let limit = if k < NEAR_END || k + NEAR_END >= params.len() - 1 {
                gap
            } else {
                OFF_FACE
            };
            let mut off: f64 = 0.0;
            for x in [0.25, 0.5, 0.75] {
                off = off.max(self.off(at(x))?);
            }
            if off > limit {
                let between = between(&sections[k], &sections[k + 1], at(0.5))?;
                loose.push((k, between));
                farthest = farthest.max(off);
            }
        }
        Some((loose, farthest))
    }
}

/// Where the ball's contact crosses an edge.
#[derive(Clone)]
pub struct Crossing {
    /// The fraction along the edge from its start.
    pub s: f64,
    /// How far the edge lies off the faces there.
    pub gap: f64,
    pub section: CircSection,
}

/// An edge of the faces the ball rolls on.
pub struct Cut {
    /// In the edge's order.
    pub crossings: Vec<Crossing>,
    /// Whether the round takes off the edge's start.
    pub starts_off: bool,
}

/// The crossings of `edge` by the ball's contact, read on `wall`.
pub fn cut_edge(topo: &Topology, ball: Ball, wall: &Wall, edge: EdgeId) -> Result<Cut, BlendError> {
    let curve = Curve::read(topo, edge)?;
    let over = |s: f64| -> Result<(f64, Point3, Vec3), BlendError> {
        let p = curve.at(curve.param(s));
        let out = wall.out(p).ok_or_else(|| failure("an edge off its face"))?;
        Ok((ball.over(p, out), p, out))
    };
    let mut crossings = Vec::new();
    let mut before = over(0.0)?.0;
    let starts_off = before > 0.0;
    let mut s0 = 0.0;
    for k in 1..=ALONG_EDGE {
        let s1 = f64::from(k) / f64::from(ALONG_EDGE);
        let now = over(s1)?.0;
        if (now > 0.0) != (before > 0.0) {
            let (mut lo, mut hi) = (s0, s1);
            loop {
                let mid = 0.5 * (lo + hi);
                if mid <= lo || mid >= hi {
                    break;
                }
                if (over(mid)?.0 > 0.0) == (before > 0.0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let (_, p, out) = over(hi)?;
            crossings.push(Crossing {
                s: hi,
                gap: wall.off(p).ok_or_else(|| failure("an edge off its face"))?,
                section: ball.section(p, out, 0.0),
            });
        }
        (before, s0) = (now, s1);
    }
    Ok(Cut {
        crossings,
        starts_off,
    })
}

/// A crossing: the edge, and which of its crossings.
type At = (EdgeId, usize);

/// One piece of the round: the wall it rests on, the crossings its contact
/// runs from and to, and its sections, in the order the wall's outward wire
/// runs its contact.
struct Piece {
    /// Its place in [`Plan::walls`].
    wall: usize,
    from: At,
    to: At,
    sections: Vec<CircSection>,
    band: NurbsSurface,
}

struct Plan {
    floor: FaceId,
    rim: EdgeId,
    ball: Ball,
    walls: Vec<Wall>,
    /// In the order the plane face runs them.
    pieces: Vec<Piece>,
    cuts: HashMap<EdgeId, Cut>,
}

/// The round of `edge_sets` where it is one closed rim of a plane face on a
/// B-spline wall that the ball rolls off, on to faces joined smoothly to it,
/// along part of the rim. The result is a new solid, and `solid` stays as it
/// was.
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

/// The crossings at which the kept parts of `wall`'s wires end, and those at
/// which they start again.
fn ends(wall: &Wall, cuts: &HashMap<EdgeId, Cut>) -> (Vec<At>, Vec<At>) {
    let (mut stop, mut start) = (Vec::new(), Vec::new());
    for oe in wall.loops.iter().flatten() {
        let Some(cut) = cuts.get(&oe.edge()) else {
            continue;
        };
        let mut off = cut.starts_off;
        for k in 0..cut.crossings.len() {
            // Along the edge the round's part ends here where `off` holds.
            if off == oe.is_forward() {
                start.push((oe.edge(), k));
            } else {
                stop.push((oe.edge(), k));
            }
            off = !off;
        }
    }
    (stop, start)
}

/// How far round the rim, as its wall's wire runs it, the ball at `section`
/// rests: a fraction of the way from the rim's start.
fn round_rim(curve: &Curve, forward: bool, section: &CircSection) -> f64 {
    let off = |s: f64| (curve.at(curve.param(s)) - section.p1).length();
    let share = |k: u32| f64::from(k) / f64::from(ALONG_EDGE);
    let near = (0..ALONG_EDGE)
        .map(share)
        .min_by(|&a, &b| off(a).total_cmp(&off(b)))
        .unwrap_or(0.0);
    let (mut lo, mut hi) = (near - share(1), near + share(1));
    let round = |s: f64| s.rem_euclid(1.0);
    for _ in 0..60 {
        let (a, b) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
        if off(round(a)) < off(round(b)) {
            hi = b;
        } else {
            lo = a;
        }
    }
    let s = round(f64::midpoint(lo, hi));
    if forward { s } else { round(1.0 - s) }
}

/// Whether the wall runs down from the plane at the rim, so that the rim is
/// convex.
pub fn convex(
    topo: &Topology,
    wall: &Wall,
    rim: OrientedEdge,
    up: Vec3,
) -> Result<bool, BlendError> {
    let points = edge_points(topo, rim.edge(), rim.is_forward(), 64)?;
    for pair in points.windows(2) {
        let out = wall
            .out(pair[0])
            .ok_or_else(|| failure("a rim off its wall"))?;
        if out.cross((pair[1] - pair[0]).normalize()?).dot(up) > -1e-3 {
            return Ok(false);
        }
    }
    Ok(true)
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
    // The faces the ball rolls on, found from the wall across the edges its
    // contact crosses.
    let mut cuts: HashMap<EdgeId, Cut> = HashMap::new();
    let mut known = HashSet::from([wall.face]);
    let mut walls = vec![wall];
    let mut next = 0;
    while next < walls.len() {
        let wall = &walls[next];
        let mut beyond = Vec::new();
        for edge in wall.loops.iter().flatten().map(OrientedEdge::edge) {
            if edge == rim || cuts.contains_key(&edge) {
                continue;
            }
            let mut cut = cut_edge(topo, ball, wall, edge)?;
            if !cut.crossings.is_empty() {
                let users = faces_using(topo, solid, edge)?;
                let &[a, b] = users.as_slice() else {
                    return Ok(None);
                };
                // The wall's own seam: the usual walk takes a contact
                // across it.
                if a == b {
                    return Ok(None);
                }
                let face = if a == wall.face { b } else { a };
                let Some(other) = Wall::read(topo, face)? else {
                    return Ok(None);
                };
                for crossing in &mut cut.crossings {
                    let p = crossing.section.p2;
                    let (Some(here), Some(there)) = (wall.out(p), other.out(p)) else {
                        return Ok(None);
                    };
                    let gap = other.off(p).unwrap_or(f64::INFINITY);
                    crossing.gap = crossing.gap.max(gap);
                    let angle = here.cross(there).length();
                    if here.dot(there) < 0.0 || angle > SMOOTH {
                        return Ok(None);
                    }
                }
                if known.insert(face) {
                    beyond.push(other);
                }
            }
            cuts.insert(edge, cut);
        }
        if next == 0 && beyond.is_empty() {
            return Ok(None);
        }
        walls.extend(beyond);
        next += 1;
    }
    // Each wall's stretches of the contact: from each crossing its kept part
    // ends at to the next one round the rim that it starts at.
    let rim_curve = Curve::read(topo, rim)?;
    let crossing = |(edge, k): At| -> Result<&Crossing, BlendError> {
        cuts.get(&edge)
            .and_then(|cut| cut.crossings.get(k))
            .ok_or_else(|| failure("a crossing of no edge"))
    };
    let mut left: Vec<(usize, At, At)> = Vec::new();
    for (k, wall) in walls.iter().enumerate() {
        let (stops, starts) = ends(wall, &cuts);
        if stops.len() != starts.len() || stops.is_empty() {
            return Err(failure("a face the ball does not leave where it came on"));
        }
        let place = |at: At| -> Result<f64, BlendError> {
            let section = &crossing(at)?.section;
            Ok(round_rim(&rim_curve, rim_use.is_forward(), section))
        };
        let starts: Vec<(At, f64)> = starts
            .into_iter()
            .map(|at| Ok((at, place(at)?)))
            .collect::<Result<_, BlendError>>()?;
        for stop in stops {
            let from = place(stop)?;
            let on = |s: f64| (s - from).rem_euclid(1.0);
            let next = starts.iter().min_by(|a, b| on(a.1).total_cmp(&on(b.1)));
            if let Some(&(start, _)) = next {
                left.push((k, stop, start));
            }
        }
    }
    // The pieces in the order the plane face runs them: each starts where
    // the wall's kept part starts, the one before it having ended there.
    let mut pieces = Vec::with_capacity(left.len());
    let first = left[0].2;
    let mut at = first;
    loop {
        let k = left
            .iter()
            .position(|&(_, _, start)| start == at)
            .ok_or_else(|| failure("the ball's contact does not close"))?;
        let (wall, stop, start) = left.swap_remove(k);
        let (from, to) = (crossing(stop)?, crossing(start)?);
        let (sections, band) = piece(ball, &walls[wall], from, to)?;
        pieces.push(Piece {
            wall,
            from: stop,
            to: start,
            sections,
            band,
        });
        at = stop;
        if at == first {
            break;
        }
    }
    if !left.is_empty() {
        return Err(failure("the ball's contact is in two loops"));
    }
    let plan = Plan {
        floor,
        rim,
        ball,
        walls,
        pieces,
        cuts,
    };
    // The plane face runs each wall's contact the other way.
    let mut side = Vec::new();
    for piece in &plan.pieces {
        side.extend(piece.sections.iter().skip(1).rev().map(|s| s.p1));
    }
    floor_holds(topo, plan.floor, plan.rim, up, &side)?;
    Ok(Some(plan))
}

/// The side of `band` on the plane (`row` 0) or on the wall (`row` 2).
pub fn side(band: &NurbsSurface, row: usize) -> Result<NurbsCurve, BlendError> {
    Ok(NurbsCurve::new(
        band.degree_v(),
        band.knots_v().to_vec(),
        band.control_points()[row].clone(),
        band.weights()[row].clone(),
    )?)
}

/// The band on `wall` between two sections, through sections close enough
/// that its side lies on the wall; with those sections.
fn piece(
    ball: Ball,
    wall: &Wall,
    from: &Crossing,
    to: &Crossing,
) -> Result<(Vec<CircSection>, NurbsSurface), BlendError> {
    let limit = OFF_FACE.max(2.0 * from.gap.max(to.gap));
    let (from, to) = (&from.section, &to.section);
    let step = (0.25 * ball.radius).min((to.p2 - from.p2).length() / 8.0);
    if step.is_nan() || step <= 1e-6 * ball.radius {
        return Err(failure("the ball barely crosses the edge"));
    }
    let mut sections = wall.follow(ball, from, to, step)?;
    loop {
        // Where the rim bends tighter than the ball can follow, the contact
        // on the plane runs backwards.
        if sections
            .windows(2)
            .any(|pair| (pair[1].p1 - pair[0].p1).dot(pair[1].p2 - pair[0].p2) <= 0.0)
        {
            return Err(failure("the rim bends tighter than the radius"));
        }
        let band = interpolate_blend_surface(&sections)?;
        let (loose, off) = wall
            .loose(&sections, &side(&band, 2)?, limit, |_, _, p| {
                let (_, contact) = wall.settle(ball, wall.project(p)?)?;
                Some(ball.section(contact.point, contact.out, 0.0))
            })
            .ok_or_else(|| failure("a band off its wall"))?;
        if loose.is_empty() {
            return Ok((sections, band));
        }
        if sections.len() + loose.len() > MOST_SECTIONS {
            return Err(failure(&format!("a band lies {off:.1e} off its wall")));
        }
        log::debug!(
            "rim run on: {} sections, {} spans up to {off:.1e} off",
            sections.len(),
            loose.len()
        );
        for (k, section) in loose.into_iter().rev() {
            sections.insert(k + 1, section);
        }
    }
}

/// Whether `p` lies inside the polygon `outline`.
fn inside(outline: &[(f64, f64)], p: (f64, f64)) -> bool {
    let mut odd = false;
    for k in 0..outline.len() {
        let (a, b) = (outline[k], outline[(k + 1) % outline.len()]);
        if (a.1 > p.1) != (b.1 > p.1) && p.0 < (b.0 - a.0) * (p.1 - a.1) / (b.1 - a.1) + a.0 {
            odd = !odd;
        }
    }
    odd
}

/// Whether segments `a` and `b` cross or touch.
fn meet(a: [(f64, f64); 2], b: [(f64, f64); 2]) -> bool {
    let apart = |x: [f64; 4]| x[0].max(x[1]) < x[2].min(x[3]) || x[2].max(x[3]) < x[0].min(x[1]);
    if apart([a[0].0, a[1].0, b[0].0, b[1].0]) || apart([a[0].1, a[1].1, b[0].1, b[1].1]) {
        return false;
    }
    let turn = |p: (f64, f64), q: (f64, f64), r: (f64, f64)| {
        (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0)
    };
    turn(a[0], a[1], b[0]) * turn(a[0], a[1], b[1]) <= 0.0
        && turn(b[0], b[1], a[0]) * turn(b[0], b[1], a[1]) <= 0.0
}

/// Checks that the round's `side` on the plane face `floor` crosses neither itself nor
/// the face's other wires, and has each of them on the side the rim had it.
pub fn floor_holds(
    topo: &Topology,
    floor: FaceId,
    rim: EdgeId,
    up: Vec3,
    side: &[Point3],
) -> Result<(), BlendError> {
    let (Some(&origin), Some(&next)) = (side.first(), side.get(1)) else {
        return Err(failure("a round with no side on the plane"));
    };
    let x = (next - origin).normalize()?;
    let y = up.cross(x);
    let flat = |p: Point3| ((p - origin).dot(x), (p - origin).dot(y));
    let new: Vec<(f64, f64)> = side.iter().copied().map(flat).collect();
    let n = new.len();
    let segment = |k: usize| [new[k], new[(k + 1) % n]];
    for i in 0..n {
        for j in i + 2..n {
            if (j + 1) % n != i && meet(segment(i), segment(j)) {
                return Err(failure("the round's side on the plane crosses itself"));
            }
        }
    }
    for wire in outward_wires(topo, floor, false)? {
        if wire.iter().any(|oe| oe.edge() == rim) {
            if wire.len() != 1 {
                return Err(failure("a closed rim in a longer wire"));
            }
            continue;
        }
        let rim: Vec<(f64, f64)> = edge_points(topo, rim, true, 4 * ALONG_EDGE)?
            .into_iter()
            .map(flat)
            .collect();
        for oe in wire {
            let points: Vec<(f64, f64)> = edge_points(topo, oe.edge(), true, ALONG_EDGE)?
                .into_iter()
                .map(flat)
                .collect();
            if inside(&new, points[0]) != inside(&rim, points[0])
                || points
                    .windows(2)
                    .any(|pair| (0..n).any(|k| meet([pair[0], pair[1]], segment(k))))
            {
                return Err(failure("the round reaches another wire of the plane face"));
            }
        }
    }
    Ok(())
}

/// A cut edge's pieces from its start to its end, `None` for those the round
/// takes off.
type Pieces = Vec<Option<EdgeId>>;

/// The round of `plan` on `solid`, as a new solid.
#[allow(clippy::too_many_lines)]
fn make(topo: &mut Topology, solid: SolidId, plan: &Plan) -> Result<SolidId, BlendError> {
    // Each crossing's vertex on the edge, its vertex on the plane, and the
    // arc from the first to the second; and each cut edge's pieces.
    let mut meets: HashMap<At, (VertexId, VertexId, EdgeId)> = HashMap::new();
    let mut pieces: HashMap<EdgeId, Pieces> = HashMap::new();
    let mut cut_edges: Vec<(&EdgeId, &Cut)> = plan.cuts.iter().collect();
    cut_edges.sort_by_key(|(edge, _)| edge.index());
    for (&edge, cut) in cut_edges {
        if cut.crossings.is_empty() {
            let kept = (!cut.starts_off).then_some(edge);
            pieces.insert(edge, vec![kept]);
            continue;
        }
        let data = topo.edge(edge)?.clone();
        let curve = Curve::read(topo, edge)?;
        let mut stops = vec![(0.0, data.start())];
        for (k, crossing) in cut.crossings.iter().enumerate() {
            let s = &crossing.section;
            let on = topo.add_vertex(Vertex::new(s.p2, ON.max(2.0 * crossing.gap)));
            let foot = topo.add_vertex(Vertex::new(s.p1, ON));
            let meridian = topo.add_edge(Edge::new(on, foot, arc(s.center, s.p2, s.p1)?));
            meets.insert((edge, k), (on, foot, meridian));
            stops.push((crossing.s, on));
        }
        stops.push((1.0, data.end()));
        let mut off = cut.starts_off;
        let mut made = Vec::new();
        for pair in stops.windows(2) {
            made.push(if off {
                None
            } else {
                Some(topo.add_edge(Edge::with_tolerance(
                    pair[0].1,
                    pair[1].1,
                    curve.piece(pair[0].0, pair[1].0)?,
                    data.tolerance(),
                )))
            });
            off = !off;
        }
        pieces.insert(edge, made);
    }

    let mut floor_run = Vec::new();
    let mut new_faces = Vec::new();
    // Each piece's contact with its wall, from where to where.
    let mut contacts: Vec<(VertexId, VertexId, EdgeId)> = Vec::new();
    for piece in &plan.pieces {
        let meet = |at: At| {
            meets
                .get(&at)
                .copied()
                .ok_or_else(|| failure("a crossing of no edge"))
        };
        let ((on0, foot0, arc0), (on1, foot1, arc1)) = (meet(piece.from)?, meet(piece.to)?);
        let contact = topo.add_edge(Edge::new(
            on0,
            on1,
            EdgeCurve::NurbsCurve(side(&piece.band, 2)?),
        ));
        let foot = topo.add_edge(Edge::new(
            foot0,
            foot1,
            EdgeCurve::NurbsCurve(side(&piece.band, 0)?),
        ));
        floor_run.push(OrientedEdge::new(foot, false));
        contacts.push((on0, on1, contact));
        let middle = &piece.sections[piece.sections.len() / 2];
        let out = ((middle.p1 - middle.center) + (middle.p2 - middle.center)).normalize()?;
        let band_loop = along(
            topo,
            &[contact, arc0, foot, arc1],
            &[on1, on0, foot0, foot1],
        )?;
        new_faces.push(add_face(
            topo,
            FaceSurface::Nurbs(piece.band.clone()),
            &[band_loop],
            (middle.center + out * middle.radius, out),
            false,
        )?);
    }

    // The walls, the parts of their wires that the round takes off replaced
    // by the contacts.
    for (place, wall) in plan.walls.iter().enumerate() {
        // The wires the round leaves whole, and the kept parts of the rest.
        let mut whole = Vec::new();
        let mut runs: Vec<Vec<OrientedEdge>> = Vec::new();
        for wire in &wall.loops {
            let mut items: Vec<Option<OrientedEdge>> = Vec::new();
            for oe in wire {
                if oe.edge() == plan.rim {
                    items.push(None);
                    continue;
                }
                let cut = pieces
                    .get(&oe.edge())
                    .ok_or_else(|| failure("an edge not looked at"))?;
                let run = cut.iter().map(|p| p.map(|e| OrientedEdge::new(e, true)));
                if oe.is_forward() {
                    items.extend(run);
                } else {
                    items.extend(run.rev().map(|p| p.map(|oe| flip(&[oe])[0])));
                }
            }
            let kept = items.iter().flatten().count();
            if kept == items.len() {
                whole.push(wire.clone());
                continue;
            }
            if kept == 0 {
                // The rim's own loop goes whole.
                if wire.iter().all(|oe| oe.edge() == plan.rim) {
                    continue;
                }
                return Err(failure("the round takes off a whole wire of its wall"));
            }
            let gap = items.iter().position(Option::is_none).unwrap_or(0);
            items.rotate_left(gap);
            runs.extend(
                items
                    .split(Option::is_none)
                    .filter(|run| !run.is_empty())
                    .map(|run| run.iter().copied().flatten().collect()),
            );
        }
        // Each contact runs from where a kept part ends to where one starts.
        let mut on: Vec<(&Piece, (VertexId, VertexId, EdgeId))> = plan
            .pieces
            .iter()
            .zip(contacts.iter().copied())
            .filter(|(piece, _)| piece.wall == place)
            .collect();
        let mut made: Vec<(Point3, Vec<OrientedEdge>)> = Vec::new();
        while let Some(mut run) = runs.pop() {
            let begin = run
                .first()
                .map(|oe| Ok::<_, BlendError>(oe.oriented_start(topo.edge(oe.edge())?)))
                .ok_or_else(|| failure("a kept part of no edge"))??;
            loop {
                let last = run
                    .last()
                    .copied()
                    .ok_or_else(|| failure("a kept part of no edge"))?;
                let end = last.oriented_end(topo.edge(last.edge())?);
                let k = on
                    .iter()
                    .position(|(_, (from, _, _))| *from == end)
                    .ok_or_else(|| failure("a wall its contact does not meet"))?;
                let (piece, (_, to, contact)) = on.swap_remove(k);
                run.push(OrientedEdge::new(contact, true));
                if to == begin {
                    made.push((piece.sections[piece.sections.len() / 2].p2, run));
                    break;
                }
                let mut next = None;
                for (k, other) in runs.iter().enumerate() {
                    if let Some(oe) = other.first()
                        && oe.oriented_start(topo.edge(oe.edge())?) == to
                    {
                        next = Some(k);
                    }
                }
                let k = next.ok_or_else(|| failure("a wall its contact does not meet"))?;
                run.extend(runs.swap_remove(k));
            }
        }
        if made.is_empty() || !on.is_empty() {
            return Err(failure("a wall its contact does not meet"));
        }
        // A wall left in several faces, each with one of these loops.
        if made.len() > 1 && !whole.is_empty() {
            return Err(failure("a wall left in pieces with holes in it"));
        }
        for (at, run) in made {
            // The outline first, as the wall has it.
            let mut loops = whole.clone();
            let first = |wires: &[Vec<OrientedEdge>]| Some(wires.first()?.first()?.edge());
            let outline = first(&wall.loops) != first(&loops);
            loops.insert(if outline { 0 } else { loops.len() }, run);
            let surface = topo.face(wall.face)?.surface().clone();
            let out = outward(topo, wall.face, at)?;
            let face = add_face(topo, surface, &loops, (at, out), false)?;
            carry_pcurves(topo, wall.face, face)?;
            new_faces.push(face);
        }
    }

    // The plane face, the round's side in place of the rim.
    let loops: Vec<Vec<OrientedEdge>> = outward_wires(topo, plan.floor, false)?
        .into_iter()
        .map(|wire| {
            if wire.iter().any(|oe| oe.edge() == plan.rim) {
                floor_run.clone()
            } else {
                wire
            }
        })
        .collect();
    let surface = topo.face(plan.floor)?.surface().clone();
    let at = plan.pieces[0].sections[0].p1;
    let floor = add_face(topo, surface, &loops, (at, plan.ball.up), false)?;
    carry_pcurves(topo, plan.floor, floor)?;
    new_faces.push(floor);

    let changed: HashSet<FaceId> = plan
        .walls
        .iter()
        .map(|wall| wall.face)
        .chain([plan.floor])
        .collect();
    let input = topo.solid(solid)?.clone();
    let mut faces = Vec::new();
    for face in topo.shell(input.outer_shell())?.faces().to_vec() {
        if !changed.contains(&face) {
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
    Ok(result)
}
